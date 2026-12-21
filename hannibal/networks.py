"""The network modules StarAgent is built from: the observation encoders (map image,
entity tokens), the MLP trunk, and the policy heads (factorized action, target pointer,
continuous parameters). agent.py wires them together."""

import math

import torch
import torch.nn as nn
import torch.nn.functional as F


class MLP(nn.Module):
    """Linear layers, each hidden one followed by an optional LayerNorm and an activation.
    SiLU by default: with ReLU, half the units of the trunk went dead in training and the
    policy stopped telling states apart."""
    def __init__(
        self,
        input_dim,
        hidden_dim,
        output_dim,
        n_layers,
        act=nn.SiLU,
        layer_norm: bool = False,
        init_orthogonal: bool = False,
        output_gain: float = 1.0,
        hidden_gain: float | None = None,
    ):
        super().__init__()
        assert n_layers >= 2, "MLP must have at least two layers"
        if hidden_gain is None:
            hidden_gain = math.sqrt(2.0)

        layers = []
        in_dim = input_dim
        for layer_idx in range(n_layers):
            out_dim = output_dim if layer_idx == n_layers - 1 else hidden_dim
            layers.append(nn.Linear(in_dim, out_dim))
            if layer_idx != n_layers - 1:
                if layer_norm:
                    layers.append(nn.LayerNorm(out_dim))
                layers.append(act())
            in_dim = out_dim

        self.model = nn.Sequential(*layers)

        if init_orthogonal:
            linears = [m for m in self.model if isinstance(m, nn.Linear)]
            last_idx = len(linears) - 1
            for idx, layer in enumerate(linears):
                gain = output_gain if idx == last_idx else hidden_gain
                nn.init.orthogonal_(layer.weight, gain)
                if layer.bias is not None:
                    nn.init.zeros_(layer.bias)

    def forward(self, x):
        return self.model(x)


def _group_norm(channels: int) -> nn.GroupNorm:
    return nn.GroupNorm(min(8, channels), channels)


class ResBlock(nn.Module):
    """3x3 residual block. GroupNorm has no batch statistics, so the block gives the
    same output in rollouts (batch 1), PPO updates (batch 64) and eval mode."""
    def __init__(self, channels: int):
        super().__init__()
        self.conv1 = nn.Conv2d(channels, channels, kernel_size=3, padding=1)
        self.norm1 = _group_norm(channels)
        self.conv2 = nn.Conv2d(channels, channels, kernel_size=3, padding=1)
        self.norm2 = _group_norm(channels)
        self.act = nn.SiLU()

    def forward(self, x):
        out = self.act(self.norm1(self.conv1(x)))
        out = self.norm2(self.conv2(out))
        return self.act(out + x)


class ImageFeatureExtractor(nn.Module):
    """Strided CNN (64x64 -> 32 -> 16 -> 8) with a position-aware output.

    The 8x8 map is flattened into a linear layer instead of global average pooling,
    so the features still encode *where* things are on the map.
    """
    def __init__(self, in_channels: int, channels=(32, 64, 64), out_dim: int = 256, input_size: int = 64):
        super().__init__()
        layers = []
        prev = in_channels
        for ch in channels:
            layers += [
                nn.Conv2d(prev, ch, kernel_size=3, stride=2, padding=1),
                _group_norm(ch),
                nn.SiLU(),
                ResBlock(ch),
            ]
            prev = ch
        self.backbone = nn.Sequential(*layers)
        self.squeeze = nn.Sequential(nn.Conv2d(prev, 16, kernel_size=1), nn.SiLU())
        spatial = input_size // (2 ** len(channels))
        self.proj = nn.Sequential(nn.Flatten(), nn.Linear(16 * spatial * spatial, out_dim), nn.SiLU())
        self.out_dim = out_dim

    def forward(self, x):
        return self.proj(self.squeeze(self.backbone(x)))


class FactorizedActionHead(nn.Module):
    """Two-stage categorical head for factorized action selection."""
    def __init__(self, input_dim: int, action_type_sizes: list[int], init_gain: float = 0.01):
        super().__init__()
        self.type_head = nn.Linear(input_dim, len(action_type_sizes))
        action_heads = [nn.Linear(input_dim, size) for size in action_type_sizes]
        # Small orthogonal init: the first policy is near-uniform but gradients still
        # depend on the state (standard PPO practice).
        for layer in [self.type_head, *action_heads]:
            nn.init.orthogonal_(layer.weight, init_gain)
            nn.init.zeros_(layer.bias)
        self.action_heads = nn.ModuleList(action_heads)

    def forward(self, x):
        type_logits = self.type_head(x)
        action_logits = [head(x) for head in self.action_heads]
        return type_logits, action_logits


class EntityEncoder(nn.Module):
    """Transformer over entity tokens with a learned unit-type embedding.

    Token columns: [type_index, group, numeric features...]
      type_index: UnitTypeId value + 1 (0 = padding)
      group:      0 own unit, 1 enemy unit, 2 own structure, 3 enemy structure
    Returns (per-token outputs, pooled vector). Pooling is a mean per group plus the
    log token count per group, so "2 marines" and "30 marines" stay distinguishable.
    """
    N_GROUPS = 4

    def __init__(self, n_unit_types: int, n_numeric: int, d_model: int = 128, n_heads: int = 4,
                 n_layers: int = 2, out_dim: int = 256, max_tokens: int = 64):
        super().__init__()
        self.type_embed = nn.Embedding(n_unit_types, d_model, padding_idx=0)
        self.group_embed = nn.Embedding(self.N_GROUPS, d_model)
        self.numeric_proj = nn.Linear(n_numeric, d_model)
        layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=n_heads,
            dim_feedforward=2 * d_model,
            dropout=0.0,          # dropout would make rollout and update log-probs disagree
            batch_first=True,
            norm_first=True,
        )
        self.transformer = nn.TransformerEncoder(
            layer,
            num_layers=n_layers,
            norm=nn.LayerNorm(d_model),
            enable_nested_tensor=False,
        )
        self.pool_proj = nn.Sequential(nn.Linear(self.N_GROUPS * (d_model + 1), out_dim), nn.SiLU())
        self.n_unit_types = n_unit_types
        self.count_scale = math.log1p(max_tokens)
        self.d_model = d_model
        self.out_dim = out_dim

    def forward(self, entities, mask):
        valid = mask > 0.5                                                  # (B, N)
        type_idx = entities[..., 0].round().long().clamp(0, self.n_unit_types - 1)
        group = entities[..., 1].round().long().clamp(0, self.N_GROUPS - 1)
        x = self.type_embed(type_idx) + self.group_embed(group) + self.numeric_proj(entities[..., 2:])

        # A sample with no tokens at all would give NaN attention; let it attend to slot 0.
        pad = ~valid
        pad = torch.cat([pad[:, :1] & valid.any(dim=1, keepdim=True), pad[:, 1:]], dim=1)
        x = self.transformer(x, src_key_padding_mask=pad)
        weights = valid.unsqueeze(-1).to(x.dtype)
        x = x * weights

        onehot = F.one_hot(group, self.N_GROUPS).to(x.dtype) * weights      # (B, N, G)
        counts = onehot.sum(dim=1)                                           # (B, G)
        means = torch.einsum("bng,bnd->bgd", onehot, x) / counts.clamp(min=1.0).unsqueeze(-1)
        count_feat = (torch.log1p(counts) / self.count_scale).unsqueeze(-1)
        pooled = torch.cat([means, count_feat], dim=-1).flatten(1)          # (B, G * (d + 1))
        return x, self.pool_proj(pooled)


class TargetPointerHead(nn.Module):
    """Scores every entity token as a target, plus a final "no target" option.

    logit_i = <query(state), key(token_i)> / sqrt(d). "No target" falls back to the
    scripted default target; its logit starts at `none_bias` so early training keeps
    the scripted choice and learns when a specific target is better.
    """
    def __init__(self, state_dim: int, token_dim: int, d: int = 128, none_bias: float = 2.0):
        super().__init__()
        self.query = nn.Linear(state_dim, d)
        self.key = nn.Linear(token_dim, d)
        self.none_logit = nn.Linear(state_dim, 1)
        nn.init.zeros_(self.none_logit.weight)
        nn.init.constant_(self.none_logit.bias, none_bias)
        self.scale = d ** -0.5

    def forward(self, state, tokens):
        scores = torch.einsum("bd,bnd->bn", self.query(state), self.key(tokens)) * self.scale
        return torch.cat([scores, self.none_logit(state)], dim=-1)          # (B, N + 1)


class ParameterHead(nn.Module):
    """Gaussian head for continuous action parameters in (0, 1).

      param[0] = quantity    – how many units/orders to issue
      param[1] = aggression  – military commitment level

    raw ~ Normal(mean, std), param = sigmoid(raw). The mean is unbounded so a param
    can settle anywhere in (0, 1). (It used to be squashed into (0, 1) itself, which
    kept sigmoid(mean) between 0.5 and 0.73.) Trained with a PPO-style loss on the
    Gaussian log-probability, plus a small supervised pull toward each action's default.
    """
    def __init__(self, input_dim: int, n_params: int, hidden_dim: int = 128):
        super().__init__()
        hidden = nn.Linear(input_dim, hidden_dim)
        out = nn.Linear(hidden_dim, n_params)
        nn.init.orthogonal_(out.weight, 0.01)
        nn.init.zeros_(out.bias)
        self.net = nn.Sequential(hidden, nn.SiLU(), out)
        self.log_std = nn.Parameter(torch.zeros(n_params))  # learnable std per param

    def forward(self, x):
        mean = self.net(x)                          # (B, n_params), pre-sigmoid
        std  = torch.exp(self.log_std.clamp(-4, 1)) # (n_params,)
        return mean, std

    def sample(self, x):
        """Sample params and return (params, log_prob)."""
        mean, std = self(x)
        dist = torch.distributions.Normal(mean, std, validate_args=False)
        raw  = dist.rsample()                      # reparameterised
        params = torch.sigmoid(raw)                # clamp to (0,1)
        # log_prob with change-of-variables for sigmoid squashing
        log_prob = dist.log_prob(raw) - torch.log(params * (1 - params) + 1e-6)
        return params, log_prob.sum(dim=-1)        # sum over param dims
