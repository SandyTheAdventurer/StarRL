import torch
import torch.nn as nn
import torch.nn.functional as F
import math
from pathlib import Path
from typing import Any
import numpy as np
from matplotlib import pyplot as plt
from torch.distributions import Normal, Categorical, Bernoulli

def _clamp(value: float, low: float, high: float) -> float:
    return max(low, min(high, value))


def _saturating_score(value: float, scale: float) -> float:
    if value <= 0:
        return 0.0
    return value / (value + scale)


def evaluate_agent(metrics: dict) -> dict:
    time_min = max(metrics.get("game_time", 0.0) / 60.0, 1.0)

    eco = metrics["economic"]
    mil = metrics["military"]
    res = metrics["resources"]
    prod = metrics["production"]
    avg = metrics.get("averages", {})

    avg_income = _clamp(avg.get("income_rate", 0.0), 0.0, 1.0)
    avg_workers = _clamp(avg.get("workers", 0.0), 0.0, 60.0) / 60.0
    avg_supply_used = float(avg.get("supply_used", 0.0))
    avg_supply_cap = max(float(avg.get("supply_cap", 0.0)), 1.0)
    avg_supply_util = _clamp(avg_supply_used / avg_supply_cap, 0.0, 1.0)
    avg_tech = _clamp(avg.get("tech_level", 0.0), 0.0, 2.0) / 2.0
    avg_army_supply = max(avg_supply_used - float(avg.get("workers", 0.0)), 0.0)
    avg_army_score = _clamp(avg_army_supply / 100.0, 0.0, 1.0)
    avg_structures = _clamp(avg.get("structures", 0.0), 0.0, 20.0) / 20.0

    mineral_eff = _clamp(eco.get("mineral_collection_efficiency", 0.0), 0.0, 5.0) / 5.0
    idle_worker_rate = _clamp(eco.get("idle_worker_time", 0.0) / time_min, 0.0, 60.0)
    idle_prod_rate = _clamp(eco.get("idle_production_time", 0.0) / time_min, 0.0, 60.0)

    eco_pts = (
        mineral_eff * 40.0
        + (1.0 - idle_worker_rate / 60.0) * 30.0
        + (1.0 - idle_prod_rate / 60.0) * 30.0
        + avg_income * 10.0
        + avg_workers * 5.0
    )

    damage_ratio = _clamp(mil.get("damage_ratio", 0.0), 0.0, 3.0) / 3.0
    kill_value_ratio = _clamp(mil.get("kill_value_ratio", 0.0), 0.0, 2.0) / 2.0
    damage_per_min = (mil.get("total_damage_dealt", 0.0) / time_min)
    damage_rate_score = _saturating_score(damage_per_min, 500.0)

    mil_pts = (
        damage_ratio * 40.0
        + kill_value_ratio * 40.0
        + damage_rate_score * 20.0
        + avg_army_score * 10.0
    )

    spending_rate = _clamp(res.get("resource_spending_rate", 0.0), 0.0, 1.2) / 1.2
    retained_score = _saturating_score(prod.get("net_value_retained", 0.0), 4000.0)
    macro_pts = (
        spending_rate * 60.0
        + retained_score * 40.0
        + avg_supply_util * 5.0
        + avg_tech * 10.0
    )

    created_score = _saturating_score(prod.get("total_value_created", 0.0), 5000.0)
    structure_score = _saturating_score(prod.get("total_structure_value", 0.0), 1500.0)
    loss_penalty = _clamp(prod.get("value_lost_structures", 0.0) / 2000.0, 0.0, 1.0)
    prod_pts = (
        created_score * 45.0
        + structure_score * 35.0
        + (1.0 - loss_penalty) * 20.0
        + avg_structures * 5.0
    )

    scores = {
        "economic_score": round(_clamp(eco_pts, 0.0, 100.0), 2),
        "military_score": round(_clamp(mil_pts, 0.0, 100.0), 2),
        "macro_score": round(_clamp(macro_pts, 0.0, 100.0), 2),
        "production_score": round(_clamp(prod_pts, 0.0, 100.0), 2),
    }
    return scores

def update_elo(player_elo, opponent_elo, actual_score, elo_k = 32):
    expected = 1 / (1 + 10 ** ((opponent_elo - player_elo) / 400))
    return player_elo + elo_k * (actual_score - expected)

def plot_radar_chart(scores: dict, output_path: str | None = None):
    """Draw the four performance scores on a radar chart. With output_path, save it there
    and close it; without, return the figure for the caller to log and close."""
    categories = ["Economic", "Military", "Macro", "Production"]
    values = [
        scores.get("economic_score", 0.0),
        scores.get("military_score", 0.0),
        scores.get("macro_score", 0.0),
        scores.get("production_score", 0.0),
    ]

    N = len(categories)
    angles = [n / float(N) * 2 * np.pi for n in range(N)]
    angles += angles[:1]
    values += values[:1]

    fig, ax = plt.subplots(figsize=(6.5, 6.5), subplot_kw=dict(polar=True))

    ax.set_theta_offset(np.pi / 2)
    ax.set_theta_direction(-1)
    ax.set_rlabel_position(0)

    ax.set_ylim(0, 100)
    ax.set_yticks([20, 40, 60, 80, 100])
    ax.set_yticklabels(["20", "40", "60", "80", "100"], color="#666666", size=9)
    ax.grid(color="#dddddd", linewidth=0.8)

    ax.set_xticks(angles[:-1])
    ax.set_xticklabels(categories, fontsize=10)

    ax.plot(angles, values, linewidth=2, linestyle="solid", color="#1f77b4")
    ax.fill(angles, values, color="#1f77b4", alpha=0.15)

    plt.title("Agent Performance Profile", size=14, y=1.08)
    fig.tight_layout()
    if output_path is None:
        return fig
    fig.savefig(output_path, dpi=150)
    plt.close(fig)
    return None

class MLP(nn.Module):
    def __init__(
        self,
        input_dim,
        hidden_dim,
        output_dim,
        n_layers,
        act=nn.ReLU,
        layer_norm: bool = False,
        init_orthogonal: bool = False,
        output_gain: float = 1.0,
        hidden_gain: float | None = None,
    ):
        super(MLP, self).__init__()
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

class RunningMeanStd:
    def __init__(self, epsilon: float = 1e-4):
        self.mean = torch.zeros((), dtype=torch.float64)
        self.var = torch.ones((), dtype=torch.float64)
        self.count = float(epsilon)

    def update(self, x: torch.Tensor):
        if x.numel() == 0:
            return
        x = x.detach().to(dtype=torch.float64, device="cpu")
        batch_mean = x.mean()
        batch_var = x.var(unbiased=False)
        batch_count = x.numel()
        self._update_from_moments(batch_mean, batch_var, batch_count)

    def _update_from_moments(self, batch_mean, batch_var, batch_count):
        delta = batch_mean - self.mean
        total_count = self.count + batch_count
        new_mean = self.mean + delta * batch_count / total_count
        m_a = self.var * self.count
        m_b = batch_var * batch_count
        m2 = m_a + m_b + delta * delta * self.count * batch_count / total_count
        new_var = m2 / total_count
        self.mean = new_mean
        self.var = new_var
        self.count = float(total_count)

    def normalize(self, x: torch.Tensor, eps: float = 1e-8):
        mean = self.mean.to(dtype=x.dtype, device=x.device)
        var = self.var.to(dtype=x.dtype, device=x.device)
        return (x - mean) / torch.sqrt(var + eps)

    def state_dict(self) -> dict[str, float]:
        return {"mean": float(self.mean), "var": float(self.var), "count": float(self.count)}

    def load_state_dict(self, state: dict[str, float]):
        self.mean = torch.tensor(state["mean"], dtype=torch.float64)
        self.var = torch.tensor(state["var"], dtype=torch.float64)
        self.count = float(state["count"])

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

class ContinuousHead(nn.Module):
    def __init__(self, input_dim):
        super(ContinuousHead, self).__init__()
        self.linear = nn.Linear(input_dim, 2)

    def forward(self, x):
        mean, log_std = self.linear(x).chunk(2, dim=-1)
        std = torch.exp(log_std)
        dist = Normal(mean, std)
        sample = dist.sample()
        logit = dist.log_prob(sample)
        return sample, logit
    
class DiscreteHead(nn.Module):
    def __init__(self, input_dim, output_dim):
        super(DiscreteHead, self).__init__()
        self.linear = nn.Linear(input_dim, output_dim)

    def forward(self, x):
        logits = self.linear(x)
        dist = Categorical(logits=logits)
        sample = dist.sample()
        log_probs = dist.log_prob(sample)
        return sample, log_probs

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

class MultiBinaryHead(nn.Module):
    def __init__(self, input_dim, output_dim):
        super().__init__()
        self.linear = nn.Linear(input_dim, output_dim)

    def forward(self, x):
        logits = self.linear(x)
        dist = Bernoulli(logits=logits)
        sample = dist.sample()
        log_prob = dist.log_prob(sample)

        return sample, log_prob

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


class RolloutBuffer:
    def __init__(self, device: str | torch.device = "cpu"):
        self.device = torch.device(device)
        self.reset()

    def reset(self):
        self.images = []
        self.resources = []
        self.entities = []
        self.masks = []
        self.action_masks = []

        self.actions = []
        self.log_probs = []
        self.rewards = []
        self.dones = []
        self.values = []

        self.h_states = []
        self.c_states = []

        self.action_types = []
        self.action_locals = []
        self.targets = []
        self.action_params = []
        self.param_log_probs = []
        self.param_targets = []

    def __len__(self):
        return len(self.rewards)

    def add_policy_extras(self, action_type: int, action_local: int, target: int,
                          action_params=None, param_log_prob=None, param_target=None):
        """Per-step data for the factorized action, target pointer and parameter heads."""
        self.action_types.append(torch.as_tensor(action_type, dtype=torch.long, device=self.device))
        self.action_locals.append(torch.as_tensor(action_local, dtype=torch.long, device=self.device))
        self.targets.append(torch.as_tensor(target, dtype=torch.long, device=self.device))
        if action_params is not None:
            self.action_params.append(action_params.detach().to(self.device))
            self.param_log_probs.append(param_log_prob.detach().to(self.device))
            self.param_targets.append(param_target.to(self.device))

    def add(self, obs, action, log_prob, reward, done, value, lstm_state, action_mask=None):
        img, res, ent, mask = obs
        self.images.append(torch.as_tensor(img, dtype=torch.float16, device=self.device))
        self.resources.append(torch.as_tensor(res, dtype=torch.float16, device=self.device))
        self.entities.append(torch.as_tensor(ent, dtype=torch.float16, device=self.device))
        self.masks.append(torch.as_tensor(mask, dtype=torch.float16, device=self.device))
        if action_mask is not None:
            self.action_masks.append(torch.as_tensor(action_mask, dtype=torch.bool, device=self.device))

        self.actions.append(torch.as_tensor(action, dtype=torch.long, device=self.device))
        self.log_probs.append(log_prob.detach().to(self.device))
        self.rewards.append(torch.as_tensor(reward, dtype=torch.float32, device=self.device))
        self.dones.append(torch.as_tensor(done, dtype=torch.float32, device=self.device))
        self.values.append(value.detach().to(self.device))

        h, c = lstm_state
        self.h_states.append(h.detach().to(self.device).squeeze(0))
        self.c_states.append(c.detach().to(self.device).squeeze(0))
