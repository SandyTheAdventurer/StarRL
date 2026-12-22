"""The arch5 network: observation encoders, an LSTM core, and the autoregressive command
decoder described in the arch5 design document.

One step of the policy is up to K commands. Each command is decoded in four parts:

  ability    masked categorical over the ABILITIES table; END_STEP ends the step
  units      one Bernoulli per own token, over the tokens that can use the ability
  target     one categorical over every token plus every grid cell. Unit abilities may
             only pick tokens; point abilities may pick either (a token means its
             position); NONE abilities skip this part
  sub-cell   for a cell target, one of the 4x4 positions inside it
  queued     yes or no

A GRU cell carries what this step has already ordered, so a later command knows the
earlier ones. During imitation the recorded commands are fed back (teacher forcing).
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint

from hannibal.actions import (
    ABILITIES,
    END_STEP,
    GRID_SIZE,
    MAX_COMMANDS,
    N_ABILITIES,
    SUB_SIZE,
    Target,
    TargetKind,
)
from hannibal.networks import MLP, ResBlock, _group_norm  # pyright: ignore[reportPrivateUsage]
from hannibal.observation import (
    N_GROUPS,
    N_OWN_TOKENS,
    N_SCALARS,
    N_SPATIAL_CHANNELS,
    N_TOKEN_FEATURES,
    N_TOKENS,
    SPATIAL_SIZE,
    TOKEN_ORDER_COLUMN,
)

N_CELLS = GRID_SIZE * GRID_SIZE
N_SUB = SUB_SIZE * SUB_SIZE
N_UNIT_TYPES = 2048
NUMERIC_COLUMNS = [c for c in range(2, N_TOKEN_FEATURES) if c != TOKEN_ORDER_COLUMN]

# Per ability: may its target be a token, may it be a cell.
_TOKEN_OK = torch.tensor([s.target in (Target.UNIT, Target.POINT, Target.ANY) for s in ABILITIES])
_CELL_OK = torch.tensor([s.target in (Target.POINT, Target.ANY) for s in ABILITIES])
_HAS_TARGET = torch.tensor([s.target != Target.NONE for s in ABILITIES])

# Per ability: may its target be one of our own tokens. Not for the orders that would hurt
# them: units do attack their own side when told to. No recording aims these at our own
# (320 games checked), so the imitation policy loses nothing. A map point stays allowed.
_HARMFUL = frozenset({"ATTACK", "EFFECT_CORROSIVEBILE", "CAUSTICSPRAY_CAUSTICSPRAY"})
_OWN_TARGET_OK = torch.tensor([s.ability is None or s.ability.name not in _HARMFUL for s in ABILITIES])

assert SPATIAL_SIZE == GRID_SIZE, "cell logits are read straight off the map features"


@dataclass
class NetConfig:
    d_token: int = 128          # transformer width
    n_layers: int = 3
    n_heads: int = 4
    d_vector: int = 256         # pooled entities and the image vector
    d_scalar: int = 128
    d_core: int = 512           # LSTM
    d_context: int = 256        # the decoder's GRU
    d_map: int = 32             # per-cell map features the cell logits read
    n_styles: int = 8           # 0 = no style; teachers from 1
    goal_core: bool = False     # add a vector for the style to the core too (tools/goals.py)


class MapEncoder(nn.Module):
    """A small U-Net: 64 -> 32 -> 16 -> 8 down, a position-aware vector from the 8x8
    map, and back up to 64x64 per-cell features with skip connections."""

    def __init__(self, cfg: NetConfig):
        super().__init__()

        def down(cin: int, cout: int) -> nn.Sequential:
            return nn.Sequential(nn.Conv2d(cin, cout, 3, stride=2, padding=1), _group_norm(cout), nn.SiLU(),
                                 ResBlock(cout))

        self.stem = nn.Sequential(nn.Conv2d(N_SPATIAL_CHANNELS, 16, 3, padding=1), _group_norm(16), nn.SiLU())
        self.d1 = down(16, 32)      # 32x32
        self.d2 = down(32, 64)      # 16x16
        self.d3 = down(64, 64)      # 8x8
        self.squeeze = nn.Sequential(nn.Conv2d(64, 16, 1), nn.SiLU())
        self.vector = nn.Sequential(nn.Flatten(), nn.Linear(16 * 8 * 8, cfg.d_vector), nn.SiLU())

        def up(cin: int, cout: int) -> nn.Sequential:
            return nn.Sequential(nn.Conv2d(cin, cout, 3, padding=1), _group_norm(cout), nn.SiLU())

        self.u2 = up(64 + 64, 64)   # 16x16
        self.u1 = up(64 + 32, 32)   # 32x32
        self.u0 = up(32 + 16, cfg.d_map)  # 64x64

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        if self.training and torch.is_grad_enabled():
            # Recompute in the backward pass: the 64x64 activations of a training batch
            # don't all fit in 4 GB next to the transformer's.
            out = checkpoint(self._forward, x, use_reentrant=False)
            assert out is not None
            return out[0], out[1]
        return self._forward(x)

    def _forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        s0 = self.stem(x)
        s1 = self.d1(s0)
        s2 = self.d2(s1)
        s3 = self.d3(s2)
        vec = self.vector(self.squeeze(s3))
        u = self.u2(torch.cat([F.interpolate(s3, scale_factor=2.0), s2], 1))
        u = self.u1(torch.cat([F.interpolate(u, scale_factor=2.0), s1], 1))
        u = self.u0(torch.cat([F.interpolate(u, scale_factor=2.0), s0], 1))
        return vec, u                                           # (B, d_vector), (B, d_map, 64, 64)


class TokenEncoder(nn.Module):
    """Transformer over the 376 entity tokens. Returns per-token outputs and a pooled
    vector (mean per group plus log count per group)."""

    numeric_columns: torch.Tensor  # pyright: ignore[reportUninitializedInstanceVariable]  (a buffer)

    def __init__(self, cfg: NetConfig):
        super().__init__()
        d = cfg.d_token
        self.type_embed = nn.Embedding(N_UNIT_TYPES, d, padding_idx=0)
        self.group_embed = nn.Embedding(N_GROUPS, d)
        self.order_embed = nn.Embedding(N_ABILITIES, d)
        self.numeric = nn.Linear(len(NUMERIC_COLUMNS), d)
        layer = nn.TransformerEncoderLayer(d, cfg.n_heads, dim_feedforward=2 * d, dropout=0.0,
                                           batch_first=True, norm_first=True)
        self.transformer = nn.TransformerEncoder(layer, cfg.n_layers, norm=nn.LayerNorm(d),
                                                 enable_nested_tensor=False)
        self.pool = nn.Sequential(nn.Linear(N_GROUPS * (d + 1), cfg.d_vector), nn.SiLU())
        self.register_buffer("numeric_columns", torch.tensor(NUMERIC_COLUMNS), persistent=False)

    def forward(self, entities: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        type_idx = entities[..., 0].round().long().clamp(0, N_UNIT_TYPES - 1)
        valid = type_idx > 0                                          # (B, N)
        group = entities[..., 1].round().long().clamp(0, N_GROUPS - 1)
        order = entities[..., TOKEN_ORDER_COLUMN].round().long().clamp(0, N_ABILITIES - 1)
        numeric = entities.index_select(-1, self.numeric_columns)
        x = self.type_embed(type_idx) + self.group_embed(group) + self.order_embed(order) + self.numeric(numeric)
        # A sample with no tokens at all would give NaN attention: let slot 0 through.
        pad = ~valid
        pad[:, 0] &= valid.any(1)
        if self.training and torch.is_grad_enabled():
            for layer in self.transformer.layers:      # recomputed in the backward pass
                x = checkpoint(layer, x, None, pad, use_reentrant=False)
            assert self.transformer.norm is not None
            x = self.transformer.norm(x)
        else:
            x = self.transformer(x, src_key_padding_mask=pad)
        w = valid.unsqueeze(-1).to(x.dtype)
        x = x * w
        onehot = F.one_hot(group, N_GROUPS).to(x.dtype) * w
        counts = onehot.sum(1)
        means = torch.einsum("bng,bnd->bgd", onehot, x) / counts.clamp(min=1.0).unsqueeze(-1)
        count_feat = (torch.log1p(counts) / math.log1p(N_TOKENS)).unsqueeze(-1)
        pooled = self.pool(torch.cat([means, count_feat], -1).flatten(1))
        return x, pooled, valid


@dataclass
class Encoded:
    """One batch of steps after the encoders and the core, flattened to rows."""
    core: torch.Tensor        # (R, d_core)
    tokens: torch.Tensor      # (R, N_TOKENS, d_token)
    token_valid: torch.Tensor  # (R, N_TOKENS) bool
    map_features: torch.Tensor  # (R, d_map, 64, 64)
    value: torch.Tensor       # (R,)


class CommandNet(nn.Module):
    builder_mask: torch.Tensor
    token_ok: torch.Tensor  # pyright: ignore[reportUninitializedInstanceVariable]  (buffers)
    cell_ok: torch.Tensor  # pyright: ignore[reportUninitializedInstanceVariable]
    has_target: torch.Tensor  # pyright: ignore[reportUninitializedInstanceVariable]
    own_target_ok: torch.Tensor  # pyright: ignore[reportUninitializedInstanceVariable]

    def __init__(self, cfg: NetConfig | None = None):
        super().__init__()
        self.cfg = cfg = cfg or NetConfig()
        d, H = cfg.d_token, cfg.d_context
        self.tokens = TokenEncoder(cfg)
        self.map = MapEncoder(cfg)
        self.style_embed = nn.Embedding(cfg.n_styles, 16)
        self.scalars = nn.Sequential(nn.Linear(N_SCALARS + 16, cfg.d_scalar), nn.SiLU())
        self.lstm = nn.LSTM(2 * cfg.d_vector + cfg.d_scalar, cfg.d_core, batch_first=True)
        self.value_head = MLP(cfg.d_core, 256, 1, 2)
        if cfg.goal_core:
            self.goal_core = nn.Embedding(cfg.n_styles, cfg.d_core)
            nn.init.zeros_(self.goal_core.weight)

        # The decoder.
        self.ability_embed = nn.Embedding(N_ABILITIES, d)
        self.context_init = nn.Linear(cfg.d_core, H)
        self.cell_embed = nn.Linear(cfg.d_map, d)
        self.gru = nn.GRUCell(3 * d, H)
        # The ability head reads the context, attention over the tokens, and how many
        # units without an order yet can use each ability ("3 larvae could make drones").
        self.ability_query = nn.Linear(H, d)
        self.ability_attention = nn.MultiheadAttention(d, cfg.n_heads, batch_first=True)
        self.ability_counts = nn.Linear(N_ABILITIES, d)
        self.ability_head = MLP(H + 2 * d, 256, N_ABILITIES, 2)
        self.select_query = nn.Linear(H + d, d)
        self.select_key = nn.Linear(d, d)
        self.select_bias = nn.Parameter(torch.tensor(-2.0))
        self.target_query = nn.Linear(H + 2 * d, d)
        self.target_key = nn.Linear(d, d)
        self.cell_query = nn.Linear(H + 2 * d, cfg.d_map)
        self.sub_head = MLP(H + 2 * d + cfg.d_map, 128, N_SUB, 2)
        self.queued_head = nn.Linear(H + d, 1)
        self.register_buffer("builder_mask", torch.tensor([s.kind == "build" for s in ABILITIES]), persistent=False)
        self.register_buffer("token_ok", _TOKEN_OK.clone(), persistent=False)
        self.register_buffer("cell_ok", _CELL_OK.clone(), persistent=False)
        self.register_buffer("has_target", _HAS_TARGET.clone(), persistent=False)
        self.register_buffer("own_target_ok", _OWN_TARGET_OK.clone(), persistent=False)

    # ----- encoders and core ----------------------------------------------------

    def encode(self, spatial: torch.Tensor, scalars: torch.Tensor, entities: torch.Tensor,
               style: torch.Tensor, state: tuple[torch.Tensor, torch.Tensor] | None = None,
               ) -> tuple[Encoded, tuple[torch.Tensor, torch.Tensor]]:
        """spatial (B, T, C, 64, 64), scalars (B, T, S), entities (B, T, N, F), style (B,)."""
        B, T = scalars.shape[:2]
        tokens, pooled, valid = self.tokens(entities.flatten(0, 1))
        vec, map_features = self.map(spatial.flatten(0, 1))
        style_vec = self.style_embed(style).unsqueeze(1).expand(B, T, -1)
        sc = self.scalars(torch.cat([scalars, style_vec], -1))
        x = torch.cat([pooled.view(B, T, -1), vec.view(B, T, -1), sc], -1)
        core, new_state = self.lstm(x, state)
        if self.cfg.goal_core:
            core = core + self.goal_core(style).unsqueeze(1)
        core = core.flatten(0, 1)
        value = self.value_head(core).squeeze(-1)
        return Encoded(core, tokens, valid, map_features, value), new_state

    # ----- one decoder step -------------------------------------------------------

    def ability_logits(self, enc: Encoded, context: torch.Tensor, free: torch.Tensor) -> torch.Tensor:
        """free: (R, N_OWN, N_ABILITIES) bool, the units without an order this step yet
        that can use each ability. Abilities none of them can use are masked."""
        counts = free.sum(1).to(context.dtype)
        mask = counts > 0
        mask[:, END_STEP] = True
        pad = ~enc.token_valid
        pad[:, 0] &= enc.token_valid.any(1)
        q = self.ability_query(context).unsqueeze(1)
        attended, _ = self.ability_attention(q, enc.tokens, enc.tokens, key_padding_mask=pad, need_weights=False)
        counts_feat = self.ability_counts(torch.log1p(counts) / math.log1p(N_OWN_TOKENS))
        logits = self.ability_head(torch.cat([context, attended.squeeze(1).to(context.dtype), counts_feat], -1))
        return logits.masked_fill(~mask, -1e9)

    def selection_logits(self, enc: Encoded, context: torch.Tensor, ability: torch.Tensor) -> torch.Tensor:
        """(R, N_OWN_TOKENS) logits; mask with the units able to use the ability."""
        q = self.select_query(torch.cat([context, self.ability_embed(ability)], -1))
        k = self.select_key(enc.tokens[:, :N_OWN_TOKENS])
        return torch.einsum("rd,rnd->rn", q, k) / math.sqrt(k.shape[-1]) + self.select_bias

    def _target_input(self, enc: Encoded, context: torch.Tensor, ability: torch.Tensor,
                      selected: torch.Tensor) -> torch.Tensor:
        sel = selected.to(enc.tokens.dtype)
        mean_sel = torch.einsum("rn,rnd->rd", sel, enc.tokens[:, :N_OWN_TOKENS]) / sel.sum(1, keepdim=True).clamp(min=1)
        return torch.cat([context, self.ability_embed(ability), mean_sel], -1)

    def target_logits(self, enc: Encoded, context: torch.Tensor, ability: torch.Tensor,
                      selected: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """(R, N_TOKENS + N_CELLS) masked logits over tokens then cells, and the query
        input (reused by the sub-cell head)."""
        inp = self._target_input(enc, context, ability, selected)
        q = self.target_query(inp)
        token_logits = torch.einsum("rd,rnd->rn", q, self.target_key(enc.tokens)) / math.sqrt(q.shape[-1])
        cq = self.cell_query(inp)
        cell_logits = torch.einsum("rc,rcyx->ryx", cq, enc.map_features).flatten(1) / math.sqrt(cq.shape[-1])
        token_mask = enc.token_valid & self.token_ok[ability].unsqueeze(1)
        token_mask[:, :N_OWN_TOKENS] &= self.own_target_ok[ability].unsqueeze(1)
        cell_mask = self.cell_ok[ability].unsqueeze(1).expand(-1, N_CELLS)
        logits = torch.cat([token_logits.masked_fill(~token_mask, -1e9),
                            cell_logits.masked_fill(~cell_mask, -1e9)], 1)
        return logits, inp

    def cell_features(self, enc: Encoded, cell: torch.Tensor) -> torch.Tensor:
        flat = enc.map_features.flatten(2)                                   # (R, C, 4096)
        return flat.gather(2, cell.clamp(min=0).view(-1, 1, 1).expand(-1, flat.shape[1], 1)).squeeze(2)

    def sub_logits(self, target_input: torch.Tensor, cell_feat: torch.Tensor) -> torch.Tensor:
        return self.sub_head(torch.cat([target_input, cell_feat], -1))

    def queued_logit(self, context: torch.Tensor, ability: torch.Tensor) -> torch.Tensor:
        return self.queued_head(torch.cat([context, self.ability_embed(ability)], -1)).squeeze(-1)

    def next_context(self, enc: Encoded, context: torch.Tensor, ability: torch.Tensor, selected: torch.Tensor,
                     target_kind: torch.Tensor, target_token: torch.Tensor, cell: torch.Tensor) -> torch.Tensor:
        sel = selected.to(enc.tokens.dtype)
        mean_sel = torch.einsum("rn,rnd->rd", sel, enc.tokens[:, :N_OWN_TOKENS]) / sel.sum(1, keepdim=True).clamp(min=1)
        tok = enc.tokens.gather(1, target_token.clamp(min=0).view(-1, 1, 1).expand(-1, 1, enc.tokens.shape[-1])).squeeze(1)
        cel = self.cell_embed(self.cell_features(enc, cell))
        kind = target_kind.unsqueeze(-1)
        target = torch.where(kind == int(TargetKind.TOKEN), tok,
                             torch.where(kind == int(TargetKind.POINT), cel, torch.zeros_like(tok)))
        inp = torch.cat([self.ability_embed(ability), mean_sel, target], -1)
        return self.gru(inp.to(context.dtype), context)


# ----- sampling ----------------------------------------------------------------------


@dataclass
class SampledCommand:
    ability: int
    units: tuple[int, ...]
    target_kind: TargetKind
    target_token: int = -1
    cell: int = -1
    sub: int = -1
    queued: bool = False
    log_prob: float = 0.0


@torch.no_grad()
def sample_step(net: CommandNet, enc: Encoded, available: torch.Tensor, max_commands: int = MAX_COMMANDS,
                greedy: bool = False, generator: torch.Generator | None = None,
                info: dict[str, float] | None = None) -> list[SampledCommand]:
    """Decode one step's commands for a single row (R = 1). available: (N_OWN, N_ABILITIES)
    bool on the network's device. info, if given, receives "end_log_prob": the
    log-probability of the END_STEP that closed the step (0 if K commands closed it)."""
    assert enc.core.shape[0] == 1
    device = enc.core.device
    used = torch.zeros(1, N_OWN_TOKENS, dtype=torch.bool, device=device)
    context = torch.tanh(net.context_init(enc.core))
    commands: list[SampledCommand] = []
    if info is not None:
        info["end_log_prob"] = 0.0

    def pick(logits: torch.Tensor) -> tuple[int, float]:
        logp = logits.float().log_softmax(-1)
        if greedy:
            i = int(logp.argmax())
        else:
            i = int(torch.multinomial(logp.exp(), 1, generator=generator))
        return i, float(logp[i])

    for _ in range(max_commands):
        free = (available & ~used[0].unsqueeze(1)).unsqueeze(0)
        a, lp = pick(net.ability_logits(enc, context, free)[0])
        if a == END_STEP:
            if info is not None:
                info["end_log_prob"] = lp
            break
        a_t = torch.tensor([a], device=device)
        eligible = free[0, :, a]
        sel_logits = net.selection_logits(enc, context, a_t)[0].float()
        masked = sel_logits.masked_fill(~eligible, -1e9)
        if ABILITIES[a].kind == "build":
            builder, builder_lp = pick(masked)
            chosen = torch.zeros_like(eligible)
            chosen[builder] = True
            lp += builder_lp
        else:
            probs = sel_logits.sigmoid().clamp(1e-6, 1 - 1e-6)
            chosen = ((probs > 0.5) if greedy else
                      (torch.rand(probs.shape, device=device, generator=generator) < probs)) & eligible
            if not chosen.any():
                fallback = _fallback_log_prob(sel_logits[None], eligible[None])[0]
                chosen[int(masked.argmax()) if greedy else
                       int(torch.multinomial(fallback.exp(), 1, generator=generator))] = True
            lp += float(_selection_log_prob(sel_logits[None], eligible[None], chosen[None])[0])
        selected = chosen.unsqueeze(0)

        kind, token, cell, sub = TargetKind.NONE, -1, -1, -1
        if ABILITIES[a].target != Target.NONE:
            t_logits, t_input = net.target_logits(enc, context, a_t, selected)
            t, t_lp = pick(t_logits[0])
            lp += t_lp
            if t < N_TOKENS:
                kind, token = TargetKind.TOKEN, t
            else:
                kind, cell = TargetKind.POINT, t - N_TOKENS
                cell_t = torch.tensor([cell], device=device)
                sub, s_lp = pick(net.sub_logits(t_input, net.cell_features(enc, cell_t))[0])
                lp += s_lp
        q = float(net.queued_logit(context, a_t)[0].float().sigmoid())
        queued = (q > 0.5) if greedy else bool(torch.rand((), device=device, generator=generator) < q)
        q = min(max(q, 1e-6), 1 - 1e-6)
        lp += math.log(q) if queued else math.log(1 - q)

        units = tuple(int(i) for i in torch.nonzero(chosen).flatten().tolist())
        commands.append(SampledCommand(a, units, kind, token, cell, sub, queued, lp))
        used |= selected
        context = net.next_context(enc, context, a_t, selected, torch.tensor([int(kind)], device=device),
                                   torch.tensor([token], device=device), torch.tensor([cell], device=device))
    return commands


# ----- imitation loss ----------------------------------------------------------------


@dataclass
class LossWeights:
    # END_STEP labels dominate, but weighting them down would bias the probabilities the
    # student samples from: it would give orders far more often than its teachers.
    end_step: float = 1.0
    selection: float = 1.0
    target: float = 1.0
    sub: float = 0.5
    queued: float = 0.2
    value: float = 0.1


def imitation_loss(net: CommandNet, enc: Encoded, batch: dict[str, torch.Tensor],
                   w: LossWeights) -> tuple[torch.Tensor, dict[str, float]]:
    """Teacher-forced loss over a batch of R steps.

    batch: available (R, N_OWN, N_ABILITIES) bool; ability (R, K) long; units (R, K, N_OWN)
    bool; target_kind, target_token, cell, sub (R, K) long; queued (R, K) bool;
    returns (R,) float, the value target. Optional command_weight (R, K) lowers the
    contribution of repeated corrective labels. The original denominators keep
    a batch consisting mostly of repeated requests from restoring their weight.
    """
    available = batch["available"]
    labels = batch["ability"]
    command_weight = batch.get("command_weight")
    R, K = labels.shape
    n_cmd = (labels != END_STEP).long().cumprod(1).sum(1)          # commands before the first END
    k_eff = min(K, int(n_cmd.max().item()) + 1)

    context = torch.tanh(net.context_init(enc.core))
    sums = {k: enc.core.new_zeros(()) for k in ("ability", "selection", "target", "sub", "queued")}
    counts = {k: enc.core.new_zeros(()) for k in sums}
    hits = {k: enc.core.new_zeros(()) for k in ("ability", "ability_cmd", "which", "selection", "target", "sub",
                                                "p_end", "is_end")}
    rows = torch.arange(R, device=labels.device)
    used = torch.zeros(R, N_OWN_TOKENS, dtype=torch.bool, device=labels.device)

    for i in range(k_eff):
        live = n_cmd >= i                                           # rows still decoding: commands and the END
        is_cmd = n_cmd > i                                          # rows whose label i is a real command
        a = labels[:, i].clamp(min=0)
        free = available & ~used.unsqueeze(2)
        logits = net.ability_logits(enc, context, free)
        ce = F.cross_entropy(logits.float(), a, reduction="none")
        weight = torch.where(a == END_STEP, w.end_step, 1.0) * live
        label_weight = command_weight[:, i] if command_weight is not None else 1.0
        sums["ability"] += (ce * weight * label_weight).sum()
        counts["ability"] += weight.sum()
        pred = logits.argmax(1)
        hits["ability"] += ((pred == a) & live).sum()
        hits["ability_cmd"] += ((pred == a) & is_cmd).sum()
        # Which ability, given that there is a command: the best guess other than END.
        which = logits.detach().clone()
        which[:, END_STEP] = -1e9
        hits["which"] += ((which.argmax(1) == a) & is_cmd).sum()
        # Calibration of "end the step now": predicted versus actual, over live rows.
        hits["p_end"] += (logits.detach().float().softmax(1)[:, END_STEP] * live).sum()
        hits["is_end"] += ((a == END_STEP) & live).sum()

        if not is_cmd.any():
            break
        # A unit gets one order a step, as the teachers' StepPlan does it.
        eligible = free[rows, :, a] & is_cmd.unsqueeze(1)                 # (R, N_OWN)
        sel_label = batch["units"][:, i] & eligible
        sel_logits = net.selection_logits(enc, context, a).float()
        bce = F.binary_cross_entropy_with_logits(sel_logits, sel_label.float(), reduction="none")
        per_row = (bce * eligible).sum(1) / eligible.sum(1).clamp(min=1)
        builder_ce = F.cross_entropy(sel_logits.masked_fill(~eligible, -1e9),
                                     sel_label.long().argmax(1), reduction="none")
        per_row = torch.where(net.builder_mask[a], builder_ce, per_row)
        sums["selection"] += (per_row * is_cmd * label_weight).sum()
        counts["selection"] += is_cmd.sum()
        exact = ((sel_logits > 0) == sel_label) | ~eligible
        hits["selection"] += (exact.all(1) & is_cmd).sum()

        kind = batch["target_kind"][:, i]
        has_t = is_cmd & (kind != int(TargetKind.NONE))
        t_logits, t_input = net.target_logits(enc, context, a, sel_label)
        t_label = torch.where(kind == int(TargetKind.TOKEN), batch["target_token"][:, i].clamp(min=0),
                              N_TOKENS + batch["cell"][:, i].clamp(min=0))
        t_ce = F.cross_entropy(t_logits.float(), t_label, reduction="none")
        sums["target"] += (t_ce * has_t * label_weight).sum()
        counts["target"] += has_t.sum()
        hits["target"] += ((t_logits.argmax(1) == t_label) & has_t).sum()

        is_point = is_cmd & (kind == int(TargetKind.POINT))
        cell = batch["cell"][:, i]
        s_logits = net.sub_logits(t_input, net.cell_features(enc, cell)).float()
        s_label = batch["sub"][:, i].clamp(min=0)
        s_ce = F.cross_entropy(s_logits, s_label, reduction="none")
        sums["sub"] += (s_ce * is_point * label_weight).sum()
        counts["sub"] += is_point.sum()
        hits["sub"] += ((s_logits.argmax(1) == s_label) & is_point).sum()

        q_logit = net.queued_logit(context, a).float()
        q_bce = F.binary_cross_entropy_with_logits(q_logit, batch["queued"][:, i].float(), reduction="none")
        sums["queued"] += (q_bce * is_cmd * label_weight).sum()
        counts["queued"] += is_cmd.sum()

        used |= sel_label
        context = torch.where(is_cmd.unsqueeze(1),
                              net.next_context(enc, context, a, sel_label, kind,
                                               batch["target_token"][:, i], cell),
                              context)

    value_loss = F.smooth_l1_loss(enc.value.float(), batch["returns"])
    loss = value_loss * w.value
    stats = {"value": value_loss.item()}
    weights = {"ability": 1.0, "selection": w.selection, "target": w.target, "sub": w.sub, "queued": w.queued}
    for k, s in sums.items():
        part = s / counts[k].clamp(min=1)
        loss = loss + weights[k] * part
        stats[k] = part.item()
    n_live = (n_cmd.clamp(max=k_eff - 1) + 1).sum().clamp(min=1)
    n_real = n_cmd.clamp(max=k_eff).sum().clamp(min=1)
    stats["acc_ability"] = (hits["ability"] / n_live).item()
    stats["acc_ability_cmd"] = (hits["ability_cmd"] / n_real).item()
    stats["acc_which"] = (hits["which"] / n_real).item()
    stats["p_end"] = (hits["p_end"] / n_live).item()
    stats["end_rate"] = (hits["is_end"] / n_live).item()
    stats["acc_selection"] = (hits["selection"] / counts["selection"].clamp(min=1)).item()
    stats["acc_target"] = (hits["target"] / counts["target"].clamp(min=1)).item()
    stats["acc_sub"] = (hits["sub"] / counts["sub"].clamp(min=1)).item()
    stats["commands"] = float(n_real.item())
    return loss, stats


# ----- reinforcement learning --------------------------------------------------------


@dataclass
class PolicyEval:
    """Per-row results of policy_eval, each (R,) float32."""
    log_prob: torch.Tensor        # log-probability of the step's commands, as sample_step scores them
    entropy: torch.Tensor         # entropy of the ability head, summed over the step's decisions
    kl: torch.Tensor              # KL(policy || reference) over every head, summed over the step
    kl_parts: dict[str, torch.Tensor]  # the KL split by head, summed over rows (for logging)


# How sharply an empty draw prefers the best unit. At 4, a unit 2 logits below the best is
# 3000 times less likely, and units within rounding error of each other are about even.
FALLBACK_SHARPNESS = 4.0


def _fallback_log_prob(logits: torch.Tensor, eligible: torch.Tensor) -> torch.Tensor:
    """Which one unit takes an order for which the Bernoulli draws picked nobody.

    Not simply the best one: larvae and drones are often tied to within rounding, so the
    best one can change between playing a step and training on it. That moved the step's
    probability by up to 35 times with the weights unchanged, and PPO doesn't clip the
    ratio of a step that went badly."""
    return (FALLBACK_SHARPNESS * logits).masked_fill(~eligible, -1e9).log_softmax(-1)


def _selection_log_prob(logits: torch.Tensor, eligible: torch.Tensor, chosen: torch.Tensor) -> torch.Tensor:
    """An empty Bernoulli draw maps to one unit (_fallback_log_prob). Count both ways to
    draw a single unit."""
    p = logits.sigmoid().clamp(1e-6, 1 - 1e-6)
    log_no = (1 - p).log()
    direct = (torch.where(chosen, p.log(), log_no) * eligible).sum(-1)
    fallback = (_fallback_log_prob(logits, eligible) * chosen).sum(-1)
    empty = (log_no * eligible).sum(-1)
    return torch.where(chosen.sum(-1) == 1, torch.logaddexp(direct, empty + fallback), direct)


def _categorical_kl(logits: torch.Tensor, ref_logits: torch.Tensor) -> torch.Tensor:
    logp = logits.float().log_softmax(-1)
    ref = ref_logits.float().log_softmax(-1)
    return (logp.exp() * (logp - ref)).sum(-1)


def _bernoulli_kl(logits: torch.Tensor, ref_logits: torch.Tensor) -> torch.Tensor:
    p = logits.float().sigmoid().clamp(1e-6, 1 - 1e-6)
    q = ref_logits.float().sigmoid().clamp(1e-6, 1 - 1e-6)
    return p * (p.log() - q.log()) + (1 - p) * ((1 - p).log() - (1 - q).log())


def policy_eval(net: CommandNet, enc: Encoded, batch: dict[str, torch.Tensor],
                ref_net: CommandNet | None = None, ref_enc: Encoded | None = None) -> PolicyEval:
    """Score steps the policy played, teacher-forced on its own commands.

    batch holds the same keys as imitation_loss reads (without returns), the commands
    being the ones sample_step drew. The log-probability matches sample_step's: the
    ability, the selection including singleton fallbacks and categorical builders, the target,
    the sub-cell and queued. With ref_net and ref_enc (the frozen imitation policy run on
    the same steps), the KL to it is computed on the underlying distributions, along the same path.
    """
    available = batch["available"]
    labels = batch["ability"]
    R, K = labels.shape
    n_cmd = (labels != END_STEP).long().cumprod(1).sum(1)
    k_eff = min(K, int(n_cmd.max().item()) + 1)
    with_ref = ref_net is not None and ref_enc is not None
    rn: CommandNet = ref_net if ref_net is not None else net      # unused without a reference
    ref_e: Encoded = ref_enc if ref_enc is not None else enc

    context = torch.tanh(net.context_init(enc.core))
    ref_context = torch.tanh(rn.context_init(ref_e.core)) if with_ref else context
    zero = enc.core.new_zeros(R, dtype=torch.float32)
    log_prob, entropy, kl = zero.clone(), zero.clone(), zero.clone()
    kl_parts = {k: enc.core.new_zeros((), dtype=torch.float32)
                for k in ("ability", "selection", "target", "sub", "queued")}
    rows = torch.arange(R, device=labels.device)
    used = torch.zeros(R, N_OWN_TOKENS, dtype=torch.bool, device=labels.device)

    def add_kl(part: str, value: torch.Tensor, mask: torch.Tensor) -> None:
        nonlocal kl
        value = value * mask
        kl = kl + value
        kl_parts[part] = kl_parts[part] + value.detach().sum()

    for i in range(k_eff):
        live = (n_cmd >= i).float()
        is_cmd = n_cmd > i
        cmd = is_cmd.float()
        a = labels[:, i].clamp(min=0)
        free = available & ~used.unsqueeze(2)

        logits = net.ability_logits(enc, context, free).float()
        logp_all = logits.log_softmax(-1)
        log_prob = log_prob + logp_all.gather(1, a.unsqueeze(1)).squeeze(1) * live
        entropy = entropy - (logp_all.exp() * logp_all).sum(-1) * live
        if with_ref:
            with torch.no_grad():
                ref_logits = rn.ability_logits(ref_e, ref_context, free)
            add_kl("ability", _categorical_kl(logits, ref_logits), live)
        if not is_cmd.any():
            break

        eligible = free[rows, :, a] & is_cmd.unsqueeze(1)
        chosen = batch["units"][:, i] & eligible
        sel_logits = net.selection_logits(enc, context, a).float()
        builder_logits = sel_logits.masked_fill(~eligible, -1e9)
        builder_lp = (builder_logits.log_softmax(-1) * chosen).sum(1)
        log_prob = log_prob + torch.where(net.builder_mask[a], builder_lp,
                                           _selection_log_prob(sel_logits, eligible, chosen))
        if with_ref:
            with torch.no_grad():
                ref_sel = rn.selection_logits(ref_e, ref_context, a)
            # Regularize the raw Bernoulli choices before the empty-set fallback.
            build_kl = _categorical_kl(builder_logits, ref_sel.float().masked_fill(~eligible, -1e9))
            add_kl("selection", torch.where(net.builder_mask[a], build_kl,
                                             (_bernoulli_kl(sel_logits, ref_sel) * eligible).sum(1)), cmd)

        kind = batch["target_kind"][:, i]
        has_t = is_cmd & (kind != int(TargetKind.NONE))
        t_logits, t_input = net.target_logits(enc, context, a, chosen)
        t_label = torch.where(kind == int(TargetKind.TOKEN), batch["target_token"][:, i].clamp(min=0),
                              N_TOKENS + batch["cell"][:, i].clamp(min=0))
        t_logp = t_logits.float().log_softmax(-1)
        log_prob = log_prob + t_logp.gather(1, t_label.unsqueeze(1)).squeeze(1) * has_t
        is_point = is_cmd & (kind == int(TargetKind.POINT))
        cell = batch["cell"][:, i]
        s_logits = net.sub_logits(t_input, net.cell_features(enc, cell)).float()
        s_label = batch["sub"][:, i].clamp(min=0)
        log_prob = log_prob + s_logits.log_softmax(-1).gather(1, s_label.unsqueeze(1)).squeeze(1) * is_point
        q_logit = net.queued_logit(context, a).float()
        q = q_logit.sigmoid().clamp(1e-6, 1 - 1e-6)
        log_prob = log_prob + torch.where(batch["queued"][:, i], q.log(), (1 - q).log()) * cmd
        if with_ref:
            with torch.no_grad():
                ref_t, ref_t_input = rn.target_logits(ref_e, ref_context, a, chosen)
                ref_s = rn.sub_logits(ref_t_input, rn.cell_features(ref_e, cell))
                ref_q = rn.queued_logit(ref_context, a)
            add_kl("target", _categorical_kl(t_logits, ref_t), has_t.float())
            add_kl("sub", _categorical_kl(s_logits, ref_s), is_point.float())
            add_kl("queued", _bernoulli_kl(q_logit, ref_q), cmd)

        used |= chosen
        new_context = net.next_context(enc, context, a, chosen, kind, batch["target_token"][:, i], cell)
        context = torch.where(is_cmd.unsqueeze(1), new_context, context)
        if with_ref:
            with torch.no_grad():
                ref_new = rn.next_context(ref_e, ref_context, a, chosen, kind,
                                               batch["target_token"][:, i], cell)
                ref_context = torch.where(is_cmd.unsqueeze(1), ref_new, ref_context)

    return PolicyEval(log_prob, entropy, kl, kl_parts)


def count_parameters(net: nn.Module) -> int:
    return sum(p.numel() for p in net.parameters())


def ability_mask_from_available(available: np.ndarray) -> np.ndarray:
    mask = available.any(0)
    mask[END_STEP] = True
    return mask


__all__ = ["CommandNet", "NetConfig", "LossWeights", "imitation_loss", "MAX_COMMANDS"]
