"""Decide for several games at once, as command_net.sample_step does for one, but fast.

A step of the network is some 260 small jobs for the GPU, and starting them takes the CPU four
times as long as doing them takes the GPU. CUDA graphs record the jobs once and start them
all together. That needs fixed shapes, so a Decider has a fixed number of rows. Rows without a
request are filled with nothing and ignored, and a few sizes serve for the number of unit slots.
On the CPU the same code runs without graphs.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import numpy as np
import torch
import torch.nn.functional as F

from hannibal.actions import END_STEP, MAX_COMMANDS, N_ABILITIES, EncodedCommand, TargetKind
from hannibal.command_net import (
    N_CELLS,
    N_SUB,
    CommandNet,
    Encoded,
    MapFeatures,
    _fallback_log_prob,
    _selection_log_prob,
)
from hannibal.observation import (
    N_OWN_TOKENS,
    N_SCALARS,
    N_SPATIAL_CHANNELS,
    N_TOKEN_FEATURES,
    N_TOKENS,
    SPATIAL_SIZE,
)


@dataclass
class Ask:
    """A game's step. reply gets the commands, their log-probability with the END_STEP that
    closed the step, the value, and the LSTM state after the step."""
    seat: int                   # whose LSTM state to use
    first: bool                 # start from an empty state
    style: int
    greedy: bool
    observation: dict[str, np.ndarray]          # playing.pack_observation
    reply: Callable[[list[EncodedCommand], float, float, np.ndarray, np.ndarray], None] | None  # None: only watch


class _Fixed(MapFeatures):
    """Map features for all rows, in a tensor that keeps its place."""

    def __init__(self, features: torch.Tensor):
        self.features = features

    def at(self, rows: torch.Tensor) -> torch.Tensor:
        return self.features


class Decider:
    # Slots the transformer runs on: the least that hold every row's units.
    SIZES = (64, 112, 160, 224, N_TOKENS)
    # Uniform random numbers a round of orders needs: builder, units, fallback unit, target,
    # sub-cell, queued, and the next ability.
    DRAWS = (N_OWN_TOKENS, N_OWN_TOKENS, N_OWN_TOKENS, N_TOKENS + N_CELLS, N_SUB, 1, N_ABILITIES)

    def __init__(self, net: CommandNet, rows: int, seats: int, seed: int | None = None):
        self.net, self.rows, self.seats = net.eval(), rows, seats
        dev = self.device = next(net.parameters()).device
        cfg = net.cfg
        self.generator = torch.Generator(dev)
        if seed is None:
            self.generator.seed()
        else:
            self.generator.manual_seed(seed)

        # What a round reads comes over in one transfer: arrays here, views of one tensor there.
        shapes = {
            "about": ((rows, 4), np.int64),             # seat, first, style, greedy
            "scalars": ((rows, N_SCALARS), np.float16),
            "entities": ((rows, N_TOKENS, N_TOKEN_FEATURES), np.float16),
            "spatial": ((rows, N_SPATIAL_CHANNELS, SPATIAL_SIZE, SPATIAL_SIZE), np.uint8),
            "available": ((rows, N_OWN_TOKENS, (N_ABILITIES + 7) // 8), np.uint8),
        }
        sizes = {k: int(np.prod(shape)) * np.dtype(t).itemsize for k, (shape, t) in shapes.items()}
        room = sum((size + 7) // 8 * 8 for size in sizes.values())
        self._sent = torch.zeros(room, dtype=torch.uint8, pin_memory=dev.type == "cuda")
        self._there = torch.zeros(room, dtype=torch.uint8, device=dev)
        self.arrays: dict[str, np.ndarray] = {}
        self.inputs: dict[str, torch.Tensor] = {}
        at = 0
        for k, (shape, t) in shapes.items():
            self.arrays[k] = self._sent.numpy()[at:at + sizes[k]].view(t).reshape(shape)
            self.inputs[k] = self._there[at:at + sizes[k]].view(getattr(torch, np.dtype(t).name)).view(shape)
            at += (sizes[k] + 7) // 8 * 8

        def zeros(*shape: int, dtype: torch.dtype = torch.float32) -> torch.Tensor:
            return torch.zeros(shape, dtype=dtype, device=dev)

        d, S = cfg.d_core, SPATIAL_SIZE
        self.h, self.c = zeros(seats + 1, d), zeros(seats + 1, d)       # the last one is nobody's
        self.context = zeros(rows, cfg.d_context)
        self.free = zeros(rows, N_OWN_TOKENS, N_ABILITIES, dtype=torch.bool)    # what units without an order can do
        self.ability = zeros(rows, dtype=torch.long)
        self.noise = zeros(rows, sum(self.DRAWS))
        self.skips = [zeros(rows, n, S >> i, S >> i) for i, n in enumerate((16, 32, 64, 64))]
        features = zeros(rows, cfg.d_map, S, S)
        self.enc = Encoded(zeros(rows, d), zeros(rows, N_TOKENS, cfg.d_token), zeros(rows, N_TOKENS, dtype=torch.bool),
                           _Fixed(features), zeros(rows))
        self.first_out = zeros(rows, 3 + 2 * d)                         # ability, log-probability, value, h, c
        self.orders_out = zeros(rows, 6 + N_OWN_TOKENS + 2)
        self._pool = torch.cuda.graph_pool_handle() if dev.type == "cuda" else None
        self._read = {n: self._record(lambda n=n: self._first_round(n)) for n in self.SIZES}
        self._round = {with_map: self._record(lambda with_map=with_map: self._orders(with_map))
                       for with_map in (True, False)}
        self.h.zero_()
        self.c.zero_()

    def _record(self, work: Callable[[], None]) -> Callable[[], None]:
        """work as one job for the GPU."""
        if self._pool is None:
            return torch.no_grad()(work)
        with torch.no_grad():
            for _ in range(2):                  # what libraries set up at first use can't be recorded
                work()
            torch.cuda.synchronize()
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph, pool=self._pool):
                work()
        return graph.replay

    # ----- the work: only fixed shapes, results into tensors that keep their place ------------

    def _draw(self, logp: torch.Tensor, noise: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Draw from each row's categorical distribution, by the Gumbel trick, so that noise
        of 0.5 everywhere gives the most likely one."""
        i = (logp - torch.log(-torch.log(noise))).argmax(-1)
        return i, logp.gather(1, i.unsqueeze(1)).squeeze(1)

    def _noise(self) -> list[torch.Tensor]:
        greedy = self.inputs["about"][:, 3:].bool()
        return list(torch.where(greedy, 0.5, self.noise).split(self.DRAWS, 1))

    def _next_ability(self, noise: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        logits = self.net.ability_logits(self.enc, self.context, self.free).float()
        ability, lp = self._draw(logits.log_softmax(-1), noise)
        self.ability.copy_(ability)
        return ability.float(), lp

    def _first_round(self, slots: int) -> None:
        """Read the step and choose the first ability."""
        seat, first, style, _ = self.inputs["about"].unbind(1)
        keep = (first == 0).unsqueeze(1)
        enc, (h, c) = self.net.encode(
            self.inputs["spatial"].float().div(255.0).unsqueeze(1), self.inputs["scalars"].float().unsqueeze(1),
            self.inputs["entities"].float().unsqueeze(1), style,
            ((self.h[seat] * keep).unsqueeze(0), (self.c[seat] * keep).unsqueeze(0)), most=slots)
        self.h.index_copy_(0, seat, h[0])
        self.c.index_copy_(0, seat, c[0])
        self.enc.tokens.copy_(enc.tokens)
        self.enc.token_valid.copy_(enc.token_valid)
        for mine, skip in zip(self.skips, enc.map.skips):
            mine.copy_(skip)
        self.context.copy_(torch.tanh(self.net.context_init(enc.core)))
        shifts = torch.arange(7, -1, -1, device=self.device)
        bits = (self.inputs["available"].unsqueeze(-1).int() >> shifts) & 1
        self.free.copy_(bits.flatten(2)[:, :, :N_ABILITIES].bool())
        ability, lp = self._next_ability(self._noise()[-1])
        self.first_out.copy_(torch.cat([ability[:, None], lp[:, None], enc.value.float()[:, None], h[0], c[0]], 1))

    def _orders(self, with_map: bool) -> None:
        """The rest of the order each row's ability begins, and the ability after it."""
        net, enc, a, context = self.net, self.enc, self.ability, self.context
        n_builder, n_units, n_single, n_target, n_sub, n_queued, n_ability = self._noise()
        if with_map:
            enc.map_features.copy_(net.map.up(*self.skips))

        eligible = self.free.gather(2, a.view(-1, 1, 1).expand(-1, N_OWN_TOKENS, 1)).squeeze(2)
        sel_logits = net.selection_logits(enc, context, a).float()
        builder, builder_lp = self._draw(sel_logits.masked_fill(~eligible, -1e9).log_softmax(-1), n_builder)
        chosen = (n_units < sel_logits.sigmoid().clamp(1e-6, 1 - 1e-6)) & eligible
        single, _ = self._draw(_fallback_log_prob(sel_logits, eligible), n_single)
        chosen = chosen | (F.one_hot(single, N_OWN_TOKENS).bool() & ~chosen.any(1, keepdim=True))
        build = net.builder_mask[a]
        lp = torch.where(build, builder_lp, _selection_log_prob(sel_logits, eligible, chosen))
        chosen = torch.where(build.unsqueeze(1), F.one_hot(builder, N_OWN_TOKENS).bool(), chosen)

        aimed = net.has_target[a]
        t_logits, t_input = net.target_logits(enc, context, a, chosen)
        t, t_lp = self._draw(t_logits.float().log_softmax(-1), n_target)
        point = aimed & (t >= N_TOKENS)
        cell = (t - N_TOKENS).clamp(min=0)
        at_cell = net.cell_features(enc, cell)
        sub, s_lp = self._draw(net.sub_logits(t_input, at_cell).float().log_softmax(-1), n_sub)
        lp = lp + t_lp * aimed + s_lp * point
        kind = torch.where(aimed, torch.where(point, int(TargetKind.POINT), int(TargetKind.TOKEN)), int(TargetKind.NONE))
        q = net.queued_logit(context, a).float().sigmoid()
        queued = n_queued[:, 0] < q
        q = q.clamp(1e-6, 1 - 1e-6)
        lp = lp + torch.where(queued, q.log(), (1 - q).log())
        order = torch.stack([kind, torch.where(aimed & ~point, t, -1), torch.where(point, cell, -1),
                             torch.where(point, sub, -1), queued.long()], 1).float()

        target = torch.where(point.unsqueeze(1), net.cell_embed(at_cell), net.token_target(enc, kind, t.clamp(max=N_TOKENS - 1)))
        self.context.copy_(net.advance(enc, context, a, chosen, target))
        self.free.copy_(self.free & ~chosen.unsqueeze(2))
        ability, next_lp = self._next_ability(n_ability)
        self.orders_out.copy_(torch.cat([order, lp[:, None], chosen.float(), ability[:, None], next_lp[:, None]], 1))

    # ----- a round ----------------------------------------------------------------------------

    def decide(self, asks: list[Ask]) -> None:
        """Answer the asks (at most `rows`, a seat at most once), each as soon as it is done:
        most steps end at the first decision and needn't wait for the others."""
        if not asks:
            return
        if len(asks) > self.rows:
            raise ValueError(f"{len(asks)} steps for {self.rows} rows")
        a = self.arrays
        a["about"][:] = (self.seats, 1, 0, 1)
        a["entities"][len(asks):, :, 0] = 0
        for i, ask in enumerate(asks):
            a["about"][i] = (ask.seat, ask.first, ask.style, ask.greedy)
            for key in ("scalars", "entities", "spatial", "available"):
                a[key][i] = ask.observation[key]
        used = int((a["entities"][:len(asks), :, 0] > 0.5).sum(1).max())
        self._there.copy_(self._sent, non_blocking=True)
        self.noise.uniform_(generator=self.generator)
        self._read[next(n for n in self.SIZES if n >= used)]()
        out = self.first_out.cpu().numpy()                      # waits for the GPU

        d = self.h.shape[1]
        commands: dict[int, list[EncodedCommand]] = {i: [] for i, ask in enumerate(asks) if ask.reply is not None}
        log_probs = dict.fromkeys(commands, 0.0)

        def finish(i: int) -> None:
            reply = asks[i].reply
            assert reply is not None
            reply(commands.pop(i), log_probs[i], float(out[i, 2]), out[i, 3:3 + d].astype(np.float16),
                  out[i, 3 + d:].astype(np.float16))

        abilities, ability_lps = out[:, 0].astype(int), out[:, 1]
        for n in range(MAX_COMMANDS):
            for i in list(commands):
                log_probs[i] += float(ability_lps[i])
                if abilities[i] == END_STEP:
                    finish(i)
            if not commands:
                return
            self.noise.uniform_(generator=self.generator)
            self._round[n == 0]()
            got = self.orders_out.cpu().numpy()
            for i in commands:
                kind, token, cell, sub, queued = (int(x) for x in got[i, :5])
                commands[i].append(EncodedCommand(int(abilities[i]), tuple(np.nonzero(got[i, 6:6 + N_OWN_TOKENS])[0].tolist()),
                                                  TargetKind(kind), token, cell, sub, bool(queued)))
                log_probs[i] += float(got[i, 5])
            abilities, ability_lps = got[:, -2].astype(int), got[:, -1]
        for i in list(commands):                                # as many as a step takes: no END_STEP
            finish(i)
