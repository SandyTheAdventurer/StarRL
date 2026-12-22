"""The network process: one copy of each network on the GPU, which decides for every game.

    python -m hannibal.network_process CONTROL_FD GAME_FD [GAME_FD ...]

hannibal/actors.py starts it. Each game's process (hannibal/game_process.py) sends what its
bot sees; the steps that are waiting are run through the network together (hannibal/deciding.py),
which takes about as long as one of them. A second copy of the GPU libraries in every game's
process would take 0.9 GB each.

From the trainer:  ("net", name, net_cfg, weights), ("weights", name, weights), ("load", name, path)
From a game:       Request
To a game:         Reply, for each Request with decide set
"""

from __future__ import annotations

import os
import sys
from collections import OrderedDict
from collections.abc import Callable
from multiprocessing.connection import Connection, wait
from typing import Any, NamedTuple

import numpy as np

from hannibal.actions import EncodedCommand


class Request(NamedTuple):
    seat: int                       # which of the game's bots: each has an LSTM state of its own
    net: str                        # a name the trainer gave, or a checkpoint's path
    first: bool                     # the game's first step: start from an empty LSTM state
    style: int
    decide: bool                    # False: only watch, to keep the LSTM state up to date
    greedy: bool
    observation: dict[str, np.ndarray]      # playing.pack_observation


class Reply(NamedTuple):
    commands: list[EncodedCommand]
    log_prob: float
    value: float
    h: np.ndarray                   # the LSTM state after the step, fp16
    c: np.ndarray


def network_vector(net) -> np.ndarray:
    import torch
    return torch.cat([p.detach().float().flatten() for p in net.parameters()]).cpu().numpy()


def load_vector(net, vector: np.ndarray) -> None:
    import torch
    params = list(net.parameters())
    flat = torch.from_numpy(vector).to(params[0].device)
    if flat.numel() != sum(p.numel() for p in params):
        raise ValueError("The weights don't fit this network")
    at = 0
    with torch.no_grad():
        for p in params:
            p.copy_(flat[at:at + p.numel()].view_as(p))
            at += p.numel()


class NetworkServer:
    """Decides for the games. Networks loaded from a path (past snapshots, for self-play)
    are dropped again when others have been used since."""

    KEEP_FROM_PATHS = 4
    SEATS = 2                       # bots with a network in one game, at most

    def __init__(self, games: int, device: str | None = None, seed: int | None = None):
        import torch
        self.games, self.seed = games, seed
        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        self.named: dict[str, Any] = {}             # name -> Decider
        self.from_paths: OrderedDict[str, Any] = OrderedDict()

    def _decider(self, net):
        from hannibal.deciding import Decider
        return Decider(net, self.games, self.games * self.SEATS, self.seed)

    def control(self, message: tuple[Any, ...]) -> None:
        from hannibal.command_net import CommandNet, NetConfig
        kind, name, *rest = message
        if kind == "net":
            net = CommandNet(NetConfig(**rest[0])).to(self.device)
            load_vector(net, rest[1])
            self.named[name] = self._decider(net)
        elif kind == "weights":
            load_vector(self.named[name].net, rest[0])      # in place: the recorded work goes on
        elif kind == "load":
            self.named[name] = self._read(rest[0])
        else:
            raise ValueError(f"Unknown message {kind!r}")

    def _read(self, path: str):
        from hannibal.student import load_net
        return self._decider(load_net(path, self.device)[0])

    def _find(self, name: str):
        if name in self.named:
            return self.named[name]
        if name not in self.from_paths:
            self.from_paths[name] = self._read(name)
            while len(self.from_paths) > self.KEEP_FROM_PATHS:
                self.from_paths.popitem(last=False)
        self.from_paths.move_to_end(name)
        return self.from_paths[name]

    def answer(self, waiting: list[tuple[int, Request, Callable[[Reply], None]]]) -> None:
        """waiting: (game, request, reply), at most one of each game. Calls reply for each
        decision, as soon as it is there."""
        from hannibal.deciding import Ask
        by_net: dict[str, list[Ask]] = {}
        for game, r, reply in waiting:
            answer = (lambda *decision, reply=reply: reply(Reply(*decision))) if r.decide else None
            by_net.setdefault(r.net, []).append(
                Ask(game * self.SEATS + r.seat, r.first, r.style, r.greedy, r.observation, answer))
        for name, asks in by_net.items():
            self._find(name).decide(asks)


def serve(server: NetworkServer, control: Connection, games: list[Connection]) -> None:
    """Answer until the trainer is gone."""
    lines: dict[Any, int] = {line: game for game, line in enumerate(games)}
    while True:
        ready: list[Any] = list(wait([control, *lines]))
        if control in ready:
            try:
                server.control(control.recv())
            except (EOFError, OSError):
                return
        waiting = []
        for line in ready:
            if line is control:
                continue
            try:
                request = line.recv()
            except (EOFError, OSError):         # that game's process is gone
                del lines[line]
                continue
            waiting.append((lines[line], request, _sender(line)))
        if waiting:
            server.answer(waiting)


def _sender(line: Connection) -> Callable[[Reply], None]:
    def send(reply: Reply) -> None:
        try:
            line.send(reply)
        except OSError:                         # gone meanwhile; the next recv says so too
            pass
    return send


def main() -> None:
    import signal

    os.environ.pop("PYTORCH_CUDA_ALLOC_CONF", None)     # the trainer's; recorded work needs plain memory
    import torch

    from hannibal.games import die_with_parent
    die_with_parent()
    signal.signal(signal.SIGINT, signal.SIG_IGN)        # Ctrl+C is the trainer's to handle
    torch.set_num_threads(1)
    control, *games = (Connection(int(fd)) for fd in sys.argv[1:])
    serve(NetworkServer(len(games)), control, games)


if __name__ == "__main__":
    main()
