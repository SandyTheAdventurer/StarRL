"""Start the network process and the games' processes, with the lines between them all.

Without torch, so that a program that only hands out games (tools/matched.py) stays small.
"""

from __future__ import annotations

import subprocess
import sys
import time
from multiprocessing import Pipe
from multiprocessing.connection import Connection


class GameProcesses:
    """The network process, the games' processes, and the lines between them all."""

    def __init__(self, games: int):
        self.control, control = Pipe()
        to_network = [Pipe() for _ in range(games)]     # (the network's end, the game's end)
        to_us = [Pipe() for _ in range(games)]          # (our end, the game's end)
        self.lines: list[Connection] = [ours for ours, _ in to_us]
        self.network = self._start("hannibal.network_process", control, *(net for net, _ in to_network))
        self.games = [self._start("hannibal.game_process", theirs, line)
                      for (_, theirs), (_, line) in zip(to_us, to_network)]
        for theirs in (control, *(end for pair in to_network for end in pair), *(end for _, end in to_us)):
            theirs.close()

    @staticmethod
    def _start(module: str, *lines: Connection) -> subprocess.Popen[bytes]:
        fds = [line.fileno() for line in lines]
        return subprocess.Popen([sys.executable, "-m", module, *map(str, fds)], pass_fds=fds)

    def close(self) -> None:
        for line in self.lines:
            try:
                line.send(("stop",))
            except OSError:
                pass
        deadline = time.monotonic() + 10
        for process in self.games:
            try:
                process.wait(max(0.1, deadline - time.monotonic()))
            except subprocess.TimeoutExpired:
                process.terminate()
        self.control.close()                            # the network process ends with it
        try:
            self.network.wait(10)
        except subprocess.TimeoutExpired:
            self.network.terminate()
