"""Run several SC2 games at once in one asyncio event loop.

python-sc2's run_game starts its own event loop for each game, so games can only be
played one after another. play_game is the same game as a coroutine: train.py awaits
several at once, and while one game's bot thinks, the other games' SC2 processes
simulate.

python-sc2 needs three fixes for that, which allow_concurrent_games() applies:

- When a game ends, SC2Process kills every SC2 process python-sc2 has ever started
  (KillSwitch keeps one list for the whole program), so the first game to end would
  take the others down. Here a game cleans up only its own processes.
- SC2Process replaces the program's Ctrl+C handler with one that kills every SC2
  process, and sets the default handler back after each game. Here the program keeps
  its own handler, and train.py decides what Ctrl+C does.
- SC2 runs in the terminal's process group, so a Ctrl+C reaches the games too and ends
  them all, though train.py meant to let them finish. Here SC2 starts in its own
  session; kill_all_games() and an exit handler end those processes instead.
"""

import asyncio
import atexit
import ctypes
import logging
import signal
import subprocess
import types

from sc2 import maps as sc2_maps
from sc2 import sc2process
from sc2.controller import Controller
from sc2.data import Result
from sc2.main import _host_game, _join_game
from sc2.player import Bot, Computer, Human
from sc2.portconfig import Portconfig

logger = logging.getLogger(__name__)

_applied = False


def die_with_parent(sig: int = signal.SIGTERM) -> None:
    """Have the kernel send this process a signal when the one that started it ends, however
    it ends: a killed trainer must not leave games of 1 GB each behind."""
    ctypes.CDLL(None).prctl(1, int(sig), 0, 0, 0)       # PR_SET_PDEATHSIG


class _OwnSessionPopen(subprocess.Popen[bytes]):
    """subprocess.Popen in a session of its own, out of reach of the terminal's Ctrl+C, that
    ends when this process does."""

    def __init__(self, *args, **kwargs):
        kwargs.setdefault("start_new_session", True)
        kwargs.setdefault("preexec_fn", lambda: die_with_parent(signal.SIGKILL))
        super().__init__(*args, **kwargs)


async def _enter(self) -> Controller:
    """SC2Process.__aenter__ without replacing the program's Ctrl+C handler."""
    sc2process.KillSwitch.add(self)
    try:
        self._process = self._launch()
        self._ws = await self._connect()
    except BaseException:
        await self._close_connection()
        self._clean()
        sc2process.KillSwitch._to_kill.remove(self)
        raise
    return Controller(self._ws, self)


async def _exit(self, *args) -> None:
    """SC2Process.__aexit__ that ends only this process. Ending it takes up to 1.5 s of
    waiting (_clean sleeps), so it runs in a thread while the other games play on."""
    del args
    await self._close_connection()
    await asyncio.to_thread(self._clean, False)
    if self in sc2process.KillSwitch._to_kill:
        sc2process.KillSwitch._to_kill.remove(self)


def allow_concurrent_games():
    """Patch python-sc2 so that games can run side by side (see the module docstring).
    Safe to call more than once."""
    global _applied
    if _applied:
        return
    sc2process.SC2Process.__aenter__ = _enter
    sc2process.SC2Process.__aexit__ = _exit
    # Only sc2process sees this Popen; the rest of the program keeps subprocess as is.
    shim = types.ModuleType("subprocess")
    shim.__dict__.update(subprocess.__dict__)
    setattr(shim, "Popen", _OwnSessionPopen)
    sc2process.subprocess = shim
    atexit.register(kill_all_games)
    _applied = True


def kill_all_games():
    """End every SC2 process still running."""
    for process in list(sc2process.KillSwitch._to_kill):
        process._clean(verbose=False)
    sc2process.KillSwitch._to_kill.clear()


async def play_game(
    map_name: str, players: list[Bot | Computer | Human], time_limit_seconds: int
) -> Result:
    """Play one game and return the first player's result, like run_game, but as a
    coroutine. Raises what the game raised, if it failed."""
    map_settings = sc2_maps.get(map_name)
    bots = [p for p in players if isinstance(p, (Human, Bot))]
    if len(bots) < 2:
        return await _host_game(
            map_settings, players, realtime=False, game_time_limit=time_limit_seconds
        )
    portconfig = Portconfig()
    try:
        host, guest = await asyncio.gather(
            _host_game(
                map_settings, bots, realtime=False, portconfig=portconfig,
                game_time_limit=time_limit_seconds,
            ),
            _join_game(bots, realtime=False, portconfig=portconfig, game_time_limit=time_limit_seconds),
            return_exceptions=True,
        )
    finally:
        portconfig.clean()
    if isinstance(host, BaseException):
        raise host
    if isinstance(guest, BaseException):
        logger.warning(f"The second player's side of the game failed: {guest!r}")
    return host
