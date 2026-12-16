"""Scripted opponents for training and play, adapted from python-sc2's example bots.

SCRIPTED_BOTS maps each bot's class name, as train.toml and play.toml name it, to its race
and class. The passive opponent (terran/noop_bot.py) is separate: train.toml asks for it
with kind = "passive". tools/reward_probe.py can load any bot file here by its path.
"""

from sc2.data import Race

from opponents.protoss.cannon_rush import CannonRushBot
from opponents.protoss.threebase_voidray import ThreebaseVoidrayBot
from opponents.protoss.warpgate_push import WarpGateBot
from opponents.terran.cyclone_push import CyclonePush
from opponents.terran.mass_reaper import MassReaperBot
from opponents.terran.onebase_battlecruiser import BCRushBot
from opponents.terran.proxy_rax import ProxyRaxBot
from opponents.zerg.hydralisk_push import Hydralisk
from opponents.zerg.onebase_broodlord import BroodlordBot
from opponents.zerg.zerg_rush import ZergRushBot

SCRIPTED_BOTS = {
    bot_class.__name__: (race, bot_class)
    for race, bot_class in (
        (Race.Zerg, Hydralisk),
        (Race.Zerg, BroodlordBot),
        (Race.Zerg, ZergRushBot),
        (Race.Protoss, CannonRushBot),
        (Race.Protoss, ThreebaseVoidrayBot),
        (Race.Protoss, WarpGateBot),
        (Race.Terran, CyclonePush),
        (Race.Terran, MassReaperBot),
        (Race.Terran, BCRushBot),
        (Race.Terran, ProxyRaxBot),
    )
}
