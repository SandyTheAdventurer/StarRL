"""Scripted teachers for imitation learning (arch5).

TEACHERS maps each teacher's `name` to its class; pretrain.toml names teachers this way.
To add one, write a Teacher subclass in this folder and add it to the tuple below.
"""

from hannibal.teachers.base import DirectOrderError, Teacher
from hannibal.teachers.example import ExampleTeacher
from hannibal.teachers.lategame import LateGameTeacher
from hannibal.teachers.macro_hlb import MacroHlbTeacher
from hannibal.teachers.muta_ling_bane import MutaLingBaneTeacher
from hannibal.teachers.pressure import RavagerAllInTeacher, SpeedlingFloodTeacher
from hannibal.teachers.roach_timing import RoachTimingTeacher

TEACHERS: dict[str, type[Teacher]] = {
    cls.name: cls
    for cls in (
        ExampleTeacher, RoachTimingTeacher, MacroHlbTeacher, LateGameTeacher,
        SpeedlingFloodTeacher, RavagerAllInTeacher, MutaLingBaneTeacher,
    )
}

__all__ = [
    "TEACHERS",
    "DirectOrderError",
    "Teacher",
    "ExampleTeacher",
    "RoachTimingTeacher",
    "MacroHlbTeacher",
    "LateGameTeacher",
    "SpeedlingFloodTeacher",
    "RavagerAllInTeacher",
    "MutaLingBaneTeacher",
]
