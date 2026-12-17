"""
How hard the aircraft is asked to turn and to change height, for the
position source it flies on (0.41.4). The tables are config.MotionConfig;
its docstring says why flow and VIO differ.

    motion(cfg, "yaw_rate_dps") -> 15.0 on flow, 30.0 on VIO, 20.0 on GPS

A table that does not name the source -- all of them in a log from before
0.41.4 -- gives what 0.41.3 did: the skills' own settings and constants
below, so an old flight replays as it flew.
"""
from __future__ import annotations

from typing import Any, Dict

from .position import effective

# What 0.41.3 did, for a table that does not say.
_SKILL_FIELD = {"yaw_rate_dps": "yaw_rate_dps",
                "search_leg_deg": "yaw_leg_deg",
                "turn_settle_s": "leg_settle_s"}
_BEFORE = {"turn_max_deg": 0.0, "nudge_max_deg": 20.0,
           "nudge_settle_s": 0.8, "centre_max_deg": 10.0,
           "centring_step_deg": 4.0, "centring_period_s": 0.5,
           "centring_climb_step_deg": 4.0, "height_step_m": 0.12,
           "height_step_s": 0.5, "height_settle_s": 0.8,
           "climb_in_steps": 0.0, "move_settle_s": 1.0,
           "probe_accept_stopped": 0.0}


def motion(cfg: Any, key: str) -> float:
    """The value of one motion setting for the source cfg flies on."""
    table: Dict[str, float] = getattr(getattr(cfg, "motion", None), key,
                                      None) or {}
    src = effective(cfg)
    if src in table and table[src] is not None:
        return float(table[src])
    if key in _SKILL_FIELD:
        return float(getattr(cfg.skills, _SKILL_FIELD[key]))
    if key in _BEFORE:
        return float(_BEFORE[key])
    raise KeyError(f"no motion setting {key!r}")
