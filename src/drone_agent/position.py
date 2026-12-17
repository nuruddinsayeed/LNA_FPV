"""
Where the autopilot's horizontal position comes from, and what follows from
that (0.41.1).

Every distance rule in this stack was written for optical flow. On
2026-12-12 the 3.5in flew on a MicoVIO module instead, and three of those
rules were then wrong for it:

  * the height correction. Flow velocity is scaled by the height the EKF
    believes, so `move` and `approach` divided every distance by
    rangefinder / EKF height. A VIO position is metric; the same division
    shrank every step by 1.14-1.35 that day.
  * what counts as a jump. A VIO resets ("VisOdom: reset") and its position
    and yaw move in one sample; a GPS glitches by metres.
  * what to check before arming. A GPS needs a fix; a VIO and a flow EKF
    must not drift while the aircraft stands still.

This module is the one place that knows the difference. Skills ask it for
the height scale; the arbiter asks it for the jump limit; the executor asks
it to resolve "auto" from the autopilot's EK3_SRC1_* parameters.
"""

from __future__ import annotations

from typing import Any, Dict, Optional, Tuple

FLOW, VIO, GPS = "flow", "vio", "gps"
SOURCES = ("auto", FLOW, VIO, GPS)
NAMES = {FLOW: "optical flow", VIO: "visual-inertial odometry (VIO)",
         GPS: "GPS"}

# EK3_SRC1_* enumerations (ArduPilot).
POSXY = {0: "None", 3: "GPS", 4: "Beacon", 6: "ExternalNav"}
VELXY = {0: "None", 3: "GPS", 4: "Beacon", 5: "OpticalFlow", 6: "ExternalNav",
         7: "WheelEncoder"}
POSZ = {0: "None", 1: "Baro", 2: "RangeFinder", 3: "GPS", 4: "Beacon",
        6: "ExternalNav"}
YAW = {0: "None", 1: "Compass", 2: "GPS", 3: "GPS with compass fallback",
       6: "ExternalNav", 8: "GSF"}

# The parameters read before arming: the source set, and the speeds the
# autopilot flies GUIDED position targets at when nothing else is said.
PARAMS = ("EK3_SRC1_POSXY", "EK3_SRC1_VELXY", "EK3_SRC1_POSZ",
          "EK3_SRC1_YAW", "VISO_TYPE", "FLOW_TYPE", "GPS1_TYPE",
          "WPNAV_SPEED", "WPNAV_SPEED_UP", "WPNAV_SPEED_DN",
          "WP_YAW_BEHAVIOR")

# Autopilot messages that say the position or its frame just moved. Matched
# case-insensitively on the start of a STATUSTEXT, per source.
JUMP_TEXTS: Dict[str, Tuple[str, ...]] = {
    VIO: ("visodom: reset", "visodom: yaw shifted"),
    GPS: ("gps glitch",),
    FLOW: (),
}


def effective(cfg: Any) -> str:
    """
    The source a rule should follow. "auto" is resolved before arming; a
    skill or the arbiter that still sees it is in a replay of a log from
    before 0.41.1, or in an offline check, and those were all flow: so it
    behaves as 0.41.0 did.
    """
    src = (getattr(getattr(cfg, "position", None), "source", "") or "auto")
    src = src.strip().lower()
    return src if src in (FLOW, VIO, GPS) else FLOW


def height_scale(cfg: Any, world: Any) -> float:
    """
    Real metres per EKF metre for a horizontal displacement. 1.0 except on
    optical flow with the correction on: rangefinder / EKF height, clamped
    (see skills/move.py for the six tape-measured flights behind it).
    """
    if effective(cfg) != FLOW or not cfg.skills.move_scale_by_height:
        return 1.0
    rf = world.rngfnd_down_m if world.rngfnd_down_trusted else None
    p = world.pose
    ekf = p.alt_m if p is not None else None
    if rf is None or ekf is None or ekf <= 0.2 or rf <= 0.2:
        return 1.0
    return max(cfg.skills.move_scale_min,
               min(cfg.skills.move_scale_max, rf / ekf))


def per_source(table: Dict[str, float], cfg: Any, default: float) -> float:
    return float(table.get(effective(cfg), default))


def detect(params: Dict[str, Optional[float]]) -> Tuple[Optional[str], str]:
    """
    Which source the autopilot's own EK3_SRC1 set says it fuses: (source or
    None, why). Velocity decides flow (a flow EKF has no position source);
    ExternalNav in either slot is a VIO; GPS in either slot is GPS.
    """
    posxy = params.get("EK3_SRC1_POSXY")
    velxy = params.get("EK3_SRC1_VELXY")
    if posxy is None and velxy is None:
        return None, "EK3_SRC1_POSXY and EK3_SRC1_VELXY could not be read"
    pxy = int(posxy) if posxy is not None else None
    vxy = int(velxy) if velxy is not None else None
    said = (f"EK3_SRC1_POSXY={POSXY.get(pxy, pxy)}, "
            f"EK3_SRC1_VELXY={VELXY.get(vxy, vxy)}")
    if vxy == 6 or pxy == 6:
        return VIO, said
    if vxy == 5:
        return FLOW, said
    if vxy == 3 or pxy == 3:
        return GPS, said
    return None, said + ": none of optical flow, ExternalNav (VIO) or GPS"


def resolve(selected: str, params: Dict[str, Optional[float]]
            ) -> Tuple[Optional[str], str, bool]:
    """
    (source, explanation, ok). "auto" takes what the autopilot says and
    fails if it says nothing usable. An explicit choice must agree with the
    autopilot when its parameters could be read; when they could not, the
    choice stands, with a warning in the explanation.
    """
    sel = (selected or "auto").strip().lower()
    if sel not in SOURCES:
        return None, f"unknown position source {selected!r}; use one of " \
                     f"{', '.join(SOURCES)}", False
    found, said = detect(params)
    if sel == "auto":
        if found is None:
            return None, (f"position source 'auto', but {said}. Pass "
                          f"--position-source flow, vio or gps."), False
        return found, f"auto: {said} -> {NAMES[found]}", True
    if found is None:
        if params.get("EK3_SRC1_POSXY") is None \
                and params.get("EK3_SRC1_VELXY") is None:
            return sel, (f"{NAMES[sel]} as selected; WARNING: the autopilot's "
                         f"EK3_SRC1 parameters could not be read to confirm "
                         f"it"), True
        return None, (f"--position-source {sel}, but {said}. Set the "
                      f"autopilot's EKF sources for {NAMES[sel]} or choose "
                      f"another source."), False
    if found != sel:
        return None, (f"--position-source {sel}, but the autopilot fuses "
                      f"{NAMES[found]} ({said}). Flying with the rules of one "
                      f"and the sensor of the other is what this check is "
                      f"for: change the autopilot's EK3_SRC1 parameters or "
                      f"the --position-source."), False
    return sel, f"{NAMES[sel]} as selected; the autopilot agrees ({said})", \
        True


def advice(source: str, params: Dict[str, Optional[float]]) -> list:
    """Things worth saying before arming, given the source and parameters.
    Warnings, not refusals."""
    out = []
    posz = params.get("EK3_SRC1_POSZ")
    if posz is not None and int(posz) == 2:
        out.append("EK3_SRC1_POSZ=RangeFinder: over a chair, table or bed "
                   "the EKF height drops and the autopilot climbs. The stack "
                   "stops a step when the floor rises under it, but it cannot "
                   "stop that climb.")
    if source == VIO and params.get("VISO_TYPE") in (0, 0.0):
        out.append("VISO_TYPE=0: no visual odometry configured, yet the "
                   "EKF sources say ExternalNav.")
    wp = params.get("WPNAV_SPEED")
    if wp is not None and wp > 50:
        out.append(f"WPNAV_SPEED={wp:.0f} cm/s: GUIDED position targets are "
                   f"flown up to that unless the speed limit command is "
                   f"accepted (watch for 'speed limits' in the log).")
    wyb = params.get("WP_YAW_BEHAVIOR")
    if wyb is not None and int(wyb) != 0:
        out.append(f"WP_YAW_BEHAVIOR={int(wyb)}: a position target without a "
                   f"heading turns the nose toward its direction of travel. "
                   f"drone_agent gives every one a heading (0.41.3); 0 is "
                   f"still the safer setting.")
    return out
