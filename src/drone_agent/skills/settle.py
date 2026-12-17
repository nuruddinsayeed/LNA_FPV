"""
Settle -- hold still after take-off before anything turns (0.41.3).

Not a planner tool and not in the registry: the executor runs it once,
after the climb and before the speed limits and the first step of any plan.

Why it exists. On 13 Dec 2026 the search's first turn came 1.2-1.6 s after
the climb ended, and two things went wrong in that time:

  * The heading moved 18-29 deg before anything had asked it to turn, on
    all 12 flights of both aircraft. ArduCopter's GUIDED points the nose
    of a position target that carries no heading as WP_YAW_BEHAVIOR says,
    by default along the direction of travel, but only for travel faster
    than 5% of its speed limit. 0.41.1 set that limit to 0.2 m/s, which
    makes a centimetre of correction travel. 0.41.0 sent the same holds
    with the autopilot's own limit in force, and on 12 Dec the heading
    moved under 1 deg on all 5 of the 3.5in's flights and on 7 of the
    2.2in's 13; five of the other six were the EKF re-aligning its yaw.

  * On the 2.2in, whose EKF takes its yaw from the compass, the EKF
    re-aligned its yaw ("EKF3 IMU0 MAG0 ground mag anomaly, yaw re-aligned")
    once, within 2.1 s of the end of the climb, on 16 of its 18 flights of
    12-13 Dec: a step of 13-42 deg. The autopilot keeps any heading it was
    GIVEN in the old frame and turns to it: a turn in progress ran on 46
    deg in 0.6 s (13 Dec 02:41), a heading held swung 68 deg (12 Dec
    17:36). A hold WITHOUT a heading stayed where it was (12 Dec, 3 of 3
    re-alignments that came during one).

So this skill holds where the climb ended without a heading, while the
autopilot's own speed limit is still in force: the executor sets the 0.2
m/s limits after it. If the heading wanders all the same (more than
WANDER_DEG from where it was, with no re-alignment to explain it), it holds
the heading the aircraft has instead, and from then on, the moment the
heading frame moves (the autopilot says so, or the heading steps further in
one sample than a hovering aircraft turns), the heading the aircraft has
NOW, sent at once. It is done when

    the time since the climb ended >= post_takeoff_settle_s[source]
    (flow 3 s, VIO 1.5 s, GPS 2 s: the re-alignment is a compass thing,
    and the 2.2in is the aircraft on flow),
    the heading has stayed within settle_steady_deg over the last second,
    and a second has passed since the frame last moved.

It never waits longer than the time plus post_takeoff_settle_extra_s: then
it goes on and says so. A slow settle is not a reason to land, and every
skill after it has its own checks.
"""
from __future__ import annotations

import math
from typing import Any, Dict, List, Optional, Tuple

from ..config import Config
from ..position import effective
from ..safety.arbiter import SetpointRequest
from ..world.state import WorldState
from .base import PreconditionResult, SkillStatus
from .hover import HoldingSkill


def _wrap_deg(a: float) -> float:
    return (a + 180.0) % 360.0 - 180.0


def is_yaw_frame_text(text: str) -> bool:
    """
    An autopilot message saying the heading frame just moved:
      EKF3 IMU0 MAG0 ground mag anomaly, yaw re-aligned
      EKF3 IMU0 MAG0 in-flight yaw alignment complete
      EKF3 IMU0 emergency yaw reset
      VisOdom: yaw shifted 345 to 7 deg          (12 Dec 12:25, at 37 s)
    """
    t = (text or "").lower()
    return "yaw" in t and any(w in t for w in ("align", "reset", "shift"))


class Settle(HoldingSkill):
    """Hold where the climb ended until the heading is steady."""

    name = "settle"

    # Heading change between two telemetry samples that a hovering aircraft
    # does not make: 8 deg in a quarter of a second is 32 deg/s. The EKF
    # re-alignments of 12-13 Dec were 13-42 deg in one sample.
    JUMP_DEG = 8.0
    # Further than this from where it was, with no re-alignment: the
    # autopilot is not holding the heading by itself, so hold it.
    WANDER_DEG = 4.0
    STEADY_WINDOW_S = 1.0     # four samples at the link's 4 Hz
    AFTER_JUMP_S = 1.0
    TEXT_WAIT_S = 0.3         # a sample period and a bit

    def __init__(self, cfg: Config, settle_s: Optional[float] = None,
                 t_airborne: Optional[float] = None,
                 source: Optional[str] = None, **params: Any) -> None:
        src = (source or effective(cfg)).strip().lower()
        if settle_s is None:
            settle_s = float((cfg.skills.post_takeoff_settle_s or {})
                             .get(src, 0.0))
        super().__init__(cfg, settle_s=settle_s, source=src, **params)
        self.settle_s = float(settle_s)
        self.extra_s = float(cfg.skills.post_takeoff_settle_extra_s)
        self.steady_deg = float(cfg.skills.settle_steady_deg)
        self.source = src
        self.t_airborne = t_airborne
        self.free = True          # no heading: the autopilot holds its own
        self._t0: Optional[float] = None
        self._ref: Optional[float] = None             # deg, where it was
        self._last_yaw: Optional[float] = None        # deg, last sample
        self._hist: List[Tuple[float, float]] = []    # (t, yaw deg)
        self._t_jump: Optional[float] = None
        self._text_pending = False
        self._t_text = 0.0
        self._send_now = True    # the first hold goes out at once
        self.jumps: List[Dict[str, Any]] = []
        self.reheld = 0
        self.held_from_s: Optional[float] = None

    # ------------------------------------------------------------------

    def check_preconditions(self, world: WorldState) -> PreconditionResult:
        return self.base_preconditions(world)

    def on_start(self, world: WorldState) -> None:
        self.capture_hold(world)
        self._t0 = (self.t_airborne if self.t_airborne is not None
                    else world.t_mono)
        if world.pose is not None:
            self._last_yaw = self._ref = world.pose.yaw_deg
            self._hist = [(world.t_mono, world.pose.yaw_deg)]
            self.metrics["start_heading_deg"] = round(world.pose.yaw_deg, 1)
        self.metrics["settle_s"] = self.settle_s
        self.metrics["source"] = self.source

    # ------------------------------------------------------------------

    def _since_climb(self, world: WorldState) -> float:
        return world.t_mono - (self._t0 if self._t0 is not None
                               else world.t_mono)

    def _note_frame_move(self, world: WorldState, **what: Any) -> None:
        self.jumps.append({"t_s": round(self._since_climb(world), 2),
                           **what})
        self.metrics["frame_moves"] = self.jumps[-6:]

    def _hold_heading_now(self, world: WorldState) -> None:
        assert world.pose is not None
        self.hold_yaw = world.pose.yaw_rad
        self._send_now = True
        self.reheld += 1

    def tick(self, world: WorldState, dt: float) -> SkillStatus:
        self.note_tick()
        self.track(world)
        if world.pose is None:
            self.request = SetpointRequest.idle("no pose")
            return SkillStatus.RUNNING
        if self.hold is None:
            self.capture_hold(world)
        now = world.t_mono
        yaw = world.pose.yaw_deg
        if self._ref is None:
            self._ref = yaw

        for txt in world.fc_texts or []:
            if is_yaw_frame_text(txt):
                # The new heading may not be in telemetry yet (13 Dec
                # 02:49: the text came 0.1 s before the step), so take it
                # from the next sample on, or TEXT_WAIT_S on at the latest.
                if not self._text_pending:
                    self._t_text = now
                self._text_pending = True
                self._t_jump = now
                self._note_frame_move(world, text=txt[:80])

        new = self._last_yaw is None or yaw != self._last_yaw
        step = (_wrap_deg(yaw - self._last_yaw)
                if new and self._last_yaw is not None else 0.0)
        if new:
            self._last_yaw = yaw
        big = abs(step) >= self.JUMP_DEG
        if big:
            self._note_frame_move(world, step_deg=round(step, 1),
                                  heading_deg=round(yaw, 1))
        moved = (big or (self._text_pending and new)
                 or (self._text_pending
                     and now - self._t_text >= self.TEXT_WAIT_S))
        if moved:
            # The frame moved. Where the aircraft points now is the
            # reference from here on; and a heading given to the autopilot
            # is in the old frame, so it is replaced at once.
            self._t_jump = now
            self._text_pending = False
            self._ref = yaw
            self._hist = []
            if not self.free:
                self._hold_heading_now(world)
        elif (self.free and not self._text_pending
              and abs(_wrap_deg(yaw - self._ref)) > self.WANDER_DEG):
            # Turning with nothing to explain it: the autopilot is pointing
            # the nose itself. Hold the heading it has.
            self.free = False
            self.held_from_s = round(self._since_climb(world), 2)
            self._ref = yaw
            self._hold_heading_now(world)
            self.metrics["held_heading_from_s"] = self.held_from_s
        # Every tick, not only every new sample: a heading that repeats is
        # a heading that has not moved.
        self._hist.append((now, yaw))
        horizon = self.STEADY_WINDOW_S + 0.5
        self._hist = [(t, y) for t, y in self._hist if now - t <= horizon]

        assert self.hold is not None
        if self.free:
            self.request = SetpointRequest.position(
                self.hold[0], self.hold[1], self.hold[2], None,
                "settling after take-off", immediate=self._send_now,
                free_heading=True)
        else:
            self.request = SetpointRequest.position(
                self.hold[0], self.hold[1], self.hold[2], self.hold_yaw,
                "settling after take-off, heading held",
                immediate=self._send_now)
        self._send_now = False

        # Steady: the samples of the last second (and the one before it,
        # so the second is covered) all within steady_deg of this one.
        covered = now - self._hist[0][0] >= self.STEADY_WINDOW_S
        recent = [y for t, y in self._hist
                  if now - t <= self.STEADY_WINDOW_S + 0.3]
        spread = max(abs(_wrap_deg(y - yaw)) for y in recent)
        steady = covered and spread <= self.steady_deg and world.pose_fresh
        since_jump = (now - self._t_jump) if self._t_jump is not None \
            else math.inf
        waited = self._since_climb(world)

        if (waited >= self.settle_s and steady
                and since_jump >= self.AFTER_JUMP_S):
            return self.succeed("settled", **self._detail_out(world, True,
                                                               spread))
        if waited >= self.settle_s + self.extra_s:
            return self.succeed(
                f"heading not steady {waited:.1f} s after the climb; "
                f"going on", **self._detail_out(world, False, spread))
        return SkillStatus.RUNNING

    def _detail_out(self, world: WorldState, settled: bool,
                    spread: float) -> Dict[str, Any]:
        assert world.pose is not None
        return {"settled": settled,
                "waited_s": round(self._since_climb(world), 2),
                "settle_s": self.settle_s, "source": self.source,
                "heading_deg": round(world.pose.yaw_deg, 1),
                "heading_spread_deg": round(spread, 1),
                "frame_moves": self.jumps[-6:],
                "heading_held_from_s": self.held_from_s,
                "reheld": self.reheld,
                "max_excursion_m": round(self.max_excursion, 3)}
