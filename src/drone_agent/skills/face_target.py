"""
FaceTarget — turn until an object that is already in view is straight ahead.

A search ends the moment the target is accepted, and the target is then at
the edge of the picture: the first three perception flights all stopped with
the person 38-44 deg off the nose and cut off by the frame. Nothing useful
can be done with a target there. Its range is a guess from a box that does
not contain the whole object, and any motion toward it would be along the
wrong line.

This skill looks, turns, and looks again:

  MEASURE   hold still and take the median bearing over a short window
  REASSERT  position target, as rotate_search does before every yaw
  COMMAND   one CONDITION_YAW by the measured bearing
  SLEWING   quiet until the heading arrives, then MEASURE again

Which object. The search hands over the track id it accepted, and this
skill follows that id and nothing else (see target_lock). It does not pick
the box nearest the nose: on 2026-11-16 that turned the aircraft toward a
second, rejected detection 87 deg away from the person the search had found,
twice.

It never decides on a bearing taken while turning. The picture is about a
quarter of a second old when a skill sees it, which at 20 deg/s is five
degrees of error that no calibration can remove. A bearing taken at rest has
no such term, and because every turn is followed by a new measurement, an
error in the camera model or in the EKF's heading only costs another
iteration.

One exception, for the first turn only (0.41.3). A search stops the moment
it accepts the target, still turning, and until 0.41.3 this skill then held
the heading the search had stopped at. The search's turn ran on for half a
second, and the hold pulled the nose back as far, AWAY from the target:
11-15 deg on 5 of 8 VIO acquisitions on 13 Dec, which the pilot saw as a
swing to the wrong side. The turn toward the target came 1.6-3.3 s after
the sighting. Handed a sighting the search made under HANDOVER_FRESH_S
ago, it now turns at once to the heading the search saw the target at,
less HANDOVER_LAG_S of the search's turn (the picture's age: that sighting
pointed 4.4 deg past the target on average, 0.8-8.2 deg). The turn goes
the shortest way, because the autopilot's own heading target is a few
degrees ahead of the one in telemetry while it turns. What it then measures
at rest decides, as before.

The yaw mechanics are rotate_search's, unchanged, because those are the ones
that have flown.

Small corrections are nudges, not turns (0.40). On 2026-11-19 18:12 every
turn took out most of the error, and every 2 s settle after it let 6-9 deg
back in: the aircraft turns without its EKF knowing, 2-4 deg/s that day
(see centre.py). Four turns later it gave up at -7 deg. A bearing under
NUDGE_MAX_DEG is now corrected by moving the held heading itself, sent at
once, with a short settle, instead of a CONDITION_YAW and a 2 s settle; and
if what came back after a nudge is still outside the tolerance, the next
nudge leads by as much again, because that is the drift coming back at the
same rate. Big errors still get a full turn.
"""

from __future__ import annotations

import math
import statistics
from enum import Enum
from typing import Any, Dict, List, Optional

from ..config import Config
from ..motion import motion
from ..safety.arbiter import SetpointRequest
from ..world.state import WorldState, wrap_pi
from .base import PreconditionResult, SkillStatus, register
from .hover import HoldingSkill
from .rotate_search import RotateSearch
from .target_lock import TargetLock


class FacePhase(str, Enum):
    MEASURE = "measure"
    REASSERT = "reassert"
    COMMAND = "command"
    SLEWING = "slewing"


@register
class FaceTarget(HoldingSkill):
    """Turn in place until an object that is already in view is straight ahead."""

    name = "face_target"
    schema = {
        "type": "object",
        "properties": {
            "target_class": {"type": "string",
                             "description": "one noun, e.g. person. The "
                                            "object must already be in view: "
                                            "use this after rotate_search "
                                            "with the same target_class"},
            "tolerance_deg": {"type": "number", "minimum": 2, "maximum": 20,
                              "description": "how far off the nose still "
                                             "counts as facing it"},
        },
        "required": ["target_class"],
    }

    MIN_FRAMES = 3            # the same bar a search sets for a sighting
    MEASURE_SAMPLES = 5       # bearings in one measurement (median taken)
    LOST_DECIDE_S = 1.0       # out of sight this long: answer with what we
    LOST_DECIDE_MIN = 2       # have, if it already says we are facing it
    LOST_S = 2.5              # no sighting for this long: the target is gone
    MAX_TURNS = 4
    STEADY_DEG = 1.5          # heading spread over the window: not turning
    STEADY_WINDOW_S = 0.5     # two telemetry samples at the link's 4 Hz
    MEASURE_LIMIT_S = 8.0     # a heading that never settles is a failure
    MIN_TURN_DEG = 2.0        # CONDITION_YAW below this is not worth sending
    EDGE = 0.01               # a box this close to the frame edge is cut off
    # Nudges (0.40): small corrections of the held heading, see the module
    # note. NUDGING = False flies as 0.39.1 did.
    NUDGING = True
    # Above this, a full turn. 20 because the 2 s settle after a full turn
    # alone lets 6-9 deg of unseen turn back in at 3-4.5 deg/s, and that
    # must come back as a nudge, not another full turn and another settle.
    NUDGE_MAX_DEG = 20.0
    MAX_NUDGES = 6
    NUDGE_QUIET_S = 0.4       # no sample while the nudge is still turning
    NUDGE_SETTLE_S = 0.8      # instead of the 2 s after a full turn
    NUDGE_LEAD_MAX_DEG = 6.0  # the most a nudge leads by
    # 0.41.3: the first turn from a search's sighting (see the module note).
    HANDOVER_FRESH_S = 2.0
    HANDOVER_LAG_S = 0.2      # 4.4 deg at the 20 deg/s the search turns

    accepts_handover = True

    def __init__(self, cfg: Config, target_class: Optional[str] = None,
                 tolerance_deg: float = 5.0,
                 handover: Optional[Dict[str, Any]] = None,
                 **params: Any) -> None:
        super().__init__(cfg, target_class=target_class,
                         tolerance_deg=tolerance_deg, **params)
        self.handover = handover or {}
        self.target_class = (target_class or "").strip().lower()
        self.tolerance = float(tolerance_deg)
        # 0.41.4: how it turns follows the position source (motion.py).
        # On flow: 15 deg/s, no single turn over 30 deg, 2.5 s still
        # after one, and nudges -- jumps in the held heading -- of at
        # most 10 deg. On VIO: 30 deg/s and 1 s.
        self.rate_dps = motion(cfg, "yaw_rate_dps")
        self.turn_settle_s = motion(cfg, "turn_settle_s")
        self.turn_max = motion(cfg, "turn_max_deg")
        self.NUDGE_MAX_DEG = motion(cfg, "nudge_max_deg")
        self.NUDGE_SETTLE_S = motion(cfg, "nudge_settle_s")
        if 0.0 < self.turn_max < 45.0:
            self.MAX_TURNS = FaceTarget.MAX_TURNS + 2
        self.phase = FacePhase.MEASURE
        self._t_phase = 0.0
        self._bearings: List[float] = []
        self._last_obj: Optional[Dict[str, Any]] = None
        self.lock: Optional[TargetLock] = None
        self._settle_until = 0.0
        self._heading: Optional[float] = None      # rad, what we hold
        self._turn_target: Optional[float] = None
        self._turn_dir = 1
        self._turn_step = 0.0
        self._yaw_hist: List[tuple] = []
        self._steady = False
        self._deadline = 0.0
        self.turns = 0
        self.turned_deg = 0.0
        self.nudges = 0
        self._quiet_until = 0.0
        self._nudged_last = False     # the last correction was a nudge
        # 0.41: when the skill began, so a target missing from the first
        # frame is given LOST_S to appear instead of being lost at once.
        self._t_begin: Optional[float] = None
        # 0.41.3: the direction to send with the next CONDITION_YAW, when
        # not the turn's own (0: the shortest way), and a hold to send at
        # once rather than at the uplink's rate.
        self._cmd_dir: Optional[int] = None
        self._send_now = False

    # ------------------------------------------------------------------

    def check_preconditions(self, world: WorldState) -> PreconditionResult:
        if not self.target_class:
            return PreconditionResult.failed("no target_class given")
        return self.base_preconditions(world)

    def on_start(self, world: WorldState) -> None:
        self.capture_hold(world)
        self._t_begin = world.t_mono
        self._heading = self.hold_yaw
        h = self.handover
        self.lock = TargetLock(
            self.target_class,
            track_id=h.get("track_id") if h.get("target_class")
            == self.target_class else None,
            bearing_deg=h.get("bearing_deg"),
            heading_deg=h.get("heading_deg"),
            max_range_sigma_m=RotateSearch.MAX_RANGE_SIGMA_M)
        self.metrics["lock"] = self.lock.to_log()
        self._enter(FacePhase.MEASURE, world)
        if world.pose is not None:
            self.metrics["start_heading_deg"] = round(world.pose.yaw_deg, 1)
        self._turn_from_handover(world)

    def _turn_from_handover(self, world: WorldState) -> bool:
        """
        0.41.3: a search saw the target a moment ago: turn toward where it
        saw it now, instead of first holding the heading the search
        stopped at (the module note says why). False, and nothing changed,
        when there is no such sighting.
        """
        h = self.handover
        if (not self.cfg.skills.face_turn_on_handover or world.pose is None
                or (h.get("target_class") or "").strip().lower()
                != self.target_class):
            return False
        t_seen, hd, b = (h.get("_t_acquired"), h.get("heading_deg"),
                         h.get("bearing_deg"))
        if t_seen is None or hd is None or b is None:
            return False
        age = world.t_mono - float(t_seen)
        if not -0.5 <= age <= self.HANDOVER_FRESH_S:
            return False
        lag = float(h.get("_turn_rate_dps") or 0.0) * self.HANDOVER_LAG_S
        target = wrap_pi(math.radians(float(hd) + float(b) - lag))
        err = math.degrees(wrap_pi(target - world.pose.yaw_rad))
        self.metrics["handover_turn"] = {
            "to_heading_deg": round(math.degrees(target), 1),
            "from_heading_deg": round(world.pose.yaw_deg, 1),
            "turn_deg": round(err, 1), "lag_deg": round(lag, 1),
            "age_s": round(age, 2)}
        if abs(err) < max(self.MIN_TURN_DEG, self.tolerance):
            # Near enough already: hold that heading, sent at once so that
            # the search's turn stops there, and measure.
            self._heading = target
            self._send_now = True
            return False
        if self.turn_max > 0 and abs(err) > self.turn_max:
            # 0.41.4: on flow no turn is bigger than this; what is left is
            # measured at rest and turned after.
            err = math.copysign(self.turn_max, err)
            target = wrap_pi(world.pose.yaw_rad + math.radians(err))
            self.metrics["handover_turn"]["turn_deg"] = round(err, 1)
            self.metrics["handover_turn"]["limited_to_deg"] = self.turn_max
        self._turn_target = target
        self._turn_dir = 1 if err > 0 else -1
        self._turn_step = abs(err)
        self._cmd_dir = 0
        self._nudged_last = False
        self._enter(FacePhase.COMMAND, world)
        return True

    def _enter(self, phase: FacePhase, world: WorldState) -> None:
        self.phase = phase
        self._t_phase = world.t_mono
        if phase is FacePhase.MEASURE:
            self._bearings = []
        if phase is FacePhase.SLEWING:
            self._steady = False
            self._yaw_hist = []

    def _phase_elapsed(self, world: WorldState) -> float:
        return world.t_mono - self._t_phase

    def _cut_off(self, obj: Dict[str, Any]) -> Optional[bool]:
        box = obj.get("bbox")
        if not box or len(box) != 4:
            return None
        return (box[0] <= self.EDGE or box[1] <= self.EDGE
                or box[2] >= 1.0 - self.EDGE or box[3] >= 1.0 - self.EDGE)

    # ------------------------------------------------------------------

    def tick(self, world: WorldState, dt: float) -> SkillStatus:
        self.note_tick()
        self.track(world)
        if world.pose is None:
            self.request = SetpointRequest.idle("no pose")
            return SkillStatus.RUNNING
        if self.hold is None:
            self.capture_hold(world)
            self._heading = self.hold_yaw
        # Not turning = the heading stayed within STEADY_DEG for a window
        # long enough to hold two telemetry samples. A search hands over in
        # the middle of a leg, so this is not true at the start.
        yaw = world.pose.yaw_rad
        self._yaw_hist.append((world.t_mono, yaw))
        self._yaw_hist = [(t, y) for t, y in self._yaw_hist
                          if world.t_mono - t <= self.STEADY_WINDOW_S]
        span = world.t_mono - self._yaw_hist[0][0]
        spread = max(abs(math.degrees(wrap_pi(y - yaw)))
                     for _, y in self._yaw_hist)
        self._steady = (span >= 0.8 * self.STEADY_WINDOW_S
                        and spread <= self.STEADY_DEG)
        assert self.lock is not None
        obj = self.lock.pick(world)
        if obj is not None:
            self._last_obj = obj
        handler = {
            FacePhase.MEASURE: self._tick_measure,
            FacePhase.REASSERT: self._tick_reassert,
            FacePhase.COMMAND: self._tick_command,
            FacePhase.SLEWING: self._tick_slewing,
        }[self.phase]
        return handler(world, obj)

    def _tick_measure(self, world: WorldState,
                      obj: Optional[Dict[str, Any]]) -> SkillStatus:
        assert self.lock is not None
        self.request = self.hold_request(
            self._heading,
            f"looking for {self.target_class}"
            + (f" (track {self.lock.track_id})" if self.lock.track_id
               else ""))
        if self._send_now and self.hold is not None:
            self.request = SetpointRequest.position(
                self.hold[0], self.hold[1], self.hold[2], self._heading,
                self.request.reason, immediate=True)
            self._send_now = False
        lost = self.lock.lost_for(world, self._t_begin)
        if lost > self.LOST_S:
            return self.fail(
                f"{self.target_class} is not in view",
                turns=self.turns, turned_deg=round(self.turned_deg, 1),
                samples=len(self._bearings), lock=self.lock.to_log(),
                last_bearing_deg=(self._last_obj or {}).get("bearing_deg"))
        if self._phase_elapsed(world) > self.MEASURE_LIMIT_S:
            return self.fail("no steady view of the target",
                             steady=self._steady, turns=self.turns,
                             samples=len(self._bearings),
                             lock=self.lock.to_log())
        if not self._steady or world.t_mono < self._quiet_until:
            self._bearings = []          # anything taken while moving is void
            return SkillStatus.RUNNING
        if obj is not None:
            self._bearings.append(float(obj["bearing_deg"]))
        enough = len(self._bearings) >= self.MEASURE_SAMPLES
        settled = world.t_mono >= self._settle_until
        if not (enough and settled):
            # The target is going out of sight and what we have already says
            # we are pointing at it: say so rather than throw the samples
            # away. A turn still needs the full count, because committing to
            # a turn toward something we can no longer see is the one
            # decision worth being slow about.
            partial = (lost >= self.LOST_DECIDE_S
                       and len(self._bearings) >= self.LOST_DECIDE_MIN
                       and abs(statistics.median(self._bearings))
                       <= self.tolerance)
            if not partial:
                return SkillStatus.RUNNING

        bearing = statistics.median(self._bearings)
        self.metrics.setdefault("bearings_deg", []).append(round(bearing, 1))
        if abs(bearing) <= self.tolerance:
            seen = obj or self._last_obj or {}
            return self.succeed(
                "facing target", target_class=self.target_class,
                bearing_deg=round(bearing, 1), turns=self.turns,
                nudges=self.nudges,
                turned_deg=round(self.turned_deg, 1),
                samples=len(self._bearings),
                track_id=self.lock.track_id,
                heading_deg=round(world.pose.yaw_deg, 1),
                range_m=seen.get("range_m"),
                range_source=seen.get("range_source"),
                box_cut_off=self._cut_off(seen) if seen else None,
                lock=self.lock.to_log(),
                max_excursion_m=round(self.max_excursion, 3))
        if (self.NUDGING and abs(bearing) <= self.NUDGE_MAX_DEG
                and self.nudges < self.MAX_NUDGES):
            return self._nudge(world, bearing)
        if self.turns >= self.MAX_TURNS:
            return self.fail(
                f"still {bearing:+.0f} deg off after {self.turns} turns"
                + (f" and {self.nudges} nudges" if self.nudges else ""),
                bearing_deg=round(bearing, 1), turns=self.turns,
                nudges=self.nudges,
                turned_deg=round(self.turned_deg, 1),
                lock=self.lock.to_log())
        self._nudged_last = False
        step = max(abs(bearing), self.MIN_TURN_DEG)
        if self.turn_max > 0:
            step = min(step, self.turn_max)
        self._turn_dir = 1 if bearing > 0 else -1
        self._turn_target = wrap_pi(world.pose.yaw_rad
                                    + math.radians(self._turn_dir * step))
        self._turn_step = step
        self._enter(FacePhase.REASSERT, world)
        return SkillStatus.RUNNING

    def _nudge(self, world: WorldState, bearing: float) -> SkillStatus:
        """Move the held heading by the bearing just measured at rest, and
        send it now. If the last correction was also a nudge, what is left
        is the unseen turn coming back, so lead by as much again."""
        lead = 0.0
        if self._nudged_last:
            lead = max(-self.NUDGE_LEAD_MAX_DEG,
                       min(self.NUDGE_LEAD_MAX_DEG, bearing))
        corr = bearing + lead
        self.nudges += 1
        self.turned_deg += corr
        self._nudged_last = True
        self._heading = wrap_pi(world.pose.yaw_rad + math.radians(corr))
        self.metrics["nudges"] = self.nudges
        assert self.hold is not None
        self.request = SetpointRequest.position(
            self.hold[0], self.hold[1], self.hold[2], self._heading,
            reason=f"nudge {self.nudges}: {corr:+.1f} deg toward "
                   f"{self.target_class}"
                   + (f" (lead {lead:+.1f})" if lead else ""),
            immediate=True)
        self._enter(FacePhase.MEASURE, world)
        self._quiet_until = world.t_mono + self.NUDGE_QUIET_S
        self._settle_until = world.t_mono + self.NUDGE_SETTLE_S
        if self.lock is not None:
            self.lock.t_last_seen = world.t_mono
        return SkillStatus.RUNNING

    def _tick_reassert(self, world: WorldState,
                       obj: Optional[Dict[str, Any]]) -> SkillStatus:
        if self.cfg.skills.reassert_position_before_yaw:
            self.request = SetpointRequest.position(
                self.hold[0], self.hold[1], self.hold[2], yaw_rad=None,
                reason=f"reassert before turn {self.turns + 1}",
                immediate=True)
        else:
            self.request = SetpointRequest.idle("no reassert")
        if self._phase_elapsed(world) >= 0.3:
            self._enter(FacePhase.COMMAND, world)
        return SkillStatus.RUNNING

    def _tick_command(self, world: WorldState,
                      obj: Optional[Dict[str, Any]]) -> SkillStatus:
        direction = self._turn_dir if self._cmd_dir is None else self._cmd_dir
        self.request = SetpointRequest.yaw(
            math.degrees(self._turn_target) % 360.0, self.rate_dps,
            direction,
            reason=f"turn {self.turns + 1}: {self._turn_dir * self._turn_step:+.0f} deg "
                   f"toward {self.target_class}"
                   + (" where the search saw it" if self._cmd_dir == 0
                      else ""))
        self._cmd_dir = None
        self._deadline = (world.t_mono + self._turn_step / max(self.rate_dps, 1e-3)
                          + self.cfg.skills.rotation_timeout_pad_s)
        self._enter(FacePhase.SLEWING, world)
        return SkillStatus.RUNNING

    def _tick_slewing(self, world: WorldState,
                      obj: Optional[Dict[str, Any]]) -> SkillStatus:
        self.request = SetpointRequest.idle(
            f"turning toward {self.target_class} - uplink silent by design")
        err = abs(math.degrees(wrap_pi(world.pose.yaw_rad - self._turn_target)))
        # A small turn starts inside the leg tolerance, so "arrived" here
        # only means "close enough to hand over to the hold": the dwell
        # holds the exact heading, and the next measurement is the judge.
        if err <= min(self.cfg.skills.yaw_tolerance_deg,
                      max(2.0, 0.5 * self._turn_step)):
            self._arrive(world)
            return SkillStatus.RUNNING
        if world.t_mono > self._deadline:
            if err <= self.cfg.skills.yaw_tolerance_deg:
                self._arrive(world)
                return SkillStatus.RUNNING
            return self.fail(
                "turn timed out - not tracking the commanded heading",
                yaw_error_deg=round(err, 1), turns=self.turns)
        return SkillStatus.RUNNING

    def _arrive(self, world: WorldState) -> None:
        self.turns += 1
        self.turned_deg += self._turn_dir * self._turn_step
        self._heading = self._turn_target
        self.metrics["turns"] = self.turns
        # Straight back to measuring, but no answer before the aircraft has
        # settled. Bearings seen while it settles still count, as long as
        # the heading is steady: an earlier version threw away every sighting
        # of this window and then failed for want of sightings.
        self._enter(FacePhase.MEASURE, world)
        self._settle_until = world.t_mono + self.turn_settle_s
        if self.lock is not None:
            # Out of sight for the length of the turn is not being lost.
            self.lock.t_last_seen = world.t_mono
