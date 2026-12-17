"""
Approach — close on a target that is already in view until it is a chosen
distance away, measuring the distance again between every step.

This is the first skill on this airframe that acts on a range. Which range
matters more than anything else here, so it is worth being explicit about
what may drive it:

  head_height   the top of the box against the floor the rangefinder is
                measuring. Tape-measured on 2026-11-16 over six looks at
                2.57 m: median error 0.13 m, worst 0.36 m. Allowed.
  boresight     a forward lidar on the beam. Allowed, better.
  size_prior    the box's height against an assumed real height. Measured
                on the same looks: +25% to +31%, consistently LONG.
                **Refused.** A range that over-reads by a quarter is a
                stack that thinks it has 2.5 m when it has 1.9 m, and the
                target is a person.
  parallax      heading-dependent, and this aircraft's heading moved 10-16
                deg during a 13 s manoeuvre with the target standing still.
                Never wired in. Refused by not existing.

Until 0.40 it did not yaw: the target was meant to stay where it was in
the frame by stepping along its bearing, because heading is the one
measurement this airframe is known to be bad at. 2026-11-19 showed that not
yawing does not keep the heading still. With the EKF heading held steady,
the person's bearing walked 2-4 deg/s beyond what the EKF's own motion
explains, mostly while stepping, and two approaches ended with the person
30 and 41 deg off the nose, at the edge of the picture, after three steps.
So it now keeps the target on the nose with small heading corrections
closed on where the camera sees it (centre.py), never on the EKF heading.
Every step is still a `move`.

Each cycle:

  MEASURE   hold still, steady heading, take the median range and bearing
            over several frames of the locked track. If the first few say
            the target is more than CENTRE_DEG off the nose, turn the held
            heading toward it once and start the look again.
  STEP      one `move`, capped, along the bearing -- delegated to the move
            skill itself, so the sub-steps, the height-ratio correction and
            the fence check are the ones that have flown. While it moves,
            the heading is corrected toward the target twice a second.
  then MEASURE again, and stop when the range is inside tolerance

The step is deliberately shorter than the distance to close: it takes the
measured move scatter (about 10%) and the measured range error (0.13 m) and
spends them on arriving slowly rather than on arriving close. STANDOFF_MIN_M
is a floor no parameter can get under.

A free cross-check falls out of this. The aircraft knows its own
displacement, so it can say where a target that had not moved would now
appear; the camera says where it is. The difference is how far the target
has moved, and approaching something that is moving is not what this skill
does.

That check started out comparing ranges only, and the first nine flights
(2026-11-17) showed why that is not enough. In two of them the person
stepped aside as the aircraft closed: the range came down roughly on
schedule while the bearing went from -7 deg to -34 deg, and a range-only
check missed it by 0.10 m. The whole vector is the signal. In the one
flight where the person stood still the implied movement stayed under
0.31 m; in the two where they moved it reached 0.76 and 1.25 m.

0.41: ANY object, measured, not assumed
---------------------------------------
Until 0.40 the head-height range needed the target's height, and assumed a
standing person's. On 2026-12-11 17:56 the person was sitting -- top of
the head 1.13 m up, 1.9 m away -- and every range read 7-10 m, too loose
to act on, so the approach refused to move. It could not have done
anything with a chair at all.

Now the approach measures the object before it moves (PROBE):

  LOOK    hold still and record where the target's top and bottom edges
          are in the picture, and the camera height
  CLIMB   change height by about 0.4 m -- down by preference, because
          that puts the camera under the top of a seated person or a
          chair and brings the floor line into view -- and LOOK again
  FIT     two looks give the range and the height of each edge in view
          (perception/edge_fit.py): no height assumed, the camera tilt
          cancels, heading never enters
  then every MEASURE ranges from the measured edges, and the approach
  goes on as before, at whichever of the two heights ranges it better
  (the starting one unless the other is clearly better)

An edge is ranged only from its safe side -- a top while the camera is
below it, a bottom while it is above -- because a face the camera can see
puts the box's edge on the far side of the object. If the lock moves to
another track the probe is repeated: the height measured belongs to an
object, not to a label. A forward lidar on the beam still beats all of it,
and when one is there no probe is flown. PROBE = False flies as 0.40.
"""

from __future__ import annotations

import math
import statistics
from enum import Enum
from typing import Any, Dict, List, Optional, Tuple

from ..config import Config
from ..motion import motion
from ..position import GPS, effective, per_source
from ..position import height_scale as source_height_scale
from ..perception.edge_fit import EdgeSample, Geometry
from ..perception.edge_fit import measure as measure_edges
from ..perception.edge_fit import plan_next_look
from ..safety.arbiter import RequestKind, SetpointRequest
from ..world.state import WorldState, wrap_pi
from .base import PreconditionResult, SkillStatus, register
from .centre import Centring
from .hover import HoldingSkill
from .move import Move
from .rotate_search import RotateSearch
from .target_lock import TargetLock


def wrap_deg(deg: float) -> float:
    return (deg + 180.0) % 360.0 - 180.0


class ApproachPhase(str, Enum):
    MEASURE = "measure"
    STEP = "step"
    PROBE_LOOK = "probe_look"      # 0.41: record the edges at one height
    PROBE_MOVE = "probe_move"      # 0.41: change height, or go back


# Only these may drive the aircraft toward something. See the module note.
TRUSTED_SOURCES = ("head_height", "boresight", "depth")
# 0.41: with the probe on, a perception range is used only if it is one of
# these; everything else is ranged from the edges the probe measured.
METRIC_SOURCES = ("boresight", "depth")


@register
class Approach(HoldingSkill):
    """Close on a target already in view until it is a chosen distance away, re-measuring between steps."""

    name = "approach"
    translates = True
    # No parameter gets under this, and it is a BELIEVED range, so it has
    # to carry what the range is known to be wrong by. Seven tape-anchored
    # sessions give ratios of measured to true range from 0.61 to 1.37: the
    # same method, the same calibration file, read 39% short at 3.77 m and
    # 37% long at 1.30 m. Two causes are now identified -- a camera tilt
    # that is no longer what the file says, and detection boxes that are a
    # fragment of the person rather than all of it -- and until the tilt
    # has been re-measured and the method re-validated against a tape,
    # nothing here should drive an aircraft close to a person on the
    # strength of it. 1.7 m rather than 1.2 m is a margin against a range
    # that has been seen to read 37% long, not a modelled correction, and
    # it should come down when the method is trustworthy again rather than
    # when it looks tidier.
    #
    # An earlier version of this comment explained the 1.7 by a
    # "close-range over-read" of about 0.45 m. That reading was wrong: the
    # two flights it rested on had boxes covering about a third of the
    # person, so their tops were not heads and the range was not measuring
    # what it claimed. The guard in RangeEstimator now rejects most of
    # them.
    #
    # 0.39: lowered to 1.0 m at the operator's request, so that "a metre
    # and a half" is flown as asked instead of being raised to 1.7. What
    # the 2026-11-17 tape says about that: with the guard and the measured
    # tilt the range read long by a median 10% (0 to +24%) in five of six
    # approaches, and the floor-plus-sigma margin absorbed it -- real end
    # gaps were 1.80-1.91 m for a 1.7 m floor, 0.1-0.2 m of margin. At a
    # 1.0 m floor the same bias puts a believed 1.2 m at about 1.1 m real,
    # and the worst start-of-approach reading (+24%) at about 0.97 m. The
    # sixth flight (23:17) is unresolved: if the tape note is right it
    # ended 1.30 m from the person believing 2.63 m, about 100% long, and
    # the same error at this floor ends near 0.6 m. Somewhere around
    # 0.6-0.8 m (estimated from the calibrated 108 deg field of view and
    # 12.8 deg tilt, not measured) the head leaves the top of the frame,
    # and a clipped head is refused (usable()), so the approach stops there
    # rather than closing further. Raise this again if the 23:17 case turns
    # out to be real.
    STANDOFF_MIN_M = 1.0
    STANDOFF_MAX_M = 4.0
    # 0.39: the margin held against the floor is sigma PLUS this fraction
    # of the range. On the 2026-11-17 tape the head range read long by a
    # median 10% (n = 5 at the end of the approach), and at 1 m sigma is
    # only about 0.09 m -- less than that bias -- so a floor held against
    # sigma alone ended a few centimetres inside it in simulation. At the
    # old 1.7 m floor sigma happened to cover it. A margin, not a
    # correction: it moves where the aircraft stops near the floor and
    # nothing else, and a standoff well above the floor is flown as asked.
    OVERREAD_FRAC = 0.10
    schema = {
        "type": "object",
        "properties": {
            "target_class": {"type": "string",
                             "description": "one noun, e.g. person. It must "
                                            "already be in view and roughly "
                                            "ahead: run face_target first"},
            "standoff_m": {"type": "number", "minimum": STANDOFF_MIN_M,
                           "maximum": STANDOFF_MAX_M,
                           "description": "how far from the target to stop, "
                                          "in metres"},
            "tolerance_m": {"type": "number", "minimum": 0.2, "maximum": 1.0,
                            "description": "how close to standoff_m counts "
                                           "as arrived"},
        },
        "required": ["target_class"],
    }

    MIN_FRAMES = 3
    MEASURE_SAMPLES = 5
    MEASURE_LIMIT_S = 8.0
    LOST_S = 2.5
    STEADY_DEG = 1.5
    STEADY_WINDOW_S = 0.5

    # A backstop, not the limit. Six (until 0.39.0) was sized for the 1.7 m
    # floor, where an approach from 3.0-4.1 m needed 3-5 steps. At 1.0 m
    # a 1.5 m standoff from the same places needs 1.3-2.4 m of closing to
    # reach its tolerance, and a 0.4 m step realises about 0.3 m (move's
    # 0.20 m / 1 s arrival rule ends it short): on 2026-11-19 16:04 an
    # approach from 3.97 m spent all six on 1.93 m and stopped at 2.29 m
    # with the person still ahead and 1.07 m of budget unused. Twelve lets
    # the 3 m travel budget (about ten full steps) be what ends an approach
    # that cannot arrive, plus two for the shortened last steps.
    MAX_STEPS = 12
    MAX_STEP_M = 0.4          # one move, well inside move's own 1.0 m limit
    # Of the distance left to close. 0.6 was timid: the aircraft travels
    # about three quarters of what it is told (measured two ways), so
    # 0.6 x 0.75 closed under half the gap per step and the five flights
    # of 2026-11-17 01:00 all stopped on the far side of the tolerance,
    # at 1.66-1.76 m for a 1.5 m standoff -- a one-sided +0.20 m. The
    # floor is held against sigma, so being less timid cannot drive it
    # closer than the floor.
    STEP_FRACTION = 0.9
    MIN_STEP_M = 0.15         # shorter than this is inside the move scatter
    BEARING_MAX_DEG = 30.0    # further off the nose than this: face it first
    TOTAL_BUDGET_M = 3.0      # travelled, over all steps
    MAX_SIGMA_M = 0.80        # a sanity bound; the floor handles the rest
    # The cross-check, and WHICH PART of it is trustworthy.
    #
    # The aircraft knows its own displacement, so it can say where a target
    # that had not moved would now appear. The gap between that and the
    # sighting is the implied movement -- but only its component ACROSS the
    # line of sight is evidence that the target moved. The component ALONG
    # the line of sight is contaminated by the range's own error, which at
    # close distances is large and one-sided: taped on 2026-11-17, a
    # believed 1.89 m was really 1.50 m and a believed 1.77 m was really
    # 1.30 m. A range that over-reads as the aircraft closes looks exactly
    # like a target backing away, and refusing on it means refusing to
    # approach a person standing still.
    #
    # Across 19 approaches with the person's behaviour known: the three
    # where the person genuinely stepped aside had an across-sight
    # component of 0.65, 0.68 and 0.83 m; every flight where the person
    # stood still stayed at or under 0.44 m, including the two taped ones
    # whose ALONG component reached 0.65 and 0.73 m. So the across-sight
    # component separates them and the total does not.
    # NOTHING here refuses on apparent target movement any more. Measured
    # over 25 approaches on 2026-11-17: the target's bearing drifted the
    # SAME WAY in 24 of them, at a median rate of -1.04 deg/s, while the
    # EKF reported its own heading steady to +-3.3 deg. A person stepping
    # aside would be a coin toss; 24 of 25 is not. The aircraft is yawing
    # and does not know it, which is the heading weakness already measured
    # two other ways on this airframe, now measured a third time and with
    # a rate: 8 s of hovering walks the bearing 5.7 deg, 18 s walks it
    # 15.9 deg, and at 3.5 m that is 0.76 m of apparent sideways movement.
    #
    # A lateral cross-check cannot tell that from a target that really
    # moved, because they are the same measurement. So the lateral gap is
    # logged with the yaw drift it implies, and the thing that stops the
    # approach is the bearing leaving the cone -- which is the right
    # response either way, since a target outside the cone needs facing
    # again whether it walked or the aircraft turned.
    TARGET_MOVED_M = 0.55       # logged, not enforced
    RANGE_DISAGREES_M = 0.5     # logged, not enforced
    EDGE = 0.01
    # Keeping the target on the nose (0.40), see the module note and
    # centre.py. CENTRING = False flies as 0.39.1 did, without any yaw.
    CENTRING = True
    CENTRE_DEG = 5.0            # a look this far off turns before measuring
    # The most that turn may be. The unseen turn was 2-4.6 deg/s, so after
    # a step and the start of a look it leaves well under this; a target
    # further off than that is moving, and is left to the cone.
    CENTRE_MAX_DEG = 10.0
    CENTRE_SAMPLES = 3          # bearings it takes to decide that
    CENTRE_QUIET_S = 0.4        # no sample while that turn is still turning

    # The probe (0.41), see the module note and perception/edge_fit.py.
    # PROBE = False flies as 0.40: head-height range, assumed height.
    PROBE = True
    # Where the looks are taken. After the first, DOWN to the probe's
    # floor: under the top of a seated person or a chair, with the floor
    # line in view, and the longest baseline the room allows (at 3 m,
    # 0.5 m moves an edge about 9 deg against about 0.35 deg of error in
    # one look of ten frames: 5-6% on the range). Or UP by PROBE_UP_M
    # first if the top is high in the picture. Then, if those two give no
    # fit, a height planned from what they saw (edge_fit.plan_next_look):
    # from 0.95 m the camera is above a chair's 0.88 m top, and at 2.5 m
    # the line where the chair meets the floor is only in the picture
    # below about 0.75 m, so the chair needs two looks between the floor
    # and 0.75 m. Less than PROBE_MIN_DH_M between two looks is no fit, and
    # a look is planned only for 0.05 m more than that, because the
    # aircraft does not stop exactly where it is asked to.
    PROBE_UP_M = 0.35
    PROBE_MIN_DH_M = 0.15
    # Never lower than this by the rangefinder, and never within this much
    # of the envelope's floor or ceiling in the EKF frame the arbiter
    # clamps in. 0.45 m is a choice, not a measurement: low enough to put
    # the camera under a chair's top, and well above the 0.30 m envelope
    # floor. Watch the flow quality the first time it is flown there.
    PROBE_FLOOR_M = 0.45
    PROBE_FLOOR_MARGIN_M = 0.10
    PROBE_CEILING_MARGIN_M = 0.15
    # Eight frames a look, at least four; a look gives up after this long.
    PROBE_SAMPLES = 8
    PROBE_MIN_SAMPLES = 4
    PROBE_EDGE_MAJORITY = 0.7   # of a look's frames, for an edge to count
    PROBE_MAX_LOOKS = 4         # heights looked from, in one probe
    PROBE_LOOK_LIMIT_S = 8.0
    # The height change goes in sub-steps, as move's horizontal ones do:
    # 0.12 EKF metres every 0.5 s, about 0.3 m/s real, so the autopilot is
    # never handed a target it would climb to at its own top speed.
    PROBE_SUBSTEP_M = 0.12
    PROBE_SUBSTEP_S = 0.5
    PROBE_ARRIVE_M = 0.05       # EKF metres from the height asked for
    PROBE_SETTLE_S = 0.8        # then still for this long before a look
    PROBE_MOVE_LIMIT_S = 8.0    # beyond the sub-steps' own time
    # 0.41.5, where motion's probe_accept_stopped is on (flow): a height
    # change that stops short also counts as arrived, once PROBE_SETTLE_S
    # has passed since its last sub-step, the heading is steady, it is no
    # more than PROBE_STOP_TOL_M (EKF) from the height asked, and, for a
    # probe look, PROBE_MIN_DH_M from the first look by the rangefinder,
    # the baseline the fit needs. On 14 Dec the 2.2in stopped 0.05-0.12 m
    # short (its EKF reported a sink while it held height) and waited for
    # the deadline instead: 7-9 s at a time, and at 17:13 the whole
    # approach. Not "still" by the rangefinder: the 2.2in bobs 2-10 cm and
    # a look does not need it still, as every frame of a look carries its
    # own rangefinder height into the fit.
    PROBE_STOP_TOL_M = 0.15
    # A top edge in the upper part of the picture goes UP first: going
    # down would raise it out of the frame (it gains several degrees for
    # 0.4 m at 2 m).
    PROBE_TOP_ROW = 0.18
    # After a probe, fly on at the starting height if it ranges the
    # object to within this, by what the look there saw; otherwise at the
    # height of whichever look ranged it best. Lower is usually better for
    # the range and worse for anything standing on the floor in the way,
    # so the height the flight was planned at is kept when it will do.
    PROBE_OK_SIGMA_M = 0.50
    # Measure again -- before stepping on, and before calling it arrived,
    # at most RE_PROBES times -- when the geometry in use was measured from
    # more than RE_PROBE_RATIO times the range now AND an elevation bias
    # of RE_PROBE_BIAS_DEG that the probe could not see would by now be
    # worth more than RE_PROBE_BIAS_M (edge_fit.Geometry.bias_error). Such
    # a bias grows with the distance closed since the probe, and divides
    # by how far the edge is above or below the camera: little for a
    # standing person's head a metre above the camera, a lot for a chair's
    # top 0.3 m above it or a laptop's base 0.2 m below it (in the offline
    # check, 2 deg of it put the laptop 27% nearer than believed). 2 deg
    # is about what the 2026-11-17 tape implied for 0.40's head range (a
    # median 10% long at 2.5 m), and the probe costs 8-10 s, so in
    # practice a 2:1 approach is measured twice. A probe from nearer
    # cancels the bias there; two probes of one edge from two ranges
    # measure it, and that goes in the log. A re-probe that cannot measure
    # leaves the earlier geometry in use.
    RE_PROBE_RATIO = 1.4
    RE_PROBE_BIAS_DEG = 2.0
    RE_PROBE_BIAS_M = 0.06
    RE_PROBES = 2
    MAX_PROBES = 4
    # 0.41.1: a re-probe whose fitted height for an edge differs from the
    # earlier probe's by more than this many combined sigmas, and by more
    # than PROBE_AGREE_MIN_M, is not a better measurement of the same
    # object: something between the two moved -- the object, or the
    # position estimate the looks were placed with. 12 Dec 12:10: a seated
    # person's head fitted at 1.22 m, then at 0.92 m (3.0 sigma), and the
    # second fit said 0.62 m away. Rejected, the first is kept.
    PROBE_AGREE_SIGMAS = 2.5
    PROBE_AGREE_MIN_M = 0.10
    # ... but an elevation error moves a fitted height by the error times
    # the range, so one edge measured from two ranges may differ by that
    # much and be the same object: up to 12 deg of it allowed. 12 Dec, the
    # 2.2in on flow, whose camera reads about 7 deg low: a standing head at
    # 1.21, 1.28, 1.40 m from 3.7, 2.7, 2.1 m. With both edges fitted both
    # times the object's height between them is compared instead, which an
    # elevation error does not change (12:10: 1.20 m tall, then 0.59 m).
    PROBE_TILT_SLOPE = math.tan(math.radians(12.0))
    # A floor-standing object's bottom is on the floor: its fitted (or
    # derived) height over its range is the camera's elevation error. Two
    # probes must agree on that error to this, and no probe may need more
    # than PROBE_TILT_MAX_DEG of it. 12:10: 0.5 deg from the first probe,
    # 28 deg from the second (feet 0.33 m up at 0.62 m).
    PROBE_TILT_AGREE_DEG = 3.0
    PROBE_TILT_MAX_DEG = 12.0
    # Above this, the camera's elevation error found in flight is reported.
    TILT_WARN_DEG = 3.0
    FLOOR_STANDING = ("person", "chair", "table", "sofa", "couch", "bench",
                      "stool", "desk", "bed", "box", "suitcase", "door",
                      "potted plant", "bicycle")
    # 0.41.1: what a probed range may be wrong by beyond its fit's sigma,
    # as a fraction of the range. 12 Dec 11:50 against the tape: both
    # probes read 12-13% short with a stated sigma of 6%.
    PROBE_REL_SIGMA = 0.12

    accepts_handover = True

    def __init__(self, cfg: Config, target_class: Optional[str] = None,
                 standoff_m: float = 1.5, tolerance_m: float = 0.25,
                 handover: Optional[Dict[str, Any]] = None,
                 **params: Any) -> None:
        super().__init__(cfg, target_class=target_class,
                         standoff_m=standoff_m, tolerance_m=tolerance_m,
                         **params)
        self.handover = handover or {}
        self.target_class = (target_class or "").strip().lower()
        # 0.41.1: the floor follows the position source. A GPS hold wanders
        # by a metre or so, so on GPS nothing stops nearer than
        # position.gps_standoff_min_m.
        self.floor_m = self.STANDOFF_MIN_M
        if effective(cfg) == GPS:
            self.floor_m = max(self.floor_m,
                               float(cfg.position.gps_standoff_min_m))
        self.standoff = max(self.floor_m, float(standoff_m))
        self.tolerance = float(tolerance_m)
        # 0.41.4: how it changes height and moves the nose follows the
        # position source (motion.py, config.MotionConfig). On flow: height
        # in 0.06 m steps every 0.8 s and 2 s still after, re-centring by
        # at most 8 deg, and nose corrections of at most 2 deg every 0.6 s,
        # half of what they were.
        self.PROBE_SUBSTEP_M = motion(cfg, "height_step_m")
        self.PROBE_SUBSTEP_S = motion(cfg, "height_step_s")
        self.PROBE_SETTLE_S = motion(cfg, "height_settle_s")
        self.CENTRE_MAX_DEG = motion(cfg, "centre_max_deg")
        self._centring_step = motion(cfg, "centring_step_deg")
        self._centring_period = motion(cfg, "centring_period_s")
        self._centring_climb_step = motion(cfg, "centring_climb_step_deg")
        # 0.41.5: on flow, a height change that stopped short is arrived.
        self._accept_stopped = motion(cfg, "probe_accept_stopped") > 0.5
        self.retreated = 0.0             # 0.41.1: metres backed up so far
        # 0.41.1: metres closed on the target by the steps (backward ones
        # count negative), and the (range, closed) the range-against-travel
        # check is measured from: the first rung under the geometry in use.
        self.closed = 0.0
        self._disagree_ref: Optional[Tuple[float, float, float]] = None
        self.phase = ApproachPhase.MEASURE
        self._t_phase = 0.0
        self._ranges: List[float] = []
        self._bearings: List[float] = []
        self._sigmas: List[float] = []
        self._sources: List[str] = []
        self._rejected = 0
        self.lock: Optional[TargetLock] = None
        self._yaw_hist: List[tuple] = []
        self._steady = False
        self._mv: Optional[Move] = None
        self._step_planned = 0.0
        self._last_range: Optional[float] = None
        self._anchor: Optional[Tuple[float, float]] = None
        self._p0: Optional[Tuple[float, float]] = None
        self._t_first: Optional[float] = None
        self.steps = 0
        self.travelled = 0.0
        self.ladder: List[Dict[str, Any]] = []
        self.centring: Optional[Centring] = None
        self._quiet_until = 0.0
        self._centred_look = 0.0     # degrees turned before this look
        # The probe (0.41).
        self.geometry: Optional[Geometry] = None
        self.probes = 0
        self.probe_log: List[Dict[str, Any]] = []
        self._looks: List[Dict[str, Any]] = []
        self._look: List[Dict[str, Any]] = []
        self._probe_ref: Optional[Tuple[float, float, float]] = None
        self._dirs_tried: List[int] = []
        self._z_from = 0.0
        self._z_to = 0.0
        self._move_n = 1
        self._move_sent = -1
        self._move_purpose = "probe"
        self._t_arrived: Optional[float] = None
        self._geom_switches = 0
        self._metric_frames = 0
        self._last_frame: Optional[Tuple[Any, ...]] = None
        self._reprobes = 0
        self._t_begin: Optional[float] = None
        self._rung_ref: Optional[Tuple[float, float]] = None
        self._prev_geometry: Optional[Geometry] = None
        self._approach_z: Optional[float] = None

    # ------------------------------------------------------------------

    def check_preconditions(self, world: WorldState) -> PreconditionResult:
        if not self.target_class:
            return PreconditionResult.failed("no target_class given")
        if self.standoff > self.STANDOFF_MAX_M:
            return PreconditionResult.failed(
                f"standoff {self.standoff:.1f} m is beyond this skill's "
                f"{self.STANDOFF_MAX_M} m")
        return self.base_preconditions(world)

    def on_start(self, world: WorldState) -> None:
        self.capture_hold(world)
        self._t_begin = world.t_mono
        h = self.handover
        self.lock = TargetLock(
            self.target_class,
            track_id=h.get("track_id") if h.get("target_class")
            == self.target_class else None,
            bearing_deg=h.get("bearing_deg"),
            heading_deg=h.get("heading_deg"),
            max_range_sigma_m=RotateSearch.MAX_RANGE_SIGMA_M)
        self.metrics["lock"] = self.lock.to_log()
        self.metrics["standoff_m"] = self.standoff
        if self.CENTRING and self.hold_yaw is not None:
            self.centring = Centring(
                self.hold_yaw, period_s=self._centring_period,
                max_step_deg=self._centring_step)
        if self.PROBE:
            self._start_probe(world, "first look at the target")
        else:
            self._enter(ApproachPhase.MEASURE, world)

    def _enter(self, phase: ApproachPhase, world: WorldState) -> None:
        self.phase = phase
        self._t_phase = world.t_mono
        if phase in (ApproachPhase.MEASURE, ApproachPhase.PROBE_LOOK):
            self._ranges, self._bearings = [], []
            self._sigmas, self._sources = [], []
            self._rejected = 0
            self._centred_look = 0.0
            self._look = []
            self._metric_frames = 0
        if phase is ApproachPhase.PROBE_MOVE:
            self._move_sent = -1
            self._t_arrived = None

    def _phase_elapsed(self, world: WorldState) -> float:
        return world.t_mono - self._t_phase

    # ------------------------------------------------------------------

    def _scale(self, world: WorldState) -> float:
        """Real metres per EKF metre, this tick. Same ratio `move` uses:
        rangefinder / EKF height on optical flow, 1.0 on VIO and GPS
        (0.41.1, drone_agent/position.py)."""
        return source_height_scale(self.cfg, world)

    def _moved_since_first(self, world: WorldState
                           ) -> Optional[Tuple[float, float]]:
        """
        How far the aircraft has really travelled since the first look, in
        real metres, as a vector in the EKF's own axes.

        The height ratio corrects a DISPLACEMENT and must never be applied
        to an absolute coordinate. The first version of this did exactly
        that, and on 2026-11-17 the EKF's origin happened to sit at
        (3648, -2060) -- so multiplying the position by a ratio that moved
        from 1.014 to 1.074 between two looks moved the computed position
        by 209 m, and the skill reported that the person had walked 194 m
        and refused to approach them. Near the origin the same bug is
        invisible: at 1 m out it is 6 cm.
        """
        p = world.pose
        if p is None or self._p0 is None:
            return None
        return ((p.x - self._p0[0]) * self._scale(world),
                (p.y - self._p0[1]) * self._scale(world))

    def _target_here(self, world: WorldState, rng: float, bearing: float
                     ) -> Optional[Tuple[float, float]]:
        """
        Where this sighting puts the target, in real metres relative to
        where the aircraft stood at the first look.
        """
        if world.pose is None:
            return None
        if self._p0 is None:
            self._p0 = (world.pose.x, world.pose.y)
        d = self._moved_since_first(world)
        if d is None:
            return None
        a = math.radians(world.pose.yaw_deg + bearing)
        return d[0] + rng * math.cos(a), d[1] + rng * math.sin(a)

    def _predict(self, world: WorldState
                 ) -> Optional[Tuple[float, float]]:
        """Range and bearing a target that had not moved would show now."""
        d = self._moved_since_first(world)
        if d is None or self._anchor is None or world.pose is None:
            return None
        dx, dy = self._anchor[0] - d[0], self._anchor[1] - d[1]
        return (math.hypot(dx, dy),
                wrap_deg(math.degrees(math.atan2(dy, dx))
                         - world.pose.yaw_deg))

    def usable(self, obj: Dict[str, Any]) -> Optional[str]:
        """
        Why this sighting cannot be used for a range, or None if it can.

        The head of the target being cut off by the top of the frame is the
        one that matters: the head range is measured FROM the top edge of
        the box, so a clipped head reads as nearer than it is. Nearer is
        the safe direction to be wrong in, but it is still wrong.
        """
        # The most specific diagnosis first. A clipped head makes the head
        # range unusable, which makes the estimator fall back to the size
        # prior, which is refused below -- but "the top of the target is
        # out of frame" is the reason worth logging, not "range source
        # size_prior".
        box = obj.get("bbox")
        if box and len(box) == 4 and box[1] <= self.EDGE:
            return "the top of the target is out of frame"
        if obj.get("range_m") is None:
            return "no range"
        src = obj.get("range_source")
        src = getattr(src, "value", src)
        if src not in TRUSTED_SOURCES:
            return (f"range source {src}: no head range, so either the "
                    f"camera has no measured tilt, or it has climbed to "
                    f"the target's own height, or the box cannot be the "
                    f"whole target")
        if abs(float(obj.get("bearing_deg") or 0.0)) > self.BEARING_MAX_DEG:
            return (f"{abs(float(obj['bearing_deg'])):.0f} deg off the nose; "
                    f"face it first")
        # A sanity bound only. A loose range is already self-limiting --
        # the floor is held against sigma, so an uncertain measurement
        # stops the aircraft further away rather than closer. What a
        # climb does instead is make the head range undefined, and the
        # estimator refuses to produce one at all below its rise floor:
        # that arrives here as a size_prior source, refused above.
        sig = obj.get("range_sigma_m")
        if sig is not None and float(sig) > self.MAX_SIGMA_M:
            return f"range good only to +-{float(sig):.2f} m"
        return None

    def _heading(self) -> Optional[float]:
        """The heading to hold: the centring's, or (without it) the one
        captured with the hold, as before 0.40."""
        if self.centring is not None:
            return self.centring.yaw_cmd
        return self.hold_yaw

    def _turn_to_centre(self, world: WorldState, off: float) -> SkillStatus:
        """Turn the held heading toward a target seen `off` degrees from
        the nose at rest, and start the look again (0.40, shared by the
        probe's first look from 0.41)."""
        assert self.centring is not None
        off = max(-self.CENTRE_MAX_DEG, min(self.CENTRE_MAX_DEG, off))
        self.centring.yaw_cmd = wrap_pi(world.pose.yaw_rad + math.radians(off))
        self.centring.corrections += 1
        self.centring.turned_deg += off
        self.centring.largest_deg = max(self.centring.largest_deg, abs(off))
        self.metrics["centring"] = self.centring.to_log()
        self._ranges, self._bearings = [], []
        self._sigmas = []
        self._look = []
        self._centred_look = off
        self._quiet_until = world.t_mono + self.CENTRE_QUIET_S
        self.request = self.hold_request(
            self._heading(),
            f"turning {off:+.1f} deg to centre the {self.target_class}")
        self.request.immediate = True
        return SkillStatus.RUNNING

    # ------------------------------------------------------------ 0.41

    def succeed(self, reason: str = "", **detail: Any) -> SkillStatus:
        lock = ({"lock": self.lock.to_log()} if self.lock is not None
                and detail.get("lock") is None else {})
        return super().succeed(reason, **{**self._probe_detail(), **detail,
                                          **lock})

    def fail(self, reason: str, **detail: Any) -> SkillStatus:
        # 0.41.1: every failure says which target it was about.
        lock = ({"lock": self.lock.to_log()} if self.lock is not None
                and detail.get("lock") is None else {})
        return super().fail(reason, **{**self._probe_detail(), **detail,
                                       **lock})

    def _probe_detail(self) -> Dict[str, Any]:
        """What the probe measured, for every result."""
        if not self.PROBE:
            return {}
        out: Dict[str, Any] = {"probes": self.probes}
        g = self.geometry
        if g is not None:
            out["geometry"] = g.to_log()
            if g.top is not None and g.top.ok and g.top.height_m is not None:
                out["target_top_m"] = round(g.top.height_m, 2)
            if g.bottom is not None and g.bottom.ok \
                    and g.bottom.height_m is not None:
                out["target_bottom_m"] = round(g.bottom.height_m, 2)
        if self.probe_log:
            out["probe"] = self.probe_log
        return out

    @staticmethod
    def _source_of(obj: Dict[str, Any]) -> str:
        src = obj.get("range_source")
        return str(getattr(src, "value", src))

    def _cam_height(self, world: WorldState,
                    obj: Dict[str, Any]) -> Optional[float]:
        """The camera height this frame was ranged at: perception's, which
        is the trusted down rangefinder's when the frame was processed."""
        h = obj.get("cam_h_m")
        if h is None and world.rngfnd_down_trusted:
            h = world.rngfnd_down_m
        return float(h) if h is not None else None

    @staticmethod
    def _edges(obj: Dict[str, Any]
               ) -> Tuple[Optional[float], Optional[float]]:
        """The top and bottom edge elevations that may be used: none from a
        box cut by the frame on that side, and none from a box cut at the
        left or right, whose top may then be a shoulder and not a head."""
        side = bool(obj.get("side_clipped"))
        top = obj.get("top_elev_deg")
        bottom = obj.get("bottom_elev_deg")
        if side or obj.get("top_clipped"):
            top = None
        if side or obj.get("bottom_clipped"):
            bottom = None
        return (float(top) if top is not None else None,
                float(bottom) if bottom is not None else None)

    def _frame_range(self, world: WorldState, obj: Dict[str, Any]
                     ) -> Tuple[Optional[float], Optional[float], str,
                                Optional[str]]:
        """
        This frame's range to the locked target: (range, sigma, source,
        why not). 0.40 took perception's range as it came, if its source
        was trusted. 0.41 ranges from the edges the probe measured, unless
        perception has a metric range on the beam.
        """
        src = self._source_of(obj)
        if not self.PROBE:
            why = self.usable(obj)
            if why is not None:
                return None, None, src, why
            return (float(obj["range_m"]),
                    float(obj.get("range_sigma_m") or 0.0), src, None)
        b = float(obj.get("bearing_deg") or 0.0)
        if abs(b) > self.BEARING_MAX_DEG:
            return None, None, src, f"{abs(b):.0f} deg off the nose; face " \
                                    f"it first"
        if src in METRIC_SOURCES and obj.get("range_m") is not None:
            sig = obj.get("range_sigma_m")
            if sig is not None and float(sig) > self.MAX_SIGMA_M:
                return None, None, src, \
                    f"range good only to +-{float(sig):.2f} m"
            return float(obj["range_m"]), float(sig or 0.0), src, None
        if self.geometry is None:
            return None, None, src, ("no measured geometry: nothing has "
                                     "measured this object yet")
        h = self._cam_height(world, obj)
        if h is None:
            return None, None, "probe", ("no camera height: the down "
                                         "rangefinder is not trusted")
        top, bottom = self._edges(obj)
        if top is None and bottom is None:
            return None, None, "probe", ("the top and the bottom of the "
                                         "target are out of frame")
        rng, sigma, used, why = self.geometry.range_from(h, top, bottom)
        if rng is None:
            return None, None, "probe", why
        # 0.41.1: never narrower than what the probe has been seen to be
        # wrong by. Not added to the fit's own sigma: where that is already
        # this wide, the two are the same error counted twice.
        sigma = max(sigma or 0.0, self.PROBE_REL_SIGMA * rng)
        if sigma is not None and sigma > self.MAX_SIGMA_M:
            return None, None, "probe:" + used, \
                f"range good only to +-{sigma:.2f} m"
        return rng, sigma, "probe:" + used, None

    def _same_object(self, world: WorldState,
                     obj: Optional[Dict[str, Any]]) -> Optional[bool]:
        """
        After the lock has moved to a new track id: does the new track
        range, by the measured edges, where the target should be -- the
        last range less the distance stepped since? None until a frame
        says; False if it cannot be ranged at all.
        """
        if obj is None:
            return None
        rng, sig, _, _ = self._frame_range(world, obj)
        if rng is None or self._rung_ref is None:
            return False
        last, at = self._rung_ref
        expected = last - (self.travelled - at)
        return abs(rng - expected) <= (max(0.3, 0.2 * expected)
                                       + 2.0 * (sig or 0.0))

    # -------------------------------------------------------- the probe

    def _start_probe(self, world: WorldState, why: str,
                     keep: Optional[Geometry] = None) -> SkillStatus:
        """Begin a probe. With `keep`, the geometry it replaces stays in
        use if this one cannot measure: a second look from nearer is an
        improvement, not a condition of carrying on."""
        self._prev_geometry = keep
        self._approach_z = self.hold[2] if self.hold is not None else None
        if self.probes >= self.MAX_PROBES:
            return self.fail(
                f"could not measure the {self.target_class}: "
                f"{self.MAX_PROBES} probes already, and now {why}",
                steps=self.steps, travelled_m=round(self.travelled, 2),
                ladder=self.ladder,
                lock=self.lock.to_log() if self.lock else None)
        self.probes += 1
        self.geometry = None
        self._looks = []
        self._dirs_tried = []
        self._probe_ref = None
        self._last_frame = None
        self.probe_log.append({"probe": self.probes, "why": why,
                               "steps_before": self.steps})
        self.metrics["probes"] = self.probes
        self._enter(ApproachPhase.PROBE_LOOK, world)
        return SkillStatus.RUNNING

    def _toward(self, world: WorldState, bearing: float) -> float:
        """Real metres the camera has moved toward the target since the
        probe's first sample: the d of perception/edge_fit.py."""
        p = world.pose
        assert p is not None
        if self._probe_ref is None:
            self._probe_ref = (p.x, p.y,
                               math.radians(p.yaw_deg + bearing))
        x0, y0, az = self._probe_ref
        k = self._scale(world)
        return ((p.x - x0) * math.cos(az) + (p.y - y0) * math.sin(az)) * k

    def _edge_sample(self, world: WorldState,
                     obj: Dict[str, Any]) -> Optional[str]:
        """Record this frame's edges for the probe, or say why not."""
        b = float(obj.get("bearing_deg") or 0.0)
        if abs(b) > self.BEARING_MAX_DEG:
            return f"{abs(b):.0f} deg off the nose; face it first"
        box = obj.get("bbox") or [None, None, None, None]
        frame = (tuple(box), obj.get("age_s"), obj.get("track_id"))
        if frame == self._last_frame:
            return None                 # the same picture again
        self._last_frame = frame
        self._bearings.append(b)
        if obj.get("top_elev_deg") is None \
                and obj.get("bottom_elev_deg") is None:
            return ("no edge elevations: the camera's tilt has not been "
                    "measured (calibrate_camera.py tilt), so nothing can be "
                    "ranged")
        h = self._cam_height(world, obj)
        if h is None:
            return "no camera height: the down rangefinder is not trusted"
        top, bottom = self._edges(obj)
        if top is None and bottom is None:
            return "the top and the bottom of the target are out of frame"
        self._look.append({"h": h, "d": self._toward(world, b), "top": top,
                           "bottom": bottom, "bearing": b, "v_top": box[1],
                           "frame": obj.get("frame_elev_deg"),
                           "track_id": obj.get("track_id")})
        return None

    def _tick_probe_look(self, world: WorldState,
                         obj: Optional[Dict[str, Any]]) -> SkillStatus:
        assert self.lock is not None
        if self.centring is not None:
            self.centring.watch(obj)
        h_now = world.rngfnd_down_m if world.rngfnd_down_trusted else None
        self.request = self.hold_request(
            self._heading(),
            f"looking at the {self.target_class}'s edges"
            + (f" from {h_now:.2f} m" if h_now is not None else ""))
        if self.lock.lost_for(world, self._t_begin) > self.LOST_S:
            return self.fail(f"{self.target_class} is not in view",
                             steps=self.steps,
                             travelled_m=round(self.travelled, 2),
                             ladder=self.ladder, lock=self.lock.to_log())
        if self._phase_elapsed(world) > self.PROBE_LOOK_LIMIT_S:
            if len(self._look) >= self.PROBE_MIN_SAMPLES:
                return self._close_look(world)
            last = self.metrics.get("last_rejection") or (
                "no steady view of it" if not self._steady
                else "no frame of it")
            return self.fail(
                f"could not measure the {self.target_class}: {last}",
                steady=self._steady, rejected_frames=self._rejected,
                samples=len(self._look), steps=self.steps,
                travelled_m=round(self.travelled, 2), ladder=self.ladder,
                lock=self.lock.to_log())
        if not self._steady or world.t_mono < self._quiet_until:
            self._look, self._bearings = [], []
            return SkillStatus.RUNNING
        if obj is not None:
            src = self._source_of(obj)
            # A lidar range on the beam needs no probe: three of them on
            # the first look and the approach goes straight to measuring.
            if (src in METRIC_SOURCES and obj.get("range_m") is not None
                    and not self._looks):
                self._metric_frames += 1
                if self._metric_frames >= 3:
                    self.probe_log[-1]["skipped"] = f"{src} range on the beam"
                    self._enter(ApproachPhase.MEASURE, world)
                    return SkillStatus.RUNNING
            why = self._edge_sample(world, obj)
            if why is not None:
                self._rejected += 1
                self.metrics["last_rejection"] = why
                if "off the nose" in why:
                    return self.fail(
                        f"the {self.target_class} is now "
                        f"{abs(float(obj['bearing_deg'])):.0f} deg off the "
                        f"nose; it needs facing again before any more "
                        f"stepping",
                        bearing_deg=round(float(obj["bearing_deg"]), 1),
                        needs_reface=True, track_id=self.lock.track_id,
                        steps=self.steps,
                        travelled_m=round(self.travelled, 2),
                        ladder=self.ladder, lock=self.lock.to_log())
        # Centre on the first look of a probe only. Between two looks a
        # turn changes nothing about the edges and costs a settle.
        if (not self._looks and self.centring is not None
                and not self._centred_look
                and len(self._bearings) >= self.CENTRE_SAMPLES):
            off = statistics.median(self._bearings)
            if abs(off) > self.CENTRE_DEG:
                return self._turn_to_centre(world, off)
        if len(self._look) >= self.PROBE_SAMPLES:
            return self._close_look(world)
        return SkillStatus.RUNNING

    def _close_look(self, world: WorldState) -> SkillStatus:
        assert self.hold is not None
        smp = self._look
        # An edge on the frame's border flickers between cut off and not,
        # and the frames where it is "not" put it ON the border, which is
        # not where the object's edge is. An edge counts in a look only if
        # most of the look's frames have it.
        for edge in ("top", "bottom"):
            have = sum(1 for x in smp if x[edge] is not None)
            if 0 < have < self.PROBE_EDGE_MAJORITY * len(smp):
                for x in smp:
                    x[edge] = None
        tops = [x["top"] for x in smp if x["top"] is not None]
        bots = [x["bottom"] for x in smp if x["bottom"] is not None]
        rows = [x["v_top"] for x in smp if x["v_top"] is not None]
        frames = [x["frame"] for x in smp
                  if x.get("frame") and len(x["frame"]) == 2]
        look = {"h_m": round(statistics.fmean(x["h"] for x in smp), 3),
                "z": self.hold[2], "n": len(smp),
                "top_deg": (round(statistics.median(tops), 3)
                            if tops else None), "n_top": len(tops),
                "bottom_deg": (round(statistics.median(bots), 3)
                               if bots else None), "n_bottom": len(bots),
                "v_top": min(rows) if rows else None,
                "frame": ([statistics.median(f[0] for f in frames),
                           statistics.median(f[1] for f in frames)]
                          if frames else None),
                "d_m": round(statistics.fmean(x["d"] for x in smp), 3),
                "samples": smp}
        self._looks.append(look)
        self._look = []
        self.probe_log[-1].setdefault("looks", []).append(
            {k: v for k, v in look.items() if k not in ("samples", "z")})
        if len(self._looks) == 1:
            return self._probe_move_next(world, None)
        return self._finish_probe(world)

    def _probe_limits(self, world: WorldState) -> Tuple[float, float]:
        """The lowest and highest camera heights (real metres, by the
        rangefinder) a probe may look from: PROBE_FLOOR_M or the envelope's
        floor plus a margin, and the envelope's ceiling less a margin, both
        of which the arbiter judges in the EKF frame."""
        a = self._looks[0]
        k = self._scale(world)
        env = self.cfg.envelope
        floor_real = max(self.PROBE_FLOOR_M,
                         (env.alt_min_m + self.PROBE_FLOOR_MARGIN_M) * k)
        ceil_real = a["h_m"] + (env.alt_max_m - self.PROBE_CEILING_MARGIN_M
                                + a["z"]) * k
        return floor_real, ceil_real

    def _plan_probe_move(self, world: WorldState
                         ) -> Optional[Tuple[str, float, float]]:
        """
        The next height to look from: (name, real metres, EKF z), or None.

        After the first look: DOWN to the probe's floor, because that puts
        the camera under the top of a seated person or a chair and brings
        the floor line into view, and gives the longest baseline the room
        allows; or UP by PROBE_UP_M first if the top edge is already high
        in the picture, where going down would lift it out of the frame.
        After that, wherever the looks so far say an edge can still be
        seen from its safe side furthest from where it already has been
        (edge_fit.plan_next_look), and failing that, whichever of down and
        up has not been tried.
        """
        a = self._looks[0]
        k = self._scale(world)
        h0 = a["h_m"]
        lo, hi = self._probe_limits(world)
        need = self.PROBE_MIN_DH_M + 0.05
        looked = [lk["h_m"] for lk in self._looks]

        def z_for(h: float) -> float:
            return a["z"] - (h - h0) / k

        # Nearer, a smaller change of height moves an edge as far: a probe
        # that already knows the range (a re-probe) goes 0.2 m per metre of
        # it, not all the way to the floor and back.
        reach = max(h0 - lo, hi - h0)
        g = self._prev_geometry
        if g is not None and g.range_m:
            reach = max(need + 0.1, 0.2 * g.range_m)
        fixed: List[Tuple[str, float]] = []
        if h0 - lo >= need:
            fixed.append(("down", max(lo, h0 - reach)))
        up = min(hi, h0 + min(self.PROBE_UP_M, reach))
        if up - h0 >= need:
            fixed.append(("up", up))
        if a["v_top"] is not None and a["v_top"] < self.PROBE_TOP_ROW:
            fixed.sort(key=lambda c: c[0] != "up")
        if len(self._looks) >= 2:
            tops, bots = self._probe_samples()
            frame = next((lk["frame"] for lk in reversed(self._looks)
                          if lk.get("frame")), None)
            nxt = plan_next_look(tops, bots, looked, lo, hi, frame,
                                 self.PROBE_MIN_DH_M + 0.05)
            if nxt is not None:
                h, edge = nxt
                return f"for its {edge}", h, z_for(h)
        for name, h in fixed:
            if name in self._dirs_tried \
                    or any(abs(h - x) < 0.10 for x in looked):
                continue
            return name, h, z_for(h)
        return None

    def _probe_samples(self) -> Tuple[List[EdgeSample], List[EdgeSample]]:
        tops: List[EdgeSample] = []
        bots: List[EdgeSample] = []
        for lk in self._looks:
            for x in lk["samples"]:
                if x["top"] is not None:
                    tops.append(EdgeSample(x["h"], x["d"], x["top"]))
                if x["bottom"] is not None:
                    bots.append(EdgeSample(x["h"], x["d"], x["bottom"]))
        return tops, bots

    def _probe_move_next(self, world: WorldState,
                         why: Optional[str]) -> SkillStatus:
        plan = (self._plan_probe_move(world)
                if len(self._looks) < self.PROBE_MAX_LOOKS else None)
        if plan is None:
            env = self.cfg.envelope
            room = (f"there is no room to change height by "
                    f"{self.PROBE_MIN_DH_M + 0.05:.2f} m (rangefinder no "
                    f"lower than {self.PROBE_FLOOR_M:.2f} m, EKF no higher "
                    f"than {env.alt_max_m - self.PROBE_CEILING_MARGIN_M:.2f}"
                    f" m)")
            if why:
                room = (f"looked from {len(self._looks)} heights ("
                        + ", ".join(f"{lk['h_m']:.2f}" for lk in self._looks)
                        + " m)")
            if self._prev_geometry is not None:
                return self._keep_previous(world, f"{why}; " if why
                                           else room)
            return self.fail(
                f"could not measure the {self.target_class}: "
                + (f"{why}; " if why else "") + room,
                steps=self.steps, travelled_m=round(self.travelled, 2),
                ladder=self.ladder,
                lock=self.lock.to_log() if self.lock else None)
        name, h, z_to = plan
        self._dirs_tried.append(name)
        self.probe_log[-1].setdefault("moves", []).append(
            {"to": name, "h_m": round(h, 2),
             **({"after": why} if why else {})})
        self._move_to(world, z_to, "probe")
        return SkillStatus.RUNNING

    def _keep_previous(self, world: WorldState, why: str) -> SkillStatus:
        """A second probe that could not measure: go on with the first
        one's geometry, from the height the approach was flying at."""
        assert self._prev_geometry is not None
        self.geometry = self._prev_geometry
        self._prev_geometry = None
        assert self.lock is not None
        self._geom_switches = self.lock.switches
        self.probe_log[-1]["kept_previous"] = why
        if self._approach_z is not None:
            self._move_to(world, self._approach_z, "return")
        else:
            self._enter(ApproachPhase.MEASURE, world)
        return SkillStatus.RUNNING

    def _move_to(self, world: WorldState, z_to: float, purpose: str) -> None:
        assert self.hold is not None
        self._z_from = self.hold[2]
        self._z_to = z_to
        self._move_n = max(1, math.ceil(abs(z_to - self._z_from)
                                        / self.PROBE_SUBSTEP_M - 1e-9))
        self._move_purpose = purpose
        self._enter(ApproachPhase.PROBE_MOVE, world)

    def _tick_probe_move(self, world: WorldState,
                         obj: Optional[Dict[str, Any]]) -> SkillStatus:
        """Change height in sub-steps, holding XY and keeping the target on
        the nose as a step does; settle; then look (or measure)."""
        assert self.hold is not None
        el = self._phase_elapsed(world)
        n = self._move_n
        k = min(n, int(el // self.PROBE_SUBSTEP_S) + 1)
        z_cmd = self._z_from + (self._z_to - self._z_from) * k / n
        new = k != self._move_sent
        self._move_sent = k
        corr = None
        if self.centring is not None:
            corr = self.centring.update(
                world, obj, max_step_deg=self._centring_climb_step)
            if corr is not None:
                self.metrics["centring"] = self.centring.to_log()
        self.hold = (self.hold[0], self.hold[1], z_cmd)
        self.request = SetpointRequest.position(
            self.hold[0], self.hold[1], z_cmd, self._heading(),
            reason=(f"{'back' if self._move_purpose == 'return' else 'probe'}"
                    f": height {-z_cmd:.2f} m EKF ({k}/{n})"
                    + (f"; nose {corr:+.1f} deg" if corr is not None
                       else "")),
            immediate=new or corr is not None)
        if k == n and abs(world.pose.z - self._z_to) <= self.PROBE_ARRIVE_M:
            if self._t_arrived is None:
                self._t_arrived = world.t_mono
            elif (world.t_mono - self._t_arrived >= self.PROBE_SETTLE_S
                  and self._steady):
                return self._arrived(world)
        else:
            self._t_arrived = None
            if self._accept_stopped and self._stopped_short(world, el, n):
                return self._arrived(world)
        if el > n * self.PROBE_SUBSTEP_S + self.PROBE_MOVE_LIMIT_S:
            if self._move_purpose != "probe":
                return self._arrived(world)   # range from where it got to
            h = world.rngfnd_down_m if world.rngfnd_down_trusted else None
            if h is not None and self._looks \
                    and abs(h - self._looks[0]["h_m"]) >= self.PROBE_MIN_DH_M:
                return self._arrived(world)   # look from where it got to
            return self.fail(
                f"could not measure the {self.target_class}: the height "
                f"change did not complete (EKF {world.pose.alt_m:.2f} m, "
                f"asked {-self._z_to:.2f} m)",
                steps=self.steps, travelled_m=round(self.travelled, 2),
                ladder=self.ladder,
                lock=self.lock.to_log() if self.lock else None)
        return SkillStatus.RUNNING

    def _stopped_short(self, world: WorldState, el: float, n: int) -> bool:
        """
        0.41.5, flow only: the height change stopped short of the height
        asked, but near enough, and long enough ago, to call it arrived.
        el is the time since the change began and n its sub-steps: the
        last one went out at (n - 1) * PROBE_SUBSTEP_S, and the settle
        counts from there. The EKF has to be within PROBE_STOP_TOL_M of the
        height asked, so a change that stalls halfway keeps waiting for the
        deadline as before; a probe look also needs PROBE_MIN_DH_M from the
        first look by the rangefinder.
        """
        if el - (n - 1) * self.PROBE_SUBSTEP_S < self.PROBE_SETTLE_S:
            return False
        short = abs(world.pose.z - self._z_to)
        if short > self.PROBE_STOP_TOL_M or not self._steady:
            return False
        h = world.rngfnd_down_m if world.rngfnd_down_trusted else None
        if self._move_purpose == "probe" and not (
                h is not None and self._looks
                and abs(h - self._looks[0]["h_m"]) >= self.PROBE_MIN_DH_M):
            return False
        self.metrics.setdefault("probe_stopped_short", []).append(
            {"purpose": self._move_purpose, "short_m": round(short, 3),
             "rf_m": None if h is None else round(h, 3),
             "after_s": round(el, 1)})
        if self.probe_log and self._move_purpose == "probe":
            self.probe_log[-1].setdefault("stopped_short", []).append(
                round(short, 3))
        return True

    def _arrived(self, world: WorldState) -> SkillStatus:
        assert self.hold is not None
        self.hold = (self.hold[0], self.hold[1], self._z_to)
        if self.lock is not None:
            # Out of sight while the height changed is not being lost.
            self.lock.t_last_seen = world.t_mono
        self._last_frame = None
        self._enter(ApproachPhase.PROBE_LOOK if self._move_purpose == "probe"
                    else ApproachPhase.MEASURE, world)
        return SkillStatus.RUNNING

    def _finish_probe(self, world: WorldState) -> SkillStatus:
        """Fit what the looks saw. On success, choose the height to range
        from; on failure, try the other direction once."""
        tops, bots = self._probe_samples()
        g = measure_edges(tops, bots)
        entry = self.probe_log[-1]
        entry["fit"] = g.to_log()
        if not g.ok:
            return self._probe_move_next(world, g.why)
        prev = self._prev_geometry
        clash = self._probes_disagree(prev, g)
        if clash is not None:
            entry["rejected"] = clash
            self.metrics["probe_rejected"] = (
                self.metrics.get("probe_rejected", 0) + 1)
            return self._keep_previous(world, f"rejected: {clash}")
        self._tilt_check(prev, g, entry)
        if prev is not None and prev.range_m and g.range_m:
            # The same edge, measured from two ranges: an elevation bias
            # moves its fitted height by bias x range, so the difference
            # measures the bias (and says how much the first probe's
            # ranges would have been off by here).
            for edge in ("top", "bottom"):
                a, b = prev.fit(edge), g.fit(edge)
                if (a is not None and b is not None and a.ok and b.ok
                        and not a.derived and not b.derived
                        and a.height_m is not None
                        and b.height_m is not None
                        and abs(prev.range_m - g.range_m) > 0.5):
                    entry.setdefault("bias_deg", {})[edge] = round(
                        math.degrees((b.height_m - a.height_m)
                                     / (prev.range_m - g.range_m)), 2)
        self._prev_geometry = None
        self.geometry = g
        self._disagree_ref = None        # 0.41.1: a new geometry, a new start
        assert self.lock is not None
        self._geom_switches = self.lock.switches
        best = self._choose_look(g)
        # Where the target is now, for _same_object until the first range.
        self._rung_ref = ((g.range_m or 0.0) - best["d_m"], self.travelled)
        entry["range_m"] = round(g.range_m or 0.0, 2)
        entry["range_sigma_m"] = round(g.range_sigma_m or 0.0, 2)
        entry["ranging_from_h_m"] = best["h_m"]
        self.metrics["geometry"] = g.to_log()
        if best is not self._looks[-1]:
            self._move_to(world, best["z"], "return")
            return SkillStatus.RUNNING
        self._enter(ApproachPhase.MEASURE, world)
        return SkillStatus.RUNNING

    def _probes_disagree(self, prev: Optional[Geometry],
                         g: Geometry) -> Optional[str]:
        """Why a re-probe's fit cannot be the same object as the earlier
        probe's (0.41.1), or None. Only edges both fitted (not derived)
        are compared."""
        if prev is None:
            return None
        if self.target_class in self.FLOOR_STANDING:
            nb, ob = g.fit("bottom"), prev.fit("bottom")
            if (nb is not None and nb.ok and nb.height_m is not None
                    and g.range_m and g.range_m > 0.3):
                d_new = math.degrees(math.atan2(nb.height_m, g.range_m))
                s_new = math.degrees((nb.height_sigma_m or 0.05) / g.range_m)
                if (ob is not None and ob.ok and ob.height_m is not None
                        and prev.range_m and prev.range_m > 0.3):
                    d_old = math.degrees(math.atan2(ob.height_m,
                                                    prev.range_m))
                    s_old = math.degrees((ob.height_sigma_m or 0.05)
                                         / prev.range_m)
                    lim = max(self.PROBE_TILT_AGREE_DEG,
                              self.PROBE_AGREE_SIGMAS * math.hypot(s_new,
                                                                   s_old))
                    if abs(d_new - d_old) > lim:
                        return (f"its bottom came out {nb.height_m:.2f} m "
                                f"above the floor at {g.range_m:.2f} m, "
                                f"where the earlier probe's said the camera "
                                f"is {d_old:+.1f} deg out and this one "
                                f"{d_new:+.1f} deg: the {self.target_class} "
                                f"or the position estimate moved between "
                                f"the looks")
                elif abs(d_new) > self.PROBE_TILT_MAX_DEG:
                    return (f"its bottom came out {nb.height_m:.2f} m above "
                            f"the floor at {g.range_m:.2f} m, more than a "
                            f"{self.PROBE_TILT_MAX_DEG:.0f} deg camera error "
                            f"would put it: the range is wrong")
        both = {}
        for edge in ("top", "bottom"):
            a, b = prev.fit(edge), g.fit(edge)
            if (a is None or b is None or not a.ok or not b.ok
                    or a.derived or b.derived or a.height_m is None
                    or b.height_m is None):
                continue
            both[edge] = (a, b)
        if len(both) == 2:
            (at, bt), (ab, bb) = both["top"], both["bottom"]
            s1 = at.height_m - ab.height_m
            s2 = bt.height_m - bb.height_m
            sig = math.sqrt(sum((f.height_sigma_m or 0.0) ** 2
                                for f in (at, bt, ab, bb)))
            if abs(s2 - s1) > max(self.PROBE_AGREE_MIN_M,
                                  self.PROBE_AGREE_SIGMAS * sig):
                return (f"the {self.target_class} measured {s2:.2f} m from "
                        f"its bottom to its top, the earlier probe "
                        f"{s1:.2f} m ({abs(s2 - s1) / max(sig, 1e-6):.1f} "
                        f"sigma): the {self.target_class} or the position "
                        f"estimate moved between the looks")
            return None
        dr = abs((prev.range_m or 0.0) - (g.range_m or 0.0))
        for edge, (a, b) in both.items():
            diff = b.height_m - a.height_m
            sig = math.hypot(a.height_sigma_m or 0.0, b.height_sigma_m or 0.0)
            lim = (max(self.PROBE_AGREE_MIN_M, self.PROBE_AGREE_SIGMAS * sig)
                   + self.PROBE_TILT_SLOPE * dr)
            if abs(diff) > lim:
                return (f"the {edge} edge fitted at {b.height_m:.2f} m, the "
                        f"earlier probe at {a.height_m:.2f} m (more than "
                        f"{lim:.2f} m apart, which a camera elevation error "
                        f"up to 12 deg would explain from these ranges): "
                        f"the {self.target_class} or the position estimate "
                        f"moved between the looks")
        return None

    def _tilt_check(self, prev: Optional[Geometry], g: Geometry,
                    entry: Dict[str, Any]) -> None:
        """0.41.1: what the probes say about the camera's elevation error,
        in degrees, negative where it reads low: from a bottom edge on the
        floor (a person's feet, a chair's legs: fitted at height 0 if the
        elevation is right), and from one edge fitted from two ranges.
        12 Dec: the 2.2in read about 7 deg low against its calibration,
        which put a seated head or a chair's back below the camera and
        failed five approaches of thirteen."""
        found: Dict[str, float] = {}
        bot = g.fit("bottom")
        if (self.target_class in self.FLOOR_STANDING and bot is not None
                and bot.ok and not bot.derived and bot.height_m is not None
                and g.range_m and g.range_m > 0.5):
            found["floor"] = math.degrees(math.atan2(bot.height_m,
                                                     g.range_m))
        if prev is not None and prev.range_m and g.range_m \
                and abs(prev.range_m - g.range_m) > 0.5:
            for edge in ("top", "bottom"):
                a, b = prev.fit(edge), g.fit(edge)
                if (a is not None and b is not None and a.ok and b.ok
                        and not a.derived and not b.derived
                        and a.height_m is not None
                        and b.height_m is not None):
                    found[f"{edge}_between_probes"] = math.degrees(math.atan(
                        (b.height_m - a.height_m)
                        / (g.range_m - prev.range_m)))
        if not found:
            return
        entry["elevation_error_deg"] = {k: round(v, 1)
                                        for k, v in found.items()}
        seen = self.metrics.setdefault("camera_elevation_error_deg", {})
        for k, v in found.items():
            seen.setdefault(k, []).append(round(v, 1))
        vals = [v for vs in seen.values() for v in vs]
        mean = sum(vals) / len(vals)
        # One estimate between two probes is good to a few degrees; two
        # are needed before saying anything.
        if len(vals) >= 2 and abs(mean) > self.TILT_WARN_DEG:
            self.metrics["camera_tilt_warning"] = (
                f"the camera's elevation reads {abs(mean):.1f} deg "
                f"{'low' if mean < 0 else 'high'} ({len(vals)} measurements "
                f"in flight): re-measure the tilt, or "
                f"{'raise' if mean < 0 else 'lower'} tilt_up_deg in the "
                f"intrinsics file by about {abs(mean):.1f} deg")

    def _choose_look(self, g: Geometry) -> Dict[str, Any]:
        """
        The height to range from for the rest of the approach. Each look's
        height is scored by the uncertainty it would range the object with
        both NOW and AT THE STANDOFF, with the edges where the measured
        heights put them and the frame where the look saw it: a height
        whose only edge leaves the picture before the standoff is no good,
        however well it ranges now (a chair's floor line, from 0.7 m, is
        cut off inside 2.4 m). The first look's height if it will do (see
        PROBE_OK_SIGMA_M), else the best; if none keeps the object to the
        standoff, the one that ranges it best now, and the approach will
        stop where it can no longer range, as it always has.
        """
        end = max(self.standoff,
                  self.floor_m + self._floor_margin(self.standoff, 0.0))
        r0 = g.range_m or 0.0
        both: List[Tuple[float, int]] = []
        now: List[Tuple[float, int]] = []
        for i, lk in enumerate(self._looks):
            frame = lk.get("frame")
            s_now = g.predict(lk["h_m"], r0 - lk["d_m"], frame)[0]
            s_end = g.predict(lk["h_m"], end, frame)[0]
            inf = float("inf")
            now.append((s_now if s_now is not None else inf, i))
            both.append((max(s_now if s_now is not None else inf,
                             s_end if s_end is not None else inf), i))
        self.probe_log[-1]["sigma_by_height"] = [
            [lk["h_m"], round(n[0], 3) if n[0] < float("inf") else None,
             round(b[0], 3) if b[0] < float("inf") else None]
            for lk, n, b in zip(self._looks, now, both)]
        if both[0][0] <= self.PROBE_OK_SIGMA_M:
            return self._looks[0]
        best = min(both)
        if best[0] < float("inf"):
            return self._looks[best[1]]
        return self._looks[min(now)[1]]

    def tick(self, world: WorldState, dt: float) -> SkillStatus:
        self.note_tick()
        if world.pose is None:
            self.request = SetpointRequest.idle("no pose")
            return SkillStatus.RUNNING
        if self.hold is None:
            self.capture_hold(world)
        if self.centring is None and self.CENTRING \
                and self.hold_yaw is not None:
            self.centring = Centring(
                self.hold_yaw, period_s=self._centring_period,
                max_step_deg=self._centring_step)
        if self.centring is not None:
            self.centring.note(world)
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
        if self.phase is ApproachPhase.MEASURE:
            self.track(world)
            return self._tick_measure(world, obj)
        if self.phase is ApproachPhase.PROBE_LOOK:
            self.track(world)
            return self._tick_probe_look(world, obj)
        if self.phase is ApproachPhase.PROBE_MOVE:
            self.track(world)
            return self._tick_probe_move(world, obj)
        return self._tick_step(world, dt, obj)

    # ------------------------------------------------------------------

    def _tick_measure(self, world: WorldState,
                      obj: Optional[Dict[str, Any]]) -> SkillStatus:
        assert self.lock is not None
        if self.centring is not None:
            self.centring.watch(obj)
        self.request = self.hold_request(
            self._heading(),
            f"measuring the range to {self.target_class}"
            + (f" (track {self.lock.track_id})" if self.lock.track_id
               else ""))
        if self.lock.lost_for(world, self._t_begin) > self.LOST_S:
            return self.fail(f"{self.target_class} is not in view",
                             steps=self.steps,
                             travelled_m=round(self.travelled, 2),
                             ladder=self.ladder, lock=self.lock.to_log())
        if self._phase_elapsed(world) > self.MEASURE_LIMIT_S:
            why = ("no steady view of the target" if not self._steady
                   else "no range good enough to act on")
            return self.fail(why, steady=self._steady, steps=self.steps,
                             travelled_m=round(self.travelled, 2),
                             rejected_frames=self._rejected,
                             sources_seen=sorted(set(self._sources)),
                             ladder=self.ladder, lock=self.lock.to_log())
        # 0.41: a height measured belongs to the object it was measured on.
        # If the lock has moved to another track since, the new track must
        # range where this object should be, or it is measured again.
        if (self.PROBE and self.geometry is not None
                and self.lock.switches != self._geom_switches):
            same = self._same_object(world, obj)
            if same is False:
                return self._start_probe(
                    world, f"the lock moved to track {self.lock.track_id}, "
                           f"which does not range where the target was")
            if same:
                self._geom_switches = self.lock.switches
                self.metrics["kept_geometry_across_id"] = (
                    self.metrics.get("kept_geometry_across_id", 0) + 1)
        if not self._steady or world.t_mono < self._quiet_until:
            self._ranges, self._bearings = [], []
            self._sigmas = []
            return SkillStatus.RUNNING
        if obj is not None:
            rng_f, sig_f, src_f, why = self._frame_range(world, obj)
            self._sources.append(src_f)
            if (why is not None and self.PROBE and self.geometry is None
                    and why.startswith("no measured geometry")):
                # A lidar range that came and went: measure the object.
                return self._start_probe(world, why)
            if why is not None:
                self._rejected += 1
                self.metrics["last_rejection"] = why
                # The cone is a stop condition, not a filter. Measuring on
                # whatever frames remain under 30 deg while the target
                # slides past it reports a convergence that is really a
                # biased sample: on 2026-11-17 a flight ended claiming
                # 1.52 m with the person's own frames split either side of
                # the limit. If the target has left the cone, say so.
                if "off the nose" in why:
                    return self.fail(
                        f"the {self.target_class} is now "
                        f"{abs(float(obj['bearing_deg'])):.0f} deg off the "
                        f"nose; it needs facing again before any more "
                        f"stepping",
                        bearing_deg=round(float(obj["bearing_deg"]), 1),
                        range_m=obj.get("range_m"), needs_reface=True,
                        track_id=self.lock.track_id, steps=self.steps,
                        travelled_m=round(self.travelled, 2),
                        ladder=self.ladder, lock=self.lock.to_log())
            else:
                assert rng_f is not None
                self._ranges.append(rng_f)
                self._bearings.append(float(obj["bearing_deg"]))
                self._sigmas.append(sig_f or 0.0)
        # Centre before measuring, once a look: a few bearings at rest say
        # how far off the nose the target is, and if it is more than
        # CENTRE_DEG the held heading turns toward it and the look starts
        # again. The range does not need it; the next step and the picture
        # do, because a target near the edge of the frame leaves it as the
        # box grows.
        if (self.centring is not None and not self._centred_look
                and len(self._bearings) >= self.CENTRE_SAMPLES):
            off = statistics.median(self._bearings)
            if abs(off) > self.CENTRE_DEG:
                return self._turn_to_centre(world, off)
        if len(self._ranges) < self.MEASURE_SAMPLES:
            return SkillStatus.RUNNING

        rng = statistics.median(self._ranges)
        bearing = statistics.median(self._bearings)
        sigma = statistics.median(self._sigmas) if self._sigmas else 0.0
        rung = {"step": self.steps, "range_m": round(rng, 2),
                "sigma_m": round(sigma, 2), "bearing_deg": round(bearing, 1),
                **({"centred_deg": round(self._centred_look, 1)}
                   if self._centred_look else {}),
                "spread_m": round(
                    statistics.pstdev(self._ranges)
                    if len(self._ranges) > 1 else 0.0, 2)}
        if self.PROBE:
            used = [x for x in self._sources if x.startswith("probe:")
                    or x in METRIC_SOURCES]
            if used:
                rung["source"] = max(set(used), key=used.count)
            if world.rngfnd_down_trusted and world.rngfnd_down_m:
                rung["cam_h_m"] = round(world.rngfnd_down_m, 2)

        # The cross-check. The aircraft's own displacement says where a
        # target that had not moved would now be; the camera says where it
        # is. The difference is the target's movement, and it is the whole
        # vector, not just the range: on 2026-11-17 a person stepped aside
        # while staying at much the same distance, and a range-only check
        # missed it by 0.10 m while the bearing was 25 deg out.
        here = self._target_here(world, rng, bearing)
        if self._anchor is None:
            self._anchor = here
            self._t_first = world.t_mono
        elif here is not None:
            vx = here[0] - self._anchor[0]
            vy = here[1] - self._anchor[1]
            moved = math.hypot(vx, vy)
            # Split it along and across this look's line of sight. Only
            # the across part is evidence about the target.
            los = math.radians(world.pose.yaw_deg + bearing)
            ux, uy = math.cos(los), math.sin(los)
            along = vx * ux + vy * uy
            across = -vx * uy + vy * ux
            rung["target_moved_m"] = round(moved, 2)
            rung["across_m"] = round(across, 2)
            rung["along_m"] = round(along, 2)
            if abs(along) > self.RANGE_DISAGREES_M:
                rung["range_disagrees_m"] = round(along, 2)
                self.metrics["range_disagrees_m"] = round(along, 2)

            pre = self._predict(world)
            if pre is not None:
                rung["expected_m"], rung["expected_bearing_deg"] = (
                    round(pre[0], 2), round(pre[1], 1))
                rung["miss_m"] = round(rng - pre[0], 2)
                rung["miss_bearing_deg"] = round(
                    wrap_deg(bearing - pre[1]), 1)
            # What yaw drift would account for this lateral gap on its
            # own. On this airframe that is usually the whole of it.
            if rng > 0.1 and self._t_first is not None:
                dps = math.degrees(math.asin(
                    max(-1.0, min(1.0, across / rng))))
                dt = world.t_mono - self._t_first
                if dt > 1.0:
                    rung["implied_yaw_drift_dps"] = round(dps / dt, 2)
                    self.metrics["implied_yaw_drift_dps"] = round(dps / dt, 2)
            if abs(across) > self.TARGET_MOVED_M:
                rung["lateral_gap_m"] = round(across, 2)
                self.metrics["lateral_gap_m"] = round(across, 2)
        self.ladder.append(rung)
        self.metrics["ladder"] = self.ladder
        self._last_range = rng
        self._rung_ref = (rng, self.travelled)
        # 0.41.1: the range against the distance flown, and above a limit
        # it STOPS. A target that stands still must come nearer by what the
        # steps closed, and only by that. When it does not, the camera's
        # range or the position estimate is wrong by the difference -- or
        # the aircraft moved without stepping, which is the position
        # estimate again -- and the next step would be flown on it. 12 Dec:
        # 12:18 measured 0.61 m nearer than the steps had closed (the VIO
        # under-read the aircraft's travel about twice over); 12:10 came
        # 0.7-0.9 m nearer during a probe while the VIO said it went back.
        # Range only, not the whole vector: the 2.2in's heading drifts 2-5
        # deg/s unseen, which rotates the vector but not the range. Measured
        # from the first rung under the geometry in use, so a re-probe that
        # corrects a biased height does not count as disagreement. The limit
        # is never inside what the two ranges are good to: a first probe
        # good to +-0.6 m can be 0.8 m out (12 Dec 15:42, 2.2in on flow).
        if self._disagree_ref is None:
            self._disagree_ref = (rng, self.closed, sigma)
        else:
            r0, c0, s0 = self._disagree_ref
            closed = self.closed - c0
            gap = rng - (r0 - closed)
            lim = self.disagree_limit(s0, sigma, closed)
            rung["range_vs_travel_m"] = round(gap, 2)
            rung["disagree_limit_m"] = round(lim, 2)
            rung["expected_by_travel_m"] = round(r0 - closed, 2)
            if self.cfg.position.disagree_stop and abs(gap) > lim:
                return self._stop_disagree(world, rng, rung)

        # The floor carries the range's uncertainty, so the distance aimed
        # for is never closer than the floor plus what the range might be
        # wrong by -- otherwise a tolerance band drawn around the floor has
        # half of itself inside it. If the measurement says the aircraft may
        # already be inside the floor, the next step is backwards.
        margin = self._floor_margin(rng, sigma)
        eff = max(self.standoff, self.floor_m + margin)
        too_close = (rng - margin) < self.floor_m
        if eff > self.standoff:
            rung["standoff_raised_to_m"] = round(eff, 2)
        if too_close and self.cfg.skills.stop_when_too_close:
            # 0.41.1: inside the floor is not fixed by flying backwards,
            # blind: 12 Dec 12:10 backed 1 m into a table on a range that
            # was wrong. Hold here; the mission ends and lands.
            return self.fail(
                f"too close: the {self.target_class} measures {rng:.2f} m "
                f"(+-{sigma:.2f}), inside the {self.floor_m:.1f} m floor "
                f"and its margin. Holding; this aircraft does not back up "
                f"without seeing behind it",
                range_m=round(rng, 2), range_sigma_m=round(sigma, 2),
                too_close=True, steps=self.steps,
                travelled_m=round(self.travelled, 2), ladder=self.ladder,
                lock=self.lock.to_log())
        g = self.geometry
        h_now = (world.rngfnd_down_m if world.rngfnd_down_trusted
                 else None)
        if (self.PROBE and g is not None and g.range_m
                and h_now is not None
                and self._reprobes < self.RE_PROBES
                and g.range_m > self.RE_PROBE_RATIO * rng
                and g.bias_error(h_now, rng, self.RE_PROBE_BIAS_DEG)
                > self.RE_PROBE_BIAS_M):
            self._reprobes += 1
            rung["re_probe"] = True
            return self._start_probe(
                world, f"nearer: {rng:.2f} m, measured at {g.range_m:.2f} m",
                keep=g)
        if self._arrived_at(rng, eff) and not too_close:
            return self.succeed(
                f"{self.target_class} is {rng:.2f} m away",
                target_class=self.target_class, range_m=round(rng, 2),
                range_sigma_m=round(sigma, 2),
                standoff_m=self.standoff, aimed_for_m=round(eff, 2),
                error_m=round(rng - eff, 2),
                bearing_deg=round(bearing, 1), steps=self.steps,
                travelled_m=round(self.travelled, 2),
                track_id=self.lock.track_id,
                heading_deg=round(world.pose.yaw_deg, 1),
                ladder=self.ladder, lock=self.lock.to_log(),
                max_excursion_m=round(self.max_excursion, 3))
        if self.steps >= self.MAX_STEPS:
            return self.fail(
                f"still {rng:.2f} m away after {self.steps} steps",
                range_m=round(rng, 2), standoff_m=self.standoff,
                steps=self.steps, travelled_m=round(self.travelled, 2),
                ladder=self.ladder, lock=self.lock.to_log())
        if self.travelled >= self.TOTAL_BUDGET_M:
            return self.fail(
                f"travelled {self.travelled:.2f} m without arriving; the "
                f"budget is {self.TOTAL_BUDGET_M} m",
                range_m=round(rng, 2), steps=self.steps,
                ladder=self.ladder, lock=self.lock.to_log())

        return self._plan_step(world, rng, bearing, sigma, eff)

    # ------------------------------------------------------------------

    def _arrived_at(self, rng: float, eff: float) -> bool:
        """Inside the arrival band. 0.41.1: by default the standoff is a
        minimum, eff <= range <= eff + tolerance ("not nearer than two
        metres", 12 Dec 11:50 and 12:07), with steps aimed at the middle of
        it. A range less than one minimum step below it is arrived too: a
        step that short cannot be flown, the range is not that good, and
        backing up is blind. skills.standoff_one_sided = False is the
        two-sided band 0.41.0 flew."""
        if self.cfg.skills.standoff_one_sided:
            return (eff - self.MIN_STEP_M - 1e-6 <= rng
                    <= eff + self.tolerance)
        return abs(rng - eff) <= self.tolerance

    def disagree_limit(self, sigma_then: float, sigma_now: float,
                       closed_m: float) -> float:
        """How far a still target's range may miss the distance flown
        (0.41.1): position.disagree_m for the source, or disagree_sigmas of
        the two ranges' combined sigma if that is more, plus disagree_frac
        of the distance closed."""
        pc = self.cfg.position
        return (max(per_source(pc.disagree_m, self.cfg, 0.5),
                    pc.disagree_sigmas * math.hypot(sigma_then, sigma_now))
                + pc.disagree_frac * abs(closed_m))

    def _aim(self, eff: float) -> float:
        """Where a step aims: a quarter into the arrival band. Enough that
        a step's scatter does not take it under the standoff; no more, as
        the 2.2in on flow already ended 0.0-0.1 m outside it (12 Dec, 7
        approaches to "not nearer than 1.5 m")."""
        if self.cfg.skills.standoff_one_sided:
            return eff + 0.25 * self.tolerance
        return eff

    def _stop_disagree(self, world: WorldState, rng: float,
                       rung: Dict[str, Any]) -> SkillStatus:
        """Hold and fail: the camera and the position estimate disagree
        about a target that should not have moved (0.41.1)."""
        self.capture_hold(world)
        self.request = self.hold_request(self._heading(),
                                         "stopped: camera and position "
                                         "disagree")
        self.request.immediate = True
        gap = rung.get("range_vs_travel_m", 0.0)
        return self.fail(
            f"the camera and the position estimate disagree by "
            f"{abs(gap):.2f} m about the {self.target_class} (limit "
            f"{rung.get('disagree_limit_m', 0.0):.2f} m): it measures "
            f"{rng:.2f} m where the distance flown says "
            f"{rung.get('expected_by_travel_m', float('nan')):.2f} m. Either "
            f"the position estimate is not measuring the aircraft's travel, "
            f"or the range is wrong, or the {self.target_class} moved; no "
            f"further step is flown on it",
            disagree=True, range_vs_travel_m=gap,
            disagree_limit_m=rung.get("disagree_limit_m"),
            range_m=round(rng, 2),
            expected_m=rung.get("expected_by_travel_m"),
            steps=self.steps, travelled_m=round(self.travelled, 2),
            ladder=self.ladder, lock=self.lock.to_log())

    def _floor_margin(self, rng: float, sigma: float) -> float:
        """What the range might be wrong by, near the floor: its own
        sigma plus the over-read measured against the tape."""
        return sigma + self.OVERREAD_FRAC * max(0.0, rng)

    def _plan_step(self, world: WorldState, rng: float, bearing: float,
                   sigma: float = 0.0,
                   eff: Optional[float] = None) -> SkillStatus:
        """One capped move along the target's bearing; the heading is the
        centring's, corrected while it moves (see _tick_step)."""
        eff = self.standoff if eff is None else eff
        want = rng - self._aim(eff)           # + closer, - back off
        # What the distance and the floor allow, before the budget.
        free = min(self.MAX_STEP_M, self.STEP_FRACTION * abs(want))
        if want < 0.0:
            # 0.41.1: backing up is blind, so it is capped over the whole
            # approach (skills.max_retreat_m).
            left = self.cfg.skills.max_retreat_m - self.retreated
            if left < self.MIN_STEP_M:
                return self.fail(
                    f"nearer than asked: the {self.target_class} measures "
                    f"{rng:.2f} m against {eff:.2f} m, and this aircraft "
                    f"has backed up {self.retreated:.2f} m already, the "
                    f"most it does without seeing behind it",
                    range_m=round(rng, 2), aimed_for_m=round(eff, 2),
                    retreated_m=round(self.retreated, 2), steps=self.steps,
                    travelled_m=round(self.travelled, 2),
                    ladder=self.ladder,
                    lock=self.lock.to_log() if self.lock else None)
            free = min(free, left)
        # Never end up closer than the floor, whatever was asked for -- and
        # the floor is held against the range's own uncertainty, not against
        # the number. A range good to +-0.2 m that is used as if it were
        # exact puts the aircraft 0.2 m inside any floor set from it.
        if want > 0.0:
            free = min(free, max(0.0, rng - self._floor_margin(rng, sigma)
                                 - self.floor_m))
        room = max(0.0, self.TOTAL_BUDGET_M - self.travelled)
        step = math.copysign(min(free, room), want)
        # A step the budget alone has shrunk below the scatter is the budget
        # running out, not an arrival. Until 0.39.0 six steps could not
        # spend 3 m, so this was never reached; with twelve it is, and
        # calling it "short of standoff" would have turned a target walking
        # away into a success.
        if abs(step) < self.MIN_STEP_M and free >= self.MIN_STEP_M:
            return self.fail(
                f"travelled {self.travelled:.2f} m without arriving; the "
                f"budget is {self.TOTAL_BUDGET_M} m",
                range_m=round(rng, 2), steps=self.steps,
                travelled_m=round(self.travelled, 2),
                ladder=self.ladder,
                lock=self.lock.to_log() if self.lock else None)
        if abs(step) < self.MIN_STEP_M:
            return self.succeed(
                f"{self.target_class} is {rng:.2f} m away; the move left to "
                f"make is {abs(step):.2f} m, which is inside this "
                f"aircraft's own scatter or inside the "
                f"{self.floor_m} m floor",
                target_class=self.target_class, range_m=round(rng, 2),
                standoff_m=self.standoff, aimed_for_m=round(eff, 2),
                error_m=round(want, 2),
                bearing_deg=round(bearing, 1), steps=self.steps,
                travelled_m=round(self.travelled, 2),
                track_id=self.lock.track_id if self.lock else None,
                ladder=self.ladder, short_of_standoff=True,
                max_excursion_m=round(self.max_excursion, 3))

        b = math.radians(bearing)
        mv = Move(self.cfg, forward_m=step * math.cos(b),
                  right_m=step * math.sin(b),
                  tolerance_m=Move.ARRIVE_M,
                  ignore_track=self.lock.track_id if self.lock else None,
                  ignore_label=self.target_class)
        pre = mv.check_preconditions(world)
        if not pre.ok:
            return self.fail(
                f"the next step is not allowed: {pre.reason}",
                range_m=round(rng, 2), step_m=round(step, 2),
                steps=self.steps, travelled_m=round(self.travelled, 2),
                ladder=self.ladder,
                lock=self.lock.to_log() if self.lock else None,
                **{k: v for k, v in (pre.detail or {}).items()
                   if k in ("in_the_way", "clearance_m")})
        mv.start(world)
        self._mv = mv
        self._step_planned = step
        self._enter(ApproachPhase.STEP, world)
        return SkillStatus.RUNNING

    def _tick_step(self, world: WorldState, dt: float,
                   obj: Optional[Dict[str, Any]] = None) -> SkillStatus:
        assert self._mv is not None
        st = self._mv.tick(world, dt)
        rq = self._mv.request
        # While it moves, keep the nose on the target: the move flies its
        # straight line in the EKF frame, and only the heading it carries
        # is the centring's. A correction goes out at once; between them
        # the move's own sub-steps go out as they always did.
        if self.centring is not None and rq.kind is RequestKind.POSITION:
            corr = self.centring.update(world, obj)
            if corr is not None:
                self.metrics["centring"] = self.centring.to_log()
            rq = SetpointRequest.position(
                rq.x, rq.y, rq.z, self.centring.yaw_cmd,
                reason=rq.reason + (f"; nose {corr:+.1f} deg"
                                    if corr is not None else ""),
                immediate=rq.immediate or corr is not None)
        self.request = rq
        if st is SkillStatus.RUNNING:
            return SkillStatus.RUNNING
        res = self._mv.result(world)
        self.steps += 1
        if st is not SkillStatus.SUCCEEDED:
            return self.fail(
                f"the step did not complete: {res.reason}",
                steps=self.steps, travelled_m=round(self.travelled, 2),
                ladder=self.ladder,
                **{k: v for k, v in (res.detail or {}).items()
                   if k in ("in_the_way", "floor_rose_m", "back_to")})
        # What the move believes it really travelled over the floor, which
        # is the EKF displacement times the height ratio it measured.
        real = res.detail.get("moved_real_m")
        flown = abs(float(real if real is not None else
                          res.detail.get("moved_m") or 0.0))
        self.travelled += flown
        if self._step_planned < 0.0:
            self.retreated += flown
            self.closed -= flown
            self.metrics["retreated_m"] = round(self.retreated, 2)
        else:
            self.closed += flown
        self.metrics["steps"] = self.steps
        self.metrics["travelled_m"] = round(self.travelled, 2)
        # The hold is now here, not where the skill started, or the next
        # MEASURE would command the aircraft back.
        self.capture_hold(world)
        self._mv = None
        self._enter(ApproachPhase.MEASURE, world)
        if self.lock is not None:
            self.lock.t_last_seen = world.t_mono
        return SkillStatus.RUNNING
