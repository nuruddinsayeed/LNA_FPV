"""
TargetLock — which of the things the detector reports is "the target".

Two flights on 2026-11-16 turned the aircraft the wrong way and lost the
person. In both, the detector was reporting two "person" boxes at the same
time, one near +45 deg and one near -45 deg, and the search and the skill
after it disagreed about which one was meant:

    search:  stopped on track 16 at +48 deg  (range uncertainty 0.32 m)
    face:    turned toward track 4 at -39 deg (range uncertainty 2.0 m)

The search had applied its acceptance rule and rejected the left-hand box as
too uncertain to be a real, rangeable object. The skill after it had no such
rule: it took whichever box was nearest the nose at that instant, which is
not a property of the world at all. Worse, when the two boxes were nearly
symmetric the nearest-the-nose choice flipped between them from frame to
frame, so a median over several frames mixed bearings to two different
objects and meant nothing.

A lock fixes both. The search hands over the track id it accepted; the
skills that follow track that id and nothing else. When the detector's
tracker drops an id and issues a new one, which it does across almost every
turn, the lock re-acquires by direction: a box that appears where the locked
target should now be, allowing for how far the aircraft has turned since,
is the same object; a box 87 deg away is not.

0.41, so that several of one kind can be in view and the aircraft keeps to
one of them:

  * Re-acquiring also asks whether the box is the SIZE the locked one was:
    its width, within a factor of two. Two people 15 deg apart at the same
    distance are told apart by direction; one at 2 m and one at 4 m in
    nearly the same direction are not, and their boxes differ by two.
  * A tracker can swap two ids. If the locked id jumps more than
    JUMP_DEG from where it was a moment ago while the aircraft has hardly
    turned, and another box is where the locked one should be, that box
    is the target and the id moved, not the person.
  * With nothing handed over, the box nearest the nose, not the one whose
    range was surest: from 0.41 a range is measured after the lock, by the
    skill, so how sure perception was of an ASSUMED height says nothing
    about which object was meant (it preferred standing people to seated
    ones). Ties go to the one seen longest.
"""

from __future__ import annotations

import math
from typing import Any, Dict, List, Optional

from ..world.state import WorldState


def _wrap(deg: float) -> float:
    return (deg + 180.0) % 360.0 - 180.0


class TargetLock:
    """Follows one object of one class across frames and across turns."""

    RE_ACQUIRE_DEG = 15.0      # a new id this close to where it should be
    RE_ACQUIRE_AFTER_S = 0.8   # ... counts as the same object, after a gap
    MIN_FRAMES = 3
    # 0.41: a box whose width differs from the locked one's by more than
    # this factor is not it. Width, not height: the bottom of a box is cut
    # off by the frame at most ranges this works at, and that changes its
    # height but not its width.
    SIZE_RATIO_MAX = 2.0
    # 0.41: a swapped id. The locked id seen this far from where it was,
    # within JUMP_WINDOW_S and with the aircraft turned less than
    # JUMP_TURN_DEG, is suspect; another box within JUMP_TAKE_DEG of where
    # the locked one was is taken instead.
    JUMP_DEG = 12.0
    JUMP_WINDOW_S = 1.0
    JUMP_TURN_DEG = 5.0
    JUMP_TAKE_DEG = 6.0

    def __init__(self, label: str, track_id: Optional[int] = None,
                 bearing_deg: Optional[float] = None,
                 heading_deg: Optional[float] = None,
                 max_range_sigma_m: float = 0.6) -> None:
        self.label = label
        self.track_id = track_id
        # Kept so callers need not change. Until 0.40 a box with no handed
        # over id was preferred if its range was surer than this; see the
        # module note for why that stopped.
        self.max_range_sigma_m = max_range_sigma_m
        # Where the handed-over target was, and which way the aircraft was
        # pointing when it was there. Enough to re-acquire it even if the
        # tracker has already dropped the id by the time we first look.
        self.last_bearing = bearing_deg
        self.last_heading = heading_deg
        self.last_width: Optional[float] = None
        self.t_last_seen: Optional[float] = None
        self.switches = 0
        self.swaps = 0
        self.from_handover = track_id is not None

    # ------------------------------------------------------------------

    def candidates(self, world: WorldState) -> List[Dict[str, Any]]:
        out = []
        for obj in world.objects or []:
            if (obj.get("label") != self.label
                    or obj.get("track_id") is None
                    or obj.get("bearing_deg") is None
                    or obj.get("frames_seen", 0) < self.MIN_FRAMES):
                continue
            out.append(obj)
        return out

    def _rangeable(self, obj: Dict[str, Any]) -> bool:
        """The search's own test for a box worth acting on, until 0.40."""
        sigma = obj.get("range_sigma_m")
        return (obj.get("range_m") is not None and sigma is not None
                and sigma <= self.max_range_sigma_m)

    def _expected_bearing(self, world: WorldState) -> Optional[float]:
        if self.last_bearing is None or self.last_heading is None \
                or world.pose is None:
            return None
        turned = _wrap(world.pose.yaw_deg - self.last_heading)
        return _wrap(self.last_bearing - turned)

    @staticmethod
    def _width(obj: Dict[str, Any]) -> Optional[float]:
        box = obj.get("bbox")
        if not box or len(box) != 4:
            return None
        w = float(box[2]) - float(box[0])
        return w if w > 1e-3 else None

    def _same_size(self, obj: Dict[str, Any]) -> bool:
        w = self._width(obj)
        if w is None or self.last_width is None:
            return True                  # nothing to compare: direction only
        ratio = w / self.last_width
        return 1.0 / self.SIZE_RATIO_MAX <= ratio <= self.SIZE_RATIO_MAX

    def _size_miss(self, obj: Dict[str, Any]) -> float:
        w = self._width(obj)
        if w is None or self.last_width is None:
            return 0.0
        return abs(math.log(w / self.last_width)) \
            / math.log(self.SIZE_RATIO_MAX)

    # ------------------------------------------------------------------

    def pick(self, world: WorldState) -> Optional[Dict[str, Any]]:
        """
        This tick's sighting of the locked target, or None. Call it every
        tick: it is what keeps the lock's idea of where the target is
        up to date.
        """
        if world.pose is None:
            return None
        cands = self.candidates(world)
        chosen: Optional[Dict[str, Any]] = None
        want = self._expected_bearing(world)

        if self.track_id is None:
            # Nothing handed over: the one nearest the nose, and of those
            # equally near, the one seen longest.
            if cands:
                chosen = min(cands, key=lambda o: (
                    abs(o["bearing_deg"]), -float(o.get("age_s") or 0.0)))
                self.track_id = chosen["track_id"]
        else:
            chosen = next((o for o in cands
                           if o["track_id"] == self.track_id), None)
            if chosen is not None and want is not None:
                chosen = self._unswap(world, chosen, cands, want)
            if chosen is None:
                # The id is gone. After a moment, take a box that is where
                # this one should be by now, and the size it was.
                stale = (self.t_last_seen is None
                         or world.t_mono - self.t_last_seen
                         >= self.RE_ACQUIRE_AFTER_S)
                if stale and want is not None and cands:
                    near = [o for o in cands
                            if abs(_wrap(o["bearing_deg"] - want))
                            <= self.RE_ACQUIRE_DEG and self._same_size(o)]
                    if near:
                        chosen = min(near, key=lambda o: (
                            abs(_wrap(o["bearing_deg"] - want))
                            / self.RE_ACQUIRE_DEG + self._size_miss(o)))
                        self.track_id = chosen["track_id"]
                        self.switches += 1

        if chosen is not None:
            self.last_bearing = float(chosen["bearing_deg"])
            self.last_heading = world.pose.yaw_deg
            self.t_last_seen = world.t_mono
            w = self._width(chosen)
            if w is not None:
                self.last_width = w
        return chosen

    def _unswap(self, world: WorldState, chosen: Dict[str, Any],
                cands: List[Dict[str, Any]], want: float
                ) -> Optional[Dict[str, Any]]:
        """The locked id, unless it has visibly jumped to another object and
        a box is still where the target was (see the module note)."""
        if (self.t_last_seen is None
                or world.t_mono - self.t_last_seen > self.JUMP_WINDOW_S
                or self.last_heading is None
                or abs(_wrap(world.pose.yaw_deg - self.last_heading))
                > self.JUMP_TURN_DEG
                or abs(_wrap(chosen["bearing_deg"] - want)) <= self.JUMP_DEG):
            return chosen
        stay = [o for o in cands if o is not chosen
                and abs(_wrap(o["bearing_deg"] - want)) <= self.JUMP_TAKE_DEG
                and self._same_size(o)]
        if not stay:
            return chosen                 # it moved, or the turn was missed
        other = min(stay, key=lambda o: abs(_wrap(o["bearing_deg"] - want)))
        self.track_id = other["track_id"]
        self.switches += 1
        self.swaps += 1
        return other

    def lost_for(self, world: WorldState,
                 since: Optional[float] = None) -> float:
        """Seconds since the target was last seen. Never seen: seconds
        since `since` (0.41: when the skill began, so a target that is
        missing from the very first frame is not lost at once), or inf."""
        if self.t_last_seen is None:
            return (world.t_mono - since if since is not None
                    else float("inf"))
        return world.t_mono - self.t_last_seen

    def to_log(self) -> Dict[str, Any]:
        out = {"label": self.label, "track_id": self.track_id,
               "from_handover": self.from_handover,
               "id_changes": self.switches}
        if self.swaps:
            out["id_swaps"] = self.swaps
        return out
