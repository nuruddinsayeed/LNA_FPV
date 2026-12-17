"""
Move — a short, straight displacement relative to the nose, holding heading
and height. The first skill that translates the aircraft.

Position here is dead reckoning with no outside reference (optical flow, or
from 0.41.1 a VIO module), so this is deliberately small: at most one metre
per call, and the target is approached in sub-steps instead of in one jump.

Why sub-steps. The autopilot flies to a position target at whatever speed
its own parameters allow. Until 0.41.1 this stack did not set those, and a
target one metre away may be taken at several metres per second. A target
0.25 m away cannot be: the aircraft has to stop again before it has gone
anywhere. One sub-step is sent, the aircraft is given time to get there,
then the next. The link carries one position target per sub-step, well
inside its budget. From 0.41.1 the executor also sets GUIDED's own speed
limits (skills.max_speed_*), so a sub-step is flown at 0.20 m/s.

What "one metre" means. Real metres over the floor, not the EKF's. On
OPTICAL FLOW, flow velocity is scaled by the height the EKF believes, and
that height reads below the rangefinder, so an uncorrected move travels
further than it is told. Six tape-measured flights (2026-11-16): commanded
0.5 m four times and 1.0 m twice, really went 0.51 to 0.71 m and 1.25 to
1.31 m, 24% long on average, while the rangefinder read 1.20 times the EKF
height in the same flights. So on flow the EKF-frame goal is the asked-for
distance DIVIDED by that ratio, measured at the start of each move. The
residual over those six flights would have been 8% +- 10%, and the scatter,
not the bias, is what is left. `skills.move_scale_by_height` turns the
correction off. On VIO and GPS (0.41.1, drone_agent/position.py) there is
no correction: their metres are metres.

What is AHEAD (0.41.1). A move does not look where it goes, and on 12 Dec
12:25 two of them flew the 3.5in into a chair 2.3 m away. Now it does, with
what perception already reports: every detected object's most pessimistic
range -- its floor line (where its base meets the floor, from the camera
height and the box's bottom edge), its perception range less 1.5 sigma,
and under a metre if its base is cut off by the bottom of the picture --
placed at its bearing, against the path still to fly. Nearer to the path
than skills.clear_path_m and the move is refused before it starts, or
stops where it is. An approach's own target is excluded (`ignore_track`):
the approach decides how close to that.

What is UNDER (0.41.1). A downward range that drops by skills.floor_rise_m
below what it read when the move began means a chair, table or bed is
under the aircraft. With EK3_SRC1_POSZ on the rangefinder, the EKF height
drops with it and the autopilot climbs -- 12 Dec 12:25 climbed into the
chair's back. The move stops, goes back to the last place the floor was
where it should be (the path it just flew, so known clear), and fails.
"""

from __future__ import annotations

import math
from typing import Any, Dict, List, Optional, Tuple

from ..config import Config
from ..motion import motion
from ..position import height_scale as source_height_scale
from ..safety.arbiter import SetpointRequest
from ..world.state import WorldState
from .base import PreconditionResult, SkillStatus, register
from .hover import HoldingSkill


def _dist_to_segment(px: float, py: float, ax: float, ay: float,
                     bx: float, by: float) -> float:
    vx, vy = bx - ax, by - ay
    L2 = vx * vx + vy * vy
    t = 0.0 if L2 < 1e-12 else max(0.0, min(1.0, ((px - ax) * vx
                                                 + (py - ay) * vy) / L2))
    return math.hypot(px - (ax + t * vx), py - (ay + t * vy))


# 0.41.4: an object whose floor line is no more than this nearer than the
# target's stands with the target: the chair a person sits on or stands
# beside. Both floor lines share the camera's height and tilt, so the
# difference between them is good to about 0.15 m at 2 m.
WITH_TARGET_M = 0.5


def floor_line(obj: Optional[Dict[str, Any]],
               cam_h: Optional[float]) -> Optional[float]:
    """Where the bottom edge of an object's box meets the floor, in metres
    from the camera; None if that edge is cut off by the picture, too
    near the horizon to mean anything, or there is no camera height."""
    if obj is None or cam_h is None or cam_h <= 0.1:
        return None
    be = obj.get("bottom_elev_deg")
    box = obj.get("bbox") or []
    clipped = bool(obj.get("bottom_clipped")) or (len(box) == 4
                                                  and box[3] >= 0.995)
    if be is None or float(be) >= -2.0 or clipped:
        return None
    return cam_h / math.tan(math.radians(-float(be)))


def pessimistic_range(obj: Dict[str, Any],
                      cam_h: Optional[float],
                      ref_floor_m: Optional[float] = None
                      ) -> Optional[Tuple[float, str]]:
    """
    The nearest an object could be, from what perception reports, and how
    that was worked out. None if nothing about it gives a range.

      floor line   where the box's bottom edge meets the floor, from the
                   camera height: right for anything standing on the floor
                   (people, chairs, tables), and it read 20% SHORT on
                   12 Dec 11:50 -- the safe side here
      perception   its own range less 1.5 sigma (a size prior is loose, so
                   this is often much nearer than the object)
      cut off      a base below the bottom of the picture is nearer than
                   where the bottom of the picture meets the floor: about
                   1.1 m on the 3.5in at 0.85 m (12 Dec 12:25, the chair),
                   3.5 m on a camera that sees only 17 deg down. With no
                   elevation to work that out from, 1.0 m.

    0.41.4: the floor line alone, and not the nearest of the three, when
    the floor line is in the picture and either
      - the object's own range agrees with it within 2 sigma: two ways of
        ranging it say the same, and the looser one's worst case is not
        where it is; or
      - it is no more than WITH_TARGET_M nearer than the target's floor
        line (ref_floor_m): it stands where the target stands.
    13 Dec 16:13-16:29, the person approached sitting on the chair or
    standing beside it: the chair's floor line said 1.8-2.0 m, at the
    person's feet, and its range from a chair's assumed height said
    1.2-1.9 m +-0.5-0.8, whose worst case of 0.41-0.79 m refused three
    approaches. The 3.5in's chair sightings in approaches agreed with their
    floor lines 1173 times in 1174 on 13 Dec, 477 in 577 on 12 Dec. On the
    2.2in, at 0.85 m, a chair's assumed top is level with the camera, and
    the range from it read 1.3-1.7 m for chairs whose floor lines put them
    with the person, at 2.5-4.7 m: there the second rule is the one that
    holds. A base cut off by the picture has no floor line, and is ranged
    as before (12 Dec 12:25).
    """
    fl = floor_line(obj, cam_h)
    if fl is not None:
        r = obj.get("range_m")
        sig = obj.get("range_sigma_m")
        if r is not None:
            sig = float(sig) if sig is not None else 0.3 * float(r)
            if abs(float(r) - fl) <= 2.0 * sig:
                return fl, "floor line"
        if ref_floor_m is not None and fl >= ref_floor_m - WITH_TARGET_M:
            return fl, "floor line, where the target stands"
    out: List[Tuple[float, str]] = []
    be = obj.get("bottom_elev_deg")
    box = obj.get("bbox") or []
    clipped = bool(obj.get("bottom_clipped")) or (len(box) == 4
                                                  and box[3] >= 0.995)
    if (cam_h is not None and cam_h > 0.1 and be is not None
            and float(be) < -2.0):
        out.append((cam_h / math.tan(math.radians(-float(be))),
                    "base below the picture, nearer than this" if clipped
                    else "floor line"))
    elif clipped:
        out.append((1.0, "base cut off by the bottom of the picture"))
    r = obj.get("range_m")
    if r is not None:
        sig = obj.get("range_sigma_m")
        sig = float(sig) if sig is not None else 0.3 * float(r)
        out.append((max(0.0, float(r) - 1.5 * sig),
                    f"{obj.get('range_source') or 'perception'} range"))
    if not out:
        return None
    return min(out, key=lambda x: x[0])


def path_clearance(objects: List[Dict[str, Any]], cam_h: Optional[float],
                   fwd: float, right: float,
                   ignore: Optional[Tuple[Optional[str], Optional[int]]] = None
                   ) -> Optional[Tuple[float, Dict[str, Any]]]:
    """
    The smallest gap between the path (from here, `fwd` metres toward the
    nose and `right` to the right) and any detected object, with what it
    is. None if nothing detected can be placed.
    """
    best: Optional[Tuple[float, Dict[str, Any]]] = None
    # 0.41.4: where the target stands, by its own floor line, if it is in
    # the picture: what stands there with it is not in the way of it.
    target = None
    if ignore is not None and ignore[1] is not None:
        target = next((o for o in objects or []
                       if o.get("label") == ignore[0]
                       and o.get("track_id") == ignore[1]), None)
    ref = floor_line(target, cam_h)
    for o in objects or []:
        if ignore is not None and o.get("label") == ignore[0] \
                and ignore[1] is not None and o.get("track_id") == ignore[1]:
            continue
        pr = pessimistic_range(o, cam_h, ref_floor_m=ref)
        if pr is None:
            continue
        r, how = pr
        b = math.radians(float(o.get("bearing_deg") or 0.0))
        ox, oy = r * math.cos(b), r * math.sin(b)
        gap = _dist_to_segment(ox, oy, 0.0, 0.0, fwd, right)
        what = {"label": o.get("label"), "track_id": o.get("track_id"),
                "range_m": round(r, 2), "how": how,
                "bearing_deg": round(float(o.get("bearing_deg") or 0.0), 1),
                "gap_m": round(gap, 2)}
        if best is None or gap < best[0]:
            best = (gap, what)
    return best


@register
class Move(HoldingSkill):
    """Move a short distance in a straight line relative to the nose, keeping heading and height."""

    name = "move"
    translates = True
    MAX_M = 1.0
    schema = {
        "type": "object",
        "properties": {
            "forward_m": {"type": "number", "minimum": -MAX_M,
                          "maximum": MAX_M,
                          "description": "metres toward the nose; negative "
                                         "is backward"},
            "right_m": {"type": "number", "minimum": -MAX_M, "maximum": MAX_M,
                        "description": "metres to the right; negative is "
                                       "left"},
        },
    }

    SUBSTEP_M = 0.25          # one position target; the aircraft must stop
    SUBSTEP_S = 1.2           # time given to each sub-step
    ARRIVE_M = 0.20           # the hold's own p95 is 0.15-0.18 m
    SETTLE_S = 1.0            # inside ARRIVE_M this long = arrived
    TIMEOUT_PAD_S = 8.0
    # Going back after the floor rose: arrived within this, or give up
    # after this long (it is failing either way; this is where it lands).
    BACK_ARRIVE_M = 0.15
    BACK_LIMIT_S = 3.0

    def __init__(self, cfg: Config, forward_m: float = 0.0,
                 right_m: float = 0.0, tolerance_m: Optional[float] = None,
                 ignore_track: Optional[int] = None,
                 ignore_label: Optional[str] = None,
                 **params: Any) -> None:
        super().__init__(cfg, forward_m=forward_m, right_m=right_m, **params)
        # 0.41.4: still this long at the end before it counts as arrived,
        # per position source (motion.py): 2 s on flow, 0.6 s on VIO.
        self.SETTLE_S = motion(cfg, "move_settle_s")
        self.arrive_m = float(tolerance_m or self.ARRIVE_M)
        self.forward, self.right = float(forward_m), float(right_m)
        self.dist = math.hypot(self.forward, self.right)
        self.scale = 1.0          # real metres -> EKF metres, set at start
        self.p0: Optional[Tuple[float, float, float]] = None
        self.goal: Optional[Tuple[float, float]] = None
        self.n_sub = max(1, math.ceil(self.dist / self.SUBSTEP_M - 1e-9))
        self._sub_sent = -1
        self._t0: Optional[float] = None
        self._t_inside: Optional[float] = None
        # 0.41.1
        self.ignore = ((ignore_label or "").strip().lower() or None,
                       ignore_track) if ignore_track is not None else None
        self._rf_ref: Optional[float] = None
        self._rf_last: Optional[float] = None
        self._rf_low = 0
        self._clear_xy: Optional[Tuple[float, float]] = None
        self._back: Optional[Dict[str, Any]] = None
        self._t_back: Optional[float] = None

    def check_preconditions(self, world: WorldState) -> PreconditionResult:
        if self.dist < 0.05:
            return PreconditionResult.failed(
                "nothing to do: give forward_m and/or right_m")
        if self.dist > self.MAX_M + 1e-6:
            return PreconditionResult.failed(
                f"{self.dist:.2f} m in one move; the limit is {self.MAX_M} m")
        base = self.base_preconditions(world)
        if not base.ok:
            return base
        # Refuse here, with a reason, what the arbiter would otherwise clamp
        # silently into a shorter move. Checked UNSCALED, which is the goal
        # further from the origin of the two.
        origin = world.origin
        if origin is not None:
            gx, gy = self._goal_from(world)
            far = math.hypot(gx - origin[0], gy - origin[1])
            if far > self.cfg.envelope.fence_radius_m:
                return PreconditionResult.failed(
                    f"that would end {far:.1f} m from where the flight "
                    f"began; the limit is "
                    f"{self.cfg.envelope.fence_radius_m} m")
        blocked = self._blocked(world, self.forward, self.right)
        if blocked is not None:
            return PreconditionResult.failed(blocked[0], **blocked[1])
        return PreconditionResult.passed()

    def height_scale(self, world: WorldState) -> float:
        """
        Real metres per EKF metre, from this tick's two heights, on optical
        flow; 1.0 on VIO and GPS, when the correction is off, or when either
        height is missing or implausible (drone_agent/position.py).
        """
        return source_height_scale(self.cfg, world)

    def _goal_from(self, world: WorldState, scale: float = 1.0
                   ) -> Tuple[float, float]:
        # NED: x north, y east, yaw clockwise from north. The goal is in the
        # EKF frame, so the real distance asked for is divided by the scale.
        p = world.pose
        c, s = math.cos(p.yaw_rad), math.sin(p.yaw_rad)
        fwd, rgt = self.forward / scale, self.right / scale
        return (p.x + fwd * c - rgt * s, p.y + fwd * s + rgt * c)

    # ------------------------------------------------------------ 0.41.1

    def _cam_h(self, world: WorldState) -> Optional[float]:
        if world.rngfnd_down_trusted and world.rngfnd_down_m is not None:
            return world.rngfnd_down_m
        return None

    def _blocked(self, world: WorldState, fwd: float, right: float
                 ) -> Optional[Tuple[str, Dict[str, Any]]]:
        """Why the path (fwd, right real metres from here) is not clear,
        or None. Only a path that goes somewhere is checked."""
        lim = self.cfg.skills.clear_path_m
        if lim <= 0 or math.hypot(fwd, right) < 0.02:
            return None
        c = path_clearance(world.objects, self._cam_h(world), fwd, right,
                           self.ignore)
        if c is None or c[0] >= lim:
            return None
        gap, what = c
        return (f"a {what['label']} is in the way: about {what['range_m']:.2f}"
                f" m away at {what['bearing_deg']:+.0f} deg ({what['how']}),"
                f" {gap:.2f} m from the path; it needs {lim:.2f} m",
                {"in_the_way": what})

    def _floor_rose(self, world: WorldState) -> Optional[float]:
        """By how much the floor has risen under the aircraft since the
        move began, once that counts; else None. Two distinct readings that
        far down, or one twice as far."""
        lim = self.cfg.skills.floor_rise_m
        rf = world.rngfnd_down_raw_m
        if lim <= 0 or rf is None:
            return None
        if self._rf_ref is None:
            self._rf_ref = rf
            self._rf_last = rf
            return None
        if self._rf_last is not None and abs(rf - self._rf_last) < 1e-6:
            return None                      # the same reading again
        self._rf_last = rf
        drop = self._rf_ref - rf
        if drop >= lim:
            self._rf_low += 1
            if self._rf_low >= 2 or drop >= 2.0 * lim:
                return drop
            return None
        self._rf_low = 0
        if abs(drop) < 0.10:
            # Floor where it should be: remember here, and let the
            # reference follow the hold's own small height changes.
            if world.pose is not None:
                self._clear_xy = (world.pose.x, world.pose.y)
            self._rf_ref = 0.9 * self._rf_ref + 0.1 * rf
        return None

    def _stop_back(self, world: WorldState, why: str,
                   detail: Dict[str, Any]) -> SkillStatus:
        """Stop, go back to where the floor was clear, then fail there."""
        assert self.p0 is not None
        if self._back is None:
            xy = self._clear_xy or (self.p0[0], self.p0[1])
            self._back = {"why": why, "to": xy, **detail}
            self._t_back = world.t_mono
            self.metrics["floor_rose"] = detail
        to = self._back["to"]
        self.hold = (to[0], to[1], self.p0[2])
        self.request = SetpointRequest.position(
            to[0], to[1], self.p0[2], self.hold_yaw,
            reason=f"back to clear floor: {why}", immediate=True)
        d = (world.pose.horizontal_distance_to(to[0], to[1])
             if world.pose is not None else 0.0)
        if d <= self.BACK_ARRIVE_M \
                or world.t_mono - (self._t_back or world.t_mono) \
                > self.BACK_LIMIT_S:
            back = {k: v for k, v in self._back.items() if k != "to"}
            return self.fail(why, **back,
                             back_to=[round(to[0], 3), round(to[1], 3)],
                             moved_m=self.metrics.get("moved_m"))
        return SkillStatus.RUNNING

    # ------------------------------------------------------------------

    def on_start(self, world: WorldState) -> None:
        if world.pose is None:
            return
        self.capture_hold(world)
        self.p0 = self.hold
        self.scale = self.height_scale(world)
        self.goal = self._goal_from(world, self.scale)
        self._t0 = world.t_mono
        self._clear_xy = (world.pose.x, world.pose.y)
        self.metrics["start_heading_deg"] = round(world.pose.yaw_deg, 1)
        self.metrics["height_scale"] = round(self.scale, 3)

    def tick(self, world: WorldState, dt: float) -> SkillStatus:
        self.note_tick()
        if world.pose is None:
            self.request = SetpointRequest.idle("no pose")
            return SkillStatus.RUNNING
        if self.goal is None:
            self.on_start(world)
        assert self.p0 is not None and self.goal is not None
        self.track(world)

        if self._back is not None:
            return self._stop_back(world, self._back["why"], {})
        rose = self._floor_rose(world)
        if rose is not None:
            return self._stop_back(
                world, f"something is under the aircraft: the floor rose "
                       f"{rose:.2f} m (downward range "
                       f"{world.rngfnd_down_raw_m:.2f} m, was "
                       f"{self._rf_ref:.2f} m)",
                {"floor_rose_m": round(rose, 2)})

        # What is left to fly, in real metres relative to the nose, against
        # what perception sees now.
        p = world.pose
        lx, ly = self.goal[0] - p.x, self.goal[1] - p.y
        c, s = math.cos(p.yaw_rad), math.sin(p.yaw_rad)
        left_fwd = (lx * c + ly * s) * self.scale
        left_rgt = (-lx * s + ly * c) * self.scale
        blocked = self._blocked(world, left_fwd, left_rgt)
        if blocked is not None:
            self.capture_hold(world)
            self.request = self.hold_request(self.hold_yaw,
                                             "stopped: " + blocked[0])
            self.request.immediate = True
            moved = world.pose.horizontal_distance_to(self.p0[0], self.p0[1])
            return self.fail(f"stopped: {blocked[0]}", **blocked[1],
                             moved_m=round(moved, 2),
                             moved_real_m=round(moved * self.scale, 2))

        elapsed = world.t_mono - self._t0
        sub = min(self.n_sub, int(elapsed // self.SUBSTEP_S) + 1)
        frac = sub / self.n_sub
        tx = self.p0[0] + frac * (self.goal[0] - self.p0[0])
        ty = self.p0[1] + frac * (self.goal[1] - self.p0[1])
        new = sub != self._sub_sent
        self._sub_sent = sub
        self.hold = (tx, ty, self.p0[2])
        self.request = SetpointRequest.position(
            tx, ty, self.p0[2], self.hold_yaw,
            reason=f"move {sub}/{self.n_sub}: "
                   f"{frac * self.dist:.2f} of {self.dist:.2f} m",
            immediate=new)

        left = world.pose.horizontal_distance_to(self.goal[0], self.goal[1])
        moved = world.pose.horizontal_distance_to(self.p0[0], self.p0[1])
        self.metrics["moved_m"] = round(moved, 3)
        if sub == self.n_sub and left <= self.arrive_m:
            if self._t_inside is None:
                self._t_inside = world.t_mono
            if world.t_mono - self._t_inside >= self.SETTLE_S:
                return self.succeed(
                    "arrived", moved_m=round(moved, 2),
                    moved_real_m=round(moved * self.scale, 2),
                    error_m=round(left, 2), forward_m=self.forward,
                    right_m=self.right, height_scale=round(self.scale, 3),
                    sub_steps=self.n_sub, took_s=round(elapsed, 1))
        else:
            self._t_inside = None
        if elapsed > self.n_sub * self.SUBSTEP_S + self.TIMEOUT_PAD_S:
            return self.fail(
                f"did not arrive: still {left:.2f} m short",
                moved_m=round(moved, 2), error_m=round(left, 2))
        return SkillStatus.RUNNING
