"""
Range and height of ANY object, from one edge of its box seen from two or
more camera heights (0.41).

Why. Until 0.40 the only camera range this stack would fly on was the
head-height range: the elevation of the top of the box against the floor
the down rangefinder measures,

    range = (object height - camera height) / tan(elevation of the top),

which needs the object's height. On 2026-12-11 17:56 the person the search
found was sitting. The top of her head was 1.13 m up, the range assumed a
standing 1.73 m, and every range came out at 7-10 m when she was 1.9 m
away. Nothing was flown on it -- the stated uncertainty was too large --
but the approach could do nothing either. A chair, or anything else, has no
height to assume at all.

So the height is measured instead. Look at an edge from one camera height,
climb or descend a little, look again:

    tan(e_k) = (H - h_k) / (r - d_k)

  h_k  camera height at look k: the down rangefinder, the best-measured
       number on the aircraft
  d_k  how far the camera has moved TOWARD the object since the first
       look (EKF times the height ratio): the drift of a hover, centimetres
  e_k  the edge's elevation above the horizontal (perception publishes it)

Two looks, two unknowns: r, the range at the first look, and H, the height
of that edge above the floor.

Three properties make it the method of choice on this airframe:

  * the baseline is vertical, so heading does not enter. Heading is what
    defeated sideways parallax (measure_range) on this aircraft;
  * an error in the camera's tilt shifts every look alike and cancels to
    first order: it moves H, not r. The tilt has been the largest single
    error in every camera range this project has taped (2026-11-17: the
    same calibration read 0.61 to 1.37 times the tape after it moved);
  * it works on whichever edge is in view -- the top of a person seated or
    standing, the top of a chair back, the line where anything meets the
    floor -- and each edge gets its own height, so nothing has to stand on
    the floor and nothing has to be told how tall it is.

What it cannot know is which physical point an edge is. A horizontal face
the camera can SEE -- a table top from above, a shelf's underside from
below -- puts the edge of the box on the FAR side of that face, and the
range to it is long by the depth of the object, the unsafe way. So an edge
is used only from its safe side: a top edge only while the camera is below
it, a bottom edge only while the camera is above it. From there the face is
hidden and the edge is the near one, whatever the object.

Against the 2026-12-11 logs: flight 17:56, where the altitude wandered by
0.22 m on its own, gives 1.92 m and a top 1.13 m up -- the seated person,
inside the 2 m standoff. tools/probe_replay.py reproduces it.

Pure arithmetic, standard library only, no state: replayable from a log.
"""

from __future__ import annotations

import math
import statistics
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence, Tuple

# One frame's edge, in degrees: the 0.0103 of a frame height the box top
# scattered by within one look on 2026-11-16, through fy = 0.8977.
EDGE_SIGMA_DEG = 0.66
# What averaging the frames of one look cannot remove. Consecutive frames
# of one detector looking at one still scene are not independent, and the
# within-look spread above is all the data there is: a quarter of a degree
# is assumed, not measured, and is the larger part of the error of a look
# of eight frames.
LOOK_SIGMA_DEG = 0.25
# The rangefinder's mean over one look, and the drift toward the object
# that the EKF reports between looks (2 cm plus 5% of it).
HEIGHT_SIGMA_M = 0.01
DRIFT_SIGMA_M = 0.02
DRIFT_FRAC = 0.05
# Samples within this much camera height of the first of a group are one
# look. A deliberate probe makes two groups a third of a metre apart.
CLUSTER_M = 0.06
# Less vertical baseline than this and the answer is mostly noise: at 3 m
# 0.15 m moves the edge 2.9 deg, about six times one look's error, and the
# range is good to about a quarter -- which its sigma says.
MIN_DH_M = 0.15
# The safe side: the camera at least this far below a top edge it ranges
# from, or above a bottom edge (and at least twice the edge height's own
# uncertainty, see measure()).
SAFE_SIDE_M = 0.05
# Ranging one frame from a measured edge needs the edge this far from the
# camera's own height, or the elevation is too flat to divide by.
MIN_EDGE_RISE_M = 0.12
MIN_ELEV_DEG = 0.5
# Everything the model leaves out once the height is measured: posture
# changes, where the detector puts the edge from a different distance.
# Half the 7% the head-height range needed, which also carried the tilt.
RANGE_FRAC = 0.05
MAX_RANGE_M = 15.0
# An elevation bias the probe cannot see -- tilt or pitch not quite what
# the calibration says -- cancels at the range the probe measured from and
# grows as the aircraft closes: a top edge then reads short and a bottom
# edge LONG, by about bias x (distance closed) / (edge height - camera
# height). In the offline check, with 2 deg of bias, a bottom edge 0.2 m
# below the camera read 27% long after closing from 2.5 to 1.2 m. The
# stated sigma carries it at this size; approach measures again when the
# range has shrunk by a third (Approach.RE_PROBE_FRAC).
BIAS_DEG = 0.5
# Where an edge of something in a room can be. The floor line fits a few
# centimetres either side of zero; a door's top is about 2.0 m.
MIN_EDGE_HEIGHT_M = -0.30
MAX_EDGE_HEIGHT_M = 3.00


@dataclass
class EdgeSample:
    """One frame: the camera height, the drift toward the object since the
    reference, and where the edge was."""

    h: float
    d: float
    e_deg: float


@dataclass
class Look:
    """The frames of one camera height, averaged."""

    h: float
    d: float
    e_deg: float
    n: int
    spread_deg: float = 0.0

    def sigma_deg(self, frame_sigma_deg: float = EDGE_SIGMA_DEG,
                  look_sigma_deg: float = LOOK_SIGMA_DEG) -> float:
        # A look whose frames scatter more than the detector usually does
        # is trusted less, not more.
        per = max(frame_sigma_deg, self.spread_deg)
        return math.sqrt(per * per / max(1, self.n)
                         + look_sigma_deg * look_sigma_deg)

    def to_log(self) -> Dict[str, Any]:
        return {"h_m": round(self.h, 3), "d_m": round(self.d, 3),
                "e_deg": round(self.e_deg, 2), "n": self.n,
                "spread_deg": round(self.spread_deg, 2)}


def group_looks(samples: Sequence[EdgeSample],
                cluster_m: float = CLUSTER_M) -> List[Look]:
    """Samples grouped by camera height: one Look per height."""
    groups: List[List[EdgeSample]] = []
    for s in sorted(samples, key=lambda x: x.h):
        if groups and s.h - groups[-1][0].h <= cluster_m:
            groups[-1].append(s)
        else:
            groups.append([s])
    looks = []
    for g in groups:
        es = [s.e_deg for s in g]
        looks.append(Look(h=statistics.fmean(s.h for s in g),
                          d=statistics.fmean(s.d for s in g),
                          e_deg=statistics.fmean(es), n=len(g),
                          spread_deg=(statistics.pstdev(es)
                                      if len(es) > 1 else 0.0)))
    return looks


@dataclass
class EdgeFit:
    """One edge's range and height, or why there is none."""

    edge: str                           # "top" | "bottom"
    ok: bool = False
    why: str = ""
    range_m: Optional[float] = None     # horizontal, at the first look (d=0)
    range_sigma_m: Optional[float] = None
    height_m: Optional[float] = None    # of the edge, above the floor
    height_sigma_m: Optional[float] = None
    dh_m: float = 0.0                   # the vertical baseline used
    rms_deg: Optional[float] = None
    looks: List[Look] = field(default_factory=list)
    # Measured from one height only, at the range the OTHER edge gave:
    # see measure().
    derived: bool = False

    def to_log(self) -> Dict[str, Any]:
        out: Dict[str, Any] = {"edge": self.edge, "ok": self.ok,
                               "dh_m": round(self.dh_m, 3),
                               "looks": [lk.to_log() for lk in self.looks]}
        if self.derived:
            out["derived"] = True
        if self.why:
            out["why"] = self.why
        for k in ("range_m", "range_sigma_m", "height_m", "height_sigma_m",
                  "rms_deg"):
            v = getattr(self, k)
            if v is not None:
                out[k] = round(v, 3)
        return out


def _solve2(a: List[List[float]], b: List[float]
            ) -> Optional[Tuple[List[float], List[List[float]]]]:
    det = a[0][0] * a[1][1] - a[0][1] * a[1][0]
    if abs(det) < 1e-18:
        return None
    inv = [[a[1][1] / det, -a[0][1] / det], [-a[1][0] / det, a[0][0] / det]]
    x = [inv[0][0] * b[0] + inv[0][1] * b[1],
         inv[1][0] * b[0] + inv[1][1] * b[1]]
    return x, inv


def fit_edge(samples: Sequence[EdgeSample], edge: str = "top",
             min_dh_m: float = MIN_DH_M,
             frame_sigma_deg: float = EDGE_SIGMA_DEG,
             look_sigma_deg: float = LOOK_SIGMA_DEG,
             cluster_m: float = CLUSTER_M) -> EdgeFit:
    """
    Range and height of one edge from samples at two or more heights.

    Closed form from the lowest and highest looks, then a weighted
    Gauss-Newton on every look in elevation, which is where the noise is.
    With two looks the two agree exactly; the second step is what lets a
    third look, or a log where the height wandered, count.
    """
    looks = group_looks(samples, cluster_m)
    fit = EdgeFit(edge=edge, looks=looks)
    if not looks:
        fit.why = f"its {edge} was never in view"
        return fit
    lo = min(looks, key=lambda lk: lk.h)
    hi = max(looks, key=lambda lk: lk.h)
    fit.dh_m = hi.h - lo.h
    if len(looks) < 2:
        fit.why = f"its {edge} was seen from one camera height only"
        return fit
    if fit.dh_m < min_dh_m:
        fit.why = (f"the camera height changed only {fit.dh_m:.2f} m "
                   f"(at least {min_dh_m:.2f} m needed)")
        return fit
    ta = math.tan(math.radians(lo.e_deg))
    tb = math.tan(math.radians(hi.e_deg))
    # Climbing lowers every fixed point in the picture. An edge that did
    # not drop is not a fixed point: the box changed, or it is not there.
    if ta - tb < 1e-4:
        fit.why = (f"its {edge} edge did not drop in the picture as the "
                   f"camera rose ({lo.e_deg:+.2f} deg at {lo.h:.2f} m, "
                   f"{hi.e_deg:+.2f} deg at {hi.h:.2f} m): it moved, or "
                   f"the box did")
        return fit
    r = (hi.h - lo.h + ta * lo.d - tb * hi.d) / (ta - tb)
    if not 0.3 <= r <= MAX_RANGE_M:
        fit.why = f"the fit put its {edge} {r:.1f} m away"
        return fit
    H = statistics.fmean(lk.h + math.tan(math.radians(lk.e_deg))
                         * (r - lk.d) for lk in looks)

    cov: Optional[List[List[float]]] = None
    chi2 = 0.0
    res_deg: List[float] = []
    for _ in range(12):
        jtj = [[0.0, 0.0], [0.0, 0.0]]
        jtr = [0.0, 0.0]
        chi2 = 0.0
        res_deg = []
        for lk in looks:
            x = r - lk.d
            if x <= 0.05:
                fit.why = f"the fit put its {edge} behind the camera"
                return fit
            q = (H - lk.h) / x
            c2 = 1.0 / (1.0 + q * q)          # cos^2 of the model angle
            dm_dr = -(H - lk.h) / (x * x) * c2
            dm_dh_edge = c2 / x
            s_e = math.radians(lk.sigma_deg(frame_sigma_deg, look_sigma_deg))
            s_h = HEIGHT_SIGMA_M * c2 / x
            s_d = ((DRIFT_SIGMA_M + DRIFT_FRAC * abs(lk.d))
                   * abs(H - lk.h) * c2 / (x * x))
            w = 1.0 / (s_e * s_e + s_h * s_h + s_d * s_d)
            res = math.radians(lk.e_deg) - math.atan(q)
            res_deg.append(math.degrees(res))
            chi2 += w * res * res
            jtj[0][0] += w * dm_dr * dm_dr
            jtj[0][1] += w * dm_dr * dm_dh_edge
            jtj[1][0] += w * dm_dr * dm_dh_edge
            jtj[1][1] += w * dm_dh_edge * dm_dh_edge
            jtr[0] += w * dm_dr * res
            jtr[1] += w * dm_dh_edge * res
        sol = _solve2(jtj, jtr)
        if sol is None:
            fit.why = f"its {edge} edge gave a degenerate fit"
            return fit
        step, cov = sol
        r += step[0]
        H += step[1]
        if not 0.3 <= r <= MAX_RANGE_M:
            fit.why = f"the fit put its {edge} {r:.1f} m away"
            return fit
        if abs(step[0]) < 1e-6 and abs(step[1]) < 1e-6:
            break
    assert cov is not None
    dof = len(looks) - 2
    k = max(1.0, chi2 / dof) if dof > 0 else 1.0
    fit.range_m = r
    fit.height_m = H
    fit.range_sigma_m = max(0.03 * r, math.sqrt(max(0.0, cov[0][0] * k)))
    fit.height_sigma_m = max(0.02, math.sqrt(max(0.0, cov[1][1] * k)))
    fit.rms_deg = math.sqrt(statistics.fmean(x * x for x in res_deg))
    fit.ok = True
    return fit


@dataclass
class Geometry:
    """
    What the probe found out about one object: which of its edges can be
    ranged from, at what height each is, and how far away it was.
    """

    top: Optional[EdgeFit] = None
    bottom: Optional[EdgeFit] = None
    use: Tuple[str, ...] = ()           # the edges that may range it
    range_m: Optional[float] = None     # at the first look
    range_sigma_m: Optional[float] = None
    deep: bool = False                  # top and bottom disagreed
    why: str = ""
    notes: List[str] = field(default_factory=list)

    @property
    def ok(self) -> bool:
        return bool(self.use)

    def fit(self, edge: str) -> Optional[EdgeFit]:
        return self.top if edge == "top" else self.bottom

    def edge_range(self, edge: str, h: float, e_deg: Optional[float],
                   frame_sigma_deg: float = EDGE_SIGMA_DEG
                   ) -> Tuple[Optional[float], float, float, str]:
        """
        One frame's horizontal range from one measured edge: (range, the
        frame's own noise, what the measured height contributes, why not).
        """
        f = self.fit(edge)
        if f is None or not f.ok or edge not in self.use \
                or f.height_m is None:
            return None, 0.0, 0.0, f"its {edge} was not measured"
        if e_deg is None:
            return None, 0.0, 0.0, f"its {edge} is out of frame"
        rise = f.height_m - h
        if edge == "top" and rise < MIN_EDGE_RISE_M:
            return None, 0.0, 0.0, (
                f"its top ({f.height_m:.2f} m) is level with the camera "
                f"({h:.2f} m) or below it")
        if edge == "bottom" and -rise < MIN_EDGE_RISE_M:
            return None, 0.0, 0.0, (
                f"its bottom ({f.height_m:.2f} m) is level with the camera "
                f"({h:.2f} m) or above it")
        if abs(e_deg) < MIN_ELEV_DEG or (e_deg > 0.0) != (rise > 0.0):
            return None, 0.0, 0.0, (
                f"its {edge} is on the wrong side of level for a height of "
                f"{f.height_m:.2f} m ({e_deg:+.1f} deg): not the same edge")
        t = math.tan(math.radians(e_deg))
        rng = rise / t
        if not 0.05 < rng <= MAX_RANGE_M:
            return None, 0.0, 0.0, f"its {edge} gives {rng:.1f} m"
        s_frame = abs(rise) * math.radians(frame_sigma_deg) \
            / max(1e-9, math.sin(math.radians(e_deg)) ** 2)
        s_geom = (f.height_sigma_m or 0.0) / abs(t)
        if self.range_m is not None:
            s_geom = math.hypot(s_geom, rng * math.radians(BIAS_DEG)
                                * abs(self.range_m - rng) * (1.0 + t * t)
                                / abs(rise))
        return rng, s_frame, s_geom, ""

    def range_from(self, h: float, top_e_deg: Optional[float],
                   bottom_e_deg: Optional[float],
                   frac: float = RANGE_FRAC
                   ) -> Tuple[Optional[float], Optional[float], str, str]:
        """
        One frame's range from whichever measured edges are in view:
        (range, sigma, edges used, why not). Two edges are averaged by
        their own errors; the unmodelled part is added once, after.
        """
        parts = []
        whys = []
        for edge, e in (("top", top_e_deg), ("bottom", bottom_e_deg)):
            if edge not in self.use:
                continue
            rng, sn, sg, why = self.edge_range(edge, h, e)
            if rng is None:
                whys.append(why)
                continue
            parts.append((edge, rng, sn * sn + sg * sg))
        if not parts:
            return None, None, "", "; ".join(whys) or "no measured edge"
        wsum = sum(1.0 / max(1e-12, v) for _, _, v in parts)
        rng = sum(r / max(1e-12, v) for _, r, v in parts) / wsum
        sigma = math.sqrt(1.0 / wsum + (frac * rng) ** 2)
        return rng, sigma, "+".join(p[0] for p in parts), ""

    def predict(self, h: float, rng: float,
                frame: Optional[Sequence[float]] = None,
                margin_deg: float = 1.0) -> Tuple[Optional[float], str]:
        """
        The sigma one frame would range this object with, from camera
        height h at horizontal range rng, if its edges are where the
        measured heights put them: (sigma, edges used) or (None, why not).
        Given the frame's own top and bottom elevations, an edge that
        would be outside them (less a margin) does not count -- which is
        how a height that loses the object before the standoff is told
        apart from one that keeps it.
        """
        es: Dict[str, Optional[float]] = {"top": None, "bottom": None}
        for edge in self.use:
            f = self.fit(edge)
            if f is None or f.height_m is None:
                continue
            e = math.degrees(math.atan2(f.height_m - h, max(0.05, rng)))
            if frame is not None and len(frame) == 2:
                if edge == "top" and e > frame[0] - margin_deg:
                    continue
                if edge == "bottom" and e < frame[1] + margin_deg:
                    continue
            es[edge] = e
        r, sigma, used, why = self.range_from(h, es["top"], es["bottom"])
        if r is None:
            return None, why or "out of frame"
        return sigma, used

    def bias_error(self, h: float, rng: float, bias_deg: float) -> float:
        """
        How far off a range from camera height h at range rng could be if
        the elevations carried a bias of bias_deg that the probe could not
        see (see BIAS_DEG): bias x distance closed since the probe /
        (edge height - camera height), for the edge in use that suffers
        least. inf if no edge in use can range from h.
        """
        if self.range_m is None:
            return float("inf")
        best = float("inf")
        for edge in self.use:
            f = self.fit(edge)
            if f is None or f.height_m is None:
                continue
            rise = f.height_m - h
            if abs(rise) < MIN_EDGE_RISE_M:
                continue
            t = rise / max(0.05, rng)
            best = min(best, rng * math.radians(bias_deg)
                       * abs(self.range_m - rng) * (1.0 + t * t)
                       / abs(rise))
        return best

    def to_log(self) -> Dict[str, Any]:
        out: Dict[str, Any] = {"use": list(self.use), "deep": self.deep}
        if self.range_m is not None:
            out["range_m"] = round(self.range_m, 3)
            out["range_sigma_m"] = round(self.range_sigma_m or 0.0, 3)
        for f in (self.top, self.bottom):
            if f is not None:
                out[f.edge] = f.to_log()
        if self.why:
            out["why"] = self.why
        if self.notes:
            out["notes"] = self.notes
        return out


def plan_next_look(top: Sequence[EdgeSample], bottom: Sequence[EdgeSample],
                   looked: Sequence[float], floor_m: float, ceiling_m: float,
                   frame: Optional[Sequence[float]] = None,
                   min_dh_m: float = MIN_DH_M) -> Optional[Tuple[float, str]]:
    """
    Where to look from next, when the looks so far do not give a fit:
    (camera height, which edge it is for), or None if no height between
    floor_m and ceiling_m can give one.

    A rough model comes from the looks so far, safe side or not: the range
    from whichever edge was seen from two heights, each edge's height from
    its samples at that range. Each edge can be used from a band of
    heights -- below its top by a margin and with the top still under the
    frame's top, above its bottom and with the bottom still above the
    frame's bottom -- and the height chosen is the end of a band furthest
    from the heights that edge has already been seen from usably. A chair
    (top 0.88 m) seen from 0.95 and 0.48 m at 2.5 m is next looked at from
    about 0.7 m: from there its top is still above the camera and the line
    it meets the floor at is still in the picture.
    """
    rough = [f for f in (fit_edge(top, "top", min_dh_m=0.05),
                         fit_edge(bottom, "bottom", min_dh_m=0.05))
             if f.ok and f.range_m is not None]
    if not rough:
        return None
    r = statistics.fmean(f.range_m for f in rough if f.range_m is not None)
    best: Optional[Tuple[float, float, str]] = None
    for edge, smp in (("top", top), ("bottom", bottom)):
        if not smp:
            continue
        H = statistics.fmean(x.h + math.tan(math.radians(x.e_deg))
                             * (r - x.d) for x in smp)
        margin = SAFE_SIDE_M + 0.03
        if edge == "top":
            lo, hi = floor_m, min(ceiling_m, H - margin)
            if frame is not None and len(frame) == 2:
                lo = max(lo, H - r * math.tan(math.radians(frame[0] - 2.0)))
        else:
            lo, hi = max(floor_m, H + margin), ceiling_m
            if frame is not None and len(frame) == 2:
                hi = min(hi, H + r * math.tan(math.radians(-frame[1] - 2.0)))
        if hi - lo < min_dh_m:
            continue
        seen = sorted({round(x.h, 2) for x in smp
                       if _safe_side(edge, H, x.h, margin)})
        for c in (lo, hi):
            if any(abs(c - h) < 0.10 for h in looked):
                continue
            gain = max((abs(c - h) for h in seen), default=0.0)
            if gain < min_dh_m:
                continue
            if best is None or gain > best[0]:
                best = (gain, c, edge)
    return (best[1], best[2]) if best else None


def _safe_side(edge: str, height: float, h: float, margin: float) -> bool:
    return (height - h >= margin) if edge == "top" else (h - height >= margin)


def fit_safe(samples: Sequence[EdgeSample], edge: str, **kw: Any) -> EdgeFit:
    """
    fit_edge, keeping only the looks taken from the edge's safe side. A
    look from the wrong side may be measuring the far side of the object,
    so it is dropped and the edge refitted from the rest; if too little is
    left, the edge is not used. A chair with a 0.88 m top looked at from
    0.95, 0.70 and 0.48 m is fitted from the last two.
    """
    f = fit_edge(samples, edge, **kw)
    for _ in range(3):
        if not f.ok or f.height_m is None:
            return f
        margin = max(SAFE_SIDE_M, 2.0 * (f.height_sigma_m or 0.0))
        bad = [lk for lk in f.looks
               if not _safe_side(edge, f.height_m, lk.h, margin)]
        if not bad:
            return f
        side = ("level with its top or above it" if edge == "top"
                else "level with its bottom or below it")
        why = (f"the camera was {side}, where the edge can be the far side "
               f"of the object ({edge} {f.height_m:.2f} m, camera at "
               f"{', '.join(f'{lk.h:.2f}' for lk in bad)} m)")
        keep = [x for x in samples
                if _safe_side(edge, f.height_m, x.h, margin)]
        if len(keep) == len(samples):
            f.ok, f.why = False, why
            return f
        samples = keep
        f = fit_edge(samples, edge, **kw)
        if not f.ok:
            f.why = f"{why}; without those looks, {f.why}"
            return f
    f.ok, f.why = False, f"its {edge} did not settle on one side of the camera"
    return f


def measure(top: Sequence[EdgeSample], bottom: Sequence[EdgeSample],
            **kw: Any) -> Geometry:
    """
    Fit whichever edges were seen at two heights from their safe side, and
    agree a range.
    """
    g = Geometry()
    if top:
        g.top = fit_safe(top, "top", **kw)
    if bottom:
        g.bottom = fit_safe(bottom, "bottom", **kw)
    for f in (g.top, g.bottom):
        # An edge of something in a room is between the floor and a little
        # over a door. One fitted outside that is not an edge of a fixed
        # object -- a box edge that flickered, or the frame's own edge --
        # and is dropped; the other edge may still be good.
        if f is not None and f.ok and f.height_m is not None \
                and not MIN_EDGE_HEIGHT_M <= f.height_m <= MAX_EDGE_HEIGHT_M:
            f.ok = False
            f.why = (f"its {f.edge} fitted {f.height_m:+.2f} m from the "
                     f"floor, which is not where an edge of anything in a "
                     f"room is")
    usable: List[EdgeFit] = [f for f in (g.top, g.bottom)
                             if f is not None and f.ok
                             and f.height_m is not None]
    if not usable:
        why = [f"{f.edge}: {f.why}" for f in (g.top, g.bottom)
               if f is not None]
        g.why = "; ".join(why) or "neither its top nor its bottom was in view"
        return g
    if len(usable) == 2:
        t, b = usable
        assert t.range_m is not None and b.range_m is not None
        st, sb = t.range_sigma_m or 0.0, b.range_sigma_m or 0.0
        gap = abs(t.range_m - b.range_m)
        if gap <= 2.0 * math.hypot(st, sb) + 0.10:
            wt, wb = 1.0 / (st * st), 1.0 / (sb * sb)
            g.range_m = (t.range_m * wt + b.range_m * wb) / (wt + wb)
            g.range_sigma_m = 1.0 / math.sqrt(wt + wb)
            g.use = ("top", "bottom")
            return g
        # Two edges a long way apart in range: an object with depth, or an
        # edge that is not what it seems. The nearer one is the one that
        # cannot put the aircraft into it.
        near = min(usable, key=lambda f: f.range_m or 0.0)
        g.deep = True
        g.notes.append(
            f"top and bottom disagree: {t.range_m:.2f} and "
            f"{b.range_m:.2f} m; using the nearer, the {near.edge}")
        usable = [near]
    f = usable[0]
    g.use = (f.edge,)
    g.range_m, g.range_sigma_m = f.range_m, f.range_sigma_m
    if not g.deep:
        other = "bottom" if f.edge == "top" else "top"
        d = derive_edge(top if other == "top" else bottom, other,
                        g.range_m or 0.0, g.range_sigma_m or 0.0,
                        kw.get("look_sigma_deg", LOOK_SIGMA_DEG))
        if d is not None:
            failed = g.fit(other)
            if failed is not None and failed.why:
                g.notes.append(f"{other} not fitted ({failed.why}); "
                               f"measured from one height instead")
            if other == "top":
                g.top = d
                g.use = ("top", f.edge)
            else:
                g.bottom = d
                g.use = (f.edge, "bottom")
    return g


def derive_edge(samples: Sequence[EdgeSample], edge: str, rng: float,
                rng_sigma: float, look_sigma_deg: float = LOOK_SIGMA_DEG
                ) -> Optional[EdgeFit]:
    """
    An edge seen from its safe side at one height only, measured at the
    range another edge has already given: H = h + tan(e) (r - d).

    Once the range is known, one look at any other edge is enough to say
    where that edge is. A chair seen from 0.95, 0.76 and 0.48 m at 3 m
    has its floor line in view from the lower two, which gives the range,
    but its 0.88 m top from below only once; with this, the top is known
    too, and it is the edge that stays in the picture all the way in.
    None if too few frames of it were taken from its safe side, or it
    lands where no edge of anything in a room is.
    """
    if not samples or rng <= 0.0:
        return None

    def height(x: EdgeSample) -> float:
        return x.h + math.tan(math.radians(x.e_deg)) * (rng - x.d)

    first = statistics.median(height(x) for x in samples)
    margin = SAFE_SIDE_M + 0.05
    safe = [x for x in samples if _safe_side(edge, first, x.h, margin)]
    if len(safe) < 3:
        return None
    H = statistics.fmean(height(x) for x in safe)
    if not MIN_EDGE_HEIGHT_M <= H <= MAX_EDGE_HEIGHT_M:
        return None
    looks = group_looks(safe)
    t = statistics.fmean(math.tan(math.radians(x.e_deg)) for x in safe)
    x_ = statistics.fmean(rng - x.d for x in safe)
    c2 = 1.0 / (1.0 + t * t)
    s_look = math.radians(min(lk.sigma_deg(look_sigma_deg=look_sigma_deg)
                              for lk in looks))
    s_h = math.sqrt((t * rng_sigma) ** 2 + (s_look * x_ / c2) ** 2
                    + HEIGHT_SIGMA_M ** 2)
    return EdgeFit(edge=edge, ok=True, range_m=rng, range_sigma_m=rng_sigma,
                   height_m=H, height_sigma_m=max(0.02, s_h), looks=looks,
                   derived=True,
                   dh_m=max(lk.h for lk in looks) - min(lk.h for lk in looks))
