#!/usr/bin/env python3
"""
What the 0.41 probe would measure in a flight already flown: the range to
the locked target and the height of its edges, from however much the
camera height changed while it was in view.

    python tools/probe_replay.py logs/*.jsonl
    python tools/probe_replay.py old.jsonl --k1 0.147 --k2 -0.107

A 0.41 flight changes height on purpose (approach's probe), and its log
carries each box's edge elevations, so this reproduces the skill's own
fit. A flight from before 0.41 did not, but its height still wandered, and
its boxes and calibration are in the log: the elevations are recomputed
from them with the 0.41 code. Logs before 0.41 do not record the lens's
distortion terms; give them (--k1 ...) or the calibration file
(--intrinsics), or the angles near the frame's edges are off.

On 2026-12-11 17:56 the height wandered 0.81-1.03 m by itself, and that is
enough to see the person was seated 1.9 m away, not standing 7.5 m away
as the head-height range had it. Nothing here flies or changes a file.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from drone_agent import __version__                       # noqa: E402
from drone_agent.perception.edge_fit import (EdgeSample,  # noqa: E402
                                             group_looks, measure)
from drone_agent.perception.geometry import CameraIntrinsics  # noqa: E402

EDGE_TOP, EDGE_BOTTOM, EDGE_SIDE = 0.01, 0.985, 0.01


def intrinsics_for(meta: Dict[str, Any], path: Optional[str],
                   over: Dict[str, float]) -> Optional[CameraIntrinsics]:
    """The calibration the flight used: from --intrinsics if given, else
    from the log's own record of it; --k1 etc. override either."""
    if path:
        intr = CameraIntrinsics.load(path)
    else:
        cal = meta.get("calibration") or {}
        fields = {f for f in CameraIntrinsics.__dataclass_fields__}
        kw = {k: v for k, v in cal.items() if k in fields}
        if "fx" not in kw:
            return None
        intr = CameraIntrinsics(**kw)
    for k, v in over.items():
        setattr(intr, k, v)
    return intr


def locked_tracks(rows: List[Dict[str, Any]]) -> Tuple[Set[int], str]:
    """The track ids the skills of this flight acted on, and the label."""
    ids: Set[int] = set()
    label = ""
    for r in rows:
        if r.get("type") != "skill" or r.get("phase") != "result":
            continue
        d = r.get("detail") or {}
        for tid in (d.get("track_id"), (d.get("lock") or {}).get("track_id")):
            if isinstance(tid, int):
                ids.add(tid)
        label = label or d.get("target_class") \
            or (d.get("lock") or {}).get("label") or ""
    return ids, label


def samples(rows: List[Dict[str, Any]], intr: Optional[CameraIntrinsics],
            ids: Set[int], label: str, skills: Set[str]
            ) -> Tuple[List[EdgeSample], List[EdgeSample], Dict[str, Any]]:
    """Edge samples of the locked target from every tick of the chosen
    skills with a trusted rangefinder, and what was skipped and why."""
    top: List[EdgeSample] = []
    bottom: List[EdgeSample] = []
    info: Dict[str, Any] = {"ticks": 0, "frames": 0, "logged_ranges": [],
                            "recomputed": 0}
    ref: Optional[Tuple[float, float, float]] = None
    last: Optional[Tuple[Any, ...]] = None
    for t in rows:
        if t.get("type") != "tick" or t.get("skill") not in skills:
            continue
        if not t.get("rngfnd_down_trusted") or not t.get("rngfnd_down"):
            continue
        pose = t.get("pose") or {}
        info["ticks"] += 1
        for o in t.get("objects") or []:
            if o.get("label") != label or o.get("track_id") not in ids:
                continue
            box = o.get("bbox")
            if not box or len(box) != 4:
                continue
            frame = (tuple(box), o.get("age_s"))
            if frame == last:
                continue                       # the same picture again
            last = frame
            h = o.get("cam_h_m") or t["rngfnd_down"]
            te, be = o.get("top_elev_deg"), o.get("bottom_elev_deg")
            if te is None and be is None:
                if intr is None:
                    continue
                u = (box[0] + box[2]) / 2.0
                pitch = pose.get("pitch_deg") or 0.0
                te = intr.angles_level(u, box[1], pitch)[1]
                be = intr.angles_level(u, box[3], pitch)[1]
                info["recomputed"] += 1
            side = box[0] <= EDGE_SIDE or box[2] >= 1.0 - EDGE_SIDE
            if side:
                continue
            az = math.radians((pose.get("yaw_deg") or 0.0)
                              + (o.get("bearing_deg") or 0.0))
            if ref is None:
                ref = (pose.get("x") or 0.0, pose.get("y") or 0.0, az)
            ekf = -(pose.get("z") or 0.0)
            k = (t["rngfnd_down"] / ekf) if ekf > 0.2 else 1.0
            k = min(1.6, max(0.9, k))
            d = (((pose.get("x") or 0.0) - ref[0]) * math.cos(ref[2])
                 + ((pose.get("y") or 0.0) - ref[1]) * math.sin(ref[2])) * k
            info["frames"] += 1
            if box[1] > EDGE_TOP:
                top.append(EdgeSample(h, d, te))
            if box[3] < EDGE_BOTTOM:
                bottom.append(EdgeSample(h, d, be))
            if o.get("range_m") is not None:
                info["logged_ranges"].append(
                    (o["range_m"], o.get("range_source")))
    return top, bottom, info


def report(path: str, args: argparse.Namespace,
           over: Dict[str, float]) -> Dict[str, Any]:
    rows = [json.loads(line) for line in open(path) if line.strip()]
    meta = rows[0] if rows else {}
    ids, label = locked_tracks(rows)
    label = args.label or label or "person"
    intr = intrinsics_for(meta, args.intrinsics, over)
    skills = set(args.skills.split(","))
    top, bottom, info = samples(rows, intr, ids, label, skills)
    print(f"\n{Path(path).name}  (drone_agent "
          f"{meta.get('drone_agent_version', '?')})")
    print(f"  target: {label}, tracks {sorted(ids) or '-'}; "
          f"{info['frames']} frames in {info['ticks']} ticks of "
          f"{', '.join(sorted(skills))}"
          + (f"; {info['recomputed']} elevations recomputed from the boxes"
             if info["recomputed"] else ""))
    out: Dict[str, Any] = {"log": Path(path).name, "frames": info["frames"]}
    hs = [s.h for s in top + bottom]
    if not hs:
        print("  no frames of it with a trusted rangefinder")
        return out
    print(f"  camera height {min(hs):.2f}-{max(hs):.2f} m "
          f"({max(hs) - min(hs):.2f} m of baseline); "
          f"{len(group_looks(top))} looks of its top, "
          f"{len(group_looks(bottom))} of its bottom")
    g = measure(top, bottom)
    out.update({"dh_m": round(max(hs) - min(hs), 3), "fit": g.to_log()})
    for f in (g.top, g.bottom):
        if f is None:
            continue
        if f.ok:
            print(f"  {f.edge:6s}: {f.range_m:.2f} +- {f.range_sigma_m:.2f} m"
                  f", {f.edge} {f.height_m:.2f} +- {f.height_sigma_m:.2f} m "
                  f"up" + (" (one look, at the other edge's range)"
                          if f.derived else
                          f", rms {f.rms_deg:.2f} deg over {len(f.looks)} "
                          f"looks"))
        else:
            print(f"  {f.edge:6s}: no fit - {f.why}")
    if g.ok:
        print(f"  => {g.range_m:.2f} +- {g.range_sigma_m:.2f} m at the "
              f"first frame, from its {' and '.join(g.use)}"
              + ("; " + "; ".join(g.notes) if g.notes else ""))
    else:
        print(f"  => no range: {g.why}")
    if info["logged_ranges"]:
        rs = sorted(r for r, _ in info["logged_ranges"])
        srcs = sorted({str(s) for _, s in info["logged_ranges"]})
        print(f"  perception logged {rs[len(rs) // 2]:.2f} m (median; "
              f"{rs[0]:.2f}-{rs[-1]:.2f}) by {', '.join(srcs)}")
    return out


def main() -> int:
    ap = argparse.ArgumentParser(
        description=__doc__.split("\n\n")[0].strip(),
        formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("logs", nargs="+")
    ap.add_argument("--label", help="the class to follow (default: the one "
                                    "the flight's skills acted on)")
    ap.add_argument("--skills", default="face_target,approach",
                    help="whose ticks to use (default face_target,approach)")
    ap.add_argument("--intrinsics", help="calibration JSON, for a log that "
                                         "does not carry all of it")
    for k in ("k1", "k2", "k3", "k4", "tilt_up_deg"):
        ap.add_argument(f"--{k.replace('_', '-')}", type=float, dest=k,
                        help=f"override the calibration's {k}")
    ap.add_argument("--json", help="also write the results here")
    args = ap.parse_args()
    over = {k: getattr(args, k) for k in ("k1", "k2", "k3", "k4",
                                          "tilt_up_deg")
            if getattr(args, k) is not None}
    print(f"probe replay - drone_agent {__version__}")
    results = [report(p, args, over) for p in args.logs]
    if args.json:
        Path(args.json).write_text(json.dumps(results, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
