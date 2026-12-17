#!/usr/bin/env python3
"""
Run this version's safety checks on a recorded flight -- a log from any
version -- and say where each would have acted.

    python3 tools/safety_replay.py LOG.jsonl [LOG ...]
        [--position-source flow|vio|gps] [--battery-cells N]

It replays, with the code that flies:

  plan       the plan validator (blind moves at something faced)
  ground     the take-off checks: battery, EKF height, EKF drift
  in flight  the arbiter's flight faults: "VisOdom: reset", "GPS Glitch"
             (GPS only), "Battery ... critical", a position that jumps
  move       each move's look-ahead along its path and the floor rising
             under it
  approach   each approach's probe agreement, its range against the
             distance flown, and a range inside the floor

Open loop: once a check has acted, the real flight went on as it did, and
so does the replay; what this version would have flown after that is not
known. Logs before 0.41.1 record no position source: --position-source
says which rules to replay with (flow when not given). The take-off point
tells nothing about the pilot's own tape; what is said here is what the
aircraft knew.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import re
import sys
from typing import Any, Dict, List, Optional, Tuple

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from drone_agent import __version__                          # noqa: E402
from drone_agent import planner as pl                        # noqa: E402
from drone_agent.config import Config, airframe_cells        # noqa: E402
from drone_agent.executor import battery_check, ground_problems  # noqa: E402
from drone_agent.perception.edge_fit import EdgeFit, Geometry  # noqa: E402
from drone_agent.safety.arbiter import Arbiter               # noqa: E402
from drone_agent.skills import build                         # noqa: E402
from drone_agent.world.state import from_log                 # noqa: E402

class _NoVehicle:
    """The arbiter wants a token; nothing is ever sent."""

    def mint_actuation_token(self) -> object:
        return object()


def load(path: str) -> List[Dict[str, Any]]:
    rows = []
    with open(path, encoding="utf-8", errors="replace") as f:
        for ln in f:
            ln = ln.strip()
            if ln:
                try:
                    rows.append(json.loads(ln))
                except ValueError:
                    pass
    return rows


def _argv_value(argv: List[str], flag: str) -> Optional[str]:
    for i, a in enumerate(argv or []):
        if a == flag and i + 1 < len(argv):
            return argv[i + 1]
        if a.startswith(flag + "="):
            return a.split("=", 1)[1]
    return None


def with_velocity(ticks: List[Dict[str, Any]]) -> None:
    """Logs before 0.41.1 carry no horizontal velocity: give each tick the
    one its neighbouring distinct samples imply, as the EKF's would be."""
    pts = []
    for i, t in enumerate(ticks):
        p = t.get("pose") or {}
        if p.get("x") is None:
            continue
        if pts and (p["x"], p["y"]) == pts[-1][1]:
            continue
        pts.append((t.get("t_sample_mono", t["t_mono"]), (p["x"], p["y"]), i))
    for k, (ts, xy, i) in enumerate(pts):
        a = pts[max(0, k - 1)]
        b = pts[min(len(pts) - 1, k + 1)]
        dt = b[0] - a[0]
        if dt <= 0:
            continue
        vx, vy = (b[1][0] - a[1][0]) / dt, (b[1][1] - a[1][1]) / dt
        j = i
        while j < len(ticks) and (j == i or (
                (ticks[j].get("pose") or {}).get("x"),
                (ticks[j].get("pose") or {}).get("y")) == xy):
            pose = ticks[j].get("pose")
            if pose is not None and pose.get("vx") is None:
                pose["vx"], pose["vy"] = vx, vy
            j += 1


def plan_check(ev: List[Dict[str, Any]]) -> List[str]:
    out = []
    for e in ev:
        if e.get("kind") != "plan" or not e.get("steps"):
            continue
        steps = [pl.Step(skill=s["skill"], params=dict(s.get("params") or {}),
                         why=s.get("why", "")) for s in e["steps"]]
        errs = pl.check_order(steps)
        out.append(("REFUSED: " + " | ".join(errs)) if errs else
                   "accepted: " + " > ".join(s.skill for s in steps))
    return out


def ground_check(cfg: Config, ticks: List[Dict[str, Any]],
                 ev: List[Dict[str, Any]]) -> List[str]:
    out = []
    gc = next((e for e in ev if e.get("kind") == "ground_checks"), None)
    if gc is not None:
        # 0.41.1 and later log the check itself: replay its summary with
        # this version's limits.
        from drone_agent.world.state import WorldState
        w = WorldState(t_mono=0.0, t_wall=0.0)
        w.battery_v = (gc.get("battery") or {}).get("v")
        b = battery_check(cfg, w)
        if b.get("cells"):
            verdict = ("REFUSES TO TAKE OFF: " + b["problem"]
                       if b.get("problem") else
                       "takes off, warning: " + b["warning"]
                       if b.get("warning") else "ok")
            out.append(f"battery {b['v']:.2f} V, {b['cell_v']:.2f} V a cell "
                       f"({b['cells']} cells): {verdict}")
        alt, drift = gc.get("alt_m") or 0.0, gc.get("drift_m") or 0.0
        probs = ground_problems(cfg, [(0.0, 0.0, alt), (drift, 0.0, alt)])
        out.append(f"EKF height on the ground {alt:+.2f} m, drift "
                   f"{drift:.2f} m (as logged): "
                   + ("REFUSES TO TAKE OFF: " + "; ".join(probs)
                      if probs else "ok"))
        return out
    first = next((t for t in ticks if (t.get("batt") or {}).get("v")), None)
    if first is not None:
        b = battery_check(cfg, from_log(first))
        if b.get("cells"):
            verdict = ("REFUSES TO TAKE OFF: " + b["problem"]
                       if b.get("problem") else
                       "takes off, warning: " + b["warning"]
                       if b.get("warning") else "ok")
            out.append(f"battery {b['v']:.2f} V, {b['cell_v']:.2f} V a cell "
                       f"({b['cells']} cells): {verdict}")
    pre = []
    for t in ticks:
        if t.get("armed"):
            break
        p = t.get("pose") or {}
        if p.get("x") is not None:
            pre.append((p["x"], p["y"], -p["z"]))
    # Logs before 0.41.1 sampled the ground only for the launch: its
    # ekf_ground_m is the EKF height with the aircraft still on the floor.
    le = next((e for e in ev if e.get("kind") == "launch_end"), None)
    if le is not None and le.get("ekf_ground_m") is not None:
        x, y = (pre[-1][0], pre[-1][1]) if pre else (0.0, 0.0)
        pre.append((x, y, le["ekf_ground_m"]))
    if pre:
        world = from_log(ticks[0]) if ticks else None
        probs = ground_problems(cfg, pre, world)
        alt = pre[-1][2]
        out.append(f"EKF height on the ground {alt:+.2f} m, {len(pre)} "
                   f"sample(s): " + ("REFUSES TO TAKE OFF: " + "; ".join(probs)
                                     if probs else "ok"))
    return out


def flight_check(cfg: Config, ticks: List[Dict[str, Any]],
                 ev: List[Dict[str, Any]], t0: float) -> List[str]:
    arb = Arbiter(_NoVehicle(), cfg)
    texts = sorted((e["t_mono"], e.get("text") or "") for e in ev
                   if e.get("kind") == "statustext")
    k = 0
    prev_t = -1e18
    seen: Dict[str, str] = {}
    for t in ticks:
        tm = t["t_mono"]
        mine = list(t.get("fc_texts") or [])
        while k < len(texts) and texts[k][0] <= tm:
            if texts[k][0] > prev_t:
                mine.append(texts[k][1])
            k += 1
        prev_t = tm
        if not t.get("armed"):
            continue
        rec = dict(t)
        rec["fc_texts"] = mine
        w = from_log(rec)
        arb._now = w.t_mono
        fault = arb.flight_fault(w)
        if fault is not None and fault[0] not in seen:
            seen[fault[0]] = f"{tm - t0:6.1f} s  {fault[0]}: {fault[1]}"
    return list(seen.values()) or ["no flight fault"]


def skill_spans(rows: List[Dict[str, Any]], name: str
                ) -> List[Tuple[Dict[str, Any], Dict[str, Any], List[Dict[str, Any]]]]:
    """(start record, result record, its ticks) for each run of a skill."""
    out = []
    cur = None
    for r in rows:
        if r.get("type") == "skill" and r.get("skill") == name:
            if r.get("phase") == "start":
                cur = [r, None, []]
            elif cur is not None:
                cur[1] = r
                out.append(tuple(cur))
                cur = None
        elif r.get("type") == "tick" and cur is not None \
                and r.get("skill") == name:
            cur[2].append(r)
    return out


def move_check(cfg: Config, rows: List[Dict[str, Any]], t0: float) -> List[str]:
    out = []
    for n, (start, res, ticks) in enumerate(skill_spans(rows, "move"), 1):
        if not ticks:
            continue
        params = {k: v for k, v in (start.get("params") or {}).items()
                  if v is not None}
        try:
            mv = build("move", cfg, **params)
        except Exception as e:  # a parameter this version does not take
            out.append(f"move #{n}: cannot be built here ({e})")
            continue
        w = from_log(ticks[0])
        pre = mv.check_preconditions(w)
        flown = (res or {}).get("status")
        if not pre.ok:
            out.append(f"move #{n} {params}: REFUSED at "
                       f"{ticks[0]['t_mono'] - t0:.1f} s: {pre.reason}"
                       f"  (it flew: {flown})")
            continue
        mv.start(w)
        last = ticks[0]["t_mono"]
        verdict = None
        for t in ticks[1:]:
            w = from_log(t)
            st = mv.tick(w, max(0.05, t["t_mono"] - last))
            last = t["t_mono"]
            if st.value != "running":
                r = mv.result(w)
                d = r.detail or {}
                tag = ("STOPS" if ("in_the_way" in d or "floor_rose_m" in d)
                       else "ends")
                verdict = (f"move #{n} {params}: {tag} at "
                           f"{t['t_mono'] - t0:.1f} s, {st.value}: "
                           f"{r.reason}  (it flew: {flown})")
                break
        out.append(verdict or f"move #{n} {params}: no check acted "
                              f"(it flew: {flown})")
    return out


def _edge(d: Optional[Dict[str, Any]]) -> Optional[EdgeFit]:
    if not d:
        return None
    return EdgeFit(d.get("edge", "top"), ok=bool(d.get("ok")),
                   why=d.get("why", ""), range_m=d.get("range_m"),
                   range_sigma_m=d.get("range_sigma_m"),
                   height_m=d.get("height_m"),
                   height_sigma_m=d.get("height_sigma_m"),
                   dh_m=d.get("dh_m", 0.0), derived=bool(d.get("derived")))


def _geometry(fit: Dict[str, Any]) -> Geometry:
    g = Geometry()
    g.top, g.bottom = _edge(fit.get("top")), _edge(fit.get("bottom"))
    g.use = tuple(fit.get("use") or ())
    g.range_m, g.range_sigma_m = fit.get("range_m"), fit.get("range_sigma_m")
    return g


def _segments(ticks: List[Dict[str, Any]], pred) -> List[Tuple[int, int]]:
    out, cur = [], None
    for i, t in enumerate(ticks):
        reason = (t.get("setpoint_requested") or {}).get("reason") or ""
        if pred(reason):
            cur = [i, i] if cur is None else [cur[0], i]
        elif cur is not None:
            out.append(tuple(cur))
            cur = None
    if cur is not None:
        out.append(tuple(cur))
    return out


def approach_check(cfg: Config, rows: List[Dict[str, Any]], t0: float,
                   vio_like: bool) -> List[str]:
    out = []
    ground = 0.0
    for r in rows:
        if r.get("type") == "event" and r.get("kind") == "launch_end":
            ground = r.get("ekf_ground_m") or 0.0
    for n, (start, res, ticks) in enumerate(skill_spans(rows, "approach"), 1):
        d = (res or {}).get("detail") or {}
        label = ((d.get("lock") or {}).get("label") or d.get("target_class")
                 or (start.get("params") or {}).get("target_class") or "person")
        standoff = (start.get("params") or {}).get("standoff_m") or 1.5
        ap = build("approach", cfg, target_class=label, standoff_m=standoff)
        said = []
        # probes, in order; a rejected one leaves the kept geometry in force
        kept = None
        for p in d.get("probe") or []:
            fit = p.get("fit") or {}
            if not fit.get("use"):
                continue
            g = _geometry(fit)
            clash = ap._probes_disagree(kept, g)
            if clash:
                said.append(f"probe {p.get('probe')} REJECTED: {clash}")
                continue
            ap._tilt_check(kept, g, {})
            kept = g
        if ap.metrics.get("camera_tilt_warning"):
            said.append("camera: " + ap.metrics["camera_tilt_warning"])
        # the ladder: the range against the distance the steps closed
        lad = d.get("ladder") or []
        meas = _segments(ticks, lambda s: s.startswith("measuring the range"))
        merged: List[Tuple[int, int]] = []
        for a, b in meas:
            if merged:
                gap = [((ticks[i].get("setpoint_requested") or {}).get("reason")
                        or "") for i in range(merged[-1][1] + 1, a)]
                if gap and all(x.startswith("turning") for x in gap):
                    merged[-1] = (a, b)
                    continue
            merged.append((a, b))
        moves = _segments(ticks, lambda s: re.match(r"move \d+/\d+", s)
                          is not None)
        closed_at, closed = [], 0.0
        for k, (a, b) in enumerate(merged):
            if k > 0:
                for (m0, m1) in moves:
                    if merged[k - 1][1] < m0 and m1 < a:
                        pa = ticks[max(0, m0 - 1)].get("pose") or {}
                        pb = ticks[min(len(ticks) - 1, m1 + 1)].get("pose") or {}
                        if pa.get("x") is None or pb.get("x") is None:
                            continue
                        yaw = math.radians(pa.get("yaw_deg") or 0.0)
                        fwd = ((pb["x"] - pa["x"]) * math.cos(yaw)
                               + (pb["y"] - pa["y"]) * math.sin(yaw))
                        ratio = 1.0
                        if not vio_like:
                            rs = []
                            for i in range(m0, m1 + 1):
                                t = ticks[i]
                                rf, pz = t.get("rngfnd_down"), (t.get("pose") or {}).get("z")
                                if rf and pz is not None and -pz - ground > 0.15 \
                                        and t.get("rngfnd_down_trusted"):
                                    rs.append(rf / (-pz - ground))
                            if rs:
                                ratio = min(cfg.skills.move_scale_max,
                                            max(cfg.skills.move_scale_min,
                                                sum(rs) / len(rs)))
                        closed += fwd * ratio
            closed_at.append(closed)
        # An approach that ended while measuring has one measurement more
        # than rungs.
        ok_rungs = len(closed_at) - 1 <= len(lad) <= len(closed_at)
        ref = None
        backed = 0.0
        acted = False
        for k, g in enumerate(lad):
            rng, sig = g.get("range_m"), g.get("sigma_m") or 0.0
            if rng is None:
                continue
            tm = (ticks[merged[k][0]]["t_mono"] - t0) if k < len(merged) else float("nan")
            margin = ap._floor_margin(rng, sig)
            if rng - margin < ap.floor_m and cfg.skills.stop_when_too_close:
                said.append(f"rung {k} at {tm:.1f} s: HOLDS AND ENDS: the "
                            f"range {rng:.2f} m (+-{sig:.2f}) is inside the "
                            f"{ap.floor_m:.1f} m floor and its margin; "
                            f"0.41.0 and before backed up from here")
                acted = True
                break
            if ok_rungs:
                c = closed_at[k]
                if ref is None or (k > 0 and lad[k - 1].get("re_probe")):
                    ref = (rng, c, sig)
                else:
                    gap = rng - (ref[0] - (c - ref[1]))
                    lim = ap.disagree_limit(ref[2], sig, c - ref[1])
                    if abs(gap) > lim and cfg.position.disagree_stop:
                        said.append(
                            f"rung {k} at {tm:.1f} s: STOPS: the range "
                            f"{rng:.2f} m is {gap:+.2f} m from what the "
                            f"steps closed ({ref[0] - (c - ref[1]):.2f} m), "
                            f"limit {lim:.2f}")
                        acted = True
                        break
                if k + 1 < len(closed_at):
                    step = closed_at[k + 1] - c
                    if step < -0.05:
                        backed += -step
                        if backed > cfg.skills.max_retreat_m + 1e-6:
                            said.append(
                                f"rung {k} at {tm:.1f} s: STOPS BACKING UP: "
                                f"{backed:.2f} m backwards, more than "
                                f"{cfg.skills.max_retreat_m:.2f} m in all")
                            acted = True
                            break
        if not ok_rungs and lad:
            said.append(f"(ladder {len(lad)} rungs against {len(closed_at)} "
                        f"measurements in the ticks: the range against the "
                        f"distance flown not replayed)")
        if not acted and lad:
            said.append("the range against the distance flown and the floor: "
                        "no check acted")
        flown = (res or {}).get("status")
        why = ((res or {}).get("reason") or "")[:90]
        out.append(f"approach #{n} ({label}, standoff {standoff}): it flew "
                   f"{flown}: {why}")
        out.extend("    " + x for x in said)
    return out


def main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("logs", nargs="+")
    ap.add_argument("--position-source", choices=("flow", "vio", "gps"),
                    default=None, help="rules to replay with when the log "
                    "does not record its source (default flow)")
    ap.add_argument("--battery-cells", type=int, default=None)
    args = ap.parse_args(argv)
    for path in args.logs:
        rows = load(path)
        if not rows:
            print(f"== {path}: empty")
            continue
        meta = rows[0]
        t0 = meta.get("t_mono", 0.0)
        ev = [r for r in rows if r.get("type") == "event"]
        ticks = [r for r in rows if r.get("type") == "tick"]
        with_velocity(ticks)
        cfg = Config()
        logged = next((e.get("resolved") for e in ev
                       if e.get("kind") == "position_source"), None)
        cfg.position.source = args.position_source or logged or "flow"
        cells = args.battery_cells or airframe_cells(
            _argv_value(meta.get("argv") or [], "--airframe"))
        if cells:
            cfg.preflight.battery_cells = cells
        print(f"== {os.path.basename(path)}  (logged by "
              f"{meta.get('drone_agent_version')}, replayed with "
              f"{__version__}, {cfg.position.source} rules)")
        print(f"   {meta.get('instruction')!r}")
        for e in ev:
            if e.get("kind") in ("flight_error", "pilot_takeover"):
                print(f"   logged    {e['kind']} at "
                      f"{e['t_mono'] - t0:.1f} s: {e.get('detail')}")
        for line in plan_check(ev):
            print("   plan      " + line)
        for line in ground_check(cfg, ticks, ev):
            print("   ground    " + line)
        for line in flight_check(cfg, ticks, ev, t0):
            print("   in flight " + line)
        for line in move_check(cfg, rows, t0):
            print("   " + line)
        for line in approach_check(cfg, rows, t0,
                                   cfg.position.source != "flow"):
            print("   " + line)
        print()
    return 0


if __name__ == "__main__":
    sys.exit(main())
