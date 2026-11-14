"""Pre-registered pass/kill scorer for the class evaluation harness.

Rule (fixed before any run; docs/class/token-model-proposal-notes.md section 5): PASS only if the
conservative token model beats the GNS-style baseline at err@10 AND in absolute energy drift at
100 balls on ALL three seed sets. Beats = strictly lower seed-set mean over scenes (a tie is not a
win). Bootstrap CIs are reported by the harness but not used here. Otherwise KILL (negative
result). If the GNS baseline has no results the verdict is INCOMPLETE, not PASS or KILL.
Both metrics are read at the 100-ball scenario (balls-100-box-100); err@10 at 4 balls is printed
as information only.

Usage: python3 scripts/score_class_pass_kill.py [--results results/class_harness/class_harness_results.json]
Exit code 0 PASS, 1 KILL, 2 INCOMPLETE.
"""
import argparse
import json
import sys

import numpy as np

SEED_SETS = [4738, 9000, 12000]
SCENARIO = "balls-100-box-100"
INFO_SCENARIO = "balls-4-box-20"


def seed_mean(scenes, model, scenario, seed, metric):
    vals = [metric(s) for s in scenes[model][scenario][str(seed)]]
    return float(np.mean(vals))


def err10(s):
    return s["err"][10]


def abs_drift(s):
    return abs((s["E_model"][100] - s["E_truth"][100]) / abs(s["E_truth"][100]))


def score(scenes, cons, gns, seeds=SEED_SETS):
    if gns not in scenes or cons not in scenes:
        return {"verdict": "INCOMPLETE", "reason": f"missing results for {gns if gns not in scenes else cons}", "rows": []}
    rows, ok = [], True
    for seed in seeds:
        row = {"seed": seed}
        for key, metric in (("err@10", err10), ("abs_energy_drift@100", abs_drift)):
            c = seed_mean(scenes, cons, SCENARIO, seed, metric)
            g = seed_mean(scenes, gns, SCENARIO, seed, metric)
            row[key] = {"cons": c, "gns": g, "cons_wins": bool(c < g)}
            ok = ok and bool(c < g)
        if INFO_SCENARIO in scenes[cons]:
            row["info_err@10_4balls"] = {"cons": seed_mean(scenes, cons, INFO_SCENARIO, seed, err10),
                                         "gns": seed_mean(scenes, gns, INFO_SCENARIO, seed, err10)}
        rows.append(row)
    return {"verdict": "PASS" if ok else "KILL", "rows": rows}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default="results/class_harness/class_harness_results.json")
    ap.add_argument("--cons", default="cons-pure-100")
    ap.add_argument("--gns", default="gns-style")
    ap.add_argument("--out", default="results/class_pass_kill_verdict.json")
    args = ap.parse_args()
    with open(args.results) as f:
        scenes = json.load(f)["scenes"]
    res = score(scenes, args.cons, args.gns)
    res.update({"cons": args.cons, "gns": args.gns, "results": args.results})
    with open(args.out, "w") as f:
        json.dump(res, f, indent=1)
    print(json.dumps(res, indent=1))
    sys.exit({"PASS": 0, "KILL": 1, "INCOMPLETE": 2}[res["verdict"]])


if __name__ == "__main__":
    main()
