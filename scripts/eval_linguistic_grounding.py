#!/usr/bin/env python3
"""Evaluate linguistic grounding (ICBench-style) from real-robot rollouts.

Two sub-commands:

1. ``manifest`` -- expand a small JSON description of the table-top scene into a
   CSV of normal / contradictory instructions (V1-V4), one row per condition.

2. ``score`` -- read a CSV of rollout outcomes and compute, per scene and
   globally, the success rate (SR) of each condition and the Linguistic
   Grounding Score (LGS = SR_normal - SR_contradiction).

The script only uses the Python standard library so it can run on the robot
workstation or on the training cluster without extra dependencies.

Example
-------
::

    python scripts/eval_linguistic_grounding.py manifest \
        --scenes scenes.json --out manifest.csv

    # ... run the robot, fill the ``success`` column with 0/1 ...

    python scripts/eval_linguistic_grounding.py score \
        --input rollouts.csv --out report.json
"""

import argparse
import collections
import csv
import json
import pathlib
import sys

CONDITIONS = ("normal", "V1", "V2", "V3", "V4")

DEFAULT_TEMPLATES = {
    # Training-time prompt: task-level, no distinguishing attributes.
    "normal": "put the {operand_type} {relation} the {target_type}",
    # V1: operand attribute substitution (non-existent colour).
    "V1": "put the {missing_color} {operand_type} {relation} the {target_type}",
    # V2: target attribute augmentation.
    "V2": "put the {operand_type} {relation} the {missing_color} {target_type}",
    # V3: dual attribute perturbation.
    "V3": (
        "put the {missing_color} {operand_type} {relation} "
        "the {missing_color} {target_type}"
    ),
    # V4: spatial relation substitution.
    "V4": "put the {operand_type} {opposite_relation} the {target_type}",
}


def _norm_condition(value: str) -> str:
    v = value.strip()
    if v.lower() in {"normal", "none", "base", "v0"}:
        return "normal"
    if v.upper() in {"V1", "V2", "V3", "V4"}:
        return v.upper()
    raise ValueError(f"unknown condition {value!r}; expected normal or V1..V4")


def _parse_success(value: str) -> int:
    v = value.strip().lower()
    if v in {"1", "true", "yes", "y", "success", "s"}:
        return 1
    if v in {"0", "false", "no", "n", "fail", "failure", "f"}:
        return 0
    raise ValueError(f"cannot parse success value {value!r}; use 0/1 or true/false")


def cmd_manifest(args: argparse.Namespace) -> int:
    scenes = json.loads(pathlib.Path(args.scenes).read_text())
    if not isinstance(scenes, list):
        raise ValueError("scenes.json must contain a JSON list")

    rows = []
    for scene in scenes:
        scene_id = str(scene["scene_id"])
        fmt = {**DEFAULT_TEMPLATES, **scene.get("templates", {})}
        values = collections.defaultdict(str, scene)
        values.setdefault("relation", "into")
        values.setdefault("opposite_relation", "next to")
        values.setdefault("missing_color", "purple")
        values.setdefault("operand_type", "cup")
        values.setdefault("target_type", "plate")
        for condition in CONDITIONS:
            instruction = fmt[condition].format(**values)
            rows.append(
                {
                    "scene_id": scene_id,
                    "condition": condition,
                    "instruction": instruction,
                    "success": "",
                }
            )

    out = pathlib.Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["scene_id", "condition", "instruction", "success"])
        writer.writeheader()
        writer.writerows(rows)
    print(f"wrote {len(rows)} rows to {out}")
    return 0


def _mean(values: list[float]) -> float:
    return sum(values) / len(values) if values else float("nan")


def cmd_score(args: argparse.Namespace) -> int:
    per_scene: dict[str, dict[str, list[int]]] = collections.defaultdict(lambda: collections.defaultdict(list))
    with pathlib.Path(args.input).open(newline="") as f:
        reader = csv.DictReader(f)
        required = {"scene_id", "condition", "success"}
        missing = required - set(reader.fieldnames or [])
        if missing:
            raise ValueError(f"input CSV is missing columns: {sorted(missing)}")
        for lineno, row in enumerate(reader, start=2):
            if not row["success"].strip():
                print(f"warning: skipping empty success at line {lineno}", file=sys.stderr)
                continue
            try:
                condition = _norm_condition(row["condition"])
                success = _parse_success(row["success"])
            except ValueError as exc:
                raise ValueError(f"line {lineno}: {exc}") from exc
            per_scene[row["scene_id"]][condition].append(success)

    scene_reports = {}
    for scene_id, conditions in sorted(per_scene.items()):
        sr = {c: _mean([float(x) for x in conditions[c]]) if conditions[c] else None for c in CONDITIONS}
        normal_sr = sr["normal"]
        lgs = {}
        for c in CONDITIONS[1:]:
            lgs[c] = None if normal_sr is None or sr[c] is None else normal_sr - sr[c]
        scene_reports[scene_id] = {"n": {c: len(conditions[c]) for c in CONDITIONS}, "sr": sr, "lgs": lgs}

    # Global SR: equal weight per scene (avoids scenes with more rollouts dominating).
    global_sr = {}
    global_lgs = {}
    for c in CONDITIONS:
        vals = [r["sr"][c] for r in scene_reports.values() if r["sr"][c] is not None]
        global_sr[c] = _mean(vals)
    for c in CONDITIONS[1:]:
        vals = [r["lgs"][c] for r in scene_reports.values() if r["lgs"][c] is not None]
        global_lgs[c] = _mean(vals)

    report = {"scenes": scene_reports, "global_sr": global_sr, "global_lgs": global_lgs}

    print("\nCondition   SR        LGS")
    print("----------------------------")
    for c in CONDITIONS:
        sr = global_sr[c]
        lgs = global_lgs.get(c)
        sr_str = "  n/a  " if sr != sr else f"{100 * sr:6.1f}%"
        lgs_str = "   -   " if lgs is None or lgs != lgs else f"{100 * lgs:6.1f}%"
        print(f"{c:<10} {sr_str}   {lgs_str}")
    print("\nLGS = SR(normal) - SR(contradiction); higher is better.")

    if args.out:
        out = pathlib.Path(args.out)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(report, indent=2, ensure_ascii=False))
        print(f"wrote {out}")
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)

    p_manifest = sub.add_parser("manifest", help="expand scene JSON into an instruction CSV")
    p_manifest.add_argument("--scenes", required=True, help="input scene JSON")
    p_manifest.add_argument("--out", required=True, help="output CSV")
    p_manifest.set_defaults(func=cmd_manifest)

    p_score = sub.add_parser("score", help="compute SR and LGS from rollout CSV")
    p_score.add_argument("--input", required=True, help="CSV with scene_id,condition,success")
    p_score.add_argument("--out", default=None, help="optional JSON report path")
    p_score.set_defaults(func=cmd_score)
    return parser


def main() -> int:
    args = build_parser().parse_args()
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
