"""Serial runner for the component-ablation schedule (harness only).

The authoritative run list is the parent-owned ``schedule.json``; this runner
never edits it and never invents an order. It validates that schedule, prints
the exact commands with ``--plan`` and executes entries strictly in recorded
order. Status is written to ``runs/ledger.json`` and admission waits to
``runs/admission-log.json``. A fresh physical-disk admission precedes every
launch; floors can be raised but never lowered below the existing policy
(1.5 GiB reserve plus per-run output headroom, 2 GiB campaign logical cap).
Stage-0 smoke runs are separately labelled, written under ``stage0/`` and
excluded from benchmark results.
"""

import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import sys
import time

SCRIPTS = Path(__file__).resolve().parent
REPO = SCRIPTS.parent
ROOT = REPO.parents[1] if REPO.parent.name == ".worktrees" else REPO
CAMPAIGN = ROOT / "results" / "component-ablation-20261022"
DEFAULT_PYTHON = Path("C:/Users/Achita/.codex/worktrees/e824/VSLAM/.venv-performance-gpu/Scripts/python.exe")
FLOOR_BYTES = 1536 * 1024**2          # existing physical reserve policy
RESERVE_BYTES = 100 * 1024**2         # existing no-image per-case headroom
LOGICAL_CAP_BYTES = 2 * 1024**3       # existing campaign logical cap
SEQUENCE_FRAMES = {"07": 1101, "01": 1101, "04": 271}
ARM_MODES = {"A": "vo", "B": "local_ba", "C": "live", "M": "map_nobundle"}
COMPLETED = ("completed", "completed_with_tracking_loss")
STAGE0_FRAMES = 12


def dump(path, payload):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(payload, indent=1), encoding="utf-8")
    os.replace(temporary, path)


def load_json(path, default):
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else default


def validate_schedule(schedule):
    """Check the recorded schedule; return its runs in recorded order."""
    runs = list(schedule["runs"])
    orders = [run["order"] for run in runs]
    if orders != list(range(1, len(runs) + 1)):
        raise ValueError("schedule orders must be 1..N in list order")
    ids = [run["run_id"] for run in runs]
    if len(set(ids)) != len(ids):
        raise ValueError("duplicate run IDs")
    primary_orders = [list(order) for order in schedule["primary_orders"]]
    for run in runs:
        if run["arm"] not in ARM_MODES:
            raise ValueError(f"unknown arm {run['arm']}")
        if (run["arm"] == "M") == (run["role"] == "primary"):
            raise ValueError(f"role/arm mismatch in {run['run_id']}")
        if run["run_id"] != f"matched-{run['sequence']}-{run['arm']}-seed{run['seed']}":
            raise ValueError(f"unexpected run id {run['run_id']}")
        if SEQUENCE_FRAMES.get(run["sequence"]) != run["requested_frames"]:
            raise ValueError(f"frame count mismatch in {run['run_id']}")
    if sum(r["role"] == "primary" for r in runs) != schedule["primary_runs"]:
        raise ValueError("primary run count mismatch")
    if sum(r["role"] != "primary" for r in runs) != schedule["diagnostic_runs"]:
        raise ValueError("diagnostic run count mismatch")
    seeds = list(dict.fromkeys(run["seed"] for run in runs))
    base_sequences = None
    for block, seed in enumerate(seeds):
        block_runs = [run for run in runs if run["seed"] == seed]
        positions = [run["order"] for run in block_runs]
        if positions != list(range(positions[0], positions[0] + len(positions))):
            raise ValueError(f"seed {seed} block is not contiguous")
        sequences = list(dict.fromkeys(run["sequence"] for run in block_runs))
        if base_sequences is None:
            base_sequences = sequences
        expected = base_sequences if block % 2 == 0 else base_sequences[::-1]
        if sequences != expected:
            raise ValueError(f"seed {seed} block sequence order {sequences} != {expected}")
        for sequence in sequences:
            group = [run for run in block_runs if run["sequence"] == sequence]
            primary = [run["arm"] for run in group if run["role"] == "primary"]
            if primary != primary_orders[block % len(primary_orders)]:
                raise ValueError(f"seed {seed} sequence {sequence} arm order {primary}")
            if [run["arm"] for run in group].count("M") != 1:
                raise ValueError(f"seed {seed} sequence {sequence} needs exactly one M")
    return runs


def m_position(runs, entry):
    group = [run for run in runs if run["seed"] == entry["seed"] and run["sequence"] == entry["sequence"]]
    return [run["run_id"] for run in group].index(entry["run_id"]) + 1


def build_command(entry, settings, *, output, launch_wall=None, stage="benchmark", max_frames=None):
    frames = max_frames if max_frames is not None else entry["requested_frames"]
    command = [str(settings["python"]), "-B", "-u", str(SCRIPTS / "component_ablation_eval.py"),
               "--component-mode", ARM_MODES[entry["arm"]],
               "--data-root", str(settings["data_root"]),
               "--poses-root", str(settings["poses_root"]),
               "--sequence", entry["sequence"], "--seed", str(entry["seed"]),
               "--output", str(output), "--run-id", entry["run_id"],
               "--expected-frames", str(frames),
               "--input-manifest", str(settings["runs_dir"] / "inputs" / f"{entry['sequence']}.json"),
               "--opencv-threads", "1", "--features", "1500", "--stage", stage]
    if max_frames is not None:
        command += ["--max-frames", str(max_frames)]
    command += ["--launch-wall", "<launch-wall>" if launch_wall is None else repr(launch_wall)]
    return command


def directory_bytes(folder):
    folder = Path(folder)
    return sum(p.stat().st_size for p in folder.rglob("*") if p.is_file()) if folder.exists() else 0


def admission(target, *, floor_bytes, reserve_bytes, logical_cap_bytes, campaign_dir,
              disk_usage=shutil.disk_usage):
    probe = Path(target)
    while not probe.exists():
        probe = probe.parent
    free = int(disk_usage(probe).free)
    logical = directory_bytes(campaign_dir)
    required = int(floor_bytes) + int(reserve_bytes)
    reasons = []
    if free < required:
        reasons.append("physical_free_below_floor_plus_reserve")
    if logical + reserve_bytes > logical_cap_bytes:
        reasons.append("campaign_logical_cap")
    return {"checked_wall": time.time(), "free_bytes": free, "floor_bytes": int(floor_bytes),
            "reserve_bytes": int(reserve_bytes), "required_free_bytes": required,
            "campaign_logical_bytes": logical, "logical_cap_bytes": int(logical_cap_bytes),
            "admitted": not reasons, "reasons": reasons}


def input_manifest(data_root, sequence, destination):
    """Ordered per-file sha256 of left/right images and calibration (computed once)."""
    if destination.exists():
        return load_json(destination, None)
    sequence_dir = Path(data_root) / "sequences" / sequence

    def rows(folder):
        return [{"name": p.name, "size": p.stat().st_size,
                 "sha256": hashlib.sha256(p.read_bytes()).hexdigest()}
                for p in sorted((sequence_dir / folder).glob("*.png"))]

    payload = {"sequence": sequence, "left": rows("image_0"), "right": rows("image_1"),
               "calibration_sha256": hashlib.sha256((sequence_dir / "calib.txt").read_bytes()).hexdigest()}
    payload["ordered_catalog_sha256"] = hashlib.sha256(json.dumps(
        [payload["left"], payload["right"], payload["calibration_sha256"]]).encode()).hexdigest()
    dump(destination, payload)
    return payload


def source_hashes():
    files = sorted((REPO / "src").glob("*.py")) + sorted(SCRIPTS.glob("component_ablation*.py"))
    return {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in files}


def validate_outputs(output, frames, *, require_full):
    run = load_json(output / "run.json", {})
    evaluation = load_json(output / "evaluation.json", {})
    problems = []
    if run.get("status") not in COMPLETED:
        problems.append(f"status={run.get('status')}")
    if run.get("frames_processed") != frames:
        problems.append(f"frames={run.get('frames_processed')}")
    if not run.get("contract", {}).get("contract_ok"):
        problems.append("contract")
    if run.get("input_manifest", {}).get("consistent") is not True:
        problems.append("input_manifest")
    if require_full and evaluation.get("coverage") != "full":
        problems.append(f"coverage={evaluation.get('coverage')}")
    if evaluation.get("reference_read_after_shutdown") is not True:
        problems.append("reference_access")
    return problems, run, evaluation


def execute_entry(entry, settings, ledger_path, *, stage="benchmark", max_frames=None, out_root=None,
                  runner=None):
    ledger = load_json(ledger_path, [])
    output = (out_root or settings["runs_dir"]) / entry["run_id"]
    if any(row["run_id"] == entry["run_id"] for row in ledger) or output.exists():
        raise RuntimeError(f"run ID already recorded or output exists: {entry['run_id']}")
    input_manifest(settings["data_root"], entry["sequence"],
                   settings["runs_dir"] / "inputs" / f"{entry['sequence']}.json")
    check = admission(output.parent, floor_bytes=settings["floor_bytes"],
                      reserve_bytes=settings["reserve_bytes"],
                      logical_cap_bytes=settings["logical_cap_bytes"],
                      campaign_dir=settings["campaign_dir"],
                      disk_usage=settings.get("disk_usage", shutil.disk_usage))
    if not check["admitted"]:
        log_path = settings["runs_dir"] / "admission-log.json"
        log = load_json(log_path, [])
        log.append({"run_id": entry["run_id"], "decision": "waiting_admission", **check})
        dump(log_path, log)
        return {"run_id": entry["run_id"], "status": "waiting_admission", "admission": check}
    launch_wall = time.time()
    command = build_command(entry, settings, output=output, launch_wall=launch_wall, stage=stage,
                            max_frames=max_frames)
    frames = max_frames if max_frames is not None else entry["requested_frames"]
    before = source_hashes()
    row = {"run_id": entry["run_id"], "order": entry.get("order"), "stage": stage,
           "benchmark": stage == "benchmark", "sequence": entry["sequence"], "seed": entry["seed"],
           "arm": entry["arm"], "mode": ARM_MODES[entry["arm"]], "role": entry.get("role"),
           "requested_frames": frames, "command": command, "admission": check,
           "launch_wall": launch_wall, "status": "running", "source_sha256": before}
    ledger.append(row)
    dump(ledger_path, ledger)
    if runner is None:
        from run_development_tests import run_owned as runner
    env = dict(os.environ, OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1", MKL_NUM_THREADS="1")
    timeout = settings.get("timeout_s") or frames * 4 + 300
    result = runner(command, output.parent / f"{entry['run_id']}.log", timeout, env)
    row.update(result)
    row["ended_wall"] = time.time()
    row["source_unchanged"] = source_hashes() == before
    problems, run, evaluation = validate_outputs(output, frames, require_full=stage == "benchmark")
    if not row["source_unchanged"]:
        problems.append("source_changed")
    frontend = run.get("frontend_identity", {}).get("sha256")
    row["frontend_identity_sha256"] = frontend
    peers = {r.get("frontend_identity_sha256") for r in load_json(ledger_path, [])
             if r.get("sequence") == entry["sequence"] and r.get("status") == "completed"
             and r.get("frontend_identity_sha256")}
    if frontend is not None and peers and peers != {frontend}:
        problems.append("frontend_identity_differs_from_completed_arms")
    if result.get("exit_code") != 0 or result.get("timed_out"):
        problems.append(f"exit_code={result.get('exit_code')} timed_out={result.get('timed_out')}")
    row["problems"] = problems
    row["evaluation_status"] = run.get("status")
    row["process_wall_s"] = run.get("process_wall_s")
    row["status"] = "completed" if not problems else (
        "incomplete" if run else "failed")
    ledger = load_json(ledger_path, [])
    ledger = [row if r["run_id"] == row["run_id"] else r for r in ledger]
    dump(ledger_path, ledger)
    return row


def settings_from(args):
    floor = args.floor_bytes if args.floor_bytes is not None else FLOOR_BYTES
    reserve = args.reserve_bytes if args.reserve_bytes is not None else RESERVE_BYTES
    if floor < FLOOR_BYTES or reserve < RESERVE_BYTES:
        raise SystemExit("admission floors may be raised but never lowered below the existing policy")
    runs_dir = args.campaign_dir / "runs"
    return {"python": args.python, "data_root": args.data_root, "poses_root": args.poses_root,
            "runs_dir": runs_dir, "campaign_dir": args.campaign_dir, "floor_bytes": floor,
            "reserve_bytes": reserve, "logical_cap_bytes": LOGICAL_CAP_BYTES,
            "timeout_s": args.timeout_s}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--campaign-dir", type=Path, default=CAMPAIGN)
    parser.add_argument("--schedule", type=Path)
    parser.add_argument("--python", type=Path, default=DEFAULT_PYTHON)
    parser.add_argument("--data-root", type=Path, default=ROOT / ".datasets" / "shared-kitti")
    parser.add_argument("--poses-root", type=Path,
                        default=ROOT / "results" / "benchmark-batch" / "reference" / "poses")
    parser.add_argument("--floor-bytes", type=int)
    parser.add_argument("--reserve-bytes", type=int)
    parser.add_argument("--timeout-s", type=float)
    action = parser.add_mutually_exclusive_group(required=True)
    action.add_argument("--plan", action="store_true", help="Print exact commands and order; execute nothing")
    action.add_argument("--next", type=int, metavar="N", help="Execute the next N unrecorded entries serially")
    action.add_argument("--stage0-smoke", action="store_true",
                        help=f"Contract smoke: each arm on 04 for {STAGE0_FRAMES} frames; excluded from results")
    args = parser.parse_args(argv)
    schedule_path = args.schedule or args.campaign_dir / "schedule.json"
    runs = validate_schedule(load_json(schedule_path, None))
    settings = settings_from(args)
    ledger_path = settings["runs_dir"] / "ledger.json"
    if args.plan:
        ledger = {row["run_id"]: row["status"] for row in load_json(ledger_path, [])}
        for entry in runs:
            output = settings["runs_dir"] / entry["run_id"]
            position = (f" M-position-in-group={m_position(runs, entry)}" if entry["arm"] == "M" else "")
            print(f"#{entry['order']:02d} {entry['run_id']} role={entry['role']} "
                  f"mode={ARM_MODES[entry['arm']]}{position} ledger={ledger.get(entry['run_id'], 'unrecorded')}")
            print("    " + " ".join(build_command(entry, settings, output=output)))
        print(f"admission: free >= {settings['floor_bytes']} + {settings['reserve_bytes']} bytes "
              f"(checked fresh before each run); campaign logical cap {LOGICAL_CAP_BYTES} bytes")
        return 0
    if args.stage0_smoke:
        stage_dir = args.campaign_dir / "stage0"
        stage_ledger = stage_dir / "ledger.json"
        existing = {row["run_id"] for row in load_json(stage_ledger, [])}
        serial = 1
        while any(f"stage0-smoke-04-{arm}-{serial:03d}" in existing for arm in ARM_MODES):
            serial += 1
        for arm in ("A", "B", "C", "M"):
            entry = {"run_id": f"stage0-smoke-04-{arm}-{serial:03d}", "sequence": "04", "seed": 0,
                     "arm": arm, "role": "stage0_contract_smoke", "requested_frames": STAGE0_FRAMES}
            row = execute_entry(entry, settings, stage_ledger, stage="stage0_contract_smoke",
                                max_frames=STAGE0_FRAMES, out_root=stage_dir)
            print(json.dumps({k: row.get(k) for k in ("run_id", "status", "problems")}), flush=True)
            if row["status"] != "completed":
                return 3 if row["status"] == "waiting_admission" else 1
        return 0
    recorded = {row["run_id"]: row for row in load_json(ledger_path, [])}
    pending = [entry for entry in runs if entry["run_id"] not in recorded]
    blocked = [entry["run_id"] for entry in runs
               if entry["run_id"] in recorded and recorded[entry["run_id"]]["status"] != "completed"]
    if blocked:
        print(f"incomplete runs are preserved and block automatic continuation: {blocked}", flush=True)
        return 1
    for entry in pending[: args.next]:
        row = execute_entry(entry, settings, ledger_path)
        print(json.dumps({k: row.get(k) for k in ("run_id", "status", "problems", "process_wall_s")}),
              flush=True)
        if row["status"] != "completed":
            return 3 if row["status"] == "waiting_admission" else 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
