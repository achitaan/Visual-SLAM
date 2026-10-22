"""One component-ablation run (arm A/M/B/C) on a local KITTI stereo sequence.

Reference poses are opened only after estimator shutdown and compact export.
Outputs are compact (no images, no full map snapshot): trajectories, a bounded
sparse sample, per-frame telemetry, run.json and evaluation.json.
"""

import time

_SCRIPT_START = time.perf_counter()
_SCRIPT_START_WALL = time.time()

import os  # noqa: E402

for _name in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_name, "1")

import argparse  # noqa: E402
import hashlib  # noqa: E402
import json  # noqa: E402
from pathlib import Path  # noqa: E402
import sys  # noqa: E402
import traceback  # noqa: E402

import cv2 as cv  # noqa: E402
import numpy as np  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from component_ablation import (  # noqa: E402
    MODES, ComponentInstrumentation, ReferenceGate, execute, write_json,
)
from kitti import load_poses_txt, validate_sequence  # noqa: E402
from shared_slam import StereoCamera  # noqa: E402
from StereoVisualOdometry import StereoVisualOdometry  # noqa: E402

_IMPORTS_DONE = time.perf_counter()
REPO = Path(__file__).resolve().parents[1]


def process_creation_wall():
    """OS process creation time (Unix seconds) where available."""
    if os.name != "nt":
        return None
    try:
        import ctypes
        from ctypes import wintypes
        creation, exited, kernel, user = (wintypes.FILETIME() for _ in range(4))
        handle = ctypes.windll.kernel32.GetCurrentProcess()
        if not ctypes.windll.kernel32.GetProcessTimes(
                handle, ctypes.byref(creation), ctypes.byref(exited),
                ctypes.byref(kernel), ctypes.byref(user)):
            return None
        ticks = (creation.dwHighDateTime << 32) | creation.dwLowDateTime
        return ticks / 1e7 - 11644473600.0
    except Exception:
        return None


def source_hashes():
    files = sorted((REPO / "src").glob("*.py")) + [
        REPO / "scripts" / "component_ablation.py", Path(__file__).resolve()]
    return {path.name: hashlib.sha256(path.read_bytes()).hexdigest() for path in files}


def check_manifest(manifest_path, sequence, left_paths, right_paths, calibration):
    """Compare the ordered catalog with the runner's precomputed input manifest."""
    manifest = json.loads(Path(manifest_path).read_text(encoding="utf-8"))
    problems = []
    if manifest.get("sequence") != sequence:
        problems.append("sequence")
    for side, paths in (("left", left_paths), ("right", right_paths)):
        expected = manifest.get(side, [])
        if [row["name"] for row in expected[: len(paths)]] != [Path(p).name for p in paths]:
            problems.append(f"{side}_names")
        elif any(Path(p).stat().st_size != row["size"] for p, row in zip(paths, expected)):
            problems.append(f"{side}_sizes")
    if hashlib.sha256(Path(calibration).read_bytes()).hexdigest() != manifest.get("calibration_sha256"):
        problems.append("calibration")
    return {"manifest_sha256": hashlib.sha256(Path(manifest_path).read_bytes()).hexdigest(),
            "content_sha256_source": "runner precomputed per-file sha256",
            "consistent": not problems, "problems": problems}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--component-mode", choices=sorted(MODES), required=True)
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--poses-root", type=Path, required=True)
    parser.add_argument("--sequence", required=True)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--max-frames", type=int)
    parser.add_argument("--expected-frames", type=int)
    parser.add_argument("--input-manifest", type=Path)
    parser.add_argument("--launch-wall", type=float, help="Runner wall clock immediately before launch")
    parser.add_argument("--opencv-threads", type=int, default=1)
    parser.add_argument("--features", type=int, default=1500)
    parser.add_argument("--stage", choices=("benchmark", "stage0_contract_smoke"), default="benchmark")
    args = parser.parse_args(argv)
    if args.output.exists():
        parser.error(f"output already exists; run IDs are never reused: {args.output}")
    if not 0 <= args.seed < 2**31:
        parser.error("--seed must be between 0 and 2147483647")
    timeline = {"script_start": _SCRIPT_START, "imports_done": _IMPORTS_DONE}
    cv.setNumThreads(args.opencv_threads)
    cv.setRNGSeed(args.seed)
    np.random.seed(args.seed)
    sequence_dir = validate_sequence(args.data_root, args.sequence, True, args.max_frames)
    vo = StereoVisualOdometry(str(sequence_dir / "image_"), str(sequence_dir / "calib.txt"), False,
                              draw_matches=False, max_frames=args.max_frames)
    camera = StereoCamera(vo.stereo, vo.Q, vo.baseline)
    instr = ComponentInstrumentation()
    slam = instr.build_slam(vo.K1, camera, args.component_mode, features=args.features)
    timeline["setup_done"] = time.perf_counter()
    left, right = vo.Images_1, vo.Images_2
    left_paths = list(left.paths)
    right_paths = list(right.paths)
    manifest = (check_manifest(args.input_manifest, args.sequence, left_paths, right_paths,
                               sequence_dir / "calib.txt")
                if args.input_manifest is not None else {"consistent": None, "problems": ["not_supplied"]})
    if args.expected_frames is not None and len(left_paths) != args.expected_frames:
        raise SystemExit(f"catalog has {len(left_paths)} frames, expected {args.expected_frames}")
    timeline["input_ready"] = time.perf_counter()
    gate = ReferenceGate(lambda: load_poses_txt(args.poses_root / f"{args.sequence}.txt"))
    meta = {
        "run_id": args.run_id,
        "stage": args.stage,
        "benchmark": args.stage == "benchmark",
        "sequence": args.sequence,
        "seed": args.seed,
        "opencv_threads": cv.getNumThreads(),
        "thread_environment": {name: os.environ.get(name) for name in
                               ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS")},
        "prefetch_frontend": False,
        "image_export": False,
        "input_manifest": manifest,
        "catalog_frames": len(left_paths),
        "calibration_identity": slam.stereo_calibration_identity,
        "frontend_identity": frontend_identity(slam, vo),
        "source_sha256": source_hashes(),
        "launch_wall": args.launch_wall,
        "process_creation_wall": process_creation_wall(),
        "script_start_wall": _SCRIPT_START_WALL,
    }
    record, evaluation = execute(
        slam, instr, mode=args.component_mode, frame_count=len(left_paths),
        load_frame=lambda i: (left[i], right[i]), output=args.output, timeline=timeline,
        run_meta=meta, reference_gate=gate, reference_count=args.expected_frames)
    ok = (record["status"] in ("completed", "completed_with_tracking_loss")
          and (args.expected_frames is None or record["frames_processed"] == args.expected_frames)
          and manifest["consistent"] is not False)
    print(json.dumps({"run_id": args.run_id, "status": record["status"],
                      "frames": record["frames_processed"], "wall_s": record["process_wall_s"],
                      "contract_ok": record["contract"]["contract_ok"]}), flush=True)
    return 0 if ok else 2


def frontend_identity(slam, vo):
    """Parameters that must be identical across arms (compared by the runner)."""
    detector = slam.detector
    sgbm = vo.stereo
    getters = {}
    for name in ("getNFeatures", "getContrastThreshold", "getEdgeThreshold", "getSigma",
                 "getNOctaveLayers"):
        if hasattr(detector, name):
            getters[f"sift_{name[3:]}"] = getattr(detector, name)()
    for name in ("getMinDisparity", "getNumDisparities", "getBlockSize", "getP1", "getP2",
                 "getDisp12MaxDiff", "getUniquenessRatio", "getSpeckleWindowSize", "getSpeckleRange",
                 "getMode", "getPreFilterCap"):
        if hasattr(sgbm, name):
            getters[f"sgbm_{name[3:]}"] = getattr(sgbm, name)()
    config = slam.config
    frontend_fields = ("features", "min_inliers", "stereo_feature_contrast_threshold",
                       "stereo_depth_policy", "stereo_verified_reference_retry",
                       "stereo_kinematic_consensus")
    payload = {**{k: (float(v) if isinstance(v, float) else v) for k, v in getters.items()},
               **{f"config_{name}": getattr(config, name) for name in frontend_fields},
               "matching_backend_requested": slam.performance.matching_backend,
               "fast_supported_rows": slam.performance.fast_supported_rows,
               "fast_texture_gate": slam.performance.fast_texture_gate,
               "calibration_identity": slam.stereo_calibration_identity}
    payload["sha256"] = hashlib.sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest()
    return payload


if __name__ == "__main__":
    try:
        sys.exit(main())
    except SystemExit:
        raise
    except Exception as error:  # record failed runs; never silently pass
        traceback.print_exc()
        try:
            parsed = argparse.ArgumentParser(add_help=False)
            parsed.add_argument("--output", type=Path)
            parsed.add_argument("--run-id")
            known, _ = parsed.parse_known_args()
            if known.output is not None:
                known.output.mkdir(parents=True, exist_ok=True)
                write_json(known.output / "failure.json", {
                    "run_id": known.run_id, "status": "failed", "error_type": type(error).__name__,
                    "error": str(error)[:2000]})
        finally:
            sys.exit(1)
