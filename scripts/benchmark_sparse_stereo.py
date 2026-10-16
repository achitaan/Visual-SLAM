"""Bounded actual-image NCC comparison; no pipeline speedup is implied.

Pass rectified actual sequence images and optional feature pixels (.npy). Without
pixels, use OpenCV image-only corner proposals, capped at 128. Run each backend
in a separate process for meaningful cold context initialization measurements.
"""

import argparse
import json
from pathlib import Path
import sys
from time import perf_counter

import cv2 as cv
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from stereo_depth import StereoSearchConfig, verify_stereo_depth_candidates
from stereo_depth_accelerated import CudaNccBackend, compare_scores, opencv_ncc_scores, prepare_search_batch


def timed(function):
    started = perf_counter()
    value = function()
    return value, (perf_counter() - started) * 1000


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--left", required=True)
    parser.add_argument("--right", required=True)
    parser.add_argument("--pixels")
    parser.add_argument("--backend", choices=("cpu", "torch", "cupy"), required=True)
    parser.add_argument("--queries", type=int, default=128)
    parser.add_argument("--repeat", type=int, default=5)
    parser.add_argument("--max-disparity", type=int, default=96)
    parser.add_argument("--minimum-disparity", type=float, default=0.)
    parser.add_argument("--upper-disparity", type=float)
    args = parser.parse_args()
    if not 1 <= args.queries <= 128 or not 1 <= args.repeat <= 20:
        parser.error("queries must be 1..128 and repeat 1..20")
    left = cv.imread(args.left, cv.IMREAD_GRAYSCALE)
    right = cv.imread(args.right, cv.IMREAD_GRAYSCALE)
    if left is None or right is None:
        parser.error("both image files must be readable")
    if args.pixels:
        pixels = np.asarray(np.load(args.pixels, allow_pickle=False), float).reshape(-1, 2)[:args.queries]
        pixel_source = str(Path(args.pixels).resolve())
    else:
        corners = cv.goodFeaturesToTrack(left, maxCorners=args.queries, qualityLevel=.01, minDistance=5)
        pixels = np.empty((0, 2)) if corners is None else corners.reshape(-1, 2)
        pixel_source = "OpenCV goodFeaturesToTrack image-only proposals"
    config = StereoSearchConfig(max_disparity=args.max_disparity)
    bounds = (args.minimum_disparity, args.upper_disparity if args.upper_disparity is not None else float(args.max_disparity))
    prepare = lambda: prepare_search_batch(left, right, pixels, config=config, disparity_bounds=bounds)
    oracle = lambda: verify_stereo_depth_candidates(left, right, pixels, config, bounds)
    batch, prep_cold_ms = timed(prepare)
    reference, cpu_scores_cold_ms = timed(lambda: opencv_ncc_scores(batch))
    (_, counters), cpu_oracle_cold_ms = timed(oracle)
    output = {"backend": args.backend, "image_shape": list(left.shape), "queries": len(pixels),
              "score_queries": len(batch.indices), "pixels_source": pixel_source,
              "left": str(Path(args.left).resolve()), "right": str(Path(args.right).resolve()),
              "opencv_version": cv.__version__, "numpy_version": np.__version__,
              "disparity_bounds": bounds, "prep_cold_ms": prep_cold_ms,
              "cpu_scores_cold_ms": cpu_scores_cold_ms, "cpu_oracle_cold_ms": cpu_oracle_cold_ms,
              "cpu_counters": counters, "accelerated_decisions": 0,
              "limitation": "forward score component only; whole-shadow includes full authoritative CPU forward/refinement/reverse work",
              "warm": []}
    if args.backend == "cpu":
        for _ in range(args.repeat):
            _, prep_ms = timed(prepare)
            _, scores_ms = timed(lambda: opencv_ncc_scores(batch))
            _, oracle_ms = timed(oracle)
            output["warm"].append({"prep_ms": prep_ms, "scores_ms": scores_ms, "cpu_oracle_ms": oracle_ms})
    else:
        try:
            cold_started = perf_counter()
            engine, init_ms = timed(lambda: CudaNccBackend(args.backend))
            cold_batch, cold_prep_ms = timed(prepare)
            scores, timing = engine.scores(cold_batch)
            _, cold_oracle_ms = timed(oracle)
            engine.synchronize()
            output["cold_whole_shadow_ms"] = (perf_counter() - cold_started) * 1000
            output["cold_shadow_prep_ms"] = cold_prep_ms
            output["cold_shadow_cpu_oracle_ms"] = cold_oracle_ms
            output["cold_scope"] = "first CUDA context and score call in this process; CPU oracle/component already measured"
            output["context_init_ms"] = init_ms
            output["cold_component"] = timing
            output["cold_score_comparison"] = compare_scores(batch, scores, reference)
            for _ in range(args.repeat):
                engine.synchronize()
                started = perf_counter()
                current, prep_ms = timed(prepare)
                scores, timing = engine.scores(current)
                _, oracle_ms = timed(oracle)
                engine.synchronize()
                output["warm"].append({"prep_ms": prep_ms, "cpu_oracle_ms": oracle_ms,
                                       "whole_shadow_ms": (perf_counter() - started) * 1000,
                                       "component": timing,
                                       "score_comparison": compare_scores(current, scores, reference)})
        except (ImportError, RuntimeError, MemoryError) as error:
            output["unavailable"] = {"type": type(error).__name__, "message": str(error)}
    print(json.dumps(output, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
