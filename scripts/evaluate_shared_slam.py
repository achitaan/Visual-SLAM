"""Evaluate shared SLAM; reference files are opened only after estimator shutdown."""

import os

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")
import argparse
from pathlib import Path
import sys
import time
import json
from collections import Counter
from contextlib import ExitStack
import tempfile
import zipfile
import re
import atexit
import hashlib
import shutil
import numpy as np
import cv2 as cv
from scipy.spatial.transform import Rotation

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from shared_slam import SharedSlam, StereoCamera, MappingConfig, validate_feature_budget
from StereoVisualOdometry import StereoVisualOdometry
from VisualOdometry import VisualOdometry
from kitti import load_poses_txt, validate_sequence
from reconstruction import export_run
from metrics import evaluate_trajectory
from benchmark_telemetry import SnapshotWriter, snapshot_target
from test_budget import Budget, write_json
from feature_cache import FeatureCache, extraction_signature
from performance import PerformanceConfig


def peak_memory_mb():
    if os.name != "nt":
        import resource

        return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (
            1024 if sys.platform != "darwin" else 1024**2
        )
    import ctypes
    from ctypes import wintypes

    class Counters(ctypes.Structure):
        _fields_ = [("cb", wintypes.DWORD), ("faults", wintypes.DWORD)] + [
            (n, ctypes.c_size_t)
            for n in [
                "peak",
                "working",
                "peak_paged",
                "paged",
                "peak_nonpaged",
                "nonpaged",
                "pagefile",
                "peak_pagefile",
            ]
        ]

    counters = Counters()
    counters.cb = ctypes.sizeof(counters)
    process = ctypes.windll.kernel32.GetCurrentProcess()
    ctypes.windll.psapi.GetProcessMemoryInfo(
        ctypes.c_void_p(process), ctypes.byref(counters), counters.cb
    )
    return counters.peak / 1024**2


def export_reserve_bytes(state, minimum_mb):
    """Conservative room for observations, keyframe images and finite map exports."""
    observations = sum(len(point.observations) for point in state.landmarks.values())
    return (
        int(minimum_mb * 1024**2)
        + len(state.keyframes) * 1024**2
        + observations * 512
        + len(state.landmarks) * 256
    )


def _mapping_config_from_args(args):
    return MappingConfig(features=args.features, bundle_enabled=not args.disable_bundle,
        loop_mode=args.loop_mode, stereo_depth_policy=args.stereo_depth_policy,
        stereo_pose_arbitration=args.stereo_pose_arbitration,
        stereo_verified_reference_retry=getattr(args, "stereo_verified_reference_retry", False),
        stereo_kinematic_consensus=getattr(args, "stereo_kinematic_consensus", False),
        **({"stereo_loss_bridge": True} if getattr(args, "stereo_loss_bridge", False) else {}),
        **({} if getattr(args, "stereo_kinematic_policy", None) is None else
           {"stereo_kinematic_policy": args.stereo_kinematic_policy}),
        stereo_arbitration_paired_z=getattr(args, "stereo_arbitration_paired_z", None),
        stereo_descriptor_association_retry=getattr(
            args, 'stereo_descriptor_association_retry', False),
        stereo_physical_match_pool=args.stereo_physical_match_pool,
        stereo_raw_reference_retry=args.stereo_raw_reference_retry,
        stereo_owned_image_bundle=args.stereo_owned_image_bundle,
        stereo_source_history_bundle=args.stereo_source_history_bundle,
        stereo_retained_source_observations=args.stereo_retained_source_observations,
        stereo_mapping_observation_retention=getattr(
            args, 'stereo_mapping_observation_retention', False),
        stereo_two_view_refinement=getattr(args, 'stereo_two_view_refinement', False),
        stereo_two_view_solver=getattr(args, 'stereo_two_view_solver', 'sparse_lsmr'),
        stereo_map_depth_policy=getattr(args, 'stereo_map_depth_policy', 'inherit'),
        stereo_map_frontend_seed_fallback=getattr(
            args, 'stereo_map_frontend_seed_fallback', False),
        bundle_solver_accuracy=args.bundle_solver_accuracy,
        bundle_linear_solver=getattr(args, 'bundle_linear_solver', 'lsmr'),
        bundle_landmark_policy=getattr(args, 'bundle_landmark_policy', 'bounded_fixed'),
        bundle_jacobian=getattr(args, 'bundle_jacobian', 'finite_difference'),
        bundle_selection=getattr(args, 'bundle_selection', 'recent'),
        bundle_max_residual_rows=getattr(args, 'bundle_max_residual_rows', 6000),
        bundle_execution=getattr(args, 'bundle_execution', 'synchronous'),
        stereo_bundle_gauge_mode=getattr(args, 'stereo_bundle_gauge_mode', 'veto'),
        stereo_bundle_holdout_guard=getattr(args, 'stereo_bundle_holdout_guard', False))


def main():
    invocation_started = time.perf_counter()
    evaluator_source = Path(__file__).read_bytes()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", choices=["kitti", "tum", "euroc"], default="kitti")
    parser.add_argument("--seed", type=int, default=0,
                        help="OpenCV/NumPy random seed for paired reproducibility")
    parser.add_argument("--data-root", type=Path)
    parser.add_argument(
        "--remote",
        action="store_true",
        help="Stream KITTI images from its official archive through bounded caches",
    )
    parser.add_argument("--poses-root", type=Path)
    parser.add_argument("--sequence", default="04")
    parser.add_argument("--stereo", action="store_true")
    parser.add_argument("--max-frames", type=int)
    parser.add_argument("--features", type=int, default=1500,
                        help="Requested SIFT feature budget (1Ã¢â‚¬â€œ10000; default 1500)")
    parser.add_argument("--max-wall-seconds", type=float)
    parser.add_argument("--stop-file", type=Path)
    parser.add_argument("--disable-bundle", action="store_true")
    parser.add_argument("--loop-mode", choices=["off", "live", "offline"], default="live")
    parser.add_argument("--feature-cache", type=Path, help="Optional diagnostic cache; excludes timings from official performance claims")
    parser.add_argument('--fast-supported-rows', action='store_true', help='Skip redundant singleton geometry comparisons')
    parser.add_argument('--diagnostic-first-ba-perturbation-m', type=float,
                        help='DIAGNOSTIC ONLY: shift the newest keyframe of the first committed bundle correction by this many metres')
    parser.add_argument('--fast-texture-gate', action='store_true',
                        help='Certified double-precision stereo texture gate with exact float32 fallback near threshold')
    parser.add_argument('--prefetch-frontend', action='store_true', help='Prepare one following frame with private OpenCV objects')
    parser.add_argument('--compact-ownership', action='store_true', help='Use equivalent scalar ownership claims')
    parser.add_argument('--matching-backend', choices=['cpu', 'cuda', 'auto'], default='cpu')
    parser.add_argument('--stereo-depth-policy', choices=['supported', 'verified_fallback', 'verified_all'], default='supported')
    parser.add_argument('--stereo-map-depth-policy', choices=['inherit', 'verified'], default='inherit',
                        help='Map geometry source only; verified uses full-range right-image correspondences')
    parser.add_argument('--stereo-map-frontend-seed-fallback', action='store_true',
                        help='Use valid current-frame frontend XYZ as a left-only seed when verified map stereo abstains')
    parser.add_argument('--stereo-kinematic-consensus', action='store_true',
                        help='Opt-in: when a stereo/map PnP consensus departs >0.5 m from constant motion, '
                             'try one prior-free consensus on the remaining rows (dynamic-object lock check)')
    parser.add_argument('--stereo-kinematic-policy', choices=('alternative', 'persistent_reject', 'persistent_prior', 'persistent_prior_minority'),
                        help='persistent_reject: keep the plausible velocity under a 1 g bound and reject '
                             'implausible map poses that have no plausible alternative')
    parser.add_argument('--stereo-loss-bridge', action='store_true',
                        help='Opt-in: after all recovery fails, dead-reckon up to 30 frames and retry reverse-verified frame-to-frame stereo (its own measurement always uses the kinematic minority waiver)')
    parser.add_argument('--stereo-arbitration-paired-z', type=float,
                        help='Opt-in: require a paired z-test improvement on reserved rows before replacing the map pose')
    parser.add_argument('--stereo-verified-reference-retry', action='store_true',
                        help='Retry only unverified one-way full-pool proposals with independently reverse-verified appearance geometry')
    parser.add_argument('--stereo-pose-arbitration', action='store_true',
                        help='Use reserved raw stereo observations to arbitrate map and independent poses')
    parser.add_argument('--stereo-descriptor-association-retry', action='store_true',
                        help='Experimentally retry map links from original descriptors at a selected reserved stereo pose')
    parser.add_argument('--stereo-two-view-refinement', action='store_true',
                        help='Opt in to capped full-XYZ two-view stereo training refinement before unchanged holdout arbitration')
    parser.add_argument('--stereo-two-view-solver', choices=['sparse_lsmr', 'dense_exact'],
                        default='sparse_lsmr',
                        help='Linear solver for the opt-in two-view training refinement')
    parser.add_argument('--stereo-physical-match-pool', action='store_true',
                        help='Use strict physical stereo match groups for reserved fit and holdout pools')
    parser.add_argument('--stereo-raw-reference-retry', action='store_true',
                        help='Retry failed configured stereo references with guarded raw-supported geometry')
    parser.add_argument('--stereo-owned-image-bundle', action='store_true',
                        help='Opt in to factors from selected reserved stereo training observations')
    parser.add_argument('--stereo-source-history-bundle', action='store_true',
                        help='Experiment with accepted source-frame left observations in owned stereo bundle adjustment')
    parser.add_argument('--stereo-retained-source-observations', action='store_true',
                        help='Retain source-image constraints using the existing anchored camera model')
    parser.add_argument('--stereo-mapping-observation-retention', action='store_true',
                        help='Retain individually validated map observations after an independent stereo pose fails only spatial coverage')
    parser.add_argument('--bundle-solver-accuracy', choices=['default', 'precise'], default='default',
                        help='Default keeps current policy; precise applies tight LSMR tolerances to all bundle solves')
    parser.add_argument('--bundle-landmark-policy', choices=['bounded_fixed', 'joint_tracks'],
                        default='bounded_fixed',
                        help='Experimental joint tracks optimize capped-out landmark XYZ using their existing image observations')
    parser.add_argument('--bundle-linear-solver', choices=['lsmr', 'schur'], default='lsmr',
                        help='Experimental damped point-block inner solve; precise image-only bundle required')
    parser.add_argument('--bundle-jacobian', choices=['finite_difference', 'analytic'], default='finite_difference')
    parser.add_argument('--bundle-selection', choices=['recent', 'recent_budgeted', 'connected'], default='recent')
    parser.add_argument('--bundle-max-residual-rows', type=int, default=6000)
    parser.add_argument('--bundle-execution', choices=['synchronous', 'snapshot', 'background'], default='synchronous')
    parser.add_argument('--stereo-bundle-gauge-mode', choices=['veto', 'canonical_two_bridge'], default='veto',
                        help='Experimental finite gauge convention for certified two-bridge stereo graphs')
    parser.add_argument('--stereo-bundle-holdout-guard', action='store_true',
                        help='Experimentally validate original stereo bundle corrections on reserved image evidence')
    parser.add_argument('--retrieval', choices=['current', 'indexed', 'exhaustive'], default='current')
    parser.add_argument('--no-cpu-optimizations', action='store_true')
    parser.add_argument('--profile', type=Path, help='Optional detailed stage timings; official timing replays should omit this')
    parser.add_argument('--bundle-diagnostics-dir', type=Path,
                        help='Owned run-output folder for selected bundle adjustment snapshots')
    parser.add_argument('--bundle-diagnostics-frames', type=int, nargs='+',
                        help='Frame IDs to capture when bundle adjustment runs')
    parser.add_argument('--tracking-diagnostics-dir', type=Path,
                        help='Owned run-output folder for bounded tracking evidence traces')
    parser.add_argument('--tracking-diagnostics-frames', type=int, nargs='+',
                        help='Distinct nonnegative frame IDs to trace (maximum seven)')
    parser.add_argument('--opencv-threads', type=int, default=1)
    parser.add_argument('--no-export-images', action='store_true', help='Retain original dataset inputs without copying keyframe PNGs into the result')
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--telemetry-file",
        type=Path,
        help="Optional display snapshot; no estimator or reference inputs",
    )
    parser.add_argument(
        "--min-free-mb",
        type=int,
        default=512,
        help="Keep this much free space in addition to estimated export size",
    )
    args = parser.parse_args()
    if args.prefetch_frontend and args.feature_cache:
        parser.error('--prefetch-frontend cannot be combined with --feature-cache')
    if args.prefetch_frontend and args.loop_mode != 'off':
        parser.error('--prefetch-frontend currently requires --loop-mode off')
    if not 0 <= args.seed < 2**31:
        parser.error('--seed must be between 0 and 2147483647')
    try:
        args.features = validate_feature_budget(args.features)
    except ValueError as error:
        parser.error(str(error))
    if args.stereo_verified_reference_retry and not args.stereo:
        parser.error('--stereo-verified-reference-retry requires --stereo')
    if args.stereo_kinematic_consensus and not args.stereo:
        parser.error('--stereo-kinematic-consensus requires --stereo')
    if (getattr(args, 'diagnostic_first_ba_perturbation_m', None) is not None
            and getattr(args, 'bundle_execution', 'synchronous') != 'synchronous'):
        parser.error('--diagnostic-first-ba-perturbation-m requires synchronous bundle execution')
    if args.stereo_arbitration_paired_z is not None and not args.stereo_pose_arbitration:
        parser.error('--stereo-arbitration-paired-z requires --stereo-pose-arbitration')
    if not args.stereo and args.stereo_depth_policy != 'supported':
        parser.error('--stereo-depth-policy verification requires --stereo')
    if not args.stereo and args.stereo_map_depth_policy != 'inherit':
        parser.error('--stereo-map-depth-policy verified requires --stereo')
    if args.stereo_map_frontend_seed_fallback and not (
            args.stereo and args.stereo_map_depth_policy == 'verified'):
        parser.error('--stereo-map-frontend-seed-fallback requires --stereo --stereo-map-depth-policy verified')
    if args.stereo_bundle_holdout_guard and (
            not args.stereo or not args.stereo_pose_arbitration or args.disable_bundle
            or args.stereo_owned_image_bundle or args.stereo_source_history_bundle
            or args.stereo_retained_source_observations or args.stereo_bundle_gauge_mode != 'veto'):
        parser.error('--stereo-bundle-holdout-guard requires original enabled stereo bundle adjustment and pose arbitration')
    if args.bundle_landmark_policy == 'joint_tracks' and (
            not args.stereo or args.disable_bundle or args.stereo_owned_image_bundle
            or args.stereo_source_history_bundle or args.stereo_retained_source_observations
            or args.stereo_bundle_gauge_mode != 'veto'):
        parser.error('--bundle-landmark-policy joint_tracks requires original enabled stereo image bundle and veto gauge mode')
    if args.stereo_pose_arbitration and not args.stereo:
        parser.error('--stereo-pose-arbitration requires --stereo')
    if args.stereo_descriptor_association_retry and not (
            args.stereo and args.stereo_pose_arbitration):
        parser.error('--stereo-descriptor-association-retry requires --stereo --stereo-pose-arbitration')
    if args.stereo_two_view_refinement and not (
            args.stereo and args.stereo_pose_arbitration):
        parser.error('--stereo-two-view-refinement requires --stereo --stereo-pose-arbitration')
    if args.stereo_two_view_solver != 'sparse_lsmr' and not args.stereo_two_view_refinement:
        parser.error('--stereo-two-view-solver dense_exact requires --stereo-two-view-refinement')
    if args.stereo_physical_match_pool and not (args.stereo and args.stereo_pose_arbitration):
        parser.error('--stereo-physical-match-pool requires --stereo --stereo-pose-arbitration')
    if args.stereo_raw_reference_retry and not args.stereo:
        parser.error('--stereo-raw-reference-retry requires --stereo')
    if args.stereo_owned_image_bundle and not (args.stereo and args.stereo_pose_arbitration):
        parser.error('--stereo-owned-image-bundle requires --stereo --stereo-pose-arbitration')
    if args.stereo_source_history_bundle and not args.stereo_owned_image_bundle:
        parser.error('--stereo-source-history-bundle requires --stereo-owned-image-bundle')
    if args.stereo_retained_source_observations and not args.stereo_source_history_bundle:
        parser.error('--stereo-retained-source-observations requires --stereo-source-history-bundle')
    if args.stereo_mapping_observation_retention and not (
            args.stereo and (args.stereo_pose_arbitration or args.stereo_raw_reference_retry)):
        parser.error('--stereo-mapping-observation-retention requires --stereo and an independent stereo reference path')
    if args.stereo_bundle_gauge_mode != 'veto' and not args.stereo:
        parser.error('--stereo-bundle-gauge-mode canonical_two_bridge requires --stereo')
    if (args.bundle_diagnostics_dir is None) != (args.bundle_diagnostics_frames is None):
        parser.error('--bundle-diagnostics-dir and --bundle-diagnostics-frames must be supplied together')
    if args.bundle_diagnostics_frames is not None:
        if any(frame < 0 for frame in args.bundle_diagnostics_frames):
            parser.error('--bundle-diagnostics-frames must contain nonnegative frame IDs')
        if len(set(args.bundle_diagnostics_frames)) != len(args.bundle_diagnostics_frames):
            parser.error('--bundle-diagnostics-frames must not contain duplicates')
        output_dir = args.output.resolve()
        diagnostic_dir = args.bundle_diagnostics_dir.resolve()
        if not diagnostic_dir.is_relative_to(output_dir):
            parser.error('--bundle-diagnostics-dir must be inside the run output directory')
    if (args.tracking_diagnostics_dir is None) != (args.tracking_diagnostics_frames is None):
        parser.error('--tracking-diagnostics-dir and --tracking-diagnostics-frames must be supplied together')
    if args.tracking_diagnostics_frames is not None:
        frames = args.tracking_diagnostics_frames
        if any(frame < 0 for frame in frames):
            parser.error('--tracking-diagnostics-frames must contain nonnegative frame IDs')
        if len(set(frames)) != len(frames):
            parser.error('--tracking-diagnostics-frames must not contain duplicates')
        if len(frames) > 7:
            parser.error('--tracking-diagnostics-frames supports a max 7 selected frames')
        output_dir = args.output.resolve()
        diagnostic_dir = args.tracking_diagnostics_dir.resolve()
        if not diagnostic_dir.is_relative_to(output_dir):
            parser.error('--tracking-diagnostics-dir must be inside the run output directory')
    if args.opencv_threads < 1:
        parser.error('--opencv-threads must be positive')
    cv.setNumThreads(args.opencv_threads)
    if args.max_wall_seconds is not None and args.max_wall_seconds <= 0:
        parser.error("--max-wall-seconds must be positive")
    budget = Budget(args.max_wall_seconds)
    budget.started -= time.perf_counter() - invocation_started
    if args.min_free_mb < 128:
        parser.error("--min-free-mb must be at least 128")
    if args.max_frames is not None and args.max_frames < 2:
        parser.error("--max-frames must be at least 2")
    if args.remote and not re.fullmatch(r"(0[0-9]|1[0-9]|2[01])", args.sequence):
        parser.error("KITTI sequence must be 00Ã¢â‚¬â€œ21")
    if args.remote and args.dataset != "kitti":
        parser.error("--remote supports KITTI only")
    if args.dataset == 'euroc' and not args.stereo:
        parser.error('EuRoC evaluation currently requires calibrated stereo input')
    if not args.remote and args.data_root is None:
        parser.error("--data-root is required for local input")
    resources = ExitStack()
    atexit.register(resources.close)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    if shutil.disk_usage(args.output.parent).free < (args.min_free_mb + 256) * 1024**2:
        raise OSError(
            "Insufficient space to start: free space must cover the export reserve"
        )
    cv.setRNGSeed(args.seed)
    np.random.seed(args.seed)
    times = None
    euroc_manifest = None
    if args.dataset in ("kitti", "euroc"):
        sources = None
        if args.remote:
            from download_kitti_sequence import RangeFile, URL
            from run_kitti_stream import RemoteImages

            remote = resources.enter_context(RangeFile(URL))
            archive = resources.enter_context(zipfile.ZipFile(remote))
            prefix = f"dataset/sequences/{args.sequence}/"
            cameras = range(2 if args.stereo else 1)
            catalogs = [
                sorted(
                    (
                        e
                        for e in archive.infolist()
                        if re.fullmatch(
                            prefix + rf"image_{camera}/[0-9]{{6}}\.png", e.filename
                        )
                    ),
                    key=lambda e: e.filename,
                )
                for camera in cameras
            ]
            if not catalogs[0] or any(len(c) != len(catalogs[0]) for c in catalogs):
                raise ValueError("Invalid image catalog")
            count = min(args.max_frames or len(catalogs[0]), len(catalogs[0]))
            # KITTI ZIP members are shuffled physically. Fetch each selected
            # member, rather than downloading unrelated multi-megabyte blocks.
            sources = [RemoteImages(archive, c[:count]) for c in catalogs]
            seq = Path(
                resources.enter_context(
                    tempfile.TemporaryDirectory(
                        prefix="shared-kitti-", dir=args.output.parent
                    )
                )
            )
            (seq / "calib.txt").write_bytes(archive.read(prefix + "calib.txt"))
            for camera, source in enumerate(sources):
                folder = seq / f"image_{camera}"
                folder.mkdir()
                for i in range(min(2, count)):
                    cv.imwrite(str(folder / f"{i:06d}.png"), source[i])
        else:
            if args.dataset == 'euroc':
                from euroc import load_prepared
                seq, euroc_manifest = load_prepared(args.data_root,args.sequence,args.max_frames)
            else:
                seq = validate_sequence(
                    args.data_root, args.sequence, args.stereo, args.max_frames
                )
        if args.stereo:
            vo = StereoVisualOdometry(
                str(seq / "image_"),
                str(seq / "calib.txt"),
                False,
                draw_matches=False,
                max_frames=args.max_frames,
            )
            images = vo.Images_1
            right = vo.Images_2
            matrix = vo.K1
        else:
            vo = VisualOdometry(
                str(seq / "image_0"),
                str(seq / "calib.txt"),
                False,
                camera_id=0,
                draw_matches=False,
                max_frames=args.max_frames,
            )
            images = vo.Images
            right = None
            matrix = vo.K
        if sources is not None:
            images = sources[0]
            right = sources[1] if args.stereo else None
            paths = [seq / "image_0" / f"{i:06d}.png" for i in range(len(images))]
        else:
            paths = images.paths
        loader = lambda i: images[i]
    else:
        if args.stereo:
            parser.error("TUM evaluation uses RGB-only monocular input")
        entries = [
            line.split()
            for line in (args.data_root / "rgb.txt").read_text().splitlines()
            if line.strip() and not line.startswith("#")
        ]
        if args.max_frames:
            entries = entries[: args.max_frames]
        times = np.array([float(e[0]) for e in entries])
        paths = [args.data_root / e[1] for e in entries]
        matrix = np.array([[517.3, 0, 318.6], [0, 516.5, 255.3], [0, 0, 1.0]])
        distortion = np.array([0.2624, -0.9531, -0.0054, 0.0026, 1.1633])

        def loader(i):
            image = cv.imread(str(paths[i]), cv.IMREAD_COLOR)
            if image is None:
                raise ValueError("Unreadable RGB input")
            return cv.undistort(image, matrix, distortion)

        vo = None
        right = None
    camera = StereoCamera(vo.stereo, vo.Q, vo.baseline) if args.stereo else None
    if getattr(args, "diagnostic_first_ba_perturbation_m", None) is not None:
        import local_bundle as _local_bundle
        _local_bundle.DIAGNOSTIC_FIRST_BA_TRANSLATION_PERTURBATION_M = args.diagnostic_first_ba_perturbation_m
    performance = PerformanceConfig(retrieval=args.retrieval, matching_backend=args.matching_backend,
                                    cpu_optimizations=not args.no_cpu_optimizations, profile=args.profile is not None,
                                    compact_ownership=getattr(args, "compact_ownership", False),
                                    fast_supported_rows=getattr(args, "fast_supported_rows", False),
                                    **({"fast_texture_gate": True}
                                       if getattr(args, "fast_texture_gate", False) else {}))
    bundle_diagnostic_writer = None
    if args.bundle_diagnostics_dir is not None:
        from bundle_diagnostics import BundleDiagnosticsWriter
        bundle_diagnostic_writer = BundleDiagnosticsWriter(
            args.bundle_diagnostics_dir,
            frames=tuple(args.bundle_diagnostics_frames),
        )
    tracking_diagnostics_writer = None
    if args.tracking_diagnostics_dir is not None:
        from tracking_diagnostics import TrackingDiagnosticsWriter
        tracking_diagnostics_writer = TrackingDiagnosticsWriter(
            args.tracking_diagnostics_dir,
            frames=tuple(args.tracking_diagnostics_frames),
        )
    tracking_writer_kwargs = (
        {"tracking_diagnostics_writer": tracking_diagnostics_writer}
        if tracking_diagnostics_writer is not None else {}
    )
    slam = SharedSlam(matrix, stereo=camera, config=_mapping_config_from_args(args), performance=performance,
                     bundle_diagnostic_writer=bundle_diagnostic_writer,
                     **tracking_writer_kwargs)
    source_snapshot = {
        p.name: p.read_bytes()
        for p in (Path(__file__).resolve().parents[1] / "src").glob("*.py")
    }
    source_hashes = {
        name: hashlib.sha256(data).hexdigest() for name, data in source_snapshot.items()
    }
    cache = None
    if args.feature_cache:
        signature = extraction_signature(slam, cv)
        cache = FeatureCache(args.feature_cache, signature)
        extract = slam._extract
        def cached_extract(image, right_image):
            key = cache.key(image, right_image)
            values = cache.get(key)
            if values is not None:
                slam.current_disparity = values[4] if args.stereo else None
                return values[:4]
            result = extract(image, right_image)
            cache.put(key, (*result, slam.current_disparity if args.stereo else np.empty((0,0))))
            return result
        slam._extract = cached_extract
    target = snapshot_target(args.output, args.telemetry_file)
    observer = (
        SnapshotWriter(target, args.sequence, args.output.name, len(paths))
        if target
        else None
    )
    started = time.perf_counter()
    initialized_at = None
    storage_interruption = None
    interruption = None
    args.output.mkdir(parents=True, exist_ok=True)
    last_image = None
    online_poses = []
    publication_latencies = []
    tracking_latencies = []
    service_latencies = []
    frontend = None
    try:
        if args.prefetch_frontend:
            from frame_input import OrderedFrameInput
            frontend = OrderedFrameInput(slam, loader, right.__getitem__ if right is not None else None, len(paths))
        for i in range(len(paths)):
            if budget.remaining <= max(2, min(30, (args.max_wall_seconds or 0) * .1)):
                interruption = {"reason": "interrupted_time_budget", "next_frame": i}
                break
            if args.stop_file and args.stop_file.exists():
                interruption = {"reason": "interrupted_user_stop", "next_frame": i}
                break
            if i % 50 == 0:
                free = shutil.disk_usage(args.output.parent).free
                required = export_reserve_bytes(slam.map, args.min_free_mb)
                if free < required:
                    storage_interruption = {
                        "next_frame": i,
                        "free_bytes": free,
                        "required_bytes": required,
                    }
                    break
            try:
                frame_started = time.perf_counter()
                with slam.profile.measure("input_handoff" if frontend else "image_loading"):
                    prepared = frontend.take(i) if frontend else None
                    if prepared is None:
                        left_image = loader(i)
                        right_image = right[i] if right is not None else None
                    else:
                        left_image, right_image = prepared.image, prepared.right
            except (OSError, ValueError) as error:
                interruption = {"reason": "interrupted_input_error", "next_frame": i, "error_type": type(error).__name__, "input_name": Path(paths[i]).name}
                break
            tracking_started = time.perf_counter()
            if prepared is None:
                emitted_pose, info = slam.process(i, left_image, right_image)
            else:
                emitted_pose, info = slam.process(i, left_image, right_image, prepared=prepared)
            tracking_latencies.append(time.perf_counter() - tracking_started)
            online_poses.append(np.array(emitted_pose,dtype=float,copy=True))
            published_at = time.perf_counter()
            publication_latencies.append(published_at - (prepared.input_started if prepared else frame_started))
            service_latencies.append(published_at - frame_started)
            last_image = left_image
            if observer:
                observer.publish(slam, i, left_image, info)
            if initialized_at is None and info["tracking_ok"]:
                initialized_at = time.perf_counter() - started
            if i % 50 == 0:
                from kitti import save_poses_txt
                save_poses_txt(args.output / "checkpoint-poses.txt", slam.map.poses)
                write_json(args.output / "checkpoint.json", {"frames": i + 1, "coverage": "partial", "status": "running_checkpoint", "source_sha256": source_hashes, "configuration": slam.config.__dict__, "states": dict(Counter(slam.map.statuses))})
                print(
                    f'{args.sequence} {i+1}/{len(paths)} {info["state"]} landmarks={len(slam.map.landmarks)}',
                    flush=True,
                )
    finally:
        try:
            if frontend is not None:
                frontend.close()
        finally:
            slam.close(finish=not (interruption or storage_interruption))
    if observer and slam.map.poses:
        observer.publish(slam, len(slam.map.poses) - 1, left_image, info, force=True)
    elapsed = time.perf_counter() - started
    if online_poses:
        from kitti import save_poses_txt
        save_poses_txt(args.output/'online-poses.txt',online_poses)
    processed_frames = len(slam.map.poses)
    paths = paths[:processed_frames]
    if bundle_diagnostic_writer is not None:
        for frame in bundle_diagnostic_writer.frames:
            if frame >= processed_frames:
                slam._skip_bundle_diagnostic(frame, 'frame_not_processed')
        bundle_diagnostic_manifest = slam.bundle_diagnostics_manifest()
        bundle_diagnostic_errors = list(slam.bundle_diagnostic_errors)
    else:
        bundle_diagnostic_manifest = {"enabled": False, "selected_frames": []}
        bundle_diagnostic_errors = []
    if tracking_diagnostics_writer is not None:
        for frame in tracking_diagnostics_writer.frames:
            if frame >= processed_frames:
                tracking_diagnostics_writer.mark_skipped(frame, 'frame_not_processed')
        tracking_diagnostic_manifest = slam.tracking_diagnostics_manifest()
        tracking_diagnostic_errors = list(slam.tracking_diagnostic_errors)
    else:
        tracking_diagnostic_manifest = {"enabled": False, "selected_frames": []}
        tracking_diagnostic_errors = []
    run_payload = export_run(slam, args.output, paths, image_loader=loader,
                             include_images=not bool(interruption) and not args.no_export_images)
    if bundle_diagnostic_writer is not None or tracking_diagnostics_writer is not None:
        run_payload['bundle_diagnostics'] = bundle_diagnostic_manifest
        run_payload['bundle_diagnostic_errors'] = list(slam.bundle_diagnostic_errors)
        run_payload['tracking_diagnostics'] = tracking_diagnostic_manifest
        run_payload['tracking_diagnostic_errors'] = tracking_diagnostic_errors
        write_json(args.output / 'run.json', run_payload)
    source_folder = args.output / "source"
    source_folder.mkdir(exist_ok=True)
    for name, data in source_snapshot.items():
        (source_folder / name).write_bytes(data)
    resources.close()
    states = Counter(slam.map.statuses)
    report = {
        "sequence": args.sequence,
        "dataset": args.dataset,
        "frames": processed_frames,
        "stereo": args.stereo,
        "translation_scale": "metric" if args.stereo else "arbitrary",
        "states": dict(states),
        "lost_frames": states["lost"],
        "initializing_frames": states["initializing"],
        "relocalized_frames": states["relocalized"],
        "initialization_frame": next(
            (i for i, s in enumerate(slam.map.statuses) if s == "tracking"), None
        ),
        "keyframes": len(slam.map.keyframes),
        "landmarks": len(slam.map.landmarks),
        "elapsed_s": elapsed,
        "processing_fps": processed_frames / elapsed,
        "peak_memory_mb": peak_memory_mb(),
        "loops": len(slam.loop_worker.verified),
        "loop_events": slam.loop_worker.events,
        "configuration": slam.config.__dict__,
        "features": getattr(slam.config, "features", 1500),
        "bundle_solver_accuracy": getattr(slam.config, "bundle_solver_accuracy", "default"),
        "bundle_linear_solver": getattr(slam.config, "bundle_linear_solver", "lsmr"),
        "stereo_owned_image_bundle": bool(getattr(slam.config, "stereo_owned_image_bundle", False)),
        "stereo_source_history_bundle": bool(getattr(slam.config, "stereo_source_history_bundle", False)),
        "stereo_retained_source_observations": bool(getattr(slam.config, "stereo_retained_source_observations", False)),
        "stereo_mapping_observation_retention": bool(getattr(slam.config, "stereo_mapping_observation_retention", False)),
        "stereo_descriptor_association_retry": bool(getattr(
            slam.config, "stereo_descriptor_association_retry", False)),
        "stereo_physical_match_pool": bool(getattr(slam.config, "stereo_physical_match_pool", False)),
        "coverage": "partial" if args.max_frames or storage_interruption or interruption else "full",
        "ground_truth_used_for_estimation": False,
    }
    report["export_images_requested"] = not args.no_export_images
    if getattr(args, "diagnostic_first_ba_perturbation_m", None) is not None:
        import local_bundle as _local_bundle
        report["diagnostic_first_ba_perturbation"] = {
            "metres": args.diagnostic_first_ba_perturbation_m,
            "applied": bool(_local_bundle._diagnostic_perturbation_applied),
            "purpose": "Priority A falsification only; not an estimator option"}
    report["source_sha256"] = source_hashes
    report["evaluator_sha256"] = hashlib.sha256(evaluator_source).hexdigest()
    report["stage_timings"] = slam.profile.report()
    report["pose_latency"] = {
        "convention": "Actual input-read start to pose publication; includes preparation and queue age; no sensor-rate replay",
        "frames": len(publication_latencies),
        "publication_ms": dict(zip(("p50", "p95", "p99"),
            np.percentile(publication_latencies, [50, 95, 99]).astype(float) * 1000)) if publication_latencies else {},
        "tracking_ms": dict(zip(("p50", "p95", "p99"),
            np.percentile(tracking_latencies, [50, 95, 99]).astype(float) * 1000)) if tracking_latencies else {},
        "consumer_service_ms": dict(zip(("p50", "p95", "p99"),
            np.percentile(service_latencies, [50, 95, 99]).astype(float) * 1000)) if service_latencies else {},
    }
    write_json(args.output / "pose-latency.json", {
        "frame_ids": list(range(len(publication_latencies))),
        "publication_seconds": publication_latencies,
        "tracking_seconds": tracking_latencies,
        "consumer_service_seconds": service_latencies,
    })
    report["stage_timing_semantics"] = "Inclusive timings; nested stages overlap"
    report['performance_configuration'] = performance.__dict__
    report['frontend_preparation'] = frontend.metadata() if frontend else {"enabled": False}
    report['random_seed'] = args.seed
    report['matching_backend'] = slam.matcher.metadata()
    report['opencv_threads'] = cv.getNumThreads()
    if args.profile:
        profile = slam.profile.detailed_report()
        args.profile.parent.mkdir(parents=True, exist_ok=True)
        write_json(args.profile, profile)
        report['performance_profile'] = profile
    report["diagnostic_overrides"] = {"disable_bundle": args.disable_bundle, "loop_mode": args.loop_mode if args.loop_mode != "live" else None}
    report["wall_budget_seconds"] = args.max_wall_seconds
    report["feature_cache"] = cache.metadata() if cache else {"enabled": False}
    report['bundle_diagnostics'] = bundle_diagnostic_manifest
    report['bundle_diagnostic_errors'] = bundle_diagnostic_errors
    report['tracking_diagnostics'] = tracking_diagnostic_manifest
    report['tracking_diagnostic_errors'] = tracking_diagnostic_errors
    report["interruption"] = interruption
    (args.output / "evaluator.py").write_bytes(evaluator_source)
    report["telemetry"] = observer.metadata() if observer else {"enabled": False}
    if observer:
        (args.output / "benchmark_telemetry.py").write_bytes(observer.source)
    report["storage_guard"] = {
        "minimum_free_mb": args.min_free_mb,
        "interruption": storage_interruption,
    }
    report["input_source"] = (
        "official_remote_archive" if args.remote else "local_images"
    )
    report["initialization_elapsed_s"] = initialized_at
    report["status"] = (
        "initialization_failed"
        if initialized_at is None
        else "completed_with_tracking_loss" if states["lost"] else "completed"
    )
    if storage_interruption:
        report["status"] = "interrupted_low_disk_space"
    if interruption:
        report["status"] = interruption["reason"]
    report["lost_intervals"] = []
    start = None
    for i, status in enumerate([*slam.map.statuses, "end"]):
        if status == "lost" and start is None:
            start = i
        elif status != "lost" and start is not None:
            report["lost_intervals"].append(
                {
                    "first_frame": start,
                    "last_frame": i - 1,
                    "recovered": status in ("tracking", "relocalized"),
                }
            )
            start = None
    errors = [
        d["reprojection_error"] for d in slam.diagnostics if "reprojection_error" in d
    ]
    report["median_tracking_reprojection_px"] = (
        float(np.median(errors)) if errors else None
    )
    report["bundle_adjustments_applied"] = sum(
        r["applied"] for r in slam.bundle_reports
    )
    # Evaluation owns reference I/O. Estimator and reconstruction only received images/calibration.
    report['trajectory_exports'] = {'online':'online-poses.txt','corrected':'poses.txt'}
    report['online_trajectory_definition'] = 'Pose emitted after each process call, before later-frame or shutdown corrections; held frames included'
    if euroc_manifest is not None:
        report['euroc_preparation'] = {
            'manifest_sha256':hashlib.sha256((seq/'euroc.json').read_bytes()).hexdigest(),
            'coordinate_frame':'rectified_left_camera','imu_observations_used':False,
            'timestamps_ns':euroc_manifest['timestamps_ns'][:processed_frames]}
    if args.poses_root is not None and args.dataset == 'euroc':
        from euroc_metrics import reference_camera_poses, evaluate_euroc
        timestamps = np.asarray(euroc_manifest['timestamps_ns'][:processed_frames],np.int64)
        indices, truth = reference_camera_poses(args.poses_root,timestamps,
            np.asarray(euroc_manifest['body_from_rectified_left'],float))
        report['metrics'] = evaluate_euroc(truth,slam.map.poses,timestamps,indices,slam.map.statuses)
        report['online_metrics'] = evaluate_euroc(truth,online_poses,timestamps,indices,slam.map.statuses)
    elif args.poses_root is not None:
        if args.dataset == "kitti":
            truth = load_poses_txt(args.poses_root / f"{args.sequence}.txt")[
                : len(paths)
            ]
            estimates = slam.map.poses
            online_estimates = online_poses
        else:
            gt = np.loadtxt(args.poses_root / "groundtruth.txt")
            truth = []
            estimates = []
            online_estimates = []
            used = set()
            for frame,(timestamp, p) in enumerate(zip(times, slam.map.poses)):
                index = int(np.argmin(abs(gt[:, 0] - timestamp)))
                if abs(gt[index, 0] - timestamp) > 0.02 or index in used:
                    continue
                used.add(index)
                g = np.eye(4)
                g[:3, :3] = Rotation.from_quat(gt[index, 4:8]).as_matrix()
                g[:3, 3] = gt[index, 1:4]
                truth.append(g)
                estimates.append(p)
                online_estimates.append(online_poses[frame])
        if len(truth) >= 2:
            for label,trajectory in (('metrics',estimates),('online_metrics',online_estimates)):
                try:
                    metrics = evaluate_trajectory(
                        truth, trajectory, "se3" if args.stereo else "sim3"
                    )
                except ValueError as error:
                    report['evaluation_error' if label == 'metrics' else 'online_evaluation_error'] = str(error)
                    metrics = {}
                if not args.stereo:
                    for key in ["raw_ate_rmse_m", "translation_percent", "rotation_deg_per_m"]:
                        metrics[key] = None
                    metrics["segments"] = []
                    metrics["segment_count"] = 0
                report[label] = {k: v for k, v in metrics.items() if k != "segments"}
    report["total_wall_seconds"] = time.perf_counter() - invocation_started
    write_json(args.output / "evaluation.json", report)
    print(json.dumps({k: v for k, v in report.items() if k not in ("loop_events", "source_sha256")}, indent=2), flush=True)


if __name__ == "__main__":
    main()
