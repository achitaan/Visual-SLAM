"""Component-ablation harness contracts on tiny synthetic data (no KITTI)."""
import importlib.util
import json
from pathlib import Path

import numpy as np
import pytest

import live_loops
import shared_slam as shared
from mapping_geometry import project
from shared_slam import MappingConfig, SharedSlam, StereoCamera
from slam_state import MappingKeyframe

REPO = Path(__file__).resolve().parents[1]
K = np.array([[250.0, 0, 320], [0, 250, 240], [0, 0, 1]])
BASELINE = 0.54
SIZE = (640, 480)


def _load(name):
    spec = importlib.util.spec_from_file_location(name, REPO / "scripts" / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


ablation = _load("component_ablation")
runner = _load("component_ablation_run")

WORLD = np.random.default_rng(2).uniform([-5, -4, 6], [5, 4, 16], (70, 3))
DESC = np.random.default_rng(4).normal(size=(len(WORLD), 128)).astype(np.float32)


def truth(frame):
    result = np.eye(4)
    result[0, 3] = 0.12 * frame
    result[2, 3] = 0.05 * frame
    return result


def observe(frame):
    pose = truth(frame)
    pixels, depth = project(WORLD, pose, K)
    visible = ((depth > 0) & (pixels[:, 0] >= 0) & (pixels[:, 0] < SIZE[0])
               & (pixels[:, 1] >= 0) & (pixels[:, 1] < SIZE[1]))
    camera_points = (WORLD - pose[:3, 3]) @ pose[:3, :3]
    return (pixels[visible].astype(np.float32), DESC[visible].copy(), camera_points[visible],
            (pixels[visible, 0] - K[0, 0] * BASELINE / depth[visible]))


def build(mode, instr=None):
    instr = instr or ablation.ComponentInstrumentation()
    slam = instr.build_slam(K, StereoCamera(None, np.eye(4), BASELINE), mode)
    holder = {}

    def extract(image, right):
        return observe(holder["frame"])

    # Keep the profiled frontend stage: wrap the synthetic extractor exactly
    # like SharedSlam wraps its own ``_extract``.
    slam._extract = slam.profile.wrap("_extract", extract)
    return slam, instr, holder


def loader(holder):
    image = np.zeros(SIZE[::-1], np.uint8)

    def load(index):
        holder["frame"] = index
        return image, image

    return load


def run_mode(tmp_path, mode, frames=9):
    slam, instr, holder = build(mode)
    timeline = {"script_start": ablation.now(), "imports_done": ablation.now(),
                "setup_done": ablation.now(), "input_ready": ablation.now()}
    gate = ablation.ReferenceGate(lambda: [truth(i) for i in range(frames)])
    record, evaluation = ablation.execute(
        slam, instr, mode=mode, frame_count=frames, load_frame=loader(holder),
        output=tmp_path / mode, timeline=timeline, run_meta={"run_id": f"t-{mode}"},
        reference_gate=gate, reference_count=frames)
    return slam, instr, record, evaluation


def test_arm_configurations_differ_only_in_bundle_and_loop_switches():
    evaluator = _load("evaluate_shared_slam")
    from types import SimpleNamespace
    defaults = SimpleNamespace(features=1500, disable_bundle=False, loop_mode="live",
                               stereo_depth_policy="supported", stereo_pose_arbitration=False,
                               stereo_physical_match_pool=False, stereo_raw_reference_retry=False,
                               stereo_owned_image_bundle=False, stereo_source_history_bundle=False,
                               stereo_retained_source_observations=False, bundle_solver_accuracy="default")
    reference = evaluator._mapping_config_from_args(defaults).__dict__
    for mode, spec in ablation.MODES.items():
        config = ablation.mapping_config(mode).__dict__
        differing = {key for key in config if config[key] != reference[key]}
        assert differing <= set(ablation.ARM_VARIABLE_CONFIG_FIELDS), (mode, differing)
        assert config["bundle_enabled"] == spec["bundle_enabled"]
        assert config["loop_mode"] == spec["loop_mode"]
    performance = ablation.performance_config()
    assert performance.matching_backend == "cpu" and not performance.profile


def test_matched_vo_refuses_map_bundle_loop_and_experimental_options():
    camera = StereoCamera(None, np.eye(4), BASELINE)
    with pytest.raises(ValueError, match="bundle_enabled=False"):
        SharedSlam(K, camera, MappingConfig(loop_mode="off"), persistent_map=False)
    with pytest.raises(ValueError, match="bundle_enabled=False"):
        SharedSlam(K, camera, MappingConfig(bundle_enabled=False), persistent_map=False)
    with pytest.raises(ValueError, match="experimental"):
        SharedSlam(K, camera, MappingConfig(bundle_enabled=False, loop_mode="off",
                                            stereo_raw_reference_retry=True), persistent_map=False)
    with pytest.raises(ValueError, match="calibrated stereo"):
        SharedSlam(K, None, MappingConfig(bundle_enabled=False, loop_mode="off"), persistent_map=False)
    with pytest.raises(TypeError):
        SharedSlam(K, camera, persistent_map=0)


def test_vo_contract_and_pose_chaining(tmp_path):
    slam, instr, holder = build("vo")
    measurements = {}
    original_call = instr.profile.call

    def recording_call(name, function, *args, **kwargs):
        result = original_call(name, function, *args, **kwargs)
        if name == "stereo_reference":
            measurements[len(slam.map.poses)] = None if result is None else result["measurement"].copy()
        return result

    instr.profile.call = recording_call
    timeline = {key: ablation.now() for key in ("script_start", "imports_done", "setup_done", "input_ready")}
    record, evaluation = ablation.execute(
        slam, instr, mode="vo", frame_count=8, load_frame=loader(holder), output=tmp_path / "vo",
        timeline=timeline, run_meta={"run_id": "t-vo"})
    counters = record["contract"]["counters"]
    assert record["contract"]["contract_ok"], record["contract"]["violations"]
    for key in ("map_tracking_calls", "keyframe_insertions", "keyframes_in_map", "landmarks_in_map",
                "ba_solver_calls", "local_bundle_blocks_entered", "loop_jobs_submitted",
                "loop_worker_threads_started", "pose_graph_solves", "relocalization_calls",
                "keyframe_stereo_reference_calls"):
        assert counters[key] == 0, key
    assert counters["stereo_reference_attempted"] == 7 == counters["stereo_reference_valid"]
    assert counters["frontend_extract_calls"] == 8
    assert slam.map.statuses == ["tracking"] * 8
    poses = slam.map.poses
    np.testing.assert_array_equal(poses[0], np.eye(4))
    for frame in range(1, 8):
        assert slam.diagnostics[frame]["vo_source_frame"] == frame - 1
        np.testing.assert_array_equal(poses[frame], poses[frame - 1] @ measurements[frame])
        np.testing.assert_allclose(poses[frame], truth(frame), atol=1e-3)
    assert record["shutdown"]["pre_close_equals_final"]
    assert not record["shutdown"]["final_only_sweep_submitted"]
    slam.close()


def test_vo_failure_holds_then_restarts_chain():
    slam, instr, holder = build("vo")
    image = np.zeros(SIZE[::-1], np.uint8)
    empty = (np.empty((0, 2), np.float32), np.empty((0, 128), np.float32), np.empty((0, 3)), np.empty(0))
    for frame in range(3):
        holder["frame"] = frame
        slam.process(frame, image, image)
    slam._extract = slam.profile.wrap("_extract", lambda *_: empty)
    for frame in range(3, 8):  # gap to the last accepted frame exceeds 3
        held, info = slam.process(frame, image, image)
        assert info["state"] == "lost"
        np.testing.assert_array_equal(held, slam.map.poses[2])
    slam._extract = slam.profile.wrap("_extract", lambda *_: observe(holder["frame"]))
    holder["frame"] = 8
    restarted, info = slam.process(8, image, image)
    assert info["state"] == "relocalized" and info["pose_source"] == "vo_chain_restart"
    np.testing.assert_array_equal(restarted, slam.map.poses[2])
    assert instr.contract("vo", slam)["contract_ok"]
    slam.close()


def test_map_without_bundle_contract(tmp_path):
    slam, instr, record, _ = run_mode(tmp_path, "map_nobundle")
    counters = record["contract"]["counters"]
    assert record["contract"]["contract_ok"], record["contract"]["violations"]
    assert counters["map_tracking_calls"] > 0 and counters["keyframe_insertions"] > 0
    assert counters["keyframes_in_map"] >= 3
    assert counters["ba_solver_calls"] == 0 and counters["loop_jobs_submitted"] == 0
    assert counters["loop_worker_threads_started"] == 0 and counters["pose_graph_solves"] == 0


def test_local_ba_contract(tmp_path):
    slam, instr, record, _ = run_mode(tmp_path, "local_ba")
    counters = record["contract"]["counters"]
    assert record["contract"]["contract_ok"], record["contract"]["violations"]
    assert counters["keyframes_in_map"] >= 3 and counters["ba_solver_calls"] > 0
    assert counters["loop_worker_mode"] == "off"
    assert counters["loop_jobs_submitted"] == counters["loop_worker_threads_started"] == 0
    assert counters["pose_graph_solves"] == 0
    assert record["contract"]["live_loop_status"] == "loops_disabled"


def test_live_short_run_reports_no_loop_honestly(tmp_path):
    slam, instr, record, evaluation = run_mode(tmp_path, "live")
    contract = record["contract"]
    assert contract["contract_ok"], contract["violations"]
    assert contract["counters"]["loop_worker_mode"] == "live"
    assert contract["counters"]["ba_solver_calls"] > 0
    assert contract["live_loop_status"] == "no_verified_loop_not_a_demonstrated_correction"
    assert evaluation["coverage"] == "full"
    for label in ("online", "pre_close", "final"):
        assert "ate_rmse_m" in evaluation[label] and "unaligned_ate_rmse_m" in evaluation[label]


def test_exclusive_timers_are_disjoint_and_within_wall(tmp_path):
    slam, instr, record, _ = run_mode(tmp_path, "local_ba", frames=6)
    main = record["exclusive_main_thread_s"]
    assert {"image_loading", "frontend_extraction", "map_tracking_maintenance", "local_ba",
            "process_frame_residual", "compact_export"} <= set(main)
    assert record["exclusive_sum_within_wall"]
    assert record["exclusive_main_thread_sum_s"] <= record["process_wall_s"]
    assert record["inclusive_profile"]["label"].startswith("INCLUSIVE")


def test_exclusive_clock_attributes_innermost_stage_only():
    ticks = iter([0.0, 1.0, 3.0, 6.0, 10.0, 12.0])
    clock = ablation.ExclusiveClock(clock=lambda: next(ticks))
    with clock.stage("outer"):          # 0
        with clock.stage("inner"):      # 1
            pass                        # 3
        with clock.stage("inner"):      # 6
            pass                        # 10
    # outer closes at 12
    report = clock.report()["main"]
    assert report == {"outer": 1.0 + 3.0 + 2.0, "inner": 2.0 + 4.0}
    assert sum(report.values()) == 12.0


def _loop_slam(tmp_path, monkeypatch, *, schedule_during_input):
    """Live SLAM whose map is synthetic; loop verification is injected."""
    instr = ablation.ComponentInstrumentation()
    slam = SharedSlam(K, StereoCamera(None, np.eye(4), BASELINE), ablation.mapping_config("live"),
                      performance=ablation.performance_config(), profile=instr.profile)
    keyframe_frames = (0, 100, 200, 300)
    pixels, desc, points, _ = observe(0)

    def keyframe_pose(frame):
        return truth(frame)

    def process(index, left, right):
        state = slam.map
        if index in keyframe_frames:
            ident = keyframe_frames.index(index)
            state.keyframes[ident] = MappingKeyframe(
                ident, index, keyframe_pose(index), pixels.copy(), desc.copy(),
                np.full(len(pixels), -1, int), depth_points=points.copy(), image_size=SIZE)
            state.revision += 1
        anchor = max(i for i, f in enumerate(keyframe_frames) if f <= index)
        state.record(truth(index), "tracking", anchor)
        if index == 250:
            # Emulate an in-input local correction so online != pre-close.
            with state.lock:
                state.poses[150] = state.poses[150].copy()
                state.poses[150][1, 3] += 0.25
        if schedule_during_input and index == keyframe_frames[-1]:
            slam.loop_worker.schedule(state)
        return state.poses[-1].copy(), {"state": "tracking", "pose_source": "stub", "num_inliers": 1}

    slam.process = process
    instr.attach(slam)

    def injected_verify(first, second, matrix, *args, **kwargs):
        measurement = np.eye(4)
        measurement[0, 3] = 0.4  # disagrees with odometry, forcing a visible correction
        return {"measurement": measurement, "inliers": 60, "matches": 80,
                "median_reprojection_px": 0.5}

    monkeypatch.setattr(live_loops, "verify_loop", injected_verify)
    return slam, instr, keyframe_frames[-1] + 1


def test_live_final_sweep_three_trajectories_and_shutdown_classification(tmp_path, monkeypatch):
    slam, instr, frames = _loop_slam(tmp_path, monkeypatch, schedule_during_input=False)
    reads = []

    def reference():
        reads.append(instr.phase)
        return [truth(i) for i in range(frames)]

    gate = ablation.ReferenceGate(reference)
    with pytest.raises(RuntimeError, match="before estimator shutdown"):
        gate.load()
    timeline = {key: ablation.now() for key in ("script_start", "imports_done", "setup_done", "input_ready")}
    record, evaluation = ablation.execute(
        slam, instr, mode="live", frame_count=frames, load_frame=lambda i: (None, None),
        output=tmp_path / "live", timeline=timeline, run_meta={"run_id": "t-live"},
        reference_gate=gate, reference_count=frames)
    assert reads == ["closed"]
    assert evaluation["reference_read_after_shutdown"] is True
    shutdown = record["shutdown"]
    assert shutdown["final_only_sweep_submitted"] and shutdown["final_only_sweep_jobs"] == [0]
    job = record["loop_log"][0]
    assert job["kind"] == "new_final_sweep" and job["submitted_phase"] == "shutdown"
    assert job["shutdown_classification"] == "new_final_sweep"
    assert job["outcome"] == "applied" and job["applied_during"] == "shutdown"
    assert job["graph_solve_invoked"] and any(p["verified"] for p in job["proposed"])
    assert all(p["first_frame"] is not None and p["second_frame"] == 300 for p in job["proposed"])
    assert record["contract"]["counters"]["pose_graph_solves"] == 1
    assert record["contract"]["counters"]["loop_worker_threads_started"] == 1
    assert record["correction_applications"][0]["phase"] == "shutdown"
    hashes = shutdown["trajectory_sha256"]
    assert len({hashes["online"], hashes["pre_close"], hashes["final"]}) == 3
    assert not shutdown["pre_close_equals_final"]
    # Only the stub's missing BA violates the contract; loop evidence is consistent.
    assert record["contract"]["violations"] == ["BA must run once three keyframes exist"]
    assert {"online", "pre_close", "final", "post_drain_pre_sweep"} <= set(evaluation)
    for name in ("trajectory-online.txt", "trajectory-pre-close.txt", "trajectory-final.txt",
                 "trajectory-post-drain-pre-sweep.txt"):
        assert (tmp_path / "live" / name).stat().st_size > 0


def test_live_preexisting_job_drained_at_shutdown_is_classified(tmp_path, monkeypatch):
    slam, instr, frames = _loop_slam(tmp_path, monkeypatch, schedule_during_input=True)
    timeline = {key: ablation.now() for key in ("script_start", "imports_done", "setup_done", "input_ready")}
    record, _ = ablation.execute(
        slam, instr, mode="live", frame_count=frames, load_frame=lambda i: (None, None),
        output=tmp_path / "drain", timeline=timeline, run_meta={"run_id": "t-drain"})
    job = record["loop_log"][0]
    assert job["submitted_phase"] == "input" and job["kind"] == "live_job"
    assert job["shutdown_classification"] == "preexisting_job_drain"
    assert job["applied_during"] == "shutdown"
    assert not record["shutdown"]["final_only_sweep_submitted"]
    assert record["shutdown"]["jobs_applied_at_shutdown"] == [0]


def _tiny_dataset(root, frames=5):
    import cv2 as cv
    sequence = root / "sequences" / "04"
    rng = np.random.default_rng(7)
    texture = cv.GaussianBlur((rng.random((200, 420)) * 255).astype(np.uint8), (3, 3), 0)
    for folder in ("image_0", "image_1"):
        (sequence / folder).mkdir(parents=True)
    for frame in range(frames):
        left = texture[:, 2 * frame: 2 * frame + 320]
        right = texture[:, 2 * frame + 8: 2 * frame + 328]
        cv.imwrite(str(sequence / "image_0" / f"{frame:06d}.png"), left)
        cv.imwrite(str(sequence / "image_1" / f"{frame:06d}.png"), right)
    (sequence / "calib.txt").write_text(
        "P0: 300 0 160 0 0 300 100 0 0 0 1 0\nP1: 300 0 160 -162 0 300 100 0 0 0 1 0\n")
    poses = root / "poses"
    poses.mkdir()
    (poses / "04.txt").write_text("\n".join("1 0 0 0 0 1 0 0 0 0 1 0" for _ in range(frames)) + "\n")
    return sequence, poses


@pytest.mark.parametrize("mode", ["vo", "live"])
def test_eval_cli_writes_compact_records_and_reads_reference_last(tmp_path, mode):
    data = tmp_path / "data"
    _, poses = _tiny_dataset(data)
    manifest = tmp_path / "inputs" / "04.json"
    runner.input_manifest(data, "04", manifest)
    evaluator = _load("component_ablation_eval")
    output = tmp_path / f"run-{mode}"
    code = evaluator.main(["--component-mode", mode, "--data-root", str(data), "--poses-root", str(poses),
                           "--sequence", "04", "--seed", "1", "--output", str(output),
                           "--run-id", f"cli-{mode}", "--expected-frames", "5",
                           "--input-manifest", str(manifest), "--stage", "stage0_contract_smoke"])
    record = json.loads((output / "run.json").read_text())
    evaluation = json.loads((output / "evaluation.json").read_text())
    assert code in (0, 2)
    assert record["component_mode"] == mode and record["benchmark"] is False
    assert record["input_manifest"]["consistent"] is True
    assert record["persistent_map"] is (mode != "vo")
    assert record["contract"]["contract_ok"], record["contract"]["violations"]
    assert record["frames_processed"] == 5 and evaluation["coverage"] == "full"
    assert evaluation["reference_read_after_shutdown"] is True
    timeline = record["timeline_s_since_script_start"]
    order = ["setup_done", "input_ready", "last_input_processed", "worker_drain_done",
             "final_export_done", "reference_released", "exit"]
    assert [timeline[key] for key in order] == sorted(timeline[key] for key in order)
    assert record["frontend_identity"]["sift_NFeatures"] == 1500
    assert record["prefetch_frontend"] is False and record["image_export"] is False
    assert not list(output.glob("*.png"))
    with pytest.raises(SystemExit):
        evaluator.main(["--component-mode", mode, "--data-root", str(data), "--poses-root", str(poses),
                        "--sequence", "04", "--output", str(output), "--run-id", "again"])


SCHEDULE = REPO.parents[1] / "results" / "component-ablation-20261022" / "schedule.json"


def _schedule():
    runs, order = [], 1
    orders = [["A", "B", "C"], ["B", "C", "A"], ["C", "A", "B"]]
    base = ["07", "01", "04"]
    for block, seed in enumerate((0, 1, 2)):
        for sequence in (base if block % 2 == 0 else base[::-1]):
            for arm in orders[block] + ["M"]:
                runs.append({"order": order, "run_id": f"matched-{sequence}-{arm}-seed{seed}",
                             "sequence": sequence, "seed": seed, "arm": arm,
                             "requested_frames": runner.SEQUENCE_FRAMES[sequence],
                             "role": "primary" if arm != "M" else "diagnostic_mapping_without_BA",
                             "status": "NOT_STARTED"})
                order += 1
    return {"version": 1, "primary_orders": orders, "primary_runs": 27, "diagnostic_runs": 9, "runs": runs}


def test_schedule_validation_and_rotation():
    schedule = _schedule()
    runs = runner.validate_schedule(schedule)
    assert [r["order"] for r in runs] == list(range(1, 37))
    assert [r["arm"] for r in runs[:4]] == ["A", "B", "C", "M"]
    assert [r["sequence"] for r in runs if r["seed"] == 1][::4] == ["04", "01", "07"]
    swapped = json.loads(json.dumps(schedule))
    swapped["runs"][0]["arm"], swapped["runs"][1]["arm"] = "B", "A"
    swapped["runs"][0]["run_id"], swapped["runs"][1]["run_id"] = "matched-07-B-seed0", "matched-07-A-seed0"
    with pytest.raises(ValueError, match="arm order"):
        runner.validate_schedule(swapped)
    unreversed = _schedule()
    block = [r for r in unreversed["runs"] if r["seed"] == 1]
    for run, sequence in zip(block, [s for s in ("07", "01", "04") for _ in range(4)]):
        run["sequence"] = sequence
        run["run_id"] = f"matched-{sequence}-{run['arm']}-seed1"
        run["requested_frames"] = runner.SEQUENCE_FRAMES[sequence]
    with pytest.raises(ValueError, match="sequence order"):
        runner.validate_schedule(unreversed)
    duplicate = _schedule()
    duplicate["runs"][5]["run_id"] = duplicate["runs"][4]["run_id"]
    with pytest.raises(ValueError, match="duplicate"):
        runner.validate_schedule(duplicate)


@pytest.mark.skipif(not SCHEDULE.exists(), reason="parent schedule not present")
def test_parent_schedule_is_valid_and_plan_prints_exact_order(capsys, tmp_path):
    runs = runner.validate_schedule(json.loads(SCHEDULE.read_text(encoding="utf-8")))
    assert len(runs) == 36
    assert runner.main(["--plan", "--campaign-dir", str(SCHEDULE.parent)]) == 0
    printed = [line.split()[1] for line in capsys.readouterr().out.splitlines() if line.startswith("#")]
    assert printed == [run["run_id"] for run in runs]


def test_runner_records_completed_and_refuses_reused_ids(tmp_path):
    campaign = tmp_path / "campaign"
    settings = {"python": Path("python"), "data_root": tmp_path / "data", "poses_root": tmp_path / "poses",
                "runs_dir": campaign / "runs", "campaign_dir": campaign,
                "floor_bytes": runner.FLOOR_BYTES, "reserve_bytes": runner.RESERVE_BYTES,
                "logical_cap_bytes": runner.LOGICAL_CAP_BYTES, "timeout_s": 1,
                "disk_usage": lambda path: type("Usage", (), {"free": 10 * 1024**3})()}
    _tiny_dataset(settings["data_root"], frames=2)
    ledger = settings["runs_dir"] / "ledger.json"

    def fake(identity):
        def launch(command, log, seconds, env):
            output = Path(command[command.index("--output") + 1])
            output.mkdir(parents=True)
            frames = int(command[command.index("--expected-frames") + 1])
            (output / "run.json").write_text(json.dumps({
                "status": "completed", "frames_processed": frames, "process_wall_s": 1.0,
                "contract": {"contract_ok": True}, "input_manifest": {"consistent": True},
                "frontend_identity": {"sha256": identity}}))
            (output / "evaluation.json").write_text(json.dumps({
                "coverage": "full", "reference_read_after_shutdown": True}))
            return {"exit_code": 0, "elapsed_s": 1.0, "timed_out": False}
        return launch

    entry = {"run_id": "matched-04-A-seed0", "order": 1, "sequence": "04", "seed": 0, "arm": "A",
             "role": "primary", "requested_frames": 2}
    row = runner.execute_entry(entry, settings, ledger, runner=fake("same"))
    assert row["status"] == "completed" and row["admission"]["free_bytes"] == 10 * 1024**3
    assert "--launch-wall" in row["command"] and "<launch-wall>" not in row["command"]
    with pytest.raises(RuntimeError, match="already recorded"):
        runner.execute_entry(entry, settings, ledger, runner=fake("same"))
    other = {**entry, "run_id": "matched-04-B-seed0", "arm": "B"}
    row = runner.execute_entry(other, settings, ledger, runner=fake("different"))
    assert row["status"] == "incomplete"
    assert "frontend_identity_differs_from_completed_arms" in row["problems"]
    assert [r["status"] for r in json.loads(ledger.read_text())] == ["completed", "incomplete"]


def test_admission_refusal_records_exact_free_bytes(tmp_path):
    campaign = tmp_path / "campaign"
    settings = {"python": Path("python"), "data_root": tmp_path / "data", "poses_root": tmp_path / "poses",
                "runs_dir": campaign / "runs", "campaign_dir": campaign,
                "floor_bytes": runner.FLOOR_BYTES, "reserve_bytes": runner.RESERVE_BYTES,
                "logical_cap_bytes": runner.LOGICAL_CAP_BYTES, "timeout_s": 1,
                "disk_usage": lambda path: type("Usage", (), {"free": 257_269_760})()}
    sequence = settings["data_root"] / "sequences" / "04"
    for folder in ("image_0", "image_1"):
        (sequence / folder).mkdir(parents=True)
        (sequence / folder / "000000.png").write_bytes(b"x")
    (sequence / "calib.txt").write_text("P0: 1\n")
    entry = {"run_id": "matched-04-A-seed0", "order": 9, "sequence": "04", "seed": 0, "arm": "A",
             "role": "primary", "requested_frames": 271}
    launched = []
    row = runner.execute_entry(entry, settings, settings["runs_dir"] / "ledger.json",
                               runner=lambda *a, **k: launched.append(a))
    assert row["status"] == "waiting_admission" and not launched
    log = json.loads((settings["runs_dir"] / "admission-log.json").read_text())
    assert log[0]["free_bytes"] == 257_269_760
    assert log[0]["required_free_bytes"] == runner.FLOOR_BYTES + runner.RESERVE_BYTES
    assert not (settings["runs_dir"] / "ledger.json").exists()
    from types import SimpleNamespace
    with pytest.raises(SystemExit):
        runner.settings_from(SimpleNamespace(
            floor_bytes=1, reserve_bytes=None, campaign_dir=campaign, python=Path("python"),
            data_root=tmp_path, poses_root=tmp_path, timeout_s=None))
