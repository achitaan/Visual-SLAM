"""Optional bounded NCC *shadow benchmark*, not an accelerated stereo verifier.

OpenCV remains authoritative for interpolation, all gates, subpixel refinement,
and reverse search. Float64 NCC reductions here are mathematically equivalent
but are NOT asserted bitwise equivalent to TM_CCOEFF_NORMED. Every shadow query
therefore falls back to the complete CPU oracle, including near thresholds.
No CUDA backend is imported at module initialization.

Timing APIs follow official documentation:
https://docs.cupy.dev/en/stable/user_guide/performance.html
https://docs.cupy.dev/en/stable/user_guide/cuda_api.html
https://docs.pytorch.org/docs/stable/notes/cuda.html
CUDA event intervals measure stream execution, not an isolated kernel profiler.
"""

from dataclasses import dataclass
from time import perf_counter

import cv2 as cv
import numpy as np

from stereo_depth import StereoSearchConfig, verify_stereo_depth_candidates


@dataclass(frozen=True)
class SearchBatch:
    indices: np.ndarray
    patches: np.ndarray
    strips: np.ndarray
    positions: np.ndarray
    valid: np.ndarray


def prepare_search_batch(source, target, pixels, *, direction=-1, config=None,
                         disparity_bounds=None) -> SearchBatch:
    """Extract <=128 exact OpenCV patches/strips; only image data is accepted."""
    config = config or StereoSearchConfig()
    bounds = disparity_bounds if disparity_bounds is not None else (0., float(config.max_disparity))
    if not (np.isfinite(bounds).all() and 0 <= bounds[0] < bounds[1] <= config.max_disparity):
        raise ValueError("Invalid calibrated disparity domain")
    if direction not in (-1, 1):
        raise ValueError("direction must be -1 or 1")
    pixels = np.asarray(pixels, float).reshape(-1, 2)
    if len(pixels) > 128:
        raise ValueError("shadow batches support at most 128 queries")
    source, target = np.asarray(source, np.float32), np.asarray(target, np.float32)
    if source.ndim != 2 or source.shape != target.shape:
        raise ValueError("Stereo verification needs matching grayscale images")
    if not np.isfinite(source).all() or not np.isfinite(target).all():
        raise ValueError("Stereo verification images must be finite")
    size, disparity = config.patch_size, config.max_disparity
    # A resource guard, not a correspondence acceptance threshold.
    if size > 63 or disparity > 1024:
        raise ValueError("shadow patch/disparity dimensions exceed bounded workspace")
    radius = size // 2
    height, width = source.shape
    indices, patches, strips, positions, masks = [], [], [], [], []
    for index, (x, y) in enumerate(pixels):
        if not (np.isfinite([x, y]).all() and radius <= x <= width-1-radius
                and radius <= y <= height-1-radius):
            continue
        patch = cv.getRectSubPix(source, (size, size), (float(x), float(y)))
        if float(np.std(patch)) < config.minimum_texture_std:
            continue
        center = x + direction * disparity / 2
        strip = cv.getRectSubPix(target, (size + disparity, size), (float(center), float(y)))
        pos = center - disparity / 2 + np.arange(disparity + 1)
        disp = direction * (pos - x)
        valid = ((pos >= radius) & (pos <= width-1-radius)
                 & (disp > bounds[0]) & (disp < bounds[1]))
        indices.append(index)
        patches.append(patch)
        strips.append(strip)
        positions.append(pos)
        masks.append(valid)
    return SearchBatch(
        np.asarray(indices, np.intp),
        np.asarray(patches, np.float32).reshape(-1, size, size),
        np.asarray(strips, np.float32).reshape(-1, size, size + disparity),
        np.asarray(positions, float).reshape(-1, disparity + 1),
        np.asarray(masks, bool).reshape(-1, disparity + 1))


def opencv_ncc_scores(batch: SearchBatch) -> np.ndarray:
    """Original score extraction, retained as component reference."""
    return np.asarray([
        np.clip(cv.matchTemplate(strip, patch, cv.TM_CCOEFF_NORMED).ravel(), -1, 1)
        for patch, strip in zip(batch.patches, batch.strips)
    ], float).reshape(len(batch.indices), batch.valid.shape[1])


class CudaNccBackend:
    """Reusable optional CUDA context for bounded score-only comparisons."""

    def __init__(self, name: str):
        if name not in ("torch", "cupy"):
            raise ValueError("backend must be 'torch' or 'cupy'")
        self.name = name
        if name == "torch":
            import torch
            if not torch.cuda.is_available():
                raise RuntimeError("Torch CUDA is unavailable")
            self.xp = torch
            self.version = torch.__version__
        else:
            import cupy
            if cupy.cuda.runtime.getDeviceCount() < 1:
                raise RuntimeError("CuPy CUDA is unavailable")
            self.xp = cupy
            self.version = cupy.__version__
        self.synchronize()

    def synchronize(self):
        if self.name == "torch":
            self.xp.cuda.synchronize()
        else:
            self.xp.cuda.get_current_stream().synchronize()

    def _event(self):
        return (self.xp.cuda.Event(enable_timing=True) if self.name == "torch"
                else self.xp.cuda.Event())

    def _elapsed(self, first, last):
        return (float(first.elapsed_time(last)) if self.name == "torch"
                else float(self.xp.cuda.get_elapsed_time(first, last)))

    def _memory(self):
        if self.name == "torch":
            return {"allocated_bytes": int(self.xp.cuda.memory_allocated()),
                    "reserved_bytes": int(self.xp.cuda.memory_reserved()),
                    "process_peak_allocated_bytes": int(self.xp.cuda.max_memory_allocated())}
        pool = self.xp.get_default_memory_pool()
        return {"allocated_bytes": int(pool.used_bytes()), "reserved_bytes": int(pool.total_bytes())}

    def scores(self, batch: SearchBatch, *, query_chunk=32, disparity_chunk=16):
        """Return scores and synchronized transfer/compute/wall diagnostics.

        Float32 source samples are converted to float64 for reductions. Windows
        are materialized only for one query/disparity chunk. No per-pixel GPU
        scalar reads or device synchronizations occur.
        """
        if (not isinstance(query_chunk, int) or isinstance(query_chunk, bool)
                or not isinstance(disparity_chunk, int) or isinstance(disparity_chunk, bool)
                or not 1 <= query_chunk <= 128 or not 1 <= disparity_chunk <= 32):
            raise ValueError("query_chunk must be 1..128 and disparity_chunk 1..32")
        count, size, _ = batch.patches.shape
        positions = batch.valid.shape[1]
        if (count > 128 or size > 63 or positions > 1025
                or batch.strips.shape != (count, size, size + positions - 1)
                or batch.patches.shape != (count, size, size)):
            raise ValueError("invalid or unbounded shadow batch shape")
        # Three full window temporaries conservatively bound each live chunk.
        workspace = min(query_chunk, count) * min(disparity_chunk, positions) * size**2 * 8 * 3
        if workspace > 64 * 1024**2:
            raise ValueError("shadow temporary workspace exceeds 64 MiB")
        output = np.empty((count, positions), float)
        telemetry = {"backend": self.name, "version": self.version,
                     "h2d_bytes": 0, "d2h_bytes": 0,
                     "h2d_ms": 0., "device_compute_ms": 0., "d2h_ms": 0.,
                     "temporary_workspace_bound_bytes": workspace,
                     "memory_before": self._memory()}
        self.synchronize()
        start = perf_counter()
        xp = self.xp
        for begin in range(0, count, query_chunk):
            patch_host = np.ascontiguousarray(batch.patches[begin:begin + query_chunk])
            strip_host = np.ascontiguousarray(batch.strips[begin:begin + query_chunk])
            events = [self._event() for _ in range(4)]
            events[0].record()
            if self.name == "torch":
                patch = xp.from_numpy(patch_host).to(device="cuda")
                strip = xp.from_numpy(strip_host).to(device="cuda")
            else:
                patch, strip = xp.asarray(patch_host), xp.asarray(strip_host)
            events[1].record()
            if self.name == "torch":
                patch = patch.to(dtype=xp.float64)
                strip = strip.to(dtype=xp.float64)
                centered = patch - patch.mean(dim=(1, 2), keepdim=True)
                energy = (centered * centered).sum(dim=(1, 2))[:, None]
                scores = xp.empty((len(patch_host), positions), dtype=xp.float64, device="cuda")
            else:
                patch, strip = patch.astype(xp.float64), strip.astype(xp.float64)
                centered = patch - patch.mean(axis=(1, 2), keepdims=True)
                energy = (centered * centered).sum(axis=(1, 2))[:, None]
                scores = xp.empty((len(patch_host), positions), dtype=xp.float64)
            for offset in range(0, positions, disparity_chunk):
                end = min(offset + disparity_chunk, positions)
                slices = [strip[:, :, column:column + size] for column in range(offset, end)]
                if self.name == "torch":
                    windows = xp.stack(slices, dim=1)
                    windows = windows - windows.mean(dim=(2, 3), keepdim=True)
                    numerator = (windows * centered[:, None]).sum(dim=(2, 3))
                    denominator = xp.sqrt((windows * windows).sum(dim=(2, 3)) * energy)
                    values = numerator / denominator.clamp_min(np.finfo(float).tiny)
                    scores[:, offset:end] = xp.where(denominator > 0, values, 0.).clamp(-1., 1.)
                else:
                    windows = xp.stack(slices, axis=1)
                    windows = windows - windows.mean(axis=(2, 3), keepdims=True)
                    numerator = (windows * centered[:, None]).sum(axis=(2, 3))
                    denominator = xp.sqrt((windows * windows).sum(axis=(2, 3)) * energy)
                    values = numerator / xp.maximum(denominator, np.finfo(float).tiny)
                    scores[:, offset:end] = xp.clip(xp.where(denominator > 0, values, 0.), -1., 1.)
            events[2].record()
            host = scores.cpu().numpy() if self.name == "torch" else xp.asnumpy(scores)
            events[3].record()
            events[3].synchronize()
            output[begin:begin + len(host)] = host
            telemetry["h2d_bytes"] += patch_host.nbytes + strip_host.nbytes
            telemetry["d2h_bytes"] += host.nbytes
            for field, first, last in (("h2d_ms", 0, 1), ("device_compute_ms", 1, 2), ("d2h_ms", 2, 3)):
                telemetry[field] += self._elapsed(events[first], events[last])
            del patch, strip, centered, energy, scores, windows, numerator, denominator, values, slices
        self.synchronize()
        telemetry["wall_ms"] = (perf_counter() - start) * 1000
        telemetry["memory_after"] = self._memory()
        return output, telemetry


def compare_scores(batch, actual, reference):
    """Describe score differences without claiming a proven error envelope."""
    actual, reference = np.asarray(actual), np.asarray(reference)
    if actual.shape != batch.valid.shape or reference.shape != batch.valid.shape:
        raise ValueError("score shapes must match prepared search batch")
    finite = np.isfinite(actual) & np.isfinite(reference)
    error = np.abs(actual[finite] - reference[finite])
    valid = batch.valid & finite
    comparable = valid.any(axis=1)
    got = np.argmax(np.where(valid, actual, -np.inf), axis=1)
    expected = np.argmax(np.where(valid, reference, -np.inf), axis=1)
    return {"max_abs_score_error": float(error.max()) if len(error) else 0.,
            "nonfinite_score_count": int((~finite).sum()),
            "bitwise_score_mismatch_count": int(np.count_nonzero(actual != reference)),
            "valid_argmax_mismatch_count": int(np.count_nonzero((got != expected) & comparable)),
            "comparable_queries": int(comparable.sum()), "certified_error_envelope": False}


def verify_stereo_depth_candidates_shadow(left, right, pixels, *, backend="cupy",
                                          config=None, disparity_bounds=None):
    """Run a bounded forward NCC comparison; return exact full CPU decisions.

    This intentionally adds work. It is an admission experiment, not a production
    speedup. Even apparently well-separated GPU scores cannot bypass the oracle.
    CUDA absence/failure is reported separately from unchanged rejection counts.
    """
    if backend not in ("torch", "cupy"):
        raise ValueError("backend must be 'torch' or 'cupy'")
    pixels = np.asarray(pixels, float).reshape(-1, 2)
    if len(pixels) > 128:
        raise ValueError("shadow batches support at most 128 queries")
    started = perf_counter()
    result, counters = verify_stereo_depth_candidates(left, right, pixels, config, disparity_bounds)
    diagnostics = {"mode": "shadow_cpu_authoritative", "backend": backend,
                   "cpu_oracle_ms": (perf_counter() - started) * 1000,
                   "cpu_fallback_queries": len(pixels), "accelerated_decisions": 0}
    if left is None or right is None:
        diagnostics["status"] = "missing_images"
        return result, counters, diagnostics
    try:
        prep = perf_counter()
        batch = prepare_search_batch(left, right, pixels, config=config, disparity_bounds=disparity_bounds)
        diagnostics["prep_ms"] = (perf_counter() - prep) * 1000
        diagnostics["score_queries"] = len(batch.indices)
        if not len(batch.indices):
            diagnostics["status"] = "no_eligible_score_queries"
            return result, counters, diagnostics
        engine = CudaNccBackend(backend)
        scores, timing = engine.scores(batch)
        diagnostics.update(timing)
        diagnostics.update(compare_scores(batch, scores, opencv_ncc_scores(batch)))
        diagnostics["status"] = "shadow_measured"
    except (ImportError, RuntimeError, MemoryError) as error:
        diagnostics.update(status="cpu_fallback", backend_error_type=type(error).__name__,
                           backend_error=str(error))
    diagnostics["whole_shadow_ms"] = (perf_counter() - started) * 1000
    return result, counters, diagnostics
