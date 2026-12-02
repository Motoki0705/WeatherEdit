"""Render WeatherEdit particle layers for explicit OpenCV cameras."""

from __future__ import annotations

import argparse
import hashlib
import json
import resource
import subprocess
from collections import OrderedDict
from pathlib import Path
from time import monotonic

import numpy as np
from court_weather_particles import GaussianState, ParticleEpisode, read_weather_config

REQUEST_SCHEMA = "weatheredit_court_layer_request_v1"
RESULT_SCHEMA = "weatheredit_court_layer_result_v1"
MIB = 1024**2


def camera_matrices(intrinsics, camera_to_scene, width, height, near, far):
    k = np.asarray(intrinsics, dtype=float).reshape(3, 3)
    pose = np.asarray(camera_to_scene, dtype=float).reshape(4, 4)
    if (
        type(width) is not int
        or type(height) is not int
        or min(width, height) < 1
        or not np.isfinite([near, far]).all()
        or not 0 < near < far
        or not np.isfinite(k).all()
        or min(k[0, 0], k[1, 1]) <= 0
        or not np.array_equal(k[2], [0, 0, 1])
        or np.linalg.det(k) <= 0
        or not np.isfinite(pose).all()
        or not np.array_equal(pose[3], [0, 0, 0, 1])
        or not np.allclose(pose[:3, :3].T @ pose[:3, :3], np.eye(3), atol=1e-6)
        or np.linalg.det(pose[:3, :3]) < 0
    ):
        raise ValueError("Invalid native-raster pinhole camera.")
    view = np.linalg.inv(pose)
    clip = np.zeros((4, 4), dtype=float)
    clip[0, :2] = 2 * k[0, :2] / width
    clip[1, :2] = 2 * k[1, :2] / height
    # ndc2Pix(x, W) = ((x + 1) * W - 1) / 2.
    clip[0, 2] = 2 * (k[0, 2] + 0.5) / width - 1
    clip[1, 2] = 2 * (k[1, 2] + 0.5) / height - 1
    clip[2, 2], clip[2, 3] = far / (far - near), -near * far / (far - near)
    clip[3, 2] = 1
    return (
        k,
        np.ascontiguousarray(view.T, dtype=np.float32),
        np.ascontiguousarray((clip @ view).T, dtype=np.float32),
    )


def rasterize(state: GaussianState, row: dict, depth: np.ndarray, bin_limit: int):
    import torch
    from diff_gaussian_rasterization import _C

    width, height, near, far = (
        row[key] for key in ("width", "height", "near_z", "far_z")
    )
    if depth.shape != (height, width) or not (depth > 0).all():
        raise ValueError("Proxy must contain positive camera Z or +inf open rays.")
    k, view, projection = camera_matrices(
        row["K"], row["camera_to_scene"], width, height, near, far
    )

    def cuda(array):
        return torch.from_numpy(np.ascontiguousarray(array, dtype=np.float32)).to(
            "cuda"
        )

    arrays = [
        state.position,
        state.linear_rgb,
        state.opacity,
        state.scale,
        state.quaternion_wxyz,
        view,
        projection,
        depth,
    ]
    inputs = [cuda(array) for array in arrays]
    begin, end = (
        torch.cuda.Event(enable_timing=True),
        torch.cuda.Event(enable_timing=True),
    )
    begin.record()
    overlap, rgb, transmittance = _C.rasterize_weather(
        *inputs,
        float(k[0, 0]),
        float(k[1, 1]),
        float(k[0, 1]),
        float(k[1, 0]),
        near,
        far,
        bin_limit,
    )
    end.record()
    end.synchronize()
    return (
        rgb.permute(1, 2, 0).cpu().numpy(),
        transmittance.cpu().numpy(),
        overlap,
        begin.elapsed_time(end),
    )


def gpu_usage():
    reply = subprocess.check_output(
        [
            "nvidia-smi",
            "--query-gpu=memory.used,memory.total",
            "--format=csv,noheader,nounits",
        ],
        text=True,
        timeout=10,
    ).splitlines()
    if len(reply) != 1:
        raise ValueError("Expected a single local NVIDIA GPU for the smoke budget.")
    used, total = (int(field.strip()) for field in reply[0].split(","))
    return used, total


def _sampling_digest(state):
    digest = hashlib.sha256()
    for array in (
        state.position,
        state.scale,
        state.quaternion_wxyz,
        state.opacity,
        state.linear_rgb,
    ):
        digest.update(memoryview(np.ascontiguousarray(array)).cast("B"))
    return digest.hexdigest()


def render_request(path: Path) -> Path:
    import torch

    request = json.loads(path.read_text())
    if request.get("schema") != REQUEST_SCHEMA:
        raise ValueError("Unexpected WeatherEdit request schema.")
    output = Path(request["output_directory"])
    output.mkdir(parents=True, exist_ok=False)
    config = read_weather_config(Path(request["weather_config"]))
    cap = request["max_gpu_mib"]
    baseline, _ = gpu_usage()
    device_total = torch.cuda.get_device_properties(0).total_memory
    # Preserve headroom for the driver and underlying CUDA library allocations.
    allowed = (cap - baseline - 512) * MIB
    if allowed <= 0:
        raise RuntimeError(
            f"Initial GPU usage {baseline} MiB leaves no headroom under {cap} MiB."
        )
    torch.cuda.set_per_process_memory_fraction(min(1.0, allowed / device_total))
    bin_limit = allowed
    scene = request["scene"]
    episodes: OrderedDict[tuple, ParticleEpisode] = OrderedDict()
    latest_key = None
    latest_state = None
    latest_digest = None
    results = []
    peak = baseline
    finished = set()
    for row in request["views"]:
        key = row["id"]
        if not key or Path(key).name != key or key in {".", ".."} or key in finished:
            raise ValueError(f"Unsafe or duplicate WeatherEdit view ID: {key!r}")
        finished.add(key)
        started = monotonic()
        if "known_gaussians" in row:
            with np.load(row["known_gaussians"], allow_pickle=False) as known:
                state = GaussianState(
                    **{k: known[k] for k in GaussianState.__dataclass_fields__}
                )
            state_digest = _sampling_digest(state)
        else:
            weather, recipe = row["weather"], row["recipe"]
            effect = weather["kind"]
            episode_id = (
                effect,
                weather["strength"],
                weather["particle_seed"],
                recipe["count"],
                recipe["scale_factor"],
                recipe["opacity_factor"],
                recipe.get("opacity_rule", "linear"),
            )
            state_key = (*episode_id, weather["time_tick"])
            if state_key != latest_key:
                if episode_id not in episodes:
                    if len(episodes) == 2:
                        episodes.popitem(last=False)
                    episodes[episode_id] = ParticleEpisode(
                        config[effect],
                        scene["minimum_m"],
                        scene["maximum_m"],
                        scene["nht_from_court"],
                        scene["source_unit_m"],
                        *episode_id,
                    )
                episodes.move_to_end(episode_id)
                latest_state = episodes[episode_id].at_tick(weather["time_tick"])
                latest_digest = _sampling_digest(latest_state)
                latest_key = state_key
            state, state_digest = latest_state, latest_digest
        proxy = np.load(row["proxy_z"], allow_pickle=False)
        torch.cuda.reset_peak_memory_stats()
        rgb, t, overlap, cuda_ms = rasterize(state, row, proxy, bin_limit)
        if (
            not np.isfinite(rgb).all()
            or not np.isfinite(t).all()
            or np.any((t < 0) | (t > 1))
        ):
            raise RuntimeError(f"Invalid weather layer: {key}")
        used, total = gpu_usage()
        peak = max(peak, used)
        if used > cap:
            raise RuntimeError(f"Measured GPU usage {used} MiB exceeds {cap} MiB.")
        name = key + ".npz"
        np.savez(output / name, premultiplied_linear_rgb=rgb, transmittance=t)
        measurement = {
            "id": key,
            "file": name,
            "sampled_state_sha256": state_digest,
            "gaussians": len(state.position),
            "tile_overlaps": overlap,
            "raster_cuda_ms": cuda_ms,
            "elapsed_seconds": monotonic() - started,
            "peak_allocated_bytes": torch.cuda.max_memory_allocated(),
            "peak_reserved_bytes": torch.cuda.max_memory_reserved(),
            "host_peak_rss_bytes": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
            * 1024,
            "gpu_used_mib": used,
            "gpu_total_mib": total,
            "output_bytes": (output / name).stat().st_size,
        }
        results.append(measurement)
        with (output / "measurements.jsonl").open("a") as log:
            log.write(json.dumps(measurement, allow_nan=False) + "\n")
    result = output / "render.json"
    result.write_text(
        json.dumps(
            {
                "schema": RESULT_SCHEMA,
                "views": results,
                "gpu_baseline_mib": baseline,
                "peak_sampled_gpu_mib": peak,
                "host_peak_rss_bytes": resource.getrusage(
                    resource.RUSAGE_SELF
                ).ru_maxrss
                * 1024,
            },
            allow_nan=False,
            indent=2,
        )
        + "\n"
    )
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--request", required=True, type=Path)
    args = parser.parse_args()
    print(render_request(args.request))


if __name__ == "__main__":
    main()
