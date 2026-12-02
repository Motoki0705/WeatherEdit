"""WeatherEdit General_Scene particles on a fixed court grid."""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

# WeatherEdit +Y is down. Preserve handedness while mapping it to court -Z.
COURT_FROM_WEATHER = np.array([[1, 0, 0], [0, 0, 1], [0, -1, 0]], dtype=float)
VECTORS = {
    "scaling_mean",
    "scaling_std",
    "rotation_axis",
    "velocity",
}
SCALARS = {"opacity_mean", "opacity_std", "features_dc"}


def _reject_duplicates(items):
    result = dict(items)
    if len(result) != len(items):
        raise ValueError("Duplicate weather config keys.")
    return result


def _number(value):
    if type(value) not in {int, float} or not math.isfinite(value):
        raise ValueError("Expected a finite weather parameter.")
    return float(value)


def read_weather_config(path: Path) -> dict:
    """Read the shipped General_Scene config and validate every entry."""
    data = json.loads(path.read_text(), object_pairs_hook=_reject_duplicates)
    if not isinstance(data, dict) or not {"rain", "fog"} <= data.keys() <= {
        "rain",
        "fog",
        "snow",
    }:
        raise ValueError("Expected rain and fog, with optional snow configuration.")
    for name, row in data.items():
        if not isinstance(row, dict) or row.keys() != VECTORS | SCALARS | {"nums"}:
            raise ValueError(f"Invalid fields for {name}.")
        if type(row["nums"]) is not int or row["nums"] <= 0:
            raise ValueError(f"Invalid particle count for {name}.")
        for key in VECTORS:
            values = row[key]
            if not isinstance(values, list) or len(values) != 3:
                raise ValueError(f"{name}.{key} requires a 3-vector.")
            row[key] = [_number(x) for x in values]
        for key in SCALARS:
            row[key] = _number(row[key])
        if (
            min(row["scaling_mean"]) <= 0
            or min(row["scaling_std"]) < 0
            or not 0 <= row["opacity_mean"] <= 1
            or row["opacity_std"] < 0
            or not 0 <= row["features_dc"] <= 1
        ):
            raise ValueError(f"Invalid scale, opacity, or DC color for {name}.")
    return data


@dataclass(frozen=True)
class GaussianState:
    position: np.ndarray
    scale: np.ndarray
    quaternion_wxyz: np.ndarray
    opacity: np.ndarray
    linear_rgb: np.ndarray


class ParticleEpisode:
    """A PCG64 sample of upstream GaussianParticle distributions.

    Longitudinal axes, weather box, and tick spacing are explicit. Position
    wraps across the box with overshoot preserved. A tick never mutates state.
    """

    def __init__(
        self,
        row,
        minimum_m,
        maximum_m,
        nht_from_court,
        source_unit_m,
        effect,
        strength,
        seed,
        count,
        scale_factor,
        opacity_factor,
        opacity_rule="linear",
    ):
        if effect not in {"rain", "fog"} or strength not in {"weak", "medium"}:
            raise ValueError(
                "Expected a frozen rain/fog effect and weak/medium assignment."
            )
        if type(seed) is not int or not 0 <= seed < 2**64:
            raise ValueError("Seed must be an unsigned 64-bit integer.")
        if type(count) is not int or count <= 0:
            raise ValueError("Particle count must be a positive integer.")
        if any(_number(v) <= 0 for v in (source_unit_m, scale_factor, opacity_factor)):
            raise ValueError("Unit and multipliers must be positive.")
        if opacity_rule not in {"linear", "optical_depth"}:
            raise ValueError("Expected linear or optical_depth opacity.")
        low, high = (
            np.asarray(minimum_m, dtype=float),
            np.asarray(maximum_m, dtype=float),
        )
        if (
            low.shape != (3,)
            or high.shape != (3,)
            or not np.isfinite([low, high]).all()
            or not (high > low).all()
        ):
            raise ValueError("Expected finite increasing court bounds.")
        transform = np.asarray(nht_from_court, dtype=float).reshape(4, 4)
        self.nht_scale = np.linalg.norm(transform[:3, 0])
        if (
            not np.isfinite(transform).all()
            or self.nht_scale <= 0
            or not np.array_equal(transform[3], [0, 0, 0, 1])
        ):
            raise ValueError("Expected a positive finite nht_from_court similarity.")
        rotation = transform[:3, :3] / self.nht_scale
        if (
            not np.allclose(rotation @ rotation.T, np.eye(3), atol=1e-6)
            or np.linalg.det(rotation) < 0
        ):
            raise ValueError("Expected a proper uniformly scaled court rotation.")

        self.center_m = (high + low) / 2
        extent = high - low
        self.extent_weather_m = extent[[0, 2, 1]]
        self.nht_from_court = transform
        self.velocity_weather_m = np.asarray(row["velocity"]) * source_unit_m
        self.velocity_court_m = COURT_FROM_WEATHER @ self.velocity_weather_m

        # Keep per-effect, per-strength streams independent even for equal seed.
        rng = np.random.Generator(
            np.random.PCG64(
                np.random.SeedSequence(
                    [seed, (effect == "fog"), (strength == "medium")]
                )
            )
        )
        self.initial = rng.random((count, 3)) * self.extent_weather_m
        scale = rng.normal(row["scaling_mean"], row["scaling_std"], size=(count, 3))
        self.scale = (
            np.maximum(scale, 1e-4) * source_unit_m * scale_factor * self.nht_scale
        ).astype(np.float32)

        axis = np.asarray(row["rotation_axis"], dtype=float)
        axis_norm = np.linalg.norm(axis)
        if axis_norm:
            angles = rng.normal(-math.pi / 32, math.pi / 64, size=count)
            local = Rotation.from_rotvec(angles[:, None] * (axis / axis_norm))
            orient = Rotation.from_matrix(rotation @ COURT_FROM_WEATHER) * local
            quaternion = orient.as_quat(scalar_first=True)
        else:
            # Preserve the equal seeded draw schedule for position/appearance.
            rng.normal(-math.pi / 32, math.pi / 64, size=count)
            orient = Rotation.from_matrix(rotation @ COURT_FROM_WEATHER)
            quaternion = np.broadcast_to(orient.as_quat(scalar_first=True), (count, 4))
        self.quaternion_wxyz = quaternion.astype(np.float32)
        opacity = rng.normal(row["opacity_mean"], row["opacity_std"], size=count)
        if opacity_rule == "optical_depth":
            self.opacity = (1 - (1 - np.clip(opacity, 0, 1)) ** opacity_factor).astype(
                np.float32
            )
        else:
            self.opacity = np.clip(opacity * opacity_factor, 0, 1).astype(np.float32)

        # General_Scene uses SH0 * features_dc + 0.5 in the image encoding.
        encoded = 0.28209479177387814 * row["features_dc"] + 0.5
        linear = (
            encoded / 12.92
            if encoded <= 0.04045
            else ((encoded + 0.055) / 1.055) ** 2.4
        )
        self.linear_rgb = np.full((count, 3), linear, dtype=np.float32)

    def at_tick(self, tick: int) -> GaussianState:
        if type(tick) is not int or not 0 <= tick <= 2**53 - 1:
            raise ValueError("Expected a nonnegative exact integer weather tick.")
        weather = np.mod(
            self.initial + tick * self.velocity_weather_m, self.extent_weather_m
        )
        court = (
            weather - self.extent_weather_m / 2
        ) @ COURT_FROM_WEATHER.T + self.center_m
        transform = self.nht_from_court
        position = court @ transform[:3, :3].T + transform[:3, 3]
        return GaussianState(
            position.astype(np.float32),
            self.scale,
            self.quaternion_wxyz,
            self.opacity,
            self.linear_rgb,
        )
