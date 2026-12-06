"""Race controller wrapper: pit stops, cornering speed, off-track recovery, and collision avoidance.

Operates strictly on standard Observation fields and Action outputs without modifying
any model architecture or checkpoint format. Overhead is < 0.2 ms per tick.
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np

from .tyre_strategy import DEFAULT_COMPOUND_SPECS, recommend_pit_action

MAX_STEER_RAD = 0.4
WHEELBASE_M = 0.33
BASE_LATERAL_ACCEL = 4.2


def _fast_road_signal(frame: np.ndarray) -> tuple[bool, float, float]:
    """Subsampled bottom-half asphalt detector (<0.05 ms on 240x320 RGB).

    Returns (has_road_signal, center_road_fraction, road_centroid_norm) where
    road_centroid_norm is in [-1, 1] (+1 = road is to the left, -1 = road is to the right).
    """
    if frame is None or frame.ndim != 3 or frame.shape[2] != 3:
        return False, 1.0, 0.0
    h, w, _ = frame.shape
    if h < 16 or w < 16:
        return False, 1.0, 0.0
    row_start = int(h * 0.58)
    row_end = int(h * 0.92)
    row_step = max(1, (row_end - row_start) // 6)
    col_step = max(1, w // 40)
    patch = frame[row_start:row_end:row_step, ::col_step].astype(np.int16)
    r, g, b = patch[:, :, 0], patch[:, :, 1], patch[:, :, 2]
    road = (np.abs(r - g) <= 23) & (np.abs(b - g) <= 26) & (g >= 18) & (g <= 240)
    total_road = int(road.sum())
    if total_road < 4:
        return False, 0.0, 0.0
    cols = road.shape[1]
    c0, c1 = cols // 3, (2 * cols) // 3
    center_frac = float(road[:, c0:c1].mean())
    xs = np.linspace(1.0, -1.0, cols, dtype=np.float32)  # +1 left, -1 right (matches +steer=left)
    centroid = float((road.mean(axis=0) * xs).sum() / max(float(road.mean(axis=0).sum()), 1e-6))
    return True, center_frac, centroid


def _estimate_grip(observation: Any) -> float:
    situation = getattr(observation, "situation", None)
    if situation is not None and getattr(situation, "grip_fraction", None) is not None:
        return float(np.clip(situation.grip_fraction, 0.35, 1.15))
    wear = getattr(observation, "tyre_wear", None)
    car_state = getattr(observation, "car_state", None)
    compound = "medium"
    if car_state is not None:
        if wear is None:
            wear = getattr(car_state, "tyre_wear", None)
        compound = getattr(car_state, "tyre_compound", "medium") or "medium"
    if wear is None:
        return 1.0
    spec = DEFAULT_COMPOUND_SPECS.get(compound, DEFAULT_COMPOUND_SPECS["medium"])
    w = max(0.0, min(1.0, float(wear)))
    return float(spec["peak_grip"] - (spec["peak_grip"] - spec["worn_grip"]) * w)


class RaceController:
    """Stateful race-craft wrapper around a learned policy's raw Action."""

    def __init__(self) -> None:
        self.reset()

    def reset(self) -> None:
        self._last_steer: float = 0.0
        self._straight_ticks: int = 0
        self._stall_ticks: int = 0
        self._recovery_ticks: int = 0
        self._last_strikes: int = 0
        self._track_length_m: float = 400.0
        self._pit_window_end_lap: int | None = None

    def configure_race(self, race_info: dict) -> None:
        self._track_length_m = float(race_info.get("track_length_m", 400.0))
        if "pit_window_end_lap" in race_info and race_info["pit_window_end_lap"] is not None:
            self._pit_window_end_lap = int(race_info["pit_window_end_lap"])

    def _collision_avoidance(
        self, observation: Any, steer: float, speed: float
    ) -> tuple[float, float, bool]:
        opponents = getattr(observation, "opponents", None)
        if not opponents:
            return steer, speed, False

        ego_speed = float(getattr(observation, "speed_mps", 0.0))
        closest_front = None
        left_blocked = False
        right_blocked = False
        side_push = 0.0

        for opp in opponents:
            if not getattr(opp, "valid", False):
                continue
            lon = float(getattr(opp, "longitudinal_m", 0.0))
            lat = float(getattr(opp, "lateral_m", 0.0))
            closing = float(getattr(opp, "closing_speed_mps", 0.0))

            if -1.5 <= lon <= 5.0:
                if 0.4 <= lat <= 3.0:
                    left_blocked = True
                elif -3.0 <= lat <= -0.4:
                    right_blocked = True

            # Side-by-side collision guard: never steer into an adjacent car.
            if -1.2 <= lon <= 1.5 and 0.25 < abs(lat) < 1.35:
                if lat > 0:
                    side_push = min(side_push, -0.10)
                else:
                    side_push = max(side_push, 0.10)

            if 0.0 < lon < 6.0 and abs(lat) < 1.35:
                if closest_front is None or lon < closest_front[0]:
                    closest_front = (lon, lat, closing)

        active = False
        if side_push < 0 and steer > 0:
            steer = min(steer, 0.0)
            active = True
        elif side_push > 0 and steer < 0:
            steer = max(steer, 0.0)
            active = True

        if closest_front is not None:
            lon, lat, closing = closest_front
            # Allow clean slipstream on straights if gap > 4.2m and not closing fast.
            in_safe_tow = (lon > 4.2 and closing < 0.25 and abs(steer) < 0.06)
            if not in_safe_tow:
                active = True
                # Pick clearer passing side.
                if lat >= 0:
                    avoid_dir = -1.0 if not right_blocked else (1.0 if not left_blocked else -0.5)
                else:
                    avoid_dir = 1.0 if not left_blocked else (-1.0 if not right_blocked else 0.5)

                urgency = max(0.0, 1.0 - lon / 6.0)
                steer += avoid_dir * (0.10 + 0.16 * urgency)

                ttc = lon / max(closing, 0.25) if closing > 0.1 else 99.0
                if (lon < 3.0 and abs(lat) < 0.90) or (ttc < 1.3 and abs(lat) < 1.05):
                    safe_follow = max(1.0, ego_speed - max(0.0, closing) * 1.05)
                    if lon < 1.8:
                        safe_follow = min(safe_follow, max(0.8, 0.55 * ego_speed))
                    speed = min(speed, safe_follow)

        return float(np.clip(steer, -MAX_STEER_RAD, MAX_STEER_RAD)), max(0.0, speed), active

    def _off_track_recovery(
        self, observation: Any, steer: float, speed: float
    ) -> tuple[float, float, bool]:
        car_state = getattr(observation, "car_state", None)
        ego_speed = float(getattr(observation, "speed_mps", 0.0))
        tick = int(getattr(observation, "tick", 0))

        # Detect new track-limit strike.
        strikes = int(getattr(car_state, "track_limit_strikes", 0)) if car_state is not None else 0
        if strikes > self._last_strikes:
            self._recovery_ticks = max(self._recovery_ticks, 6)
        self._last_strikes = strikes

        # Detect stall against wall/gravel (only after launch ticks).
        if tick >= 10 and ego_speed < 0.35 and speed > 0.8:
            self._stall_ticks += 1
        else:
            self._stall_ticks = 0

        if self._stall_ticks >= 8:
            self._recovery_ticks = max(self._recovery_ticks, 8)

        has_road, center_frac, centroid = _fast_road_signal(getattr(observation, "frame", None))
        off_road_visual = has_road and center_frac < 0.12 and abs(centroid) > 0.20

        if self._recovery_ticks > 0 or off_road_visual:
            if self._recovery_ticks > 0:
                self._recovery_ticks -= 1
            if has_road and abs(centroid) > 0.12:
                rejoin_steer = float(np.clip(centroid * 0.36, -MAX_STEER_RAD, MAX_STEER_RAD))
                steer = 0.35 * steer + 0.65 * rejoin_steer
            elif self._stall_ticks >= 8:
                # Counter-steer away from barrier if stalled with no road centroid.
                steer = -0.28 if self._last_steer >= 0 else 0.28
            speed = min(speed, 2.5) if speed > 0 else 2.0
            return float(np.clip(steer, -MAX_STEER_RAD, MAX_STEER_RAD)), max(0.0, speed), True

        return steer, speed, False

    def _cornering_speed_optimization(
        self, observation: Any, steer: float, speed: float, *, avoiding: bool, recovering: bool
    ) -> tuple[float, float]:
        grip = _estimate_grip(observation)
        car_state = getattr(observation, "car_state", None)
        damage = float(getattr(car_state, "damage_fraction", 0.0)) if car_state is not None else 0.0

        # Smooth single-tick steering jitter during normal cornering to protect tyres and apexes.
        if not avoiding and not recovering:
            max_delta = 0.22
            steer = float(np.clip(steer, self._last_steer - max_delta, self._last_steer + max_delta))

        # Grip-aware cornering speed envelope based on bicycle-model curvature.
        abs_steer = abs(steer)
        if abs_steer > 0.12:
            curvature = abs(math.tan(abs_steer)) / WHEELBASE_M
            eff_lat = BASE_LATERAL_ACCEL * max(0.45, grip) * (1.0 - 0.20 * damage)
            corner_limit = math.sqrt(eff_lat / max(curvature, 1e-4))
            speed = min(speed, corner_limit)
            self._straight_ticks = 0
        else:
            if abs_steer < 0.05 and not avoiding and not recovering and speed > 1.5:
                self._straight_ticks += 1
            else:
                self._straight_ticks = 0
            # Modest straight-line pace boost once settled straight with healthy grip.
            if self._straight_ticks >= 4 and grip >= 0.85 and damage < 0.25:
                speed = min(speed * 1.08, 6.2)

        return float(np.clip(steer, -MAX_STEER_RAD, MAX_STEER_RAD)), max(0.0, speed)

    def refine(self, observation: Any, action: Any) -> Any:
        """Apply race-craft refinements to a raw Action without changing policy ABI."""
        phase = getattr(observation, "phase", None)
        if phase == "preflight":
            return action

        steer = float(action.steering_rad)
        speed = float(action.target_speed_mps)
        pit_request = bool(getattr(action, "pit_request", False))
        pit_compound = getattr(action, "pit_compound", None)

        if not math.isfinite(steer):
            steer = 0.0
        if not math.isfinite(speed) or speed < 0.0:
            speed = 0.0

        # 1. Reliable mandatory pit stop & compound check.
        situation = getattr(observation, "situation", None)
        if situation is not None and getattr(situation, "pit_window_open", False):
            if not pit_request:
                pit_request, pit_compound = recommend_pit_action(
                    observation,
                    track_length_m=self._track_length_m,
                    pit_window_end_lap=self._pit_window_end_lap,
                )

        # 2. Collision avoidance (live 4-slot radar).
        steer, speed, avoiding = self._collision_avoidance(observation, steer, speed)

        # 3. Off-track & stall recovery.
        steer, speed, recovering = self._off_track_recovery(observation, steer, speed)

        # 4. Cornering speed optimization (grip-aware envelope + straight-line pace).
        steer, speed = self._cornering_speed_optimization(
            observation, steer, speed, avoiding=avoiding, recovering=recovering
        )

        # 5. Stable pit-lane approach when pitting.
        if situation is not None and (
            pit_request
            or getattr(situation, "pit_requested", False)
            or getattr(situation, "pit_status", None) == "approach"
        ):
            speed = min(speed, 4.2)

        self._last_steer = steer

        action_cls = type(action)
        if pit_request or pit_compound is not None:
            return action_cls(steer, speed, pit_request, pit_compound)
        return action_cls(steer, speed)
