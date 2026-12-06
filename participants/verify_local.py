"""Offline local verification for staged Grand Prix weights and inference latency."""

from __future__ import annotations

import argparse
from dataclasses import dataclass, field
import json
import math
from pathlib import Path
import sys
from time import perf_counter
import types

import numpy as np

MAX_FILE_BYTES = 25 * 1024 * 1024
MAX_TREE_BYTES = 100 * 1024 * 1024
RACE_DEADLINE_MS = 50.0


def _ensure_stub_policy_module() -> None:
    if "simulation.grand_prix.policy" in sys.modules:
        return
    try:
        __import__("simulation.grand_prix.policy")
        return
    except ModuleNotFoundError:
        pass

    @dataclass
    class Action:
        steering_rad: float
        target_speed_mps: float
        pit_request: bool = False
        pit_compound: str | None = None

    @dataclass
    class OpponentReading:
        valid: bool = False
        range_m: float = 0.0
        longitudinal_m: float = 0.0
        lateral_m: float = 0.0
        side: float = 0.0
        track_gap_m: float = 0.0
        closing_speed_mps: float = 0.0
        track_closing_speed_mps: float = 0.0
        relative_heading_rad: float = 0.0
        length_m: float = 0.0
        width_m: float = 0.0

    @dataclass
    class CarState:
        damage_fraction: float = 0.0
        tyre_wear: float = 0.0
        tyre_compound: str = "medium"
        track_limit_strikes: int = 0

    @dataclass
    class RaceSituation:
        position: int = 1
        lap: int = 3
        total_laps: int = 10
        gap_ahead_m: float | None = 5.0
        gap_behind_m: float | None = 5.0
        grip_fraction: float = 0.95
        tyre_compound: str = "medium"
        tyre_age_laps: int = 3
        compounds_used: tuple[str, ...] = ("medium",)
        track_degradation: float = 1.0
        track_abrasion: float = 1.0
        two_compound_satisfied: bool = False
        pit_window_open: bool = True
        pit_status: str = "open"
        pit_requested: bool = False
        pit_compound_requested: str | None = None
        mandatory_stop_served: bool = False

    @dataclass
    class Observation:
        frame: np.ndarray
        speed_mps: float
        tick: int
        phase: str
        previous_frame: np.ndarray | None = None
        opponents: tuple[OpponentReading, ...] = field(
            default_factory=lambda: tuple(OpponentReading() for _ in range(4))
        )
        car_state: CarState | None = None
        situation: RaceSituation | None = None
        tyre_wear: float | None = None

    sim = types.ModuleType("simulation")
    gp = types.ModuleType("simulation.grand_prix")
    pol = types.ModuleType("simulation.grand_prix.policy")
    pol.Action = Action
    pol.Observation = Observation
    pol.OpponentReading = OpponentReading
    pol.CarState = CarState
    pol.RaceSituation = RaceSituation
    pol.OPPONENT_SLOTS = 4
    sys.modules["simulation"] = sim
    sys.modules["simulation.grand_prix"] = gp
    sys.modules["simulation.grand_prix.policy"] = pol


def verify(weights_dir: Path, ticks: int = 50, max_ms: float = RACE_DEADLINE_MS) -> dict:
    files = [p for p in weights_dir.rglob("*") if p.is_file()]
    if not files:
        raise FileNotFoundError(f"No files found in {weights_dir}")
    total_bytes = sum(p.stat().st_size for p in files)
    largest = max(p.stat().st_size for p in files)
    if largest > MAX_FILE_BYTES:
        raise ValueError(f"Weight file exceeds 25 MiB limit: {largest / (1024 * 1024):.2f} MiB")
    if total_bytes > MAX_TREE_BYTES:
        raise ValueError(f"Weights directory exceeds 100 MiB limit: {total_bytes / (1024 * 1024):.2f} MiB")

    _ensure_stub_policy_module()
    from driver import Drive
    from simulation.grand_prix.policy import CarState, Observation, OpponentReading, RaceSituation

    t0 = perf_counter()
    policy = Drive()
    policy.load(weights_dir)
    load_s = perf_counter() - t0
    if load_s >= 10.0:
        raise RuntimeError(f"Startup load took {load_s:.2f}s (limit: 10s)")

    tyre = policy.choose_starting_tyre({"total_laps": 10, "track_length_m": 400.0, "track_degradation": 1.0})
    if tyre not in ("soft", "medium", "hard"):
        raise ValueError(f"Invalid starting tyre: {tyre!r}")

    rng = np.random.default_rng(0)
    frames = rng.integers(0, 256, (ticks + 1, 240, 320, 3), dtype=np.uint8)
    opponents = (
        OpponentReading(valid=True, range_m=10.0, longitudinal_m=9.5, lateral_m=1.2),
        OpponentReading(), OpponentReading(), OpponentReading(),
    )
    car_state = CarState(damage_fraction=0.0, tyre_wear=0.35, track_limit_strikes=0, tyre_compound=tyre)
    situation = RaceSituation(
        position=1,
        lap=3,
        total_laps=10,
        gap_ahead_m=5.0,
        gap_behind_m=5.0,
        grip_fraction=0.95,
        pit_window_open=True,
        pit_status="open",
        pit_requested=False,
        mandatory_stop_served=False,
        tyre_compound=tyre,
        tyre_age_laps=3,
        compounds_used=(tyre,),
        track_degradation=1.0,
        track_abrasion=1.0,
        two_compound_satisfied=False,
    )

    latencies_ms = []
    for tick in range(ticks):
        obs = Observation(
            frame=frames[tick + 1],
            speed_mps=3.0,
            tick=tick,
            phase="race",
            previous_frame=frames[tick] if tick > 0 else None,
            opponents=opponents,
            car_state=car_state,
            situation=situation,
            tyre_wear=0.35,
        )
        start = perf_counter()
        action = policy.drive(obs)
        latencies_ms.append((perf_counter() - start) * 1000.0)
        if not math.isfinite(action.steering_rad):
            raise ValueError(f"Non-finite steering_rad at tick {tick}: {action.steering_rad}")
        if not math.isfinite(action.target_speed_mps) or action.target_speed_mps < 0:
            raise ValueError(f"Invalid target_speed_mps at tick {tick}: {action.target_speed_mps}")

    p95 = float(np.percentile(latencies_ms, 95))
    peak = float(np.max(latencies_ms))
    report = {
        "valid": peak < max_ms,
        "weights_dir": str(weights_dir),
        "files": [p.name for p in files],
        "total_mib": round(total_bytes / (1024 * 1024), 3),
        "load_s": round(load_s, 3),
        "starting_tyre": tyre,
        "mean_ms": round(float(np.mean(latencies_ms)), 3),
        "p95_ms": round(p95, 3),
        "max_ms": round(peak, 3),
    }
    if peak >= max_ms:
        raise RuntimeError(f"Inference peak {peak:.2f}ms >= {max_ms:.1f}ms limit")
    return report


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--weights", required=True, type=Path)
    parser.add_argument("--ticks", type=int, default=50)
    parser.add_argument("--max-ms", type=float, default=RACE_DEADLINE_MS)
    args = parser.parse_args()
    report = verify(args.weights, ticks=args.ticks, max_ms=args.max_ms)
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
