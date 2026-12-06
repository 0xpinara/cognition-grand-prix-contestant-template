"""F1-style tyre compound and pit strategy helpers for contestant policies.

Policies can replace or fine-tune these decisions using their own learned models.
All decisions rely only on race telemetry and circuit degradation signals — never
hardcoded track names.
"""

from __future__ import annotations

from typing import Mapping

COMPOUNDS = ("soft", "medium", "hard")

# Fallback compound specs matching the official Grand Prix simulator.
DEFAULT_COMPOUND_SPECS: dict[str, dict[str, float]] = {
    "soft": {"peak_grip": 1.08, "worn_grip": 0.56, "wear_rate": 1.55, "cliff_wear": 0.68, "cliff_drop": 0.18},
    "medium": {"peak_grip": 1.00, "worn_grip": 0.65, "wear_rate": 1.00, "cliff_wear": 0.78, "cliff_drop": 0.12},
    "hard": {"peak_grip": 0.94, "worn_grip": 0.74, "wear_rate": 0.62, "cliff_wear": 0.88, "cliff_drop": 0.08},
}


def _grip_at_wear(spec: Mapping[str, float], wear: float) -> float:
    clamped = max(0.0, min(1.0, float(wear)))
    base = spec["peak_grip"] - (spec["peak_grip"] - spec["worn_grip"]) * clamped
    cliff = spec["cliff_wear"]
    cliff_penalty = 0.0
    if clamped > cliff:
        over = (clamped - cliff) / max(1e-6, 1.0 - cliff)
        cliff_penalty = spec["cliff_drop"] * (over * over)
    return max(0.35, base - cliff_penalty)


def _estimate_lap_wear(
    compound: str,
    track_length_m: float,
    track_degradation: float,
    total_laps: int,
    specs: Mapping[str, Mapping[str, float]],
) -> float:
    base_per_m = 0.00022 if total_laps >= 8 else 0.0005
    lateral_factor = 1.35
    return track_length_m * base_per_m * lateral_factor * track_degradation * specs[compound]["wear_rate"]


def _stint_score(
    compound: str,
    laps: int,
    track_length_m: float,
    track_degradation: float,
    total_laps: int,
    specs: Mapping[str, Mapping[str, float]],
) -> float:
    """Higher is faster: sum of average grip across each lap of a stint."""
    spec = specs[compound]
    lap_wear = _estimate_lap_wear(compound, track_length_m, track_degradation, total_laps, specs)
    total = 0.0
    for lap_index in range(laps):
        mid_wear = min(1.0, (lap_index + 0.5) * lap_wear)
        end_wear = min(1.0, (lap_index + 1.0) * lap_wear)
        grip = 0.5 * (_grip_at_wear(spec, mid_wear) + _grip_at_wear(spec, end_wear))
        if end_wear > spec["cliff_wear"]:
            grip -= 0.08 * (end_wear - spec["cliff_wear"])
        total += grip
    return total


def choose_starting_tyre(race_info: Mapping[str, object]) -> str:
    """Select the starting dry compound ('soft', 'medium', or 'hard') for a race."""
    available = tuple(race_info.get("available_compounds") or COMPOUNDS)
    specs = race_info.get("compounds") or DEFAULT_COMPOUND_SPECS
    total_laps = int(race_info.get("total_laps", 10))
    track_length_m = float(race_info.get("track_length_m", 400.0))
    track_deg = float(race_info.get("track_degradation", 1.0))
    pit_start = max(1, int(race_info.get("pit_window_start_lap", 2)))
    pit_end = min(total_laps - 1, int(race_info.get("pit_window_end_lap", max(2, total_laps - 1))))
    require_two = bool(race_info.get("mandatory_two_compounds", True))

    best_score = float("-inf")
    best_first = "medium"
    for first in available:
        for second in available:
            if require_two and first == second and len(available) > 1:
                continue
            for pit_lap in range(pit_start, max(pit_start, pit_end) + 1):
                stint1 = pit_lap
                stint2 = max(1, total_laps - pit_lap)
                score = (
                    _stint_score(first, stint1, track_length_m, track_deg, total_laps, specs)
                    + _stint_score(second, stint2, track_length_m, track_deg, total_laps, specs)
                )
                if score > best_score:
                    best_score = score
                    best_first = first
    return best_first


def choose_pit_compound(
    *,
    current_compound: str,
    compounds_used: tuple[str, ...],
    remaining_laps: int,
    track_degradation: float,
    total_laps: int = 10,
    track_length_m: float = 400.0,
    two_compound_satisfied: bool = False,
) -> str:
    """Pick the best tyre compound to fit at a pit stop for the remaining laps."""
    candidates = [
        c for c in COMPOUNDS
        if two_compound_satisfied or c not in compounds_used or len(COMPOUNDS) == 1
    ]
    if not candidates:
        candidates = [c for c in COMPOUNDS if c != current_compound] or ["medium"]
    best = candidates[0]
    best_score = float("-inf")
    stint = max(1, remaining_laps)
    for compound in candidates:
        score = _stint_score(compound, stint, track_length_m, track_degradation, total_laps, DEFAULT_COMPOUND_SPECS)
        if score > best_score:
            best_score = score
            best = compound
    return best


def recommend_pit_action(
    observation,
    *,
    track_length_m: float = 400.0,
    pit_window_end_lap: int | None = None,
) -> tuple[bool, str | None]:
    """Return (pit_request, pit_compound) from the live RaceSituation."""
    situation = getattr(observation, "situation", None)
    if situation is None or not situation.pit_window_open or situation.pit_requested:
        return False, None

    wear = observation.tyre_wear
    car_state = getattr(observation, "car_state", None)
    if wear is None and car_state is not None:
        wear = car_state.tyre_wear
    wear = 0.0 if wear is None else float(wear)
    damage = float(getattr(car_state, "damage_fraction", 0.0)) if car_state is not None else 0.0

    compound = getattr(situation, "tyre_compound", "medium")
    spec = DEFAULT_COMPOUND_SPECS.get(compound, DEFAULT_COMPOUND_SPECS["medium"])
    remaining = max(1, situation.total_laps - situation.lap)
    used = tuple(getattr(situation, "compounds_used", (compound,)))
    satisfied = bool(getattr(situation, "two_compound_satisfied", len(set(used)) >= 2))
    track_deg = float(getattr(situation, "track_degradation", 1.0))

    window_end = (
        min(situation.total_laps - 1, pit_window_end_lap)
        if pit_window_end_lap is not None
        else max(2, situation.total_laps - 1)
    )
    # Give two laps of margin before the pit window closes so the mandatory stop is never missed.
    late_window_lap = situation.lap >= max(2, window_end - 1)
    near_cliff = wear >= spec["cliff_wear"] - 0.10
    heavy_damage = damage >= 0.45 and remaining >= 2
    must_serve = not situation.mandatory_stop_served or not satisfied
    should_pit = (
        (must_serve and (near_cliff or late_window_lap or heavy_damage))
        or (wear >= spec["cliff_wear"] + 0.04 and remaining >= 2)
        or (damage >= 0.65 and remaining >= 2)
    )
    if not should_pit:
        return False, None

    next_compound = choose_pit_compound(
        current_compound=compound,
        compounds_used=used,
        remaining_laps=remaining,
        track_degradation=track_deg,
        total_laps=situation.total_laps,
        track_length_m=track_length_m,
        two_compound_satisfied=satisfied,
    )
    return True, next_compound
