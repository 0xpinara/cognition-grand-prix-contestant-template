"""NumPy inference for a CUDA-trained Grand Prix policy. No run-time GPU needed."""

from dataclasses import asdict
from pathlib import Path

import numpy as np

try:
    from simulation.grand_prix.policy import Action, Observation, OPPONENT_SLOTS
except ModuleNotFoundError:
    Action = Observation = object
    OPPONENT_SLOTS = 4

from .pretrained_policy import _limit_blas_threads
from .tyre_strategy import choose_pit_compound, choose_starting_tyre as default_starting_tyre, recommend_pit_action

CHECKPOINT = "grand-prix.weights.npz"
LEGACY_IMAGE_SHAPE = (60, 80, 3)
IMAGE_SHAPE = (240, 320, 3)
CHECKPOINT_VERSION = 3
CHECKPOINT_IMAGE_SHAPES = {1: LEGACY_IMAGE_SHAPE, 2: IMAGE_SHAPE, CHECKPOINT_VERSION: IMAGE_SHAPE}
STRIDES = (2, 2, 2)
CONVS = ((16, 3, 5, 5), (32, 16, 3, 3), (48, 32, 3, 3))
LEGACY_NUM_CONTEXT = 12
RADAR_FIELDS = (
    ("range_m", 30), ("longitudinal_m", 30), ("lateral_m", 30), ("side", 1),
    ("track_gap_m", 30), ("closing_speed_mps", 8), ("track_closing_speed_mps", 8),
    ("relative_heading_rad", np.pi), ("length_m", 1), ("width_m", 1),
)
NUM_CONTEXT = LEGACY_NUM_CONTEXT + 5 + OPPONENT_SLOTS * (1 + len(RADAR_FIELDS))


def model_layout(version):
    if version == CHECKPOINT_VERSION:
        return ((16, 6, 5, 5), *CONVS[1:]), (4, *STRIDES[1:]), NUM_CONTEXT
    return CONVS, STRIDES, LEGACY_NUM_CONTEXT


def flattened_size(image_shape, version=CHECKPOINT_VERSION):
    height, width, channels = image_shape
    convs, strides, _ = model_layout(version)
    for (channels, _, kernel_h, kernel_w), stride in zip(convs, strides):
        height = (height - kernel_h) // stride + 1
        width = (width - kernel_w) // stride + 1
    return channels * height * width


def weight_shapes(image_shape, version):
    convs, _, num_context = model_layout(version)
    shapes = {f"conv{i}.{param}": shape for i, dims in enumerate(convs)
              for param, shape in (("weight", dims), ("bias", dims[:1]))}
    shapes.update({"fc.weight": (128, flattened_size(image_shape, version) + num_context), "fc.bias": (128,),
                   "output.weight": (3, 128), "output.bias": (3,)})
    return shapes


_CHECKPOINT_LAYOUTS = {weight_shapes(shape, version)["fc.weight"]: (version, shape)
                       for version, shape in CHECKPOINT_IMAGE_SHAPES.items()}


def checkpoint_layout(weights):
    return _CHECKPOINT_LAYOUTS[weights["fc.weight"].shape]


def pool_frame(frame: np.ndarray, image_shape=IMAGE_SHAPE) -> np.ndarray:
    if frame.shape == image_shape:
        return frame
    height, width, channels = image_shape
    input_height, input_width, input_channels = frame.shape
    if input_channels != channels or input_height % height or input_width % width:
        raise ValueError(f"RGB frame shape {frame.shape} must be a multiple of policy input {image_shape}")
    blocks = frame.reshape(height, input_height // height, width, input_width // width, channels)
    return blocks.mean(axis=(1, 3), dtype=np.float32).astype(np.uint8)


def resize_observation_frame(frame: np.ndarray, image_shape) -> np.ndarray:
    height, width, channels = image_shape
    if frame.ndim == 3:
        input_height, input_width, input_channels = frame.shape
        if input_channels == channels and input_height and input_width:
            if input_height % height == 0 and input_width % width == 0:
                return pool_frame(frame, image_shape)
            if height % input_height == 0 and width % input_width == 0:
                return frame.repeat(height // input_height, axis=0).repeat(width // input_width, axis=1)
    raise ValueError(f"RGB frame shape {frame.shape} must have the same channels and dimensions that "
                     f"are integer multiples or divisors of policy input {image_shape}")


def context(speed, wear=None, situation=None):
    if situation is None:
        return np.array([speed / 8, 0, 0, 1, 0, 0, 1, 1, 0, 0, 0, 0], dtype=np.float32)

    def gap(name):
        value = situation[name]
        return 1.0 if value is None else min(1.0, value / 20)

    return np.array([
        speed / 8, 1, wear or 0.0, situation["grip_fraction"],
        situation["lap"] / situation["total_laps"], situation["position"] / 12,
        gap("gap_ahead_m"), gap("gap_behind_m"),
        situation["pit_window_open"], situation["pit_requested"], situation["mandatory_stop_served"],
        situation["pit_status"] == "approach",
    ], dtype=np.float32)


def observation_context(speed, wear=None, situation=None, *, car_state=None, opponents=(),
                        has_previous=False, version=CHECKPOINT_VERSION):
    base = context(speed, wear, situation)
    if version != CHECKPOINT_VERSION:
        return base
    state = car_state or {}
    own = [has_previous, car_state is not None, state.get("damage_fraction", 0),
           state.get("tyre_wear", wear or 0), min(state.get("track_limit_strikes", 0) / 10, 1)]
    radar = np.zeros((OPPONENT_SLOTS, 1 + len(RADAR_FIELDS)), dtype=np.float32)
    for features, reading in zip(radar, opponents):
        if reading["valid"]:
            features[:] = [1, *(np.clip(reading[name] / scale, -1, 1) for name, scale in RADAR_FIELDS)]
    return np.concatenate((base, np.asarray(own, dtype=np.float32), radar.ravel()))


def observation_image(frame, previous, image_shape, version):
    current = resize_observation_frame(frame, image_shape)
    if version != CHECKPOINT_VERSION:
        return current
    history = current if previous is None else resize_observation_frame(previous, image_shape)
    return np.concatenate((current, history), axis=-1)


def load_weights(path):
    with np.load(path, allow_pickle=False) as checkpoint:
        version = checkpoint["version"].item()
        if version not in CHECKPOINT_IMAGE_SHAPES:
            raise ValueError("expected Grand Prix checkpoint version 1, 2 or 3")
        shapes = weight_shapes(CHECKPOINT_IMAGE_SHAPES[version], version)
        weights = {key: checkpoint[key] for key in shapes}
    if any(w.shape != shapes[key] or w.dtype != np.float32 or not np.isfinite(w).all()
           for key, w in weights.items()):
        raise ValueError("invalid Grand Prix weight tensors")
    return weights


def _conv(x, w, b, stride):
    from numpy.lib.stride_tricks import sliding_window_view

    _, channels, kernel, _ = w.shape
    windows = sliding_window_view(x, (kernel, kernel), axis=(1, 2))[:, ::stride, ::stride]
    _, h, width, _, _ = windows.shape
    patches = windows.transpose(1, 2, 0, 3, 4).reshape(h * width, channels * kernel * kernel)
    y = np.einsum("ij,kj->ik", patches, w.reshape(len(w), -1)) + b
    return np.maximum(y, 0).T.reshape(len(w), h, width)


class Driver:
    def load(self, weights_dir: Path | None) -> None:
        if weights_dir is None:
            raise ValueError(f"stage {CHECKPOINT} in the weights directory")
        self.weights = load_weights(weights_dir / CHECKPOINT)
        self.version, self.image_shape = checkpoint_layout(self.weights)
        _limit_blas_threads()
        dummy_frame = np.zeros(self.image_shape, dtype=np.uint8)
        dummy_image = observation_image(dummy_frame, None, self.image_shape, self.version)
        dummy_features = observation_context(0.0, version=self.version)
        for _ in range(2):
            self.predict(dummy_image, dummy_features)

    def predict(self, image, features):
        x = image.transpose(2, 0, 1).astype(np.float32) / 255
        for i, stride in enumerate(model_layout(self.version)[1]):
            x = _conv(x, self.weights[f"conv{i}.weight"], self.weights[f"conv{i}.bias"], stride)
        hidden = np.maximum(np.einsum("ij,j->i", self.weights["fc.weight"], np.r_[x.ravel(), features])
                            + self.weights["fc.bias"], 0)
        return np.einsum("ij,j->i", self.weights["output.weight"], hidden) + self.weights["output.bias"]

    def choose_starting_tyre(self, race_info: dict) -> str:
        self._track_length_m = float(race_info.get("track_length_m", 400.0))
        return default_starting_tyre(race_info)

    def drive(self, observation: Observation) -> Action:
        situation = observation.situation
        state = observation.car_state
        previous = observation.previous_frame
        features = observation_context(
            observation.speed_mps, observation.tyre_wear, asdict(situation) if situation else None,
            car_state=asdict(state) if state is not None else None, opponents=tuple(map(asdict, observation.opponents)),
            has_previous=previous is not None, version=self.version,
        )
        steer, speed, pit = self.predict(observation_image(observation.frame, previous, self.image_shape, self.version),
                                        features)
        pit_request = bool(pit > 0 and situation and situation.pit_window_open
                           and not situation.mandatory_stop_served)
        pit_compound = None
        if situation is not None and situation.pit_window_open:
            track_length_m = getattr(self, "_track_length_m", 400.0)
            if pit_request:
                pit_compound = choose_pit_compound(
                    current_compound=getattr(situation, "tyre_compound", "medium"),
                    compounds_used=tuple(getattr(situation, "compounds_used", ())),
                    remaining_laps=max(1, situation.total_laps - situation.lap),
                    track_degradation=float(getattr(situation, "track_degradation", 1.0)),
                    total_laps=situation.total_laps,
                    track_length_m=track_length_m,
                    two_compound_satisfied=bool(getattr(situation, "two_compound_satisfied", False)),
                )
            else:
                pit_request, pit_compound = recommend_pit_action(observation, track_length_m=track_length_m)
        return Action(float(np.clip(steer, -1, 1)) * 0.4, float(np.clip(speed, 0, 1)) * 8,
                      pit_request, pit_compound)
