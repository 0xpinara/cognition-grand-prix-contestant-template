"""Offline NumPy worker for the truncated ImageNet ResNet-18 starter."""

import ctypes
from functools import lru_cache
import os
from pathlib import Path

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view

try:
    from simulation.grand_prix.policy import Action, Observation
except ModuleNotFoundError:
    Action = Observation = object

from .tyre_strategy import choose_starting_tyre as default_starting_tyre, recommend_pit_action

HEIGHT, WIDTH = 64, 96
MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)
STEER_SCALE, SPEED_SCALE = 0.4, 8.0
FEATURES, HIDDEN = 4 * 6 * 128 + 1, 64
CHECKPOINT = "pretrained.weights.npz"
FORMAT = "resnet18-layer2-v1"
STEM = "conv1"
BLOCKS = (
    ("layer1.0", 64, 64, 1),
    ("layer1.1", 64, 64, 1),
    ("layer2.0", 64, 128, 2),
    ("layer2.1", 128, 128, 1),
)


@lru_cache(maxsize=8)
def _resize_indices(height, width):
    rows = ((2 * np.arange(HEIGHT) + 1) * height) // (2 * HEIGHT)
    cols = ((2 * np.arange(WIDTH) + 1) * width) // (2 * WIDTH)
    return rows[:, None], cols


def resize_frames(frames):
    rows, cols = _resize_indices(*frames.shape[-3:-1])
    return frames[..., rows, cols, :]


@lru_cache(maxsize=8)
def _resize_offsets(height, width):
    rows, cols = _resize_indices(height, width)
    return (rows * width + cols).ravel()


def weight_shapes():
    shapes = {}

    def layer(name, inputs, outputs):
        shapes[f"{name}.weight"] = (inputs, outputs)
        shapes[f"{name}.bias"] = (outputs,)

    layer(STEM, 7 * 7 * 3, 64)
    for name, inputs, outputs, stride in BLOCKS:
        layer(f"{name}.conv1", 9 * inputs, outputs)
        layer(f"{name}.conv2", 9 * outputs, outputs)
        if stride == 2:
            layer(f"{name}.downsample.0", inputs, outputs)
    layer("head.0", FEATURES, HIDDEN)
    layer("head.2", HIDDEN, 2)
    return shapes


def _affine(x, weights, name, out):
    np.matmul(x, weights[f"{name}.weight"], out=out)
    out += weights[f"{name}.bias"]


class _Conv:
    def __init__(self, shape, outputs, kernel, stride=1):
        height, width, channels = shape
        self.out = np.empty(((height + stride - 1) // stride, (width + stride - 1) // stride, outputs),
                            dtype=np.float32)
        h, w, _ = self.out.shape
        self.flat_out = self.out.reshape(h * w, outputs)
        self.stride = stride
        self.pad = pad = kernel // 2
        if pad:
            self.padded = np.zeros((height + 2 * pad, width + 2 * pad, channels), dtype=np.float32)
            self.center = self.padded[pad:-pad, pad:-pad]
            self.windows = sliding_window_view(self.padded, (kernel, kernel), axis=(0, 1))[
                ::stride, ::stride].transpose(0, 1, 3, 4, 2)
            self.patches = np.empty(self.windows.shape, dtype=np.float32)
            self.matrix = self.patches.reshape(h * w, -1)
        else:
            self.patches = np.empty((h, w, channels), dtype=np.float32)
            self.matrix = self.patches.reshape(h * w, channels)

    def __call__(self, x, weights, name):
        if self.pad:
            self.center[:] = x
            np.copyto(self.patches, self.windows)
        else:
            np.copyto(self.patches, x[::self.stride, ::self.stride])
        _affine(self.matrix, weights, name, self.flat_out)
        return self.out


def _relu(x):
    return np.maximum(x, 0, out=x)


class _Inference:
    def __init__(self):
        self.rgb = np.empty((HEIGHT * WIDTH, 3), dtype=np.uint8)
        self.resized = self.rgb.reshape((HEIGHT, WIDTH, 3))
        self.image = np.empty((HEIGHT, WIDTH, 3), dtype=np.float32)
        self.stem = _Conv(self.image.shape, 64, 7, 2)
        h, w, channels = self.stem.out.shape
        self.pool_pad = np.full((h + 2, w + 2, channels), -np.inf, dtype=np.float32)
        self.pool_windows = sliding_window_view(self.pool_pad, (3, 3), axis=(0, 1))[::2, ::2]
        self.pool = np.empty(self.pool_windows.shape[:3], dtype=np.float32)
        shape = self.pool.shape
        self.blocks = []
        for name, _, outputs, stride in BLOCKS:
            conv1 = _Conv(shape, outputs, 3, stride)
            conv2 = _Conv(conv1.out.shape, outputs, 3)
            downsample = _Conv(shape, outputs, 1, stride) if stride != 1 else None
            self.blocks.append((name, conv1, conv2, downsample))
            shape = conv2.out.shape
        self.features = np.empty(FEATURES, dtype=np.float32)
        self.pooled = self.features[:-1].reshape(4, 6, 128)
        self.hidden = np.empty(HIDDEN, dtype=np.float32)
        self.action = np.empty(2, dtype=np.float32)

    def predict(self, frame, speed_mps, weights):
        offsets = _resize_offsets(*frame.shape[:2])
        np.take(frame.reshape(-1, 3), offsets, axis=0, out=self.rgb, mode="clip")
        np.divide(self.resized, np.float32(255), out=self.image)
        self.image -= MEAN
        self.image /= STD
        self.pool_pad[1:-1, 1:-1] = _relu(self.stem(self.image, weights, STEM))
        self.pool_windows.max(axis=(-2, -1), out=self.pool)
        x = self.pool
        for name, conv1, conv2, downsample in self.blocks:
            skip = downsample(x, weights, f"{name}.downsample.0") if downsample is not None else x
            y = _relu(conv1(x, weights, f"{name}.conv1"))
            x = conv2(y, weights, f"{name}.conv2")
            x += skip
            _relu(x)
        x.reshape(4, 2, 6, 2, 128).mean(axis=(1, 3), out=self.pooled)
        self.features[-1] = speed_mps / SPEED_SCALE
        _affine(self.features, weights, "head.0", self.hidden)
        _affine(_relu(self.hidden), weights, "head.2", self.action)
        return self.action


def predict(frame, speed_mps, weights):
    return _Inference().predict(frame, speed_mps, weights)


def _limit_blas_threads():
    mode = getattr(os, "RTLD_NOLOAD", None)
    if mode is None:
        return
    # The worker imports NumPy before the policy; environment variables are too late.
    bundled_libs = Path(np.__file__).resolve().parents[1] / "numpy.libs"
    for library in bundled_libs.glob("libscipy_openblas64_*.so"):
        try:
            set_threads = ctypes.CDLL(str(library), mode=mode).scipy_openblas_set_num_threads64_
        except (OSError, AttributeError):
            continue
        set_threads.argtypes = (ctypes.c_int,)
        set_threads.restype = None
        set_threads(1)
        return


class Driver:
    def load(self, weights_dir: Path | None) -> None:
        if weights_dir is None:
            raise FileNotFoundError(f"Stage {CHECKPOINT} in the weights directory")
        with np.load(weights_dir / CHECKPOINT, allow_pickle=False) as data:
            if data["format"].item() != FORMAT:
                raise ValueError(f"{CHECKPOINT}: unsupported checkpoint format")
            weights = {}
            for name, shape in weight_shapes().items():
                value = data[name]
                if value.shape != shape or value.dtype != np.float32 or not np.isfinite(value).all():
                    raise ValueError(f"{CHECKPOINT}: invalid {name}, expected float32 {shape}")
                weights[name] = np.ascontiguousarray(value)
            self.speed_cap = float(data["speed_cap"].item())
            if not 0 < self.speed_cap <= SPEED_SCALE:
                raise ValueError(f"{CHECKPOINT}: invalid speed_cap")
        self.weights = weights
        _limit_blas_threads()
        self.inference = _Inference()
        frame = np.zeros((240, 320, 3), dtype=np.uint8)
        for _ in range(3):
            self.inference.predict(frame, 0, self.weights)

    def choose_starting_tyre(self, race_info: dict) -> str:
        self._track_length_m = float(race_info.get("track_length_m", 400.0))
        return default_starting_tyre(race_info)

    def drive(self, observation: Observation) -> Action:
        steer, speed = self.inference.predict(observation.frame, observation.speed_mps, self.weights)
        steering_rad = float(np.clip(steer, -1, 1)) * STEER_SCALE
        target_speed_mps = float(np.clip(speed * SPEED_SCALE, 0, self.speed_cap))
        situation = getattr(observation, "situation", None)
        if situation is not None and situation.pit_window_open:
            track_length_m = getattr(self, "_track_length_m", 400.0)
            pit_request, pit_compound = recommend_pit_action(observation, track_length_m=track_length_m)
            if pit_request:
                return Action(steering_rad, target_speed_mps, pit_request, pit_compound)
        return Action(steering_rad, target_speed_mps)


drive = Driver()
