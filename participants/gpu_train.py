"""Generate Godot training examples and fit/post-train a Grand Prix policy on CUDA."""

import argparse
import json
import os
from pathlib import Path
import re
from time import perf_counter

import numpy as np

try:
    from simulation.grand_prix.gpu_challenge import CAMERA_BACKEND, CAMERA_BACKENDS, HEIGHT, WIDTH
except ModuleNotFoundError:
    CAMERA_BACKEND = "godot"
    CAMERA_BACKENDS = ("godot", "numpy")
    HEIGHT, WIDTH = 240, 320

from .gpu_policy import (
    CHECKPOINT, CHECKPOINT_VERSION, IMAGE_SHAPE, LEGACY_NUM_CONTEXT, NUM_CONTEXT,
    checkpoint_layout, flattened_size, load_weights, model_layout, observation_context,
    observation_image,
)


def generate(output, tracks, map_dir, first_seed, shards, samples, *,
             camera_factory=None, camera_backend=CAMERA_BACKEND):
    from simulation.grand_prix.race import TrackGeometry
    from simulation.grand_prix.time_trial import TimeTrialConfig, load_track_assets, open_camera

    from .driving_dataset import _fast_map_teacher_action, validate_public_tracks

    tracks = validate_public_tracks(tracks)
    output.mkdir(parents=True)
    manifest = []
    for track in tracks:
        assets = load_track_assets(track, map_dir)
        geometry = TrackGeometry(*assets.centerline_widths.T)
        for seed in range(first_seed, first_seed + shards):
            cfg = (TimeTrialConfig.grand_prix(map_name=track, seed=seed) if camera_backend == CAMERA_BACKEND
                   else TimeTrialConfig.onboard(map_name=track, seed=seed, camera_backend=camera_backend,
                                                image_width=WIDTH, image_height=HEIGHT))
            rng = np.random.default_rng(seed)
            frames = np.empty((samples, *IMAGE_SHAPE), dtype=np.uint8)
            features = np.empty((samples, NUM_CONTEXT), dtype=np.float32)
            labels = np.empty((samples, 3), dtype=np.float32)
            with (camera_factory or open_camera)(assets.centerline_widths, cfg) as camera:
                for i in range(samples):
                    s = rng.uniform(0, geometry.length_m)
                    right, left = geometry.width_at(s)
                    x, y, heading = geometry.point_at(s, rng.uniform(-0.60 * right, 0.60 * left))
                    yaw = heading + rng.uniform(-0.30, 0.30)
                    speed = rng.uniform(0, 7.0)
                    steer, target = _fast_map_teacher_action(geometry, x, y, yaw, speed, max_speed=7.4)
                    frames[i] = camera.render(x, y, yaw)
                    features[i] = observation_context(speed)
                    labels[i] = steer / 0.4, target / 8, 0
            path = output / f"{track}-{seed}.npz"
            np.savez(path, frames=frames, features=features, labels=labels, renderer=camera_backend)
            manifest.append({"path": path.name, "map": track, "map_sha256": assets.digest_sha256,
                             "seed": seed, "samples": samples})
    (output / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")


def load_examples(path, *, image_shape=IMAGE_SHAPE, version=CHECKPOINT_VERSION, previous_path=None):
    with np.load(path, allow_pickle=False) as shard:
        images = shard["frames"]
        if "features" in shard:
            features = shard["features"]
            num_context = model_layout(version)[2]
            if features.shape == (len(images), LEGACY_NUM_CONTEXT) and version == CHECKPOINT_VERSION:
                features = np.pad(features, ((0, 0), (0, num_context - LEGACY_NUM_CONTEXT)))
            elif features.shape == (len(images), NUM_CONTEXT) and version != CHECKPOINT_VERSION:
                features = features[:, :num_context]
            if features.shape != (len(images), num_context):
                raise ValueError(f"{path}: unexpected packed context shape {features.shape}")
            frames = np.stack([observation_image(frame, None, image_shape, version) for frame in images])
            return frames, features, shard["labels"]
        frames, features, labels = [], [], []
        if "records" in shard:
            previous, last_tick, last_phase = None, None, None
            if previous_path is not None and version == CHECKPOINT_VERSION:
                with np.load(previous_path, allow_pickle=False) as prior:
                    previous = prior["frames"][-1]
                    last_row = json.loads(prior["records"][-1])
                    last_tick, last_phase = last_row["tick"], last_row.get("phase")
            for frame, record in zip(images, shard["records"]):
                row = json.loads(record)
                action, tick, phase = row["action"], row["tick"], row.get("phase")
                if action is not None:
                    history = (previous if row.get("has_previous_frame") and last_tick is not None
                               and tick == last_tick + 1 and phase == last_phase
                               and previous.shape == frame.shape else None)
                    frames.append(observation_image(frame, history, image_shape, version))
                    features.append(observation_context(
                        row["speed_mps"], row.get("tyre_wear"), row.get("situation"),
                        car_state=row.get("car_state"), opponents=row.get("opponents", ()),
                        has_previous=history is not None, version=version,
                    ))
                    labels.append((action["steering_rad"] / 0.4, action["target_speed_mps"] / 8,
                                   action.get("pit_request", False)))
                previous, last_tick, last_phase = frame, tick, phase
        else:
            speeds, actions = shard["speeds"], shard["actions"]
            wear = shard["tyre_wear"] if "tyre_wear" in shard else np.full(len(images), np.nan)
            pit = shard["pit_requests"] if "pit_requests" in shard else np.zeros(len(images))
            episodes = shard["episode_ids"] if "episode_ids" in shard else np.full(len(images), -1)
            ticks = shard["ticks"] if "ticks" in shard else np.zeros(len(images))
            contexts = shard["contexts"] if "contexts" in shard else None
            for i, frame in enumerate(images):
                history = (images[i - 1] if i > 0 and episodes[i] >= 0 and episodes[i] == episodes[i - 1]
                           and ticks[i] == ticks[i - 1] + 1 else None)
                frames.append(observation_image(frame, history, image_shape, version))
                state = json.loads(contexts[i]) if contexts is not None else {}
                features.append(observation_context(
                    speeds[i], float(wear[i]) if np.isfinite(wear[i]) else None,
                    state.get("situation"), car_state=state.get("car_state"), opponents=state.get("opponents", ()),
                    has_previous=history is not None, version=version,
                ))
                labels.append((actions[i, 0] / 0.4, actions[i, 1] / 8, pit[i]))
        return np.asarray(frames), np.asarray(features, dtype=np.float32), np.asarray(labels, dtype=np.float32)


def previous_capture_shard(path, selected):
    match = re.fullmatch(r"(\d{2,})-(\d{5,})\.npz", path.name)
    if match and (chunk := int(match[2])) > 0:
        previous = path.with_name(f"{match[1]}-{chunk - 1:05d}.npz")
        if previous in selected:
            return previous
    return None


def make_model(image_shape=IMAGE_SHAPE, version=CHECKPOINT_VERSION):
    import torch
    from torch import nn

    convs, strides, num_context = model_layout(version)

    class Policy(nn.Module):
        def __init__(self):
            super().__init__()
            for i, ((c_out, c_in, kernel, _), stride) in enumerate(zip(convs, strides)):
                setattr(self, f"conv{i}", nn.Conv2d(c_in, c_out, kernel, stride))
            self.fc = nn.Linear(flattened_size(image_shape, version) + num_context, 128)
            self.output = nn.Linear(128, 3)

        def forward(self, image, features):
            for i in range(len(convs)):
                image = getattr(self, f"conv{i}")(image).relu()
            return self.output(self.fc(torch.cat((image.flatten(1), features), dim=1)).relu())

    return Policy()


def _write_checkpoint(output: Path, version: int, model) -> Path:
    output.mkdir(parents=True, exist_ok=True)
    target = output / CHECKPOINT
    tmp = target.with_name(f".{target.name}.tmp")
    save_checkpoint = np.savez_compressed if version == CHECKPOINT_VERSION else np.savez
    with tmp.open("wb") as stream:
        save_checkpoint(stream, version=version,
                        **{key: value.detach().cpu().numpy() for key, value in model.state_dict().items()})
    os.replace(tmp, target)
    return target


def fit(shards, output, *, epochs, batch_size, seed, initial=None, device="cuda",
        save_every=1, overwrite=False):
    import torch
    from torch.nn import functional as F

    if device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA is required for training; --device cpu is for a smoke test only")
    started = perf_counter()
    rng = np.random.default_rng(seed)
    torch.manual_seed(seed)
    weights = load_weights(initial) if initial else None
    version, image_shape = checkpoint_layout(weights) if weights is not None else (CHECKPOINT_VERSION, IMAGE_SHAPE)
    model = make_model(image_shape, version)
    if weights is not None:
        model.load_state_dict({key: torch.from_numpy(w) for key, w in weights.items()})
    if output.exists() and not overwrite:
        raise FileExistsError(output)
    model.to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=3e-4 if initial else 1e-3)
    positive_weight = torch.tensor(20.0, device=device)
    use_amp = device == "cuda"
    amp_dtype = torch.bfloat16 if (use_amp and torch.cuda.is_bf16_supported()) else torch.float16
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp and amp_dtype == torch.float16)
    selected = set(shards)
    for epoch in range(epochs):
        total = count = 0
        for index in rng.permutation(len(shards)):
            path = shards[index]
            frames, features, labels = load_examples(path, image_shape=image_shape, version=version,
                                                      previous_path=previous_capture_shard(path, selected))
            order = rng.permutation(len(frames))
            for start in range(0, len(order), batch_size):
                idx = order[start:start + batch_size]
                image = torch.from_numpy(frames[idx]).to(device, non_blocking=True).permute(0, 3, 1, 2).float() / 255
                state = torch.from_numpy(features[idx]).to(device, non_blocking=True)
                target = torch.from_numpy(labels[idx]).to(device, non_blocking=True)
                optimizer.zero_grad(set_to_none=True)
                with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=use_amp):
                    prediction = model(image, state)
                    loss = F.smooth_l1_loss(prediction[:, :2], target[:, :2])
                    loss += F.binary_cross_entropy_with_logits(prediction[:, 2], target[:, 2], pos_weight=positive_weight)
                if scaler.is_enabled():
                    scaler.scale(loss).backward()
                    scaler.step(optimizer)
                    scaler.update()
                else:
                    loss.backward()
                    optimizer.step()
                total += float(loss.detach().float()) * len(idx)
                count += len(idx)
        if not count:
            raise ValueError("no valid training observations")
        print(f"epoch={epoch + 1} examples={count} loss={total / count:.6f} elapsed_s={perf_counter() - started:.1f}",
              flush=True)
        if save_every and ((epoch + 1) % save_every == 0):
            saved = _write_checkpoint(output, version, model)
            print(f"saved={saved}", flush=True)
    _write_checkpoint(output, version, model)


def training_shards(path):
    path = path.resolve()
    if not path.is_dir():
        return [path]
    shard_dir = path / "shards" if (path / "shards").is_dir() else path
    if shard_dir.name == "shards":
        manifest_path = shard_dir.parent / "manifest.json"
        if manifest_path.is_file():
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            if "split" in manifest:
                return [shard_dir / name for name in manifest["split"]["train"]["shards"]]
    return sorted(shard_dir.glob("*.npz"))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    gen = sub.add_parser("generate")
    gen.add_argument("--track", action="append", required=True)
    gen.add_argument("--map-dir")
    gen.add_argument("--output", type=Path, required=True)
    gen.add_argument("--seed", type=int, default=2000)
    gen.add_argument("--shards-per-track", type=int, default=32)
    gen.add_argument("--samples-per-shard", type=int, default=512)
    gen.add_argument("--camera-backend", choices=CAMERA_BACKENDS, default=CAMERA_BACKEND)
    train = sub.add_parser("fit")
    train.add_argument("--data", type=Path, action="append", required=True,
                       help="NPZ file, shard directory or dataset directory (uses its train split)")
    train.add_argument("--output", type=Path, required=True)
    train.add_argument("--init", type=Path, help="previous Grand Prix checkpoint for post-training")
    train.add_argument("--seed", type=int, default=2026)
    train.add_argument("--epochs", type=int, default=30)
    train.add_argument("--batch-size", type=int, default=32)
    train.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    train.add_argument("--save-every", type=int, default=1, help="save checkpoint every N epochs")
    train.add_argument("--overwrite", action="store_true", help="allow writing into an existing output directory")
    args = parser.parse_args()
    if args.command == "generate":
        if args.seed < 0 or min(args.shards_per_track, args.samples_per_shard) < 1:
            parser.error("positive shard/sample counts and a nonnegative seed are required")
        generate(args.output, args.track, args.map_dir, args.seed, args.shards_per_track, args.samples_per_shard,
                 camera_backend=args.camera_backend)
    else:
        shards = [shard for path in args.data for shard in training_shards(path)]
        if not shards or args.seed < 0 or min(args.epochs, args.batch_size) < 1:
            parser.error("provide data, positive epoch/batch counts and a nonnegative seed")
        fit(shards, args.output, epochs=args.epochs, batch_size=args.batch_size,
            seed=args.seed, initial=args.init, device=args.device,
            save_every=args.save_every, overwrite=args.overwrite)


if __name__ == "__main__":
    main()
