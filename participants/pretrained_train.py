"""Fit an ImageNet ResNet-18 driving head, or export its offline NumPy checkpoint."""

import argparse
import json
import os
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from torch import nn
from torchvision.models import ResNet18_Weights, resnet18

from .pretrained_policy import (
    BLOCKS, CHECKPOINT, FEATURES, FORMAT, HIDDEN, MEAN, SPEED_SCALE, STD,
    STEER_SCALE, resize_frames,
)

TRACKS = ("Spielberg", "Spa", "Silverstone", "Zandvoort")
SEGMENTS = ("map_reference", "recovery")
ALL_SEGMENTS = (
    "vision_lap", "demo_vision_lap", "map_reference", "recovery",
    "race_traffic_tyrewear", "race_grid", "race_godot", "crash_recovery", "corner", "race_overtake",
)


class DrivingNet(nn.Module):
    def __init__(self, *, pretrained=False):
        super().__init__()
        base = resnet18(weights=ResNet18_Weights.IMAGENET1K_V1 if pretrained else None)
        self.conv1, self.bn1, self.maxpool = base.conv1, base.bn1, base.maxpool
        self.layer1, self.layer2 = base.layer1, base.layer2
        self.head = nn.Sequential(nn.Linear(FEATURES, HIDDEN), nn.ReLU(), nn.Linear(HIDDEN, 2))
        self.register_buffer("mean", torch.tensor(MEAN).view(1, 3, 1, 1), persistent=False)
        self.register_buffer("std", torch.tensor(STD).view(1, 3, 1, 1), persistent=False)

    def forward(self, frames, speeds):
        x = (frames.permute(0, 3, 1, 2).float() / 255 - self.mean) / self.std
        x = self.maxpool(self.bn1(self.conv1(x)).relu())
        x = self.layer2(self.layer1(x))
        x = nn.functional.avg_pool2d(x, 2).permute(0, 2, 3, 1).reshape(len(x), -1)
        return self.head(torch.cat((x, speeds[:, None] / SPEED_SCALE), dim=1))


def training_rows(manifest, tracks, segments):
    if not set(tracks) <= set(TRACKS):
        raise ValueError(f"Training tracks must come from {TRACKS}")
    train = set(manifest["split"]["train"]["shards"]) if "split" in manifest else None
    for row in manifest["shards"]:
        name = row["path"]
        if (row["map"] in tracks and row["segment_type"] in segments
                and row.get("renderer", manifest.get("renderer")) == "godot"
                and (train is None or name in train)):
            if Path(name).name != name or Path(name).suffix != ".npz":
                raise ValueError(f"Invalid shard filename: {name!r}")
            yield row


def load_data(root, tracks, segments, limit_per_shard, rng):
    manifest = json.loads((root / "manifest.json").read_text(encoding="utf-8"))
    rows = list(training_rows(manifest, tracks, segments))
    if not rows:
        raise ValueError("No eligible Godot shards in the dataset manifest")
    names, frames, speeds, actions = [], [], [], []
    for row in rows:
        path = root / "shards" / row["path"]
        with np.load(path, allow_pickle=False) as shard:
            if (shard["map"].item() != row["map"]
                    or shard["renderer"].item() != "godot"
                    or shard["segment_type"].item() != row["segment_type"]):
                raise ValueError(f"Shard metadata does not match the manifest: {path.name}")
            rgb, mps, labels = shard["frames"], shard["speeds"], shard["actions"]
            if (rgb.ndim != 4 or rgb.shape[-1] != 3 or rgb.dtype != np.uint8
                    or mps.shape != (len(rgb),) or labels.shape != (len(rgb), 2)
                    or not len(rgb) or not np.isfinite(mps).all() or not np.isfinite(labels).all()):
                raise ValueError(f"Invalid frames, speeds or actions: {path.name}")
            if limit_per_shard and len(rgb) > limit_per_shard:
                indices = np.sort(rng.choice(len(rgb), limit_per_shard, replace=False))
                rgb, mps, labels = rgb[indices], mps[indices], labels[indices]
            frames.append(resize_frames(rgb))
            speeds.append(mps.astype(np.float32))
            actions.append(labels.astype(np.float32) / np.array([STEER_SCALE, SPEED_SCALE], dtype=np.float32))
            names.append(path.name)
    return tuple(torch.from_numpy(np.concatenate(values)) for values in (frames, speeds, actions)), names


def _save_torch_atomic(state_dict, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.tmp")
    torch.save(state_dict, tmp)
    os.replace(tmp, path)


def fit(args):
    started = perf_counter()
    device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable; use --device cpu only for a smoke fit")
    torch.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)
    (frames, speeds, targets), names = load_data(
        args.dataset, args.track or TRACKS, args.segment or SEGMENTS, args.limit_per_shard, rng,
    )
    model = DrivingNet(pretrained=True).to(device)
    hardware = torch.cuda.get_device_name(device) if device.type == "cuda" else "CPU"
    use_amp = device.type == "cuda"
    amp_dtype = torch.bfloat16 if (use_amp and torch.cuda.is_bf16_supported()) else torch.float16
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp and amp_dtype == torch.float16)
    print(json.dumps({"device": hardware, "samples": len(frames), "shards": names}), flush=True)

    def save_checkpoint(tag: str) -> None:
        state = {k: v.detach().cpu() for k, v in model.state_dict().items()}
        _save_torch_atomic(state, args.output)
        if args.export_dir is not None:
            export_weights(model, args.export_dir, args.speed_cap)
            print(json.dumps({"saved": tag, "exported": str(args.export_dir / CHECKPOINT)}), flush=True)
        else:
            print(json.dumps({"saved": tag, "checkpoint": str(args.output)}), flush=True)

    global_epoch = 0
    for stage, epochs in enumerate((args.warmup_epochs, args.finetune_epochs), start=1):
        model.requires_grad_(False).eval()
        model.head.requires_grad_(True).train()
        groups = [{"params": model.head.parameters(), "lr": 1e-3 if stage == 1 else 3e-4}]
        if stage == 2:
            model.layer2.requires_grad_(True)
            groups.append({"params": model.layer2.parameters(), "lr": 5e-5})
        optimizer = torch.optim.AdamW(groups)
        for epoch in range(epochs):
            model.eval()
            model.head.train()
            total = torch.zeros((), device=device)
            for indices in torch.randperm(len(frames)).split(args.batch_size):
                image = frames[indices].to(device, non_blocking=True)
                speed = speeds[indices].to(device, non_blocking=True)
                target = targets[indices].to(device, non_blocking=True)
                flip = torch.rand(len(image), device=device) < 0.5
                image = torch.where(flip[:, None, None, None], image.flip(2), image)
                target[:, 0] *= torch.where(flip, -1, 1)
                optimizer.zero_grad(set_to_none=True)
                with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=use_amp):
                    prediction = model(image, speed)
                    loss = nn.functional.smooth_l1_loss(prediction, target, beta=0.1)
                if scaler.is_enabled():
                    scaler.scale(loss).backward()
                    scaler.step(optimizer)
                    scaler.update()
                else:
                    loss.backward()
                    optimizer.step()
                total += loss.detach().float() * len(indices)
            global_epoch += 1
            print(json.dumps({
                "stage": stage, "epoch": epoch + 1, "loss": float(total) / len(frames),
                "elapsed_s": round(perf_counter() - started, 1),
            }), flush=True)
            if args.save_every and (global_epoch % args.save_every == 0):
                save_checkpoint(f"stage{stage}-epoch{epoch + 1}")
    save_checkpoint("final")
    print(json.dumps({"checkpoint": str(args.output), "training_seconds": round(perf_counter() - started, 2)}))


def export_weights(model, output, speed_cap):
    if not 0 < speed_cap <= SPEED_SCALE:
        raise ValueError(f"speed cap must be in (0, {SPEED_SCALE}]")
    arrays = {"format": np.array(FORMAT), "speed_cap": np.float32(speed_cap)}

    def fold(name, conv, bn):
        fused = nn.utils.fusion.fuse_conv_bn_eval(conv, bn)
        kernel = fused.weight.detach().cpu().permute(2, 3, 1, 0)
        arrays[f"{name}.weight"] = kernel.reshape(-1, conv.out_channels).contiguous().numpy()
        arrays[f"{name}.bias"] = fused.bias.detach().cpu().numpy()

    model.eval()
    fold("conv1", model.conv1, model.bn1)
    for name, _, _, stride in BLOCKS:
        block = model.get_submodule(name)
        fold(f"{name}.conv1", block.conv1, block.bn1)
        fold(f"{name}.conv2", block.conv2, block.bn2)
        if stride == 2:
            fold(f"{name}.downsample.0", *block.downsample)
    for i in (0, 2):
        layer = model.head[i]
        arrays[f"head.{i}.weight"] = layer.weight.detach().cpu().T.contiguous().numpy()
        arrays[f"head.{i}.bias"] = layer.bias.detach().cpu().numpy()
    output.mkdir(parents=True, exist_ok=True)
    target = output / CHECKPOINT
    tmp = target.with_name(f".{target.name}.tmp")
    with tmp.open("wb") as stream:
        np.savez(stream, **arrays)
    os.replace(tmp, target)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    train = commands.add_parser("fit")
    train.add_argument("--dataset", required=True, type=Path)
    train.add_argument("--output", required=True, type=Path, help="intermediate PyTorch checkpoint")
    train.add_argument("--track", choices=TRACKS, action="append")
    train.add_argument("--segment", choices=ALL_SEGMENTS, action="append")
    train.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    train.add_argument("--warmup-epochs", type=int, default=5)
    train.add_argument("--finetune-epochs", type=int, default=20)
    train.add_argument("--batch-size", type=int, default=128)
    train.add_argument("--limit-per-shard", type=int, default=0, help="subsample for a smoke run")
    train.add_argument("--export-dir", type=Path, help="if set, atomically export pretrained.weights.npz every --save-every epochs")
    train.add_argument("--speed-cap", type=float, default=3.2, help="target speed ceiling in m/s for --export-dir")
    train.add_argument("--save-every", type=int, default=1, help="save checkpoint every N epochs (0 disables intermediate saves)")
    train.add_argument("--seed", type=int, default=100)
    export = commands.add_parser("export")
    export.add_argument("--checkpoint", required=True, type=Path)
    export.add_argument("--output", required=True, type=Path, help="staged weights directory")
    export.add_argument("--speed-cap", type=float, default=3.2, help="target speed ceiling in m/s")
    args = parser.parse_args()
    if args.command == "fit":
        if min(args.warmup_epochs, args.finetune_epochs, args.batch_size) < 1 or args.limit_per_shard < 0:
            parser.error("epochs and batch size must be positive, and shard limit cannot be negative")
        fit(args)
    else:
        model = DrivingNet()
        model.load_state_dict(torch.load(args.checkpoint, map_location="cpu", weights_only=True))
        export_weights(model, args.output, args.speed_cap)
        print(args.output / CHECKPOINT)


if __name__ == "__main__":
    main()
