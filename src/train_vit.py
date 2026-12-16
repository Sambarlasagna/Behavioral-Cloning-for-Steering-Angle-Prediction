import argparse
import os
import random
import time
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import ConcatDataset, DataLoader

from src.data import (
    SequenceSteeringDataset,
    SteeringDataset,
    expand_multi_camera_samples,
    load_driving_log,
    preprocess_vit_bgr,
)
from src.metrics import compute_steering_metrics
from src.models.vit_lstm import ViTLSTMSteering
from src.models.vit_steering import ViTSteering


def set_seed(seed: int = 42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def train_one_epoch(model, loader, optimizer, scaler, criterion, device, use_amp: bool):
    model.train()
    total_loss = 0.0
    for x, targets in loader:
        x = x.to(device, non_blocking=True)
        targets = targets.to(device, non_blocking=True).unsqueeze(1)

        optimizer.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda", enabled=use_amp):
            preds = model(x)
            loss = criterion(preds, targets)

        scaler.scale(loss).backward()
        scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        scaler.step(optimizer)
        scaler.update()

        total_loss += loss.item() * x.size(0)
    return total_loss / len(loader.dataset)


@torch.no_grad()
def validate(model, loader, criterion, device, use_amp: bool):
    model.eval()
    total_loss = 0.0
    for x, targets in loader:
        x = x.to(device, non_blocking=True)
        targets = targets.to(device, non_blocking=True).unsqueeze(1)
        with torch.amp.autocast("cuda", enabled=use_amp):
            preds = model(x)
            loss = criterion(preds, targets)
        total_loss += loss.item() * x.size(0)
    return total_loss / len(loader.dataset)


@torch.no_grad()
def evaluate_vit_dataset(model, data_dir: str, arch: str, seq_len: int, device, batch_size: int, use_amp: bool) -> dict:
    df = load_driving_log(data_dir)
    if arch == "vit":
        ds = SteeringDataset(df["center"].values, df["steering"].values, preprocess_fn=preprocess_vit_bgr)
    else:
        ds = SequenceSteeringDataset(df, seq_len=seq_len, preprocess_fn=preprocess_vit_bgr, use_multi_cam=False)

    loader = DataLoader(ds, batch_size=batch_size, shuffle=False, num_workers=0)
    model.eval()
    preds, targets = [], []
    for x, y in loader:
        x = x.to(device)
        with torch.amp.autocast("cuda", enabled=use_amp):
            out = model(x).squeeze(-1)
        preds.append(out.float().cpu().numpy())
        targets.append(y.numpy())

    preds = np.concatenate(preds)
    targets = np.concatenate(targets)
    m = compute_steering_metrics(preds, targets)
    m["samples"] = len(ds)
    return m


@torch.no_grad()
def benchmark_vit_latency(model, arch: str, seq_len: int, device, use_amp: bool, runs: int = 100) -> dict:
    model.eval()
    shape = (1, 3, 224, 224) if arch == "vit" else (1, seq_len, 3, 224, 224)
    x = torch.randn(*shape, device=device)

    for _ in range(15):
        with torch.amp.autocast("cuda", enabled=use_amp):
            _ = model(x)
    if device.type == "cuda":
        torch.cuda.synchronize()

    t0 = time.perf_counter()
    for _ in range(runs):
        with torch.amp.autocast("cuda", enabled=use_amp):
            _ = model(x)
    if device.type == "cuda":
        torch.cuda.synchronize()
    elapsed = time.perf_counter() - t0
    return {"ms_per_frame": (elapsed / runs) * 1000.0, "fps": runs / elapsed}


def main():
    parser = argparse.ArgumentParser(description="Train ViT or ViT+LSTM steering model")
    parser.add_argument("--arch", choices=["vit", "vit_lstm"], required=True)
    parser.add_argument("--backbone", default="vit_tiny_patch16_224")
    parser.add_argument("--seq-len", type=int, default=5)
    parser.add_argument("--epochs", type=int, default=8)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--backbone-lr", type=float, default=1e-4)
    parser.add_argument("--head-lr", type=float, default=5e-4)
    parser.add_argument("--track-dirs", nargs="+", default=["track"])
    parser.add_argument("--forest-dir", default="track/forest")
    parser.add_argument("--min-speed", type=float, default=0.5)
    parser.add_argument("--resume", default=None, help="Optional checkpoint path to fine-tune from")
    parser.add_argument("--save-path", default=None)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    set_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_amp = device.type == "cuda"
    save_path = args.save_path or f"models/{args.arch}.pth"
    print(f"Arch: {args.arch} | Backbone: {args.backbone} | Tracks: {args.track_dirs} | Device: {device} | AMP: {use_amp}", flush=True)

    # Chronological 80/20 split per track so sequence windows never cross tracks or leak
    train_datasets, val_datasets = [], []
    for tdir in args.track_dirs:
        raw_df = load_driving_log(tdir, min_speed=args.min_speed, drop_reverse=True)
        split_idx = int(len(raw_df) * 0.8)
        train_df = raw_df.iloc[:split_idx].reset_index(drop=True)
        val_df = raw_df.iloc[split_idx:].reset_index(drop=True)

        if args.arch == "vit":
            X_tr, y_tr = expand_multi_camera_samples(train_df, correction=0.2)
            train_datasets.append(SteeringDataset(X_tr, y_tr, preprocess_fn=preprocess_vit_bgr, augment=True))
            val_datasets.append(
                SteeringDataset(val_df["center"].values, val_df["steering"].values, preprocess_fn=preprocess_vit_bgr, augment=False)
            )
        else:
            train_datasets.append(
                SequenceSteeringDataset(
                    train_df, seq_len=args.seq_len, preprocess_fn=preprocess_vit_bgr, use_multi_cam=True, augment=True
                )
            )
            val_datasets.append(
                SequenceSteeringDataset(
                    val_df, seq_len=args.seq_len, preprocess_fn=preprocess_vit_bgr, use_multi_cam=False, augment=False
                )
            )

    train_ds = ConcatDataset(train_datasets)
    val_ds = ConcatDataset(val_datasets)

    if args.arch == "vit":
        model = ViTSteering(backbone_name=args.backbone, pretrained=not args.resume).to(device)
    else:
        model = ViTLSTMSteering(backbone_name=args.backbone, pretrained=not args.resume).to(device)

    if args.resume:
        model.load_state_dict(torch.load(args.resume, map_location=device, weights_only=True))
        print(f"Resumed weights from {args.resume}", flush=True)

    print(f"Train samples: {len(train_ds)} | Val samples: {len(val_ds)} | Params: {sum(p.numel() for p in model.parameters()):,}", flush=True)

    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, num_workers=0, pin_memory=use_amp)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False, num_workers=0, pin_memory=use_amp)

    # Differential learning rate: smaller LR for pretrained ViT, larger LR for new LSTM/head
    backbone_params = list(model.backbone.parameters())
    head_params = [p for n, p in model.named_parameters() if not n.startswith("backbone.")]
    optimizer = torch.optim.AdamW(
        [
            {"params": backbone_params, "lr": args.backbone_lr},
            {"params": head_params, "lr": args.head_lr},
        ],
        weight_decay=1e-4,
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)
    criterion = nn.MSELoss()
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    best_val_loss = float("inf")

    for epoch in range(1, args.epochs + 1):
        t0 = time.perf_counter()
        train_loss = train_one_epoch(model, train_loader, optimizer, scaler, criterion, device, use_amp)
        val_loss = validate(model, val_loader, criterion, device, use_amp)
        scheduler.step()
        dt = time.perf_counter() - t0

        marker = ""
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            torch.save(model.state_dict(), save_path)
            marker = " *"

        print(f"Epoch {epoch:02d}/{args.epochs} ({dt:.1f}s) | train_mse={train_loss:.5f} | val_mse={val_loss:.5f}{marker}", flush=True)

    print("\n--- Best Checkpoint Evaluation ---", flush=True)
    model.load_state_dict(torch.load(save_path, map_location=device, weights_only=True))
    for name, path in [("Track 1 (all)", args.track_dirs[0]), ("Forest (held-out)", args.forest_dir)]:
        m = evaluate_vit_dataset(model, path, args.arch, args.seq_len, device, args.batch_size, use_amp)
        print(
            f"[{name}] n={m['samples']} | MSE={m['mse']:.5f} | RMSE={m['rmse']:.4f} | "
            f"MAE={m['mae']:.4f} | Jitter={m['pred_jitter']:.4f} (gt={m['target_jitter']:.4f}) | "
            f"Jerk={m['pred_jerk']:.4f}",
            flush=True,
        )
    lat = benchmark_vit_latency(model, args.arch, args.seq_len, device, use_amp)
    print(f"[Latency] {lat['ms_per_frame']:.2f} ms/frame ({lat['fps']:.1f} FPS)", flush=True)


if __name__ == "__main__":
    main()

