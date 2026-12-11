import argparse
import os
import random
import numpy as np
import torch
import torch.nn as nn
from sklearn.model_selection import train_test_split
from torch.utils.data import DataLoader

from src.data import (
    SteeringDataset,
    balance_steering_df,
    expand_multi_camera_samples,
    load_driving_log,
)
from src.eval import benchmark_latency, evaluate_dataset
from src.models.nvidia_cnn import NvidiaModel


def set_seed(seed: int = 42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def train_one_epoch(model, loader, optimizer, criterion, device):
    model.train()
    total_loss = 0.0
    for imgs, targets in loader:
        imgs = imgs.to(device)
        targets = targets.to(device).unsqueeze(1)

        optimizer.zero_grad()
        preds = model(imgs)
        loss = criterion(preds, targets)
        loss.backward()
        optimizer.step()

        total_loss += loss.item() * imgs.size(0)
    return total_loss / len(loader.dataset)


@torch.no_grad()
def validate(model, loader, criterion, device):
    model.eval()
    total_loss = 0.0
    for imgs, targets in loader:
        imgs = imgs.to(device)
        targets = targets.to(device).unsqueeze(1)
        preds = model(imgs)
        loss = criterion(preds, targets)
        total_loss += loss.item() * imgs.size(0)
    return total_loss / len(loader.dataset)


def main():
    parser = argparse.ArgumentParser(description="Train NVIDIA CNN with imitation-learning fixes")
    parser.add_argument("--track-dir", default="track")
    parser.add_argument("--forest-dir", default="track/forest")
    parser.add_argument("--save-path", default="models/nvidia_cnn_v2.pth")
    parser.add_argument("--epochs", type=int, default=15)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--dropout", type=float, default=0.3)
    parser.add_argument("--max-per-bin", type=int, default=400)
    parser.add_argument("--cam-correction", type=float, default=0.2)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    set_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}" + (f" ({torch.cuda.get_device_name(0)})" if device.type == "cuda" else ""))

    # 1. Load & split raw rows FIRST so train/val never leak across cameras of the same frame
    raw_df = load_driving_log(args.track_dir)
    balanced_df = balance_steering_df(raw_df, max_per_bin=args.max_per_bin, seed=args.seed)
    train_df, val_df = train_test_split(balanced_df, test_size=0.2, random_state=args.seed)

    # 2. Expand train with left/right recovery cameras; keep val on center camera only
    X_train, y_train = expand_multi_camera_samples(train_df, correction=args.cam_correction)
    X_val = val_df["center"].values
    y_val = val_df["steering"].values

    print(
        f"Rows: raw={len(raw_df)} -> balanced={len(balanced_df)} | "
        f"Train samples (3-cam)={len(X_train)} | Val samples (center)={len(X_val)}"
    )

    train_loader = DataLoader(
        SteeringDataset(X_train, y_train, augment=True),
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=0,
    )
    val_loader = DataLoader(
        SteeringDataset(X_val, y_val, augment=False),
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=0,
    )

    model = NvidiaModel(dropout=args.dropout).to(device)
    criterion = nn.MSELoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="min", factor=0.5, patience=2)

    os.makedirs(os.path.dirname(args.save_path), exist_ok=True)
    best_val_loss = float("inf")

    for epoch in range(1, args.epochs + 1):
        train_loss = train_one_epoch(model, train_loader, optimizer, criterion, device)
        val_loss = validate(model, val_loader, criterion, device)
        scheduler.step(val_loss)
        lr_now = optimizer.param_groups[0]["lr"]

        marker = ""
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            torch.save(model.state_dict(), args.save_path)
            marker = " *"

        print(f"Epoch {epoch:02d}/{args.epochs} | train_mse={train_loss:.5f} | val_mse={val_loss:.5f} | lr={lr_now:.1e}{marker}")

    # 3. Evaluate best checkpoint on full Track 1 & unseen Forest
    print("\n--- Best Checkpoint Evaluation ---")
    model.load_state_dict(torch.load(args.save_path, map_location=device, weights_only=True))
    for name, path in [("Track 1 (seen)", args.track_dir), ("Forest (unseen)", args.forest_dir)]:
        m = evaluate_dataset(model, path, device, batch_size=args.batch_size)
        print(
            f"[{name}] n={m['samples']} | MSE={m['mse']:.5f} | RMSE={m['rmse']:.4f} | "
            f"MAE={m['mae']:.4f} | Jitter={m['pred_jitter']:.4f} (gt={m['target_jitter']:.4f}) | "
            f"Jerk={m['pred_jerk']:.4f}"
        )
    lat = benchmark_latency(model, device)
    print(f"[Latency] {lat['ms_per_frame']:.2f} ms/frame ({lat['fps']:.1f} FPS)")


if __name__ == "__main__":
    main()

