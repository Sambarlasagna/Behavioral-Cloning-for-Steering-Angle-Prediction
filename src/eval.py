import argparse
import time
import numpy as np
import torch
from torch.utils.data import DataLoader

from src.data import SteeringDataset, load_driving_log
from src.metrics import compute_steering_metrics
from src.models.nvidia_cnn import NvidiaModel


@torch.no_grad()
def evaluate_dataset(model: torch.nn.Module, data_dir: str, device: torch.device, batch_size: int = 64) -> dict:
    df = load_driving_log(data_dir)
    dataset = SteeringDataset(df["center"].values, df["steering"].values)
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False, num_workers=0)

    model.eval()
    preds, targets = [], []
    for imgs, y in loader:
        imgs = imgs.to(device)
        out = model(imgs).squeeze(-1).cpu().numpy()
        preds.append(out)
        targets.append(y.numpy())

    preds = np.concatenate(preds)
    targets = np.concatenate(targets)
    metrics = compute_steering_metrics(preds, targets)
    metrics["samples"] = len(dataset)
    return metrics


@torch.no_grad()
def benchmark_latency(model: torch.nn.Module, device: torch.device, input_shape=(1, 3, 66, 200), runs: int = 200) -> dict:
    model.eval()
    x = torch.randn(*input_shape, device=device)

    for _ in range(20):  # warmup
        _ = model(x)
    if device.type == "cuda":
        torch.cuda.synchronize()

    t0 = time.perf_counter()
    for _ in range(runs):
        _ = model(x)
    if device.type == "cuda":
        torch.cuda.synchronize()
    elapsed = time.perf_counter() - t0

    ms_per_frame = (elapsed / runs) * 1000.0
    fps = runs / elapsed
    return {"ms_per_frame": ms_per_frame, "fps": fps}


def main():
    parser = argparse.ArgumentParser(description="Evaluate NVIDIA CNN steering baseline")
    parser.add_argument("--checkpoint", default="models/nvidia_model.pth")
    parser.add_argument("--track-dir", default="track")
    parser.add_argument("--forest-dir", default="track/forest")
    parser.add_argument("--batch-size", type=int, default=64)
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}" + (f" ({torch.cuda.get_device_name(0)})" if device.type == "cuda" else ""))

    model = NvidiaModel().to(device)
    model.load_state_dict(torch.load(args.checkpoint, map_location=device, weights_only=True))
    n_params = sum(p.numel() for p in model.parameters())
    print(f"Loaded {args.checkpoint} ({n_params:,} parameters)")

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

