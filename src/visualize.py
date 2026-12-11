import argparse
import os
from collections import deque
import cv2
import matplotlib.pyplot as plt
import numpy as np
import torch
from torch.utils.data import DataLoader

from src.data import (
    SequenceSteeringDataset,
    SteeringDataset,
    load_driving_log,
    preprocess_nvidia_bgr,
    preprocess_vit_bgr,
)
from src.metrics import compute_steering_metrics
from src.models import NvidiaModel, ViTLSTMSteering, ViTSteering


def _predict_all(model, loader, device):
    model.eval()
    preds, targets = [], []
    with torch.no_grad():
        for x, y in loader:
            x = x.to(device)
            out = model(x).squeeze(-1).float().cpu().numpy()
            preds.append(out)
            targets.append(y.numpy())
    return np.concatenate(preds), np.concatenate(targets)


def evaluate_models(data_dir: str, device: torch.device, seq_len: int = 5):
    df = load_driving_log(data_dir)
    results = {}

    # 1. CNN v2
    cnn_ds = SteeringDataset(df["center"].values, df["steering"].values, preprocess_fn=preprocess_nvidia_bgr)
    cnn_loader = DataLoader(cnn_ds, batch_size=64, shuffle=False)
    cnn = NvidiaModel().to(device)
    cnn.load_state_dict(torch.load("models/nvidia_cnn_v2.pth", map_location=device, weights_only=True))
    p_cnn, gt_cnn = _predict_all(cnn, cnn_loader, device)
    results["CNN v2"] = (p_cnn[seq_len - 1 :], gt_cnn[seq_len - 1 :])

    # 2. ViT (single-frame)
    vit_ds = SteeringDataset(df["center"].values, df["steering"].values, preprocess_fn=preprocess_vit_bgr)
    vit_loader = DataLoader(vit_ds, batch_size=32, shuffle=False)
    vit = ViTSteering(pretrained=False).to(device)
    vit.load_state_dict(torch.load("models/vit.pth", map_location=device, weights_only=True))
    p_vit, gt_vit = _predict_all(vit, vit_loader, device)
    results["ViT (1-frame)"] = (p_vit[seq_len - 1 :], gt_vit[seq_len - 1 :])

    # 3. ViT + LSTM (5-frame)
    lstm_ds = SequenceSteeringDataset(df, seq_len=seq_len, preprocess_fn=preprocess_vit_bgr)
    lstm_loader = DataLoader(lstm_ds, batch_size=16, shuffle=False)
    vit_lstm = ViTLSTMSteering(pretrained=False).to(device)
    vit_lstm.load_state_dict(torch.load("models/vit_lstm.pth", map_location=device, weights_only=True))
    p_lstm, gt_lstm = _predict_all(vit_lstm, lstm_loader, device)
    results["ViT+LSTM (5-frame)"] = (p_lstm, gt_lstm)

    return df, results, cnn, vit_lstm


def save_plots(track_results, forest_results, out_dir: str = "assets"):
    os.makedirs(out_dir, exist_ok=True)

    # 1. Steering trace on unseen Forest track (first 250 frames)
    fig, ax = plt.subplots(figsize=(12, 4.5), dpi=150)
    gt = forest_results["ViT+LSTM (5-frame)"][1]
    n = min(250, len(gt))
    x = np.arange(n)

    ax.plot(x, gt[:n], label="Human Ground Truth", color="#22c55e", linewidth=2.0, alpha=0.9)
    ax.plot(x, forest_results["CNN v2"][0][:n], label="NVIDIA CNN v2", color="#ef4444", linewidth=1.2, alpha=0.75)
    ax.plot(x, forest_results["ViT (1-frame)"][0][:n], label="ViT (1-frame)", color="#f59e0b", linewidth=1.2, alpha=0.75)
    ax.plot(x, forest_results["ViT+LSTM (5-frame)"][0][:n], label="ViT + LSTM (5-frame)", color="#06b6d4", linewidth=2.0)

    ax.set_title("Unseen Forest Track: Steering Angle Predictions vs. Ground Truth", fontsize=12, fontweight="bold")
    ax.set_xlabel("Frame Index")
    ax.set_ylabel("Steering Angle (normalized)")
    ax.legend(loc="upper right", frameon=True)
    ax.grid(True, alpha=0.25)
    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, "steering_trace.png"))
    plt.close(fig)

    # 2. Ablation bar chart (Forest MAE & Track 1 Jitter)
    names = list(track_results.keys())
    track_jitter = [compute_steering_metrics(*track_results[k])["pred_jitter"] for k in names]
    forest_mae = [compute_steering_metrics(*forest_results[k])["mae"] for k in names]
    forest_jitter = [compute_steering_metrics(*forest_results[k])["pred_jitter"] for k in names]

    fig, axes = plt.subplots(1, 2, figsize=(10, 4), dpi=150)
    colors = ["#ef4444", "#f59e0b", "#06b6d4"]

    axes[0].bar(names, forest_mae, color=colors)
    axes[0].set_title("Unseen Forest Track MAE (Lower is Better)")
    axes[0].set_ylabel("MAE")
    axes[0].grid(axis="y", alpha=0.25)

    x_pos = np.arange(len(names))
    w = 0.35
    axes[1].bar(x_pos - w / 2, track_jitter, width=w, label="Track 1", color="#3b82f6")
    axes[1].bar(x_pos + w / 2, forest_jitter, width=w, label="Forest (unseen)", color="#06b6d4")
    axes[1].set_xticks(x_pos)
    axes[1].set_xticklabels(names)
    axes[1].set_title("Temporal Smoothness: Steering Jitter (Lower is Better)")
    axes[1].set_ylabel("Mean |Δ Steering|")
    axes[1].legend()
    axes[1].grid(axis="y", alpha=0.25)

    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, "model_ablation.png"))
    plt.close(fig)
    print(f"[DONE] Saved plots to {out_dir}/steering_trace.png and {out_dir}/model_ablation.png")


def _draw_gauge(canvas, cx, cy, radius, angle_val, color, label, thickness=3):
    deg = float(np.clip(angle_val, -1.0, 1.0)) * 45.0
    rad = np.deg2rad(deg)
    ex = int(cx + radius * np.sin(rad))
    ey = int(cy - radius * np.cos(rad))
    cv2.arrowedLine(canvas, (cx, cy), (ex, ey), color, thickness, tipLength=0.25)


def render_hud_video(
    df,
    forest_results,
    vit_lstm_model,
    device,
    output_path: str = "videos/comparison_hud.mp4",
    seq_len: int = 5,
    fps: int = 20,
):
    os.makedirs(os.path.dirname(output_path), exist_ok=True)

    # Hook last ViT attention block to capture CLS-to-patch attention map
    attn_store = {}
    last_attn = vit_lstm_model.backbone.blocks[-1].attn
    if hasattr(last_attn, "fused_attn"):
        last_attn.fused_attn = False

    def _attn_hook(_mod, _inp, out):
        attn_store["attn"] = out.detach()

    hook_handle = last_attn.attn_drop.register_forward_hook(_attn_hook)

    paths = df["center"].tolist()
    gt_arr = forest_results["ViT+LSTM (5-frame)"][1]
    cnn_arr = forest_results["CNN v2"][0]
    lstm_arr = forest_results["ViT+LSTM (5-frame)"][0]

    sample_img = cv2.imread(paths[0])
    h, w, _ = sample_img.shape  # typically 160x320
    scale = 2
    vw, vh = w * scale, h * scale + 130  # extra bottom panel for rolling trace

    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(output_path, fourcc, fps, (vw, vh))

    vit_buf = deque(maxlen=seq_len)
    trace_len = 120
    gt_hist, cnn_hist, lstm_hist = deque(maxlen=trace_len), deque(maxlen=trace_len), deque(maxlen=trace_len)

    vit_lstm_model.eval()
    for i in range(len(paths)):
        frame_bgr = cv2.imread(paths[i])
        vit_img = np.transpose(preprocess_vit_bgr(frame_bgr), (2, 0, 1))
        vit_buf.append(vit_img)
        if i < seq_len - 1:
            continue

        idx = i - (seq_len - 1)
        x_seq = torch.from_numpy(np.stack(list(vit_buf), axis=0)).unsqueeze(0).to(device)
        with torch.no_grad():
            _ = vit_lstm_model(x_seq)

        # Extract CLS attention over 14x14 patches for the latest frame in the sequence
        attn = attn_store.get("attn")
        vis_top = cv2.resize(frame_bgr, (w * scale, h * scale))
        if attn is not None:
            # attn: (seq_len, heads, 197, 197) -> take last frame, mean over heads, CLS->patches
            cls_attn = attn[-1].mean(dim=0)[0, 1:].reshape(14, 14).cpu().numpy()
            cls_attn = (cls_attn - cls_attn.min()) / (cls_attn.max() - cls_attn.min() + 1e-8)
            heatmap = cv2.resize(cls_attn, (w * scale, (135 - 60) * scale))
            heatmap_u8 = np.uint8(255 * heatmap)
            heatmap_color = cv2.applyColorMap(heatmap_u8, cv2.COLORMAP_JET)
            y1, y2 = 60 * scale, 135 * scale
            vis_top[y1:y2, :] = cv2.addWeighted(vis_top[y1:y2, :], 0.65, heatmap_color, 0.35, 0)

        # Steering gauges
        cx, cy = (w * scale) // 2, h * scale - 20
        cv2.circle(vis_top, (cx, cy), 68, (40, 40, 40), 2)
        _draw_gauge(vis_top, cx, cy, 65, gt_arr[idx], (0, 220, 80), "GT", thickness=3)
        _draw_gauge(vis_top, cx, cy, 55, cnn_arr[idx], (60, 60, 240), "CNN", thickness=2)
        _draw_gauge(vis_top, cx, cy, 65, lstm_arr[idx], (240, 210, 0), "ViT+LSTM", thickness=3)

        # Legend & metrics HUD
        cv2.rectangle(vis_top, (8, 8), (290, 86), (15, 15, 15), -1)
        cv2.putText(vis_top, f"GT:       {gt_arr[idx]:+.3f}", (16, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 220, 80), 2)
        cv2.putText(vis_top, f"CNN v2:   {cnn_arr[idx]:+.3f}", (16, 52), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (60, 60, 240), 2)
        cv2.putText(vis_top, f"ViT+LSTM: {lstm_arr[idx]:+.3f}", (16, 76), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (240, 210, 0), 2)

        # Bottom rolling trace panel
        panel = np.full((130, vw, 3), 22, dtype=np.uint8)
        cv2.line(panel, (0, 65), (vw, 65), (60, 60, 60), 1)
        gt_hist.append(gt_arr[idx])
        cnn_hist.append(cnn_arr[idx])
        lstm_hist.append(lstm_arr[idx])

        for hist, col in [(gt_hist, (0, 220, 80)), (cnn_hist, (60, 60, 240)), (lstm_hist, (240, 210, 0))]:
            pts = []
            for j, val in enumerate(hist):
                px = int(j * (vw / max(1, trace_len - 1)))
                py = int(65 - np.clip(val, -1.0, 1.0) * 52)
                pts.append((px, py))
            if len(pts) > 1:
                cv2.polylines(panel, [np.array(pts, dtype=np.int32)], False, col, 2)

        cv2.putText(panel, "Rolling Steering Trace (Forest Unseen Track) + ViT Attention Overlay", (10, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (200, 200, 200), 1)

        out_frame = np.vstack([vis_top, panel])
        writer.write(out_frame)

    hook_handle.remove()
    writer.release()
    print(f"[DONE] Saved HUD comparison video to {output_path}")


def main():
    parser = argparse.ArgumentParser(description="Generate comparison plots and HUD + ViT attention video")
    parser.add_argument("--track-dir", default="track")
    parser.add_argument("--forest-dir", default="track/forest")
    parser.add_argument("--seq-len", type=int, default=5)
    parser.add_argument("--skip-video", action="store_true")
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")

    _, track_results, _, _ = evaluate_models(args.track_dir, device, seq_len=args.seq_len)
    forest_df, forest_results, _, vit_lstm = evaluate_models(args.forest_dir, device, seq_len=args.seq_len)

    save_plots(track_results, forest_results, out_dir="assets")
    if not args.skip_video:
        render_hud_video(forest_df, forest_results, vit_lstm, device, seq_len=args.seq_len)


if __name__ == "__main__":
    main()

