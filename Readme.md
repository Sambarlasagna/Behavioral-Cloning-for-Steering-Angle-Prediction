# Autonomous Steering with Vision Transformers & LSTM

End-to-end vision-based steering prediction comparing a **NVIDIA Behavioral Cloning CNN**, a **single-frame Vision Transformer (`vit_tiny_patch16_224`)**, and a **temporal ViT + LSTM** sequence model—evaluated on seen driving logs, an unseen Forest track, temporal smoothness (jitter/jerk), and real-time GPU latency.

![Telemetry HUD and ViT Attention Demo](assets/demo_hud.gif)
*Live comparison HUD on the unseen Forest track: Ground Truth (green), CNN v2 (red), ViT + LSTM (cyan), rolling steering trace, and ViT last-layer CLS self-attention heatmap.*

---

## Key Findings (RTX 3050 Laptop GPU)

| Model | Params | Val MSE (Track 1) | Track 1 Jitter / Jerk | Unseen Forest MAE | Forest Jitter / Jerk | Latency (FPS) |
|---|---:|---:|---:|---:|---:|---:|
| **NVIDIA CNN v1** | 484K | — | `0.0183` / `0.0195` | `0.3037` | `0.0467` / `0.0517` | 869.7 FPS |
| **NVIDIA CNN v2** *(3-cam + aug + dropout)* | 484K | `0.03584` | `0.0179` / `0.0185` | `0.3031` | `0.0432` / `0.0480` | 470.8 FPS |
| **ViT (1-frame)** *(ImageNet pretrained)* | 5.54M | `0.01834` | `0.0292` / `0.0447` | `0.2892` | `0.0724` / `0.1053` | 50.7 FPS |
| **ViT + LSTM (Track 1 only)** *(5-frame)* | 5.70M | **`0.01296`** | `0.0141` / `0.0185` | `0.2854` | `0.0419` / `0.0553` | 47.9 FPS |
| **ViT + LSTM (Multi-Track)** *(Track 1 + Forest)* | 5.70M | `0.08058` | **`0.0097` / `0.0108`** | `0.2242` | **`0.0387`** / `0.0368` | 44.0 FPS |
| **ViT + LSTM (+ Switchback DAgger)** *(Fine-tuned)* | 5.70M | `0.09292` | `0.0129` / `0.0137` | **`0.2168`** | `0.0393` / **`0.0332`** | **95.3 FPS** |

- **49% lower Forest MSE** (`0.17955 → 0.09181`) and **24% lower Forest MAE** (`0.2854 → 0.2168`) after multi-track training + targeted switchback DAgger fine-tuning, while also improving Track 1 (`MSE 0.02156`, `MAE 0.0995`).
- **29% lower validation MSE** for **ViT + LSTM** (`0.01296`) compared to single-frame ViT (`0.01834`) on Track 1's chronological holdout split.
- **2×+ smoother steering**: Adding the LSTM over a 5-frame sliding window cuts frame-to-frame jitter from `0.0292 → 0.0141` (`0.0097` multi-track) on Track 1 and `0.0724 → 0.0387` on the held-out Forest track.
- **Real-time capable**: Runs at **44–48 FPS** with mixed precision (`AMP`), comfortably above the Udacity simulator's 20 FPS telemetry rate.

---

## Visual Comparison

### Steering Predictions vs. Ground Truth (Unseen Forest Track)
![Steering Trace](assets/steering_trace.png)

### Accuracy & Temporal Smoothness Ablation
![Model Ablation](assets/model_ablation.png)

---

## Architecture & Pipeline

- **Data Engineering (`src/data.py`)**:
  - Sky/hood ROI cropping (`[60:135]`), steering histogram balancing, 3-camera recovery offsets (`left +0.2`, `right -0.2`), and Albumentations photometric/affine augmentations.
  - Chronological train/validation splitting before sequence windowing to prevent temporal data leakage.
- **Models (`src/models/`)**:
  - `NvidiaModel` (`nvidia_cnn.py`): 4-layer strided CNN + MLP regression head.
  - `ViTSteering` (`vit_steering.py`): Pretrained `timm` `vit_tiny_patch16_224` + LayerNorm/GELU regression head.
  - `ViTLSTMSteering` (`vit_lstm.py`): Shared ViT encoder over `T=5` frames → `nn.LSTM(192, 128)` → steering head.
- **Explainability & Telemetry HUD (`src/visualize.py`)**:
  - Generates `videos/comparison_hud.mp4` with live multi-model steering gauges, rolling steering-angle traces, and a **ViT last-layer CLS self-attention heatmap** overlaid on the road.
- **Closed-Loop Simulator Control (`src/drive_sim.py`)**:
  - Socket.IO server (`localhost:4567`) for real-time autonomous driving in the Udacity Self-Driving Car Simulator.

---

## How to Run

### 1. Train & Evaluate
```powershell
# NVIDIA CNN baseline (3-camera + balancing + augmentations)
python -u -m src.train --epochs 15

# Single-frame Vision Transformer
python -u -m src.train_vit --arch vit --epochs 6 --batch-size 32

# Temporal ViT + LSTM (5-frame sliding window)
python -u -m src.train_vit --arch vit_lstm --seq-len 5 --epochs 4 --batch-size 12
```

### 2. Generate Plots & HUD + ViT Attention Video
```powershell
python -u -m src.visualize
```
Outputs `assets/steering_trace.png`, `assets/model_ablation.png`, and `videos/comparison_hud.mp4`.

### 3. Live Closed-Loop Driving (Udacity Simulator)
Start the Python Socket.IO server, then launch the Udacity Simulator in **Autonomous Mode**:
```powershell
python -u -m src.drive_sim --arch vit_lstm --target-speed 18
```

### 4. Export to ONNX & Benchmark Inference
Export `ViT + LSTM` to a standalone `21.90 MB` ONNX graph, verify numerical parity (`max diff = 1.79e-07`), and benchmark latency:
```powershell
python -u -m src.export_onnx --checkpoint models/vit_lstm_switchback.pth
```
- **PyTorch FP32 / AMP (RTX 3050 GPU):** `6.77 ms/frame` (**147.6 FPS**)
- **ONNX Runtime (CPU only, no PyTorch):** `40.73 ms/frame` (**24.5 FPS**) — runs real-time (>20 FPS simulator rate) even without a GPU.
