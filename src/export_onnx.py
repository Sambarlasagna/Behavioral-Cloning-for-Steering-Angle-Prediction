import argparse
import os
import time
import numpy as np
import onnx
import onnxruntime as ort
import torch

from src.models import ViTLSTMSteering


def bench_torch(model, x: torch.Tensor, device: torch.device, use_amp: bool, runs: int = 100) -> dict:
    model.eval()
    with torch.no_grad():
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

    return {"ms": (elapsed / runs) * 1000.0, "fps": runs / elapsed}


def bench_ort(onnx_path: str, x_np: np.ndarray, provider: str, runs: int = 100) -> dict:
    sess = ort.InferenceSession(onnx_path, providers=[provider])
    input_name = sess.get_inputs()[0].name

    for _ in range(10):
        _ = sess.run(None, {input_name: x_np})

    t0 = time.perf_counter()
    for _ in range(runs):
        _ = sess.run(None, {input_name: x_np})
    elapsed = time.perf_counter() - t0

    return {"ms": (elapsed / runs) * 1000.0, "fps": runs / elapsed}


def main():
    parser = argparse.ArgumentParser(description="Export ViT+LSTM to ONNX, verify parity, and benchmark")
    parser.add_argument("--checkpoint", default="models/vit_lstm_switchback.pth")
    parser.add_argument("--onnx-path", default="models/vit_lstm_switchback.onnx")
    parser.add_argument("--seq-len", type=int, default=5)
    parser.add_argument("--runs", type=int, default=100)
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = ViTLSTMSteering(pretrained=False).to(device)
    model.load_state_dict(torch.load(args.checkpoint, map_location=device, weights_only=True))
    model.eval()

    # Export on CPU in FP32 for clean, portable ONNX graph
    model_cpu = model.cpu()
    dummy = torch.randn(1, args.seq_len, 3, 224, 224, dtype=torch.float32)

    os.makedirs(os.path.dirname(args.onnx_path), exist_ok=True)
    print(f"[1/3] Exporting {args.checkpoint} -> {args.onnx_path} ...")
    torch.onnx.export(
        model_cpu,
        dummy,
        args.onnx_path,
        export_params=True,
        opset_version=17,
        do_constant_folding=True,
        input_names=["frames"],
        output_names=["steering"],
        dynamic_axes={"frames": {0: "batch_size"}, "steering": {0: "batch_size"}},
        dynamo=False,
    )

    onnx_model = onnx.load(args.onnx_path)
    onnx.checker.check_model(onnx_model)
    size_mb = os.path.getsize(args.onnx_path) / (1024 * 1024)
    print(f"      ONNX graph valid! File size: {size_mb:.2f} MB")

    # Verify numerical parity between PyTorch and ONNX Runtime
    print("[2/3] Verifying numerical parity (PyTorch vs ONNX Runtime)...")
    test_np = np.random.randn(4, args.seq_len, 3, 224, 224).astype(np.float32)
    with torch.no_grad():
        pt_out = model_cpu(torch.from_numpy(test_np)).numpy()

    sess_cpu = ort.InferenceSession(args.onnx_path, providers=["CPUExecutionProvider"])
    ort_out = sess_cpu.run(None, {"frames": test_np})[0]
    max_diff = float(np.max(np.abs(pt_out - ort_out)))
    print(f"      Max absolute difference: {max_diff:.2e}")

    # Benchmark latencies
    print(f"[3/3] Benchmarking latency ({args.runs} runs, batch=1)...")
    if device.type == "cuda":
        model_gpu = model.to(device)
        x_gpu = dummy.to(device)
        r_fp32 = bench_torch(model_gpu, x_gpu, device, use_amp=False, runs=args.runs)
        r_fp16 = bench_torch(model_gpu, x_gpu, device, use_amp=True, runs=args.runs)
        print(f"  PyTorch FP32 (GPU): {r_fp32['ms']:.2f} ms/frame ({r_fp32['fps']:.1f} FPS)")
        print(f"  PyTorch AMP  (GPU): {r_fp16['ms']:.2f} ms/frame ({r_fp16['fps']:.1f} FPS)")

    avail = ort.get_available_providers()
    x_np = dummy.numpy()
    if "CUDAExecutionProvider" in avail:
        r_ort_gpu = bench_ort(args.onnx_path, x_np, "CUDAExecutionProvider", runs=args.runs)
        print(f"  ONNX Runtime (GPU): {r_ort_gpu['ms']:.2f} ms/frame ({r_ort_gpu['fps']:.1f} FPS)")

    r_ort_cpu = bench_ort(args.onnx_path, x_np, "CPUExecutionProvider", runs=min(30, args.runs))
    print(f"  ONNX Runtime (CPU): {r_ort_cpu['ms']:.2f} ms/frame ({r_ort_cpu['fps']:.1f} FPS)")


if __name__ == "__main__":
    main()
