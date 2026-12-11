import argparse
import base64
from collections import deque
from io import BytesIO
import cv2
from flask import Flask
from gevent import pywsgi
from geventwebsocket.handler import WebSocketHandler
import numpy as np
from PIL import Image
import socketio
import torch

from src.data import preprocess_nvidia_bgr, preprocess_vit_bgr
from src.models import NvidiaModel, ViTLSTMSteering, ViTSteering


def build_server(model, arch: str, device: torch.device, seq_len: int, target_speed: float):
    sio = socketio.Server(async_mode="gevent", cors_allowed_origins="*")
    app = Flask(__name__)
    app.wsgi_app = socketio.WSGIApp(sio, app.wsgi_app)

    frame_buf = deque(maxlen=seq_len)
    state = {"has_moved": False, "stuck_frames": 0, "recover_frames": 0, "recover_steer": 0.0}

    @sio.on("connect")
    def connect(sid, environ):
        print(f"[SIM] Connected: {sid}", flush=True)
        frame_buf.clear()
        state.update({"has_moved": False, "stuck_frames": 0, "recover_frames": 0, "recover_steer": 0.0})
        sio.emit("steer", data={"steering_angle": "0", "throttle": "0"})

    @sio.on("telemetry")
    def telemetry(sid, data):
        if not data:
            sio.emit("manual", data={})
            return

        speed = float(data["speed"])
        img_bytes = base64.b64decode(data["image"])
        img_rgb = np.array(Image.open(BytesIO(img_bytes)))
        img_bgr = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2BGR)

        with torch.no_grad():
            if arch == "cnn":
                x = np.transpose(preprocess_nvidia_bgr(img_bgr), (2, 0, 1))
                t = torch.from_numpy(x).unsqueeze(0).to(device)
                steering = float(model(t).item())
            elif arch == "vit":
                x = np.transpose(preprocess_vit_bgr(img_bgr), (2, 0, 1))
                t = torch.from_numpy(x).unsqueeze(0).to(device)
                steering = float(model(t).item())
            else:
                x = np.transpose(preprocess_vit_bgr(img_bgr), (2, 0, 1))
                if len(frame_buf) == 0:
                    for _ in range(seq_len):
                        frame_buf.append(x)
                else:
                    frame_buf.append(x)
                t = torch.from_numpy(np.stack(list(frame_buf), axis=0)).unsqueeze(0).to(device)
                steering = float(model(t).item())

        steering = float(np.clip(steering, -1.0, 1.0))
        if speed > 2.0:
            state["has_moved"] = True

        # Stuck-recovery state machine: if wedged against a wall, reverse and counter-steer
        if state["recover_frames"] > 0:
            state["recover_frames"] -= 1
            steering = state["recover_steer"]
            throttle = -0.8
            mode = "RECOVER"
            if state["recover_frames"] == 0:
                frame_buf.clear()  # drop old wall-facing frames from LSTM memory
        elif state["has_moved"] and speed < 0.8:
            state["stuck_frames"] += 1
            if state["stuck_frames"] >= 20:
                state["recover_frames"] = 45
                state["stuck_frames"] = 0
                state["recover_steer"] = -float(np.sign(steering)) if abs(steering) > 0.05 else -0.5
            effective_target = max(10.0, target_speed * (1.0 - 0.35 * abs(steering)))
            throttle = float(np.clip(1.0 - (speed / effective_target), -0.2, 0.8))
            mode = "DRIVE"
        else:
            state["stuck_frames"] = 0
            effective_target = max(10.0, target_speed * (1.0 - 0.35 * abs(steering)))
            throttle = float(np.clip(1.0 - (speed / effective_target), -0.2, 0.8))
            mode = "DRIVE"

        print(f"[{mode}] steer={steering:+.4f} | throttle={throttle:+.3f} | speed={speed:.1f}", flush=True)
        sio.emit("steer", data={"steering_angle": str(steering), "throttle": str(throttle)})

    return app


def main():
    parser = argparse.ArgumentParser(description="Live closed-loop Udacity simulator server")
    parser.add_argument("--arch", choices=["cnn", "vit", "vit_lstm"], default="vit_lstm")
    parser.add_argument("--checkpoint", default=None)
    parser.add_argument("--seq-len", type=int, default=5)
    parser.add_argument("--target-speed", type=float, default=18.0)
    parser.add_argument("--port", type=int, default=4567)
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ckpt = args.checkpoint or {
        "cnn": "models/nvidia_cnn_v2.pth",
        "vit": "models/vit.pth",
        "vit_lstm": "models/vit_lstm.pth",
    }[args.arch]

    if args.arch == "cnn":
        model = NvidiaModel().to(device)
    elif args.arch == "vit":
        model = ViTSteering(pretrained=False).to(device)
    else:
        model = ViTLSTMSteering(pretrained=False).to(device)

    model.load_state_dict(torch.load(ckpt, map_location=device, weights_only=True))
    model.eval()
    print(f"[READY] Loaded {args.arch} from {ckpt} on {device}. Listening on port {args.port}...")

    app = build_server(model, args.arch, device, args.seq_len, args.target_speed)
    server = pywsgi.WSGIServer(("0.0.0.0", args.port), app, handler_class=WebSocketHandler)
    server.serve_forever()


if __name__ == "__main__":
    main()

