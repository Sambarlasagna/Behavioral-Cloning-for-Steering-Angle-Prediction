import os
import cv2
import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset


COLUMNS = ["center", "left", "right", "steering", "throttle", "reverse", "speed"]


def preprocess_nvidia_bgr(img_bgr: np.ndarray) -> np.ndarray:
    """Crop sky/hood, convert BGR->YUV, blur, resize to (200, 66), and scale to [0, 1]."""
    img = img_bgr[60:135, :, :]
    img = cv2.cvtColor(img, cv2.COLOR_BGR2YUV)
    img = cv2.GaussianBlur(img, (3, 3), 0)
    img = cv2.resize(img, (200, 66))
    img = img.astype(np.float32) / 255.0
    return img


def load_driving_log(data_dir: str) -> pd.DataFrame:
    """Load driving_log.csv from data_dir and resolve image paths relative to data_dir/IMG."""
    csv_path = os.path.join(data_dir, "driving_log.csv")
    df = pd.read_csv(csv_path, names=COLUMNS)
    img_dir = os.path.join(data_dir, "IMG")
    for col in ("center", "left", "right"):
        df[col] = df[col].astype(str).apply(
            lambda p: os.path.join(img_dir, os.path.basename(p.strip().replace("\\", "/")))
        )
    df["steering"] = df["steering"].astype(np.float32)
    return df


class SteeringDataset(Dataset):
    """Single-frame dataset returning (C, H, W) tensor and scalar steering target."""

    def __init__(self, image_paths, steerings, preprocess_fn=preprocess_nvidia_bgr):
        self.image_paths = list(image_paths)
        self.steerings = np.asarray(steerings, dtype=np.float32)
        self.preprocess_fn = preprocess_fn

    def __len__(self) -> int:
        return len(self.image_paths)

    def __getitem__(self, idx: int):
        img = cv2.imread(self.image_paths[idx])
        if img is None:
            raise FileNotFoundError(f"Could not read image: {self.image_paths[idx]}")
        img = self.preprocess_fn(img)
        img = np.transpose(img, (2, 0, 1))  # HWC -> CHW
        return torch.from_numpy(img), torch.tensor(self.steerings[idx], dtype=torch.float32)

