import os
import random
import albumentations as A
import cv2
import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset


COLUMNS = ["center", "left", "right", "steering", "throttle", "reverse", "speed"]

_AUG_TRANSFORM = A.Compose(
    [
        A.Affine(
            scale=(0.95, 1.15),
            translate_percent={"x": (-0.08, 0.08), "y": (-0.04, 0.04)},
            p=0.5,
        ),
        A.RandomBrightnessContrast(brightness_limit=0.25, contrast_limit=0.25, p=0.6),
    ]
)


IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)


def preprocess_nvidia_bgr(img_bgr: np.ndarray) -> np.ndarray:
    """Crop sky/hood, convert BGR->YUV, blur, resize to (200, 66), and scale to [0, 1]."""
    img = img_bgr[60:135, :, :]
    img = cv2.cvtColor(img, cv2.COLOR_BGR2YUV)
    img = cv2.GaussianBlur(img, (3, 3), 0)
    img = cv2.resize(img, (200, 66))
    img = img.astype(np.float32) / 255.0
    return img


def preprocess_vit_bgr(img_bgr: np.ndarray, img_size: int = 224) -> np.ndarray:
    """Crop distant horizon/switchbacks and hood ([75:135]), BGR->RGB, resize, ImageNet norm."""
    img = img_bgr[75:135, :, :]
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    img = cv2.resize(img, (img_size, img_size))
    img = img.astype(np.float32) / 255.0
    img = (img - IMAGENET_MEAN) / IMAGENET_STD
    return img


def load_driving_log(data_dir: str, min_speed: float = 0.0, drop_reverse: bool = False) -> pd.DataFrame:
    """Load driving_log.csv from data_dir and resolve image paths relative to data_dir/IMG."""
    csv_path = os.path.join(data_dir, "driving_log.csv")
    df = pd.read_csv(csv_path, names=COLUMNS)
    img_dir = os.path.join(data_dir, "IMG")
    for col in ("center", "left", "right"):
        df[col] = df[col].astype(str).apply(
            lambda p: os.path.join(img_dir, os.path.basename(p.strip().replace("\\", "/")))
        )
    df["steering"] = df["steering"].astype(np.float32)
    df["speed"] = df["speed"].astype(np.float32)
    df["reverse"] = df["reverse"].astype(np.float32)
    if min_speed > 0.0:
        df = df[df["speed"] >= min_speed]
    if drop_reverse:
        df = df[df["reverse"] <= 0.01]
    return df.reset_index(drop=True)


def balance_steering_df(
    df: pd.DataFrame, num_bins: int = 25, max_per_bin: int = 400, seed: int = 42
) -> pd.DataFrame:
    """Downsample over-represented steering bins (especially 0.0 straight driving)."""
    rng = np.random.default_rng(seed)
    _, bins = np.histogram(df["steering"].values, bins=num_bins)
    keep_indices = []

    for j in range(num_bins):
        low, high = bins[j], bins[j + 1]
        if j == num_bins - 1:
            mask = (df["steering"] >= low) & (df["steering"] <= high)
        else:
            mask = (df["steering"] >= low) & (df["steering"] < high)
        idx = df.index[mask].to_numpy()
        if len(idx) > max_per_bin:
            idx = rng.choice(idx, size=max_per_bin, replace=False)
        keep_indices.append(idx)

    balanced = df.loc[np.concatenate(keep_indices)].sample(frac=1.0, random_state=seed)
    return balanced.reset_index(drop=True)


def expand_multi_camera_samples(df: pd.DataFrame, correction: float = 0.2):
    """Expand each log row into (center, left + correction, right - correction) samples."""
    paths, steerings = [], []
    for _, row in df.iterrows():
        s = float(row["steering"])
        paths.extend([row["center"], row["left"], row["right"]])
        steerings.extend([s, s + correction, s - correction])
    return np.array(paths), np.array(steerings, dtype=np.float32)


def add_random_shadow_bgr(img_bgr: np.ndarray) -> np.ndarray:
    """Overlay a random half-plane shadow to simulate tree/building shadows."""
    h, w, _ = img_bgr.shape
    x1, x2 = random.randint(0, w), random.randint(0, w)
    xm = np.mgrid[0:h, 0:w][1]
    ym = np.mgrid[0:h, 0:w][0]
    mask = np.zeros((h, w), dtype=np.uint8)
    mask[(ym - 0) * (x2 - x1) - (h - 0) * (xm - x1) > 0] = 1
    out = img_bgr.astype(np.float32)
    factor = random.uniform(0.45, 0.75)
    side = random.choice([0, 1])
    out[mask == side] *= factor
    return np.clip(out, 0, 255).astype(np.uint8)


def augment_bgr(img_bgr: np.ndarray, steering: float):
    """Apply photometric/geometric augmentations and random horizontal flip."""
    img = _AUG_TRANSFORM(image=img_bgr)["image"]
    if random.random() < 0.4:
        img = add_random_shadow_bgr(img)
    if random.random() < 0.5:
        img = cv2.flip(img, 1)
        steering = -steering
    return img, float(steering)


class SteeringDataset(Dataset):
    """Single-frame dataset returning (C, H, W) tensor and scalar steering target."""

    def __init__(
        self,
        image_paths,
        steerings,
        preprocess_fn=preprocess_nvidia_bgr,
        augment: bool = False,
    ):
        self.image_paths = list(image_paths)
        self.steerings = np.asarray(steerings, dtype=np.float32)
        self.preprocess_fn = preprocess_fn
        self.augment = augment

    def __len__(self) -> int:
        return len(self.image_paths)

    def __getitem__(self, idx: int):
        img = cv2.imread(self.image_paths[idx])
        if img is None:
            raise FileNotFoundError(f"Could not read image: {self.image_paths[idx]}")

        steering = float(self.steerings[idx])
        if self.augment:
            img, steering = augment_bgr(img, steering)

        img = self.preprocess_fn(img)
        img = np.transpose(img, (2, 0, 1))  # HWC -> CHW
        return torch.from_numpy(img), torch.tensor(steering, dtype=torch.float32)


class SequenceSteeringDataset(Dataset):
    """Sliding-window sequence dataset returning (T, C, H, W) tensor and steering at frame t."""

    def __init__(
        self,
        df: pd.DataFrame,
        seq_len: int = 5,
        preprocess_fn=preprocess_vit_bgr,
        use_multi_cam: bool = False,
        cam_correction: float = 0.2,
        augment: bool = False,
    ):
        self.seq_len = seq_len
        self.preprocess_fn = preprocess_fn
        self.augment = augment

        # Build contiguous windows (idx - seq_len + 1 ... idx) per camera stream
        self.windows = []
        cameras = [("center", 0.0)]
        if use_multi_cam:
            cameras.extend([("left", cam_correction), ("right", -cam_correction)])

        for cam_col, offset in cameras:
            paths = df[cam_col].tolist()
            steers = df["steering"].to_numpy(dtype=np.float32)
            for end_idx in range(seq_len - 1, len(paths)):
                win_paths = paths[end_idx - seq_len + 1 : end_idx + 1]
                target = float(steers[end_idx] + offset)
                self.windows.append((win_paths, target))

    def __len__(self) -> int:
        return len(self.windows)

    def __getitem__(self, idx: int):
        win_paths, steering = self.windows[idx]
        do_flip = self.augment and (random.random() < 0.5)
        do_shadow = self.augment and (random.random() < 0.4)
        if do_flip:
            steering = -steering

        frames = []
        for p in win_paths:
            img = cv2.imread(p)
            if img is None:
                raise FileNotFoundError(f"Could not read image: {p}")
            if self.augment:
                img = _AUG_TRANSFORM(image=img)["image"]
            if do_shadow:
                img = add_random_shadow_bgr(img)
            if do_flip:
                img = cv2.flip(img, 1)
            img = self.preprocess_fn(img)
            frames.append(np.transpose(img, (2, 0, 1)))  # HWC -> CHW

        seq_arr = np.stack(frames, axis=0)  # (T, C, H, W)
        return torch.from_numpy(seq_arr), torch.tensor(steering, dtype=torch.float32)
