
from pathlib import Path
import json
import pandas as pd
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
VARIANT = "improved"
INPUT_DIR = ROOT / "data" / "processed" / VARIANT / "train"
OUTPUT_DIR = ROOT / "data" / "dataset"

NORMALIZE = "scale"

AUG_SPEEDS = [1.0]

SEQ_LENGTH = 30
STRIDE = 15
VAL_RATIO = 0.2
SEED = 42

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

def load_raw_keypoints(path):
    if path.suffix == ".npy":
        # Processed keypoints: (T, 33, 3)
        motion = np.load(path)

        if motion.ndim == 3 and motion.shape[1:] == (33, 3):
            return motion

        raise ValueError(f"Invalid processed data shape: {motion.shape}")

    elif path.suffix == ".npz":
        # Raw keypoints: (T * 33, 6)
        data = np.load(path, allow_pickle=True)["data"]

        df = pd.DataFrame(
            data,
            columns=["frame", "landmark", "x", "y", "z", "visibility"]
        )

        pts_seq = []

        for _, group in df.groupby("frame"):
            group = group.sort_values("landmark")
            pts = group[["x", "y", "z"]].values
            pts_seq.append(pts)

        return np.array(pts_seq)

def normalize_motion(motion, mode="yaw+scale"):
    """
    motion: (T, 33, 3) -> (T, 33, 3)
    scale     : 클립의 중앙값 몸통 길이로 나눔 (엉덩이 중심 이동은 하지 않아 지면 기준 높이 유지)
    yaw+scale : 먼저 클립의 중앙값 yaw 로 정면 회전(엉덩이 중심 기준) 후 크기 정규화
    """
    if mode in (None, False, "none"):
        return motion
    m = motion.astype(np.float64).copy()
    hip = (m[:, 23] + m[:, 24]) / 2
    if mode in (True, "yaw+scale"):
        m = m - hip[:, None, :] 
        sh = m[:, 12] - m[:, 11]        
        hp = m[:, 24] - m[:, 23]                  
        v = sh[:, [0, 2]] + hp[:, [0, 2]]
        n = np.linalg.norm(v, axis=1, keepdims=True)
        u = np.where(n > 1e-6, v / np.maximum(n, 1e-6), 0.0)
        a = np.arctan2(u[:, 1].mean(), u[:, 0].mean())
        c, s = np.cos(a), np.sin(a)
        x, z = m[..., 0].copy(), m[..., 2].copy()
        m[..., 0] = x * c + z * s
        m[..., 2] = -x * s + z * c
        hip = (m[:, 23] + m[:, 24]) / 2
    torso = np.linalg.norm((m[:, 11] + m[:, 12]) / 2 - hip, axis=1)
    scale = np.median(torso[torso > 1e-6]) if (torso > 1e-6).any() else 1.0
    return (m / scale).astype(np.float32)


def time_stretch(motion, speed):
    """(T,33,3) 를 speed 배 속도로 다시 샘플링. speed<1 이면 느려져서 프레임 수가 늘어남."""
    if abs(speed - 1.0) < 1e-6:
        return motion
    T = len(motion)
    new_T = max(2, int(round(T / speed)))
    t_old = np.arange(T)
    t_new = np.linspace(0, T - 1, new_T)
    flat = motion.reshape(T, -1)
    out = np.stack([np.interp(t_new, t_old, flat[:, k]) for k in range(flat.shape[1])], axis=1)
    return out.reshape(new_T, 33, 3).astype(np.float32)


def create_sequences(motion):
    """
    motion: (T, 33, 3)
    return: (N, SEQ_LENGTH, 99)
    """
    if motion.ndim != 3 or motion.shape[1:] != (33, 3):
        raise ValueError(f"Invalid motion shape: {motion.shape}")

    if not np.isfinite(motion).all():
        raise ValueError("Motion contains NaN or Inf")

    sequences = []

    for start in range(0, len(motion) - SEQ_LENGTH + 1, STRIDE):
        clip = motion[start:start + SEQ_LENGTH]
        sequences.append(clip.reshape(SEQ_LENGTH, 99))

    return sequences


def split_video_paths(paths, rng):
    """
    Split by video, not by individual sequence.
    """
    paths = list(paths)
    rng.shuffle(paths)

    if len(paths) < 2:
        raise ValueError(
            "Each class needs at least two videos "
            "for train/validation splitting."
        )

    n_val = max(1, round(len(paths) * VAL_RATIO))
    n_val = min(n_val, len(paths) - 1)

    return paths[n_val:], paths[:n_val]


def build_dataset():
    rng = np.random.default_rng(SEED)

    class_dirs = sorted(
        p for p in INPUT_DIR.iterdir() if p.is_dir()
    )

    if not class_dirs:
        raise RuntimeError(f"No class folders found: {INPUT_DIR}")

    labels = {
        class_dir.name: i
        for i, class_dir in enumerate(class_dirs)
    }

    X_train, y_train = [], []
    X_val, y_val = [], []
    split_log = {}  

    for class_dir in class_dirs:
        label = labels[class_dir.name]
        # paths = sorted(class_dir.glob("*.npy"))
        paths = sorted(list(class_dir.glob("*.npz")) +
    list(class_dir.glob("*.npy")))

        if len(paths) < 2:
            raise ValueError(
                f"클래스 '{class_dir.name}' 의 영상이 {len(paths)}개뿐입니다 ({class_dir}). "
                "클래스 이름 오타로 생긴 폴더라면 지우세요 "
                "(data/raw_keypoints/ 와 data/processed/*/train/ 둘 다)."
            )
        train_paths, val_paths = split_video_paths(paths, rng)
        split_log[class_dir.name] = {
            "train": [p.name for p in train_paths],
            "val": [p.name for p in val_paths],
        }

        print(f"\nClass: {class_dir.name}")
        print(f"  Train videos: {len(train_paths)}")
        print(f"  Val videos:   {len(val_paths)}")

        for split, selected_paths in [
            ("train", train_paths),
            ("val", val_paths),
        ]:
            for path in selected_paths:
                motion = load_raw_keypoints(path)
                
                # TODO (Optional):
            
                motion = normalize_motion(motion, NORMALIZE)
                sequences = []
                speeds = AUG_SPEEDS if split == "train" else [1.0]
                for sp in speeds:
                    sequences.extend(create_sequences(time_stretch(motion, sp)))

                if not sequences:
                    print(f"  Skipped (too short): {path.name}")
                    continue

                if split == "train":
                    X_train.extend(sequences)
                    y_train.extend([label] * len(sequences))
                else:
                    X_val.extend(sequences)
                    y_val.extend([label] * len(sequences))

    if not X_train or not X_val:
        raise RuntimeError(
            "No valid training or validation sequences were created."
        )

    X_train = np.asarray(X_train, dtype=np.float32)
    X_val = np.asarray(X_val, dtype=np.float32)
    y_train = np.asarray(y_train, dtype=np.int64)
    y_val = np.asarray(y_val, dtype=np.int64)

    np.save(OUTPUT_DIR / "X_train.npy", X_train)
    np.save(OUTPUT_DIR / "y_train.npy", y_train)
    np.save(OUTPUT_DIR / "X_val.npy", X_val)
    np.save(OUTPUT_DIR / "y_val.npy", y_val)

    with open(OUTPUT_DIR / "labels.json", "w", encoding="utf-8") as f:
        json.dump(labels, f, indent=2, ensure_ascii=False)

    meta = {
        "variant": VARIANT,
        "normalize": NORMALIZE,
        "aug_speeds": AUG_SPEEDS,
        "seq_length": SEQ_LENGTH,
        "stride": STRIDE,
        "val_ratio": VAL_RATIO,
        "seed": SEED,
        "classes": labels,
        "n_train_windows": int(len(X_train)),
        "n_val_windows": int(len(X_val)),
        "split": split_log,
    }
    with open(OUTPUT_DIR / "meta.json", "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2, ensure_ascii=False)

    print("\nDataset created successfully!")
    print("Variant:", VARIANT, "| normalize:", NORMALIZE)
    print("X_train:", X_train.shape)
    print("y_train:", y_train.shape)
    print("X_val:  ", X_val.shape)
    print("y_val:  ", y_val.shape)
    print("Labels: ", labels)


if __name__ == "__main__":
    build_dataset()
