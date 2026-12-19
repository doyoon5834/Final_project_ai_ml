import os
import numpy as np
import pandas as pd
from glob import glob
import os, sys
from scipy.ndimage import median_filter
from scipy.signal import savgol_filter

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

if ROOT not in sys.path:
    sys.path.insert(0, ROOT)
from utils.viser_test import PoseViser

RAW_KEYPOINTS_DIR = os.path.join(ROOT, "data", "raw_keypoints")
OUT_DIR = os.path.join(ROOT, "data", "processed")

os.makedirs(OUT_DIR, exist_ok=True)

MED_WIN = 7        
DEV_TH = 0.20     
VIS_TH = 0.30     
DEV_TH_LOW = 0.10
SG_WIN = 7         
SG_POLY = 2        

TEST_KEYPOINTS_DIR = os.path.join(ROOT, "data", "test_keypoints")
SPLITS = {"train": RAW_KEYPOINTS_DIR, "test": TEST_KEYPOINTS_DIR}
VARIANTS = ("raw", "provided", "improved")
VISUALIZE = False



def load_raw_keypoints(npz_path):
    data = np.load(npz_path, allow_pickle=True)["data"]
    df = pd.DataFrame(data, columns=["frame","landmark","x","y","z","visibility"])

    pts_seq = []

    for f, group in df.groupby("frame"):
        group = group.sort_values("landmark")
        pts = group[["x","y","z"]].values  # (33,3)
        pts_seq.append(pts)

    return np.array(pts_seq)   # (T,33,3)


def load_visibility(npz_path):
    data = np.load(npz_path, allow_pickle=True)["data"]
    df = pd.DataFrame(data, columns=["frame","landmark","x","y","z","visibility"])

    vis_seq = []

    for f, group in df.groupby("frame"):
        group = group.sort_values("landmark")
        vis_seq.append(group["visibility"].values) 

    return np.array(vis_seq)

def remove_outliers_and_interpolate(raw_seq, vis_seq):
    seq = raw_seq.copy()
    T = len(seq)
    t = np.arange(T)

    med = median_filter(seq, size=(MED_WIN, 1, 1), mode="nearest")
    dev = np.linalg.norm(seq - med, axis=2)  

    bad = (dev > DEV_TH) | ((vis_seq < VIS_TH) & (dev > DEV_TH_LOW))

    for j in range(seq.shape[1]):
        m = bad[:, j]
        if m.any() and (~m).sum() >= 2:
            for axis in range(3):
                seq[m, j, axis] = np.interp(t[m], t[~m], raw_seq[~m, j, axis])

    print(f"[outlier] flagged joints: {bad.mean()*100:.2f}% "
          f"({bad.any(axis=1).sum()} / {T} frames)")
    return seq

def smooth_motion(seq):
    return savgol_filter(seq, window_length=SG_WIN, polyorder=SG_POLY, axis=0)


def create_height_corrected_target(raw_seq):

    seq = raw_seq.copy()

    LEFT_FOOT = 31
    RIGHT_FOOT = 32

    foot_y = np.minimum(seq[:, LEFT_FOOT, 1], seq[:, RIGHT_FOOT, 1])
    
    frame_ground = foot_y[:, None]

    seq[:, :, 1] -= frame_ground

    seq[:, :, 1] = np.maximum(seq[:, :, 1], 0)

    return seq

def export_unity_csv(motion, output_path):

    T, n_landmarks, _ = motion.shape

    rows = []

    for t in range(T):
        for landmark in range(n_landmarks):

            x, y, z = motion[t, landmark]

            rows.append([
                t,
                landmark,
                float(x),
                float(y),
                float(z),
                1.0
            ])

    df = pd.DataFrame(
        rows,
        columns=[
            "frame",
            "landmark",
            "x",
            "y",
            "z",
            "visibility"
        ]
    )

    output_path = os.path.abspath(output_path)

    os.makedirs(
        os.path.dirname(output_path),
        exist_ok=True
    )

    df.to_csv(
        output_path,
        index=False,
        encoding="utf-8"
    )

    print(f"Unity CSV saved: {output_path}")
    print(f"Frames: {T}")
    print(f"Landmarks: {n_landmarks}")
    print(f"Total rows: {len(df)}")

def main():
    n_clips = 0
    last = None

    for split, in_dir in SPLITS.items():
        if not os.path.isdir(in_dir):
            continue
        class_dirs = sorted(d for d in glob(os.path.join(in_dir, "*")) if os.path.isdir(d))
        for class_dir in class_dirs:
            cls = os.path.basename(class_dir)
            for path in sorted(glob(os.path.join(class_dir, "*.npz"))):
                base = os.path.basename(path).replace(".npz", "")
                raw_seq = load_raw_keypoints(path) 
                vis_seq = load_visibility(path)      
                clean_seq = remove_outliers_and_interpolate(raw_seq, vis_seq)
                smooth_seq = smooth_motion(clean_seq)

                outputs = {
                    "raw": raw_seq,
                    "provided": create_height_corrected_target(raw_seq),
                    "improved": create_height_corrected_target(smooth_seq),
                }
                for variant in VARIANTS:
                    out_dir = os.path.join(OUT_DIR, variant, split, cls)
                    os.makedirs(out_dir, exist_ok=True)
                    np.save(os.path.join(out_dir, f"{base}.npy"), outputs[variant])
                print(f"[{split}/{cls}] {base}: {raw_seq.shape} -> raw / provided / improved 저장")
                n_clips += 1
                last = outputs["improved"]

    if n_clips == 0:
        print("처리할 클립이 없습니다. data/raw_keypoints/<클래스>/*.npz 가 있는지 확인하세요 "
              "(p1_create_raw_keypoints.py 를 먼저 실행).")
        return
    print(f"\nDone processing {n_clips} clips -> {OUT_DIR}")

    if VISUALIZE:
        vis = PoseViser(fps=30)
        print(last.shape)
        vis.play_sequence(last)


if __name__ == "__main__":
    main()