# scripts/download_and_extract.py

import os
import sys
import csv
import cv2
import numpy as np
import pandas as pd
from pytubefix import YouTube
import mediapipe as mp
from tqdm import tqdm

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RAW_VIDEO_DIR = os.path.join(ROOT, "data", "raw_videos")
RAW_KEYPOINT_DIR = os.path.join(ROOT, "data", "raw_keypoints")
RAW_TEST_DIR = os.path.join(ROOT, "data", "test_keypoints")

os.makedirs(RAW_VIDEO_DIR, exist_ok=True)
os.makedirs(RAW_KEYPOINT_DIR, exist_ok=True)

DATA_DIR = os.path.join(ROOT, "data")
SOURCES_CSV = os.path.join(DATA_DIR, "sources.csv")
SUMMARY_CSV = os.path.join(DATA_DIR, "dataset_summary.csv")
COLUMNS = ["split", "class", "source", "start", "end", "note"]
OUT_DIRS = {"train": RAW_KEYPOINT_DIR, "test": RAW_TEST_DIR}
MIN_TRAIN_PER_CLASS = 5

mp_pose = mp.solutions.pose

def make_pose_model():
    return mp_pose.Pose(
        static_image_mode=False,
        model_complexity=2,
        smooth_landmarks=True,
        enable_segmentation=False,
        min_detection_confidence=0.5,
        min_tracking_confidence=0.5
    )

def download_youtube(url, name=None, out_dir=RAW_VIDEO_DIR):
    yt = YouTube(url)
    if name is None:
        name = yt.title.replace(" ", "_").replace("/", "_")
    os.makedirs(out_dir, exist_ok=True)
    filepath = f"{out_dir}/{name}.mp4"
    if not os.path.exists(filepath):
        yt.streams.filter(file_extension='mp4').first().download(
            output_path=out_dir,
            filename=f"{name}.mp4"
        )
        print(f"🎬 Downloaded → {filepath}")
    return filepath, name, yt.title, yt.author


def extract_3d_keypoints(video_path, dir_path =RAW_KEYPOINT_DIR, name ="Data", start=None, end=None):
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise RuntimeError(f"영상을 열 수 없습니다: {video_path}")
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    f0 = int(start * fps) if start else 0  
    f1 = min(int(end * fps), total_frames) if end else total_frames
    cap.set(cv2.CAP_PROP_POS_FRAMES, f0)
    pose_rows = []

    pbar = tqdm(total=f1 - f0, desc="Extracting BlazePose 3D",
                ascii=True,
                dynamic_ncols=False,
                disable=True
                )
    frame_idx = 0

    with make_pose_model() as pose_model: 
        while frame_idx < f1 - f0:
            ret, frame = cap.read()
            if not ret:
                break

            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            res = pose_model.process(rgb)

            if res.pose_world_landmarks:
                for i, lm in enumerate(res.pose_world_landmarks.landmark):
                    pose_rows.append({
                        "frame": frame_idx,
                        "landmark": i,
                        "x": lm.x,
                        "y": -lm.y, 
                        "z": lm.z,
                        "visibility": lm.visibility,
                    })

            frame_idx += 1
            pbar.update(1)
    cap.release()
    pbar.close()

    if frame_idx == 0:
        print(f"읽은 프레임이 없습니다. start/end(초)가 영상 길이 안인지 확인하세요: {name}")
        return None
    if not pose_rows:
        print(f"사람이 검출되지 않았습니다 (frames {frame_idx}): {name}")
        return None

    df = pd.DataFrame(pose_rows)

    os.makedirs(dir_path, exist_ok=True)
    out_path = f"{dir_path}/{name}.npz"
    np.savez(out_path, data=df.to_numpy())
    print(f"📌 Saved 3D keypoints → {out_path}")

    n_det = df["frame"].nunique()
    return dict(fps=round(fps, 2), frames_read=frame_idx, frames_detected=int(n_det),
                detect_rate=round(n_det / frame_idx, 3) if frame_idx else 0.0,
                mean_visibility=round(float(df["visibility"].mean()), 3),
                keypoints=os.path.relpath(out_path, ROOT))

def read_sources():
    if not os.path.exists(SOURCES_CSV):
        os.makedirs(DATA_DIR, exist_ok=True)
        with open(SOURCES_CSV, "w", newline="", encoding="utf-8-sig") as f:
            csv.writer(f).writerow(COLUMNS)
        print(f"{SOURCES_CSV} 를 만들었습니다. 영상 목록을 채운 뒤 다시 실행하세요.")
        sys.exit(0)
    df = pd.read_csv(SOURCES_CSV, encoding="utf-8-sig", dtype=str).fillna("")
    missing = [c for c in COLUMNS if c not in df.columns]
    if missing:
        raise ValueError(f"sources.csv 에 열이 없습니다: {missing}")
    df = df[df["source"].str.strip() != ""].copy()
    bad = df[~df["split"].isin(["train", "test"])]
    if len(bad):
        raise ValueError(f"split 은 train 또는 test 여야 합니다:\n{bad[['split', 'class', 'source']]}")
    return df.reset_index(drop=True)


def to_float(x):
    x = str(x).strip()
    return float(x) if x else None

def main():
    force = "--force" in sys.argv
    src = read_sources()

    old = {}
    if os.path.exists(SUMMARY_CSV) and not force:
        old = {r["name"]: r for r in pd.read_csv(SUMMARY_CSV, encoding="utf-8-sig").fillna("").to_dict("records")}

    counters, records = {}, []
    for _, r in src.iterrows():
        split, cls, source = r["split"], r["class"].strip(), r["source"].strip()
        counters[(split, cls)] = counters.get((split, cls), 0) + 1
        name = f"{cls}_{split}_{counters[(split, cls)]:02d}"
        out_dir = os.path.join(OUT_DIRS[split], cls)

        changed = name in old and str(old[name].get("source", "")) != source
        if changed:
            print(f"changed {name}: source 가 바뀌어 다시 처리합니다")
            old_mp4 = os.path.join(RAW_VIDEO_DIR, split, cls, f"{name}.mp4")
            if source.startswith("http") and os.path.exists(old_mp4):
                os.remove(old_mp4)

        if name in old and not changed and os.path.exists(os.path.join(out_dir, f"{name}.npz")):
            records.append(old[name])
            print(f"skip   {name} (이미 처리됨)")
            continue

        title = author = ""
        try:
            if source.startswith("http"):
                video_path, _, title, author = download_youtube(
                    source, name, os.path.join(RAW_VIDEO_DIR, split, cls))
            else:
                video_path = source if os.path.isabs(source) else os.path.join(ROOT, source)
            stats = extract_3d_keypoints(video_path, out_dir, name,
                                         to_float(r["start"]), to_float(r["end"]))
        except Exception as e:
            print(f"FAIL   {name}: {e}")
            continue
        if stats is None:
            continue
        print(f"saved  {name}: {stats['frames_detected']}/{stats['frames_read']} frames detected "
              f"({stats['detect_rate']:.0%}), mean visibility {stats['mean_visibility']:.2f}")
        records.append(dict(name=name, split=split, **{"class": cls}, source=source,
                            title=title, author=author, start=r["start"], end=r["end"],
                            note=r["note"], **stats))

    if records:
        pd.DataFrame(records).to_csv(SUMMARY_CSV, index=False, encoding="utf-8-sig")
        print(f"\n기록 저장 -> {SUMMARY_CSV}")
        df = pd.DataFrame(records)
        table = df.groupby(["class", "split"]).size().unstack(fill_value=0)
        for col in ("train", "test"):
            if col not in table.columns:
                table[col] = 0
        print("\n클래스별 영상 수")
        print(table[["train", "test"]].to_string())
        short = table[table["train"] < MIN_TRAIN_PER_CLASS]
        if len(short):
            print(f"\n주의: 학습 영상이 {MIN_TRAIN_PER_CLASS}개 미만인 클래스 -> {list(short.index)}")
        if (table["test"] == 0).any():
            print("주의: 테스트 영상이 없는 클래스 ->", list(table.index[table["test"] == 0]))
        low = df[df["detect_rate"].astype(float) < 0.8]
        if len(low):
            print("주의: 검출률 80% 미만 영상 ->", list(low["name"]))

if __name__ == "__main__":
    main()