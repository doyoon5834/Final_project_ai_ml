
from pathlib import Path
import sys
import json
import csv            
import time               
import numpy as np
import pandas as pd
import torch
import os
import cv2

ROOT = Path(__file__).resolve().parent.parent

sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
from utils.viser_test import PoseViser
from importlib import import_module

build_model = import_module("p3_train_mlp").build_model
normalize_motion = import_module("p2_create_dataset").normalize_motion
ACTIVE_KICK_ANKLE_TH = 0.8
ACTIVE_PUNCH_SPEED_TH = 4.0

MODEL_DIR = ROOT / "checkpoints" 
RESULT_DIR = ROOT / "results"
SUMMARY_CSV = ROOT / "data" / "dataset_summary.csv"
LABEL_PATH = ROOT / "data" / "dataset" / "labels.json"
RESULT_DIR.mkdir(parents=True, exist_ok=True)

MODE = "video"
RUN_TAG = "mlp_improved_scale_cw" 
INPUT_PATH = None
EVAL_STRIDE = None

DEMO_CLIPS = ["guard_test_01", "kick_test_02", "punch_test_02"]
DEMO_MAX_SEC = 25
DEMO_SIZE = (540, 960)   
DEMO_SHOW_TRUE = True 
DEMO_OUT = RESULT_DIR / "demo.mp4"



def load_raw_keypoints(path):
    if path.suffix == ".npy":
        motion = np.load(path)

        if motion.ndim == 3 and motion.shape[1:] == (33, 3):
            return motion

        raise ValueError(f"Invalid processed data shape: {motion.shape}")

    elif path.suffix == ".npz":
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

def create_sequences(motion, seq_length=30, stride=15, normalize=False):
    """Convert (T, 33, 3) to (N, seq_length, 99) and the start index of each window."""
    motion = normalize_motion(motion, normalize if normalize else "none")

    sequences, starts = [], []

    for start in range(0, len(motion) - seq_length + 1, stride):
        clip = motion[start:start + seq_length]
        sequences.append(clip.reshape(seq_length, 99))
        starts.append(start)

    if not sequences:
        raise ValueError(f"Video is shorter than {seq_length} detected frames.")

    return np.asarray(sequences, dtype=np.float32), starts

def export_unity_csv(motion, output_path):
    """
    motion: (T, 33, 3)
    output: Unity-compatible CSV
    """
    rows = []

    T, n_bones, _ = motion.shape

    for t in range(T):
        for b in range(n_bones):
            x, y, z = motion[t, b]
            rows.append([t, b, x, y, z, 1.0])

    df = pd.DataFrame(
        rows,
        columns=[
            "frame", "landmark",
            "x", "y", "z", "visibility"
        ]
    )

    output_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(output_path, index=False)

    print(f"Unity CSV saved: {output_path}")

def get_device():
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def load_run(device):
    """p3 가 저장한 설정(.json)과 가중치(.pth)로 모델을 복원"""
    tag = RUN_TAG
    if tag is None:
        with open(MODEL_DIR / "last_run.json", "r", encoding="utf-8") as f:
            tag = json.load(f)["tag"]
    with open(MODEL_DIR / f"best_{tag}.json", "r", encoding="utf-8") as f:
        cfg = json.load(f)
    model = build_model(cfg["model"], cfg["seq_length"], len(cfg["classes"])).to(device)
    model.load_state_dict(
        torch.load(MODEL_DIR / f"best_{tag}.pth", map_location=device, weights_only=True)
    )
    model.eval()
    print(f"Run: {tag} | model={cfg['model']} | variant={cfg['variant']} | note={cfg.get('note')}")
    return model, cfg


def predict_probs(model, windows, device):
    """(N, L, 99) -> (N, num_classes) softmax 확률"""
    X = torch.from_numpy(windows).to(device)
    with torch.no_grad():
        return torch.softmax(model(X), dim=1).cpu().numpy()


def list_test_clips(variant):
    """data/processed/<variant>/test/<class>/*.npy -> [(class, name, path)]"""
    base = ROOT / "data" / "processed" / variant / "test"
    if not base.exists():
        raise FileNotFoundError(f"{base} 가 없습니다. p1_2_post_processing.py 를 먼저 실행하세요.")
    clips = []
    for cdir in sorted(p for p in base.iterdir() if p.is_dir()):
        for f in sorted(cdir.glob("*.npy")):
            clips.append((cdir.name, f.stem, f))
    return clips


def frame_ids(cls, name):
    """검출된 프레임들의 (구간 기준) 프레임 번호. processed 의 i 번째 프레임이 영상의 몇 번째인지 알려 줌"""
    p = ROOT / "data" / "test_keypoints" / cls / f"{name}.npz"
    if not p.exists():
        return None
    data = np.load(p, allow_pickle=True)["data"]
    return np.unique(data[:, 0]).astype(int)


def summary_info(name):
    """dataset_summary.csv 에서 이 클립의 출처, 시작 초, fps"""
    if not SUMMARY_CSV.exists():
        return {}
    df = pd.read_csv(SUMMARY_CSV, encoding="utf-8-sig")
    r = df[df["name"] == name]
    if r.empty:
        return {}
    r = r.iloc[0]
    start = r["start"] if pd.notna(r["start"]) and str(r["start"]).strip() != "" else 0.0
    return {"source": str(r["source"]), "start": float(start), "fps": float(r["fps"])}


def confusion_matrix(y_true, y_pred, n):
    cm = np.zeros((n, n), dtype=int)
    for t, p in zip(y_true, y_pred):
        cm[t, p] += 1
    return cm


def per_class_recall(cm):
    return cm.diagonal() / np.maximum(cm.sum(axis=1), 1)


def macro_f1(cm):
    tp = cm.diagonal().astype(float)
    precision = tp / np.maximum(cm.sum(axis=0), 1)
    recall = tp / np.maximum(cm.sum(axis=1), 1)
    f1 = 2 * precision * recall / np.maximum(precision + recall, 1e-12)
    return float(f1.mean())


def plot_confusion(cm, names, title, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    norm = cm / np.maximum(cm.sum(axis=1, keepdims=True), 1)
    fig, ax = plt.subplots(figsize=(4.8, 4.2))
    ax.imshow(norm, vmin=0, vmax=1, cmap="Blues")
    ax.set_xticks(range(len(names)))
    ax.set_xticklabels(names)
    ax.set_yticks(range(len(names)))
    ax.set_yticklabels(names)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("True")
    ax.set_title(title)
    for i in range(len(names)):
        for j in range(len(names)):
            ax.text(j, i, f"{cm[i, j]}\n({norm[i, j]:.0%})", ha="center", va="center",
                    color="white" if norm[i, j] > 0.5 else "black")
    plt.tight_layout()
    plt.savefig(path, dpi=150)
    plt.close(fig)


def wrong_runs(rows):
    """한 클립에서 연속으로 틀린 윈도우를 하나의 구간으로 묶어서 반환 (가장 긴 구간부터)"""
    runs, cur = [], None
    for r in rows:
        if r["correct"]:
            cur = None
            continue
        if cur is None:
            cur = {"t0": r["time_s"], "t1": r["time_end_s"], "preds": {}}
            runs.append(cur)
        cur["t1"] = r["time_end_s"]
        cur["preds"][r["pred"]] = cur["preds"].get(r["pred"], 0) + 1
    for run in runs:
        run["pred"] = max(run["preds"], key=run["preds"].get)
        run["len"] = run["t1"] - run["t0"]
    return sorted(runs, key=lambda x: -x["len"])


def window_active(cls, w):
    """[ADDED] 윈도우 w (L,33,3) 가 해당 클래스의 '동작 중' 구간인지 (진단용 휴리스틱)."""
    if cls == "guard":
        return True
    torso = np.linalg.norm((w[:, 11] + w[:, 12]) / 2 - (w[:, 23] + w[:, 24]) / 2, axis=1).mean()
    torso = max(float(torso), 1e-6)
    if cls == "kick":
        return float(np.abs(w[:, 27, 1] - w[:, 28, 1]).max() / torso) > ACTIVE_KICK_ANKLE_TH
    v = np.linalg.norm(np.diff(w[:, [15, 16, 27, 28]], axis=0), axis=2).mean() / torso * 100
    return float(v) > ACTIVE_PUNCH_SPEED_TH

def evaluate():
    device = get_device()
    model, cfg = load_run(device)
    classes = cfg["classes"]
    id_to_label = {v: k for k, v in classes.items()}
    names = [id_to_label[i] for i in range(len(classes))]
    L = cfg["seq_length"]
    stride = EVAL_STRIDE or cfg.get("stride") or 15

    y_true_w, y_pred_w, y_true_c, y_pred_c = [], [], [], []
    y_true_a, y_pred_a = [], [] 
    clip_rows, win_rows = [], []

    for cls, name, path in list_test_clips(cfg["variant"]):
        motion = np.load(path)
        windows, starts = create_sequences(motion, L, stride, cfg.get("normalize", False))
        probs = predict_probs(model, windows, device)
        pred = probs.argmax(axis=1)
        true_id = classes[cls]

        fids = frame_ids(cls, name)
        info = summary_info(name)
        fps = info.get("fps", 30.0)
        t_off = info.get("start", 0.0)
        ok_ids = fids is not None and len(fids) == len(motion)

        clip_rows_w = []
        for k, s in enumerate(starts):
            f0 = int(fids[s]) if ok_ids else s
            f1 = int(fids[s + L - 1]) if ok_ids else s + L - 1
            row = dict(clip=name, true=cls, pred=id_to_label[int(pred[k])],
                       conf=round(float(probs[k].max()), 3), correct=int(pred[k] == true_id),
                       frame_start=f0, frame_end=f1,
                       active=int(window_active(cls, motion[s:s + L])),
                       time_s=round(t_off + f0 / fps, 2), time_end_s=round(t_off + f1 / fps, 2))
            clip_rows_w.append(row)
            if row["active"]: 
                y_true_a.append(true_id)
                y_pred_a.append(int(pred[k]))
        win_rows.extend(clip_rows_w)

        y_true_w += [true_id] * len(pred)
        y_pred_w += pred.tolist()
        clip_prob = probs.mean(axis=0)
        clip_pred = int(clip_prob.argmax())
        y_true_c.append(true_id)
        y_pred_c.append(clip_pred)
        clip_rows.append(dict(clip=name, true=cls, pred=id_to_label[clip_pred],
                              conf=round(float(clip_prob[clip_pred]), 3),
                              window_acc=round(float((pred == true_id).mean()), 3),
                              n_windows=len(pred)))

    n = len(names)
    cm_w = confusion_matrix(y_true_w, y_pred_w, n)
    cm_c = confusion_matrix(y_true_c, y_pred_c, n)
    tag = cfg["tag"]

    print("\n=== 영상(클립) 단위 ===")
    for r in clip_rows:
        mark = "O" if r["true"] == r["pred"] else "X"
        print(f"  [{mark}] {r['clip']:<16} true={r['true']:<6} pred={r['pred']:<6} "
              f"conf={r['conf']:.2f} window_acc={r['window_acc']:.2f}")
    acc_c = float(np.mean(np.array(y_true_c) == np.array(y_pred_c)))
    acc_w = float(np.mean(np.array(y_true_w) == np.array(y_pred_w)))
    f1 = macro_f1(cm_w)
    recall = per_class_recall(cm_w)

    print(f"\n영상 단위 정확도: {acc_c:.3f} ({len(y_true_c)} clips)")
    print(f"윈도우 단위 정확도: {acc_w:.3f} ({len(y_true_w)} windows), macro-F1 {f1:.3f}")
    print("클래스별 recall:", {n_: round(float(r), 3) for n_, r in zip(names, recall)})
    cm_a = confusion_matrix(y_true_a, y_pred_a, n)
    print(f"\n[진단] 동작 중 윈도우만: {len(y_true_a)}/{len(y_true_w)} windows "
          f"(클래스별 {dict(zip(names, np.bincount(y_true_a, minlength=n).tolist()))}), "
          f"acc {float(np.mean(np.array(y_true_a) == np.array(y_pred_a))):.3f}, macro-F1 {macro_f1(cm_a):.3f}")
    print("[진단] 동작 중 recall:", {n_: round(float(r_), 3) for n_, r_ in zip(names, per_class_recall(cm_a))})
    pd.DataFrame(cm_a, index=names, columns=names).to_csv(RESULT_DIR / f"confusion_{tag}_active.csv", encoding="utf-8-sig")
    print("\n혼동 행렬 (행=정답, 열=예측, 윈도우 단위)")
    print(pd.DataFrame(cm_w, index=names, columns=names).to_string())

    print("\n=== 틀린 구간 (영상에서 직접 확인하세요) ===")
    for cname in dict.fromkeys(r["clip"] for r in win_rows):
        rows = [r for r in win_rows if r["clip"] == cname]
        runs = wrong_runs(rows)
        for run in runs[:5]:
            print(f"  {cname}: {run['t0']:.1f}s ~ {run['t1']:.1f}s -> 주로 '{run['pred']}' 로 오인")
        if len(runs) > 5:
            print(f"  {cname}: ... 외 {len(runs) - 5}개 구간")

    pd.DataFrame(cm_w, index=names, columns=names).to_csv(RESULT_DIR / f"confusion_{tag}_window.csv", encoding="utf-8-sig")
    pd.DataFrame(cm_c, index=names, columns=names).to_csv(RESULT_DIR / f"confusion_{tag}_clip.csv", encoding="utf-8-sig")
    plot_confusion(cm_w, names, f"{tag} (window level)", RESULT_DIR / f"confusion_{tag}_window.png")
    plot_confusion(cm_c, names, f"{tag} (clip level)", RESULT_DIR / f"confusion_{tag}_clip.png")
    pd.DataFrame(clip_rows).to_csv(RESULT_DIR / f"test_clips_{tag}.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(win_rows).to_csv(RESULT_DIR / f"test_windows_{tag}.csv", index=False, encoding="utf-8-sig")

    path = RESULT_DIR / "test_results.csv"
    new = not path.exists()
    row = dict(time=time.strftime("%Y-%m-%d %H:%M"), tag=tag, model=cfg["model"], variant=cfg["variant"],
               n_clips=len(y_true_c), clip_acc=round(acc_c, 4), n_windows=len(y_true_w),
               window_acc=round(acc_w, 4), macro_f1=round(f1, 4),
               recall=";".join(f"{n_}={r:.3f}" for n_, r in zip(names, recall)), note=cfg.get("note", ""))
    with open(path, "a", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=list(row.keys()))
        if new:
            w.writeheader()
        w.writerow(row)
    print(f"\n저장 -> {RESULT_DIR} (confusion_{tag}_*.png/csv, test_clips_/test_windows_{tag}.csv, test_results.csv)")

CLASS_COLORS = [(60, 180, 75), (230, 160, 40), (60, 120, 230), (200, 80, 200), (80, 200, 200)]   # BGR


def fit_to_canvas(frame, size):
    """비율을 유지해서 size(가로, 세로) 캔버스 가운데에 맞춤 (여백은 검정)"""
    W, H = size
    h, w = frame.shape[:2]
    s = min(W / w, H / h)
    nw, nh = int(round(w * s)), int(round(h * s))
    canvas = np.zeros((H, W, 3), dtype=np.uint8)
    resized = cv2.resize(frame, (nw, nh))
    y0, x0 = (H - nh) // 2, (W - nw) // 2
    canvas[y0:y0 + nh, x0:x0 + nw] = resized
    return canvas


def draw_overlay(canvas, avg_probs, names, true_name, clip_name):
    H, W = canvas.shape[:2]
    cv2.rectangle(canvas, (0, 0), (W, 96 if DEMO_SHOW_TRUE else 70), (0, 0, 0), -1)
    if avg_probs is None:
        pred_text, color = "Pred: -", (200, 200, 200)
    else:
        k = int(np.argmax(avg_probs))
        pred_text = f"Pred: {names[k]}  {avg_probs[k]:.2f}"
        color = (60, 200, 60) if (true_name is None or names[k] == true_name) else (50, 50, 240)
    cv2.putText(canvas, pred_text, (14, 40), cv2.FONT_HERSHEY_SIMPLEX, 1.1, color, 3, cv2.LINE_AA)
    if DEMO_SHOW_TRUE and true_name is not None:
        cv2.putText(canvas, f"True: {true_name}   [{clip_name}]", (14, 80),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (230, 230, 230), 2, cv2.LINE_AA)

    if avg_probs is not None:
        bar_w = W - 28
        y = H - 24 - 30 * len(names)
        for i, nm in enumerate(names):
            yy = y + 30 * i
            cv2.rectangle(canvas, (14, yy), (14 + bar_w, yy + 20), (50, 50, 50), -1)
            cv2.rectangle(canvas, (14, yy), (14 + int(bar_w * avg_probs[i]), yy + 20),
                          CLASS_COLORS[i % len(CLASS_COLORS)], -1)
            cv2.putText(canvas, f"{nm} {avg_probs[i]:.2f}", (20, yy + 16),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1, cv2.LINE_AA)
    return canvas


def render_clip(writer, video_path, start_sec, fids, starts, probs, L, names, true_name, clip_name):
    """한 클립을 읽어 예측 라벨·확신도를 입혀 writer 에 기록. 프레임별 확률은 겹치는 윈도우의 평균."""
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        print(f"  영상을 열 수 없어 건너뜀: {video_path}")
        return 0
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    step = max(1, int(round(fps / 30.0)))
    n_frames = int(fids[-1]) + 1
    acc = np.zeros((n_frames, probs.shape[1]))
    cnt = np.zeros(n_frames)
    for k, s in enumerate(starts):
        f0, f1 = int(fids[s]), int(fids[s + L - 1])
        acc[f0:f1 + 1] += probs[k]
        cnt[f0:f1 + 1] += 1

    cap.set(cv2.CAP_PROP_POS_FRAMES, int(start_sec * fps))
    last = min(n_frames, int(DEMO_MAX_SEC * fps))
    written = 0
    for rel in range(last):
        ret, frame = cap.read()
        if not ret:
            break
        if rel % step:
            continue
        avg = acc[rel] / cnt[rel] if cnt[rel] > 0 else None
        canvas = fit_to_canvas(frame, DEMO_SIZE)
        writer.write(draw_overlay(canvas, avg, names, true_name, clip_name))
        written += 1
    cap.release()
    return written


def make_demo_video():
    device = get_device()
    model, cfg = load_run(device)
    classes = cfg["classes"]
    id_to_label = {v: k for k, v in classes.items()}
    names = [id_to_label[i] for i in range(len(classes))]
    L = cfg["seq_length"]
    stride = EVAL_STRIDE or cfg.get("stride") or 15

    clips = list_test_clips(cfg["variant"])
    if DEMO_CLIPS:
        clips = [c for c in clips if c[1] in DEMO_CLIPS]
        clips.sort(key=lambda c: DEMO_CLIPS.index(c[1]))

    DEMO_OUT.parent.mkdir(parents=True, exist_ok=True)
    writer = cv2.VideoWriter(str(DEMO_OUT), cv2.VideoWriter_fourcc(*"mp4v"), 30.0, DEMO_SIZE)
    if not writer.isOpened():
        raise RuntimeError("영상 파일을 만들 수 없습니다 (mp4v 코덱 확인).")

    total = 0
    for cls, name, path in clips:
        info = summary_info(name)
        src = info.get("source", "")
        video_path = Path(src) if src and os.path.isabs(src) else ROOT / src
        fids = frame_ids(cls, name)
        if not src or not video_path.exists() or fids is None:
            print(f"건너뜀 {name}: 원본 영상({src}) 또는 키포인트를 찾을 수 없음")
            continue
        motion = np.load(path)
        if len(fids) != len(motion):
            print(f"건너뜀 {name}: 프레임 수가 맞지 않음")
            continue
        windows, starts = create_sequences(motion, L, stride, cfg.get("normalize", False))
        probs = predict_probs(model, windows, device)
        n = render_clip(writer, video_path, info.get("start", 0.0), fids, starts, probs, L,
                        names, cls, name)
        print(f"  {name}: {n} frames ({n / 30:.1f}s)")
        total += n
    writer.release()
    sec = total / 30.0
    print(f"\n데모 영상 저장 -> {DEMO_OUT} ({sec:.0f}초)")
    if not 60 <= sec <= 180:
        print("주의: 데모 영상은 1~3분이어야 합니다. DEMO_CLIPS 또는 DEMO_MAX_SEC 로 길이를 조절하세요.")

def demo():
    device = get_device()

    with open(LABEL_PATH, "r", encoding="utf-8") as f:
        labels = json.load(f)

    id_to_label = {v: k for k, v in labels.items()}

    model, cfg = load_run(device) 
    input_path = INPUT_PATH or list_test_clips(cfg["variant"])[0][2] 
    input_path = Path(input_path)
    motion = load_raw_keypoints(input_path)
    sequences, _ = create_sequences(motion, cfg["seq_length"], cfg.get("stride") or 15, cfg.get("normalize", False))

    X = torch.from_numpy(sequences).to(device)

    with torch.no_grad():
        logits = model(X)
        probabilities = torch.softmax(logits, dim=1)

    avg_probabilities = probabilities.mean(dim=0)

    predicted_id = avg_probabilities.argmax().item()
    predicted_label = id_to_label[predicted_id]

    print(f"\nInput: {input_path.name}")
    print(f"Frames: {len(motion)}")
    print(f"Sequences: {len(sequences)}")

    print("\nPrediction probabilities:")
    for i, probability in enumerate(avg_probabilities):
        print(f"  {id_to_label[i]}: {probability.item():.4f}")

    print(f"\nPredicted action: {predicted_label}")

    OUTPUT_PATH = (
        ROOT / "data" / "output" /
        f"{input_path.stem}_{predicted_label}.csv"
    )

    export_unity_csv(motion, OUTPUT_PATH)

    vis = PoseViser(fps=30)

    vis.server.gui.add_text(
        "Predicted Action",
        initial_value=predicted_label,
        disabled=True
    )

    vis.server.gui.add_number(
        "Confidence",
        initial_value=float(avg_probabilities[predicted_id].item()),
        disabled=True
    )

    vis.play_sequence(motion)


def main():
    if MODE == "eval":
        evaluate()
    elif MODE == "video":
        make_demo_video()
    elif MODE == "demo":
        demo()
    else:
        raise ValueError(f"unknown MODE: {MODE}")


if __name__ == "__main__":
    main()
