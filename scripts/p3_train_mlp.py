
from pathlib import Path
import csv              # [ADDED]
import json             # [ADDED]
import time             # [ADDED]

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import TensorDataset, DataLoader

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data" / "dataset"
MODEL_DIR = ROOT / "checkpoints"
RESULT_DIR = ROOT / "results"                      # [ADDED]
MODEL_DIR.mkdir(parents=True, exist_ok=True)
RESULT_DIR.mkdir(parents=True, exist_ok=True)      # [ADDED]

BATCH_SIZE = 16
EPOCHS = 30
LEARNING_RATE = 0.001

# ===================== [ADDED] 실험 설정 =====================
# 한 번 실행 = 한 실험. 바꾼 것 하나만 바꾸고, NOTE 에 "진단 -> 바꾼 것" 을 적어 두면
# results/experiments.csv 에 그대로 기록되어 보고서의 실험 표를 만들 수 있습니다.
MODEL = "mlp"             # "mlp"(제공된 베이스라인) | "gru" | "cnn"
WEIGHT_DECAY = 0.0
USE_CLASS_WEIGHTS = False  # True 면 학습 윈도우 수가 적은 클래스에 가중치를 더 줌
SEED = 42
RUN_NAME = ""             # 비우면 자동: <MODEL>_<VARIANT>[_cw]. 실험마다 다르게 쓰면 결과가 덮어써지지 않음
NOTE = "baseline"         # 예: "baseline" / "val loss 가 올라감(과적합) -> GRU 로 변경"
# =============================================================

# TODO (Optional):
# Design a domain-specific model for your motion classification task.
class ActionMLP(nn.Module):
    def __init__(self, input_size=30 * 99, num_classes=2):
        super().__init__()

        self.network = nn.Sequential(
            nn.Flatten(),
            nn.Linear(input_size, 128),
            nn.ReLU(),
            nn.Linear(128, 64),
            nn.ReLU(),
            nn.Linear(64, num_classes)
        )

    def forward(self, x):
        return self.network(x)


# ===================== [ADDED] 비교용 모델 =====================
class ActionGRU(nn.Module):
    """프레임 순서를 직접 다루는 모델: (B, T, 99) -> GRU -> 마지막 은닉 상태 -> 분류"""
    def __init__(self, input_dim=99, hidden=128, num_classes=3):
        super().__init__()
        self.gru = nn.GRU(input_dim, hidden, batch_first=True)
        self.head = nn.Sequential(nn.Dropout(0.3), nn.Linear(hidden, num_classes))

    def forward(self, x):
        _, h = self.gru(x)          # h: (1, B, hidden)
        return self.head(h[-1])


class ActionCNN(nn.Module):
    """시간 축 1D 합성곱: (B, T, 99) -> (B, 99, T) -> Conv1d x2 -> 평균 풀링 -> 분류"""
    def __init__(self, input_dim=99, num_classes=3):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv1d(input_dim, 64, kernel_size=5, padding=2),
            nn.ReLU(),
            nn.Conv1d(64, 128, kernel_size=5, padding=2),
            nn.ReLU(),
            nn.AdaptiveAvgPool1d(1),
        )
        self.head = nn.Sequential(nn.Flatten(), nn.Dropout(0.3), nn.Linear(128, num_classes))

    def forward(self, x):
        return self.head(self.features(x.transpose(1, 2)))


def build_model(name, seq_length, num_classes):
    """p4 도 같은 함수로 모델을 만들어 학습 때와 구조가 어긋나지 않게 함"""
    if name == "mlp":
        return ActionMLP(input_size=seq_length * 99, num_classes=num_classes)
    if name == "gru":
        return ActionGRU(input_dim=99, hidden=128, num_classes=num_classes)
    if name == "cnn":
        return ActionCNN(input_dim=99, num_classes=num_classes)
    raise ValueError(f"unknown MODEL: {name}")


def save_curve(history, tag):
    """학습 곡선 그래프와 표 저장 (보고서용)"""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    with open(RESULT_DIR / f"curve_{tag}.csv", "w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f)
        w.writerow(["epoch", "train_loss", "train_acc", "val_loss", "val_acc"])
        w.writerows(history)
    h = np.array(history, dtype=float)
    fig, ax = plt.subplots(1, 2, figsize=(10, 3.6))
    ax[0].plot(h[:, 0], h[:, 1], label="train")
    ax[0].plot(h[:, 0], h[:, 3], label="val")
    ax[0].set_title("Loss"); ax[0].set_xlabel("epoch"); ax[0].legend(); ax[0].grid(alpha=0.3)
    ax[1].plot(h[:, 0], h[:, 2], label="train")
    ax[1].plot(h[:, 0], h[:, 4], label="val")
    ax[1].set_title("Accuracy"); ax[1].set_xlabel("epoch"); ax[1].set_ylim(0, 1.02)
    ax[1].legend(); ax[1].grid(alpha=0.3)
    fig.suptitle(tag)
    plt.tight_layout()
    plt.savefig(RESULT_DIR / f"curve_{tag}.png", dpi=150)
    plt.close(fig)


def log_experiment(row):
    path = RESULT_DIR / "experiments.csv"
    new = not path.exists()
    with open(path, "a", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=list(row.keys()))
        if new:
            w.writeheader()
        w.writerow(row)
# ==============================================================


def main():
    torch.manual_seed(SEED)
    np.random.seed(SEED)                           # [MODIFIED] 42 고정 -> SEED

    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )
    print("Device:", device)

    # Load dataset
    X_train = np.load(DATA_DIR / "X_train.npy")
    y_train = np.load(DATA_DIR / "y_train.npy")
    X_val = np.load(DATA_DIR / "X_val.npy")
    y_val = np.load(DATA_DIR / "y_val.npy")

    # [ADDED] p2 가 저장한 메타 정보 (전처리 종류, 윈도우 길이, 클래스)
    meta = {}
    if (DATA_DIR / "meta.json").exists():
        with open(DATA_DIR / "meta.json", "r", encoding="utf-8") as f:
            meta = json.load(f)
    with open(DATA_DIR / "labels.json", "r", encoding="utf-8") as f:
        labels = json.load(f)
    num_classes = len(labels)                      # [ADDED] 클래스 수는 labels.json 에서
    variant = meta.get("variant", "unknown")
    seq_length = X_train.shape[1]
    normalize = meta.get("normalize", "none")                               # [ADDED] "none" | "scale" | "yaw+scale"
    if normalize is True: normalize = "yaw+scale"
    if normalize in (False, None): normalize = "none"
    _nt = {"none": "", "scale": "_scale", "yaw+scale": "_yawscale"}[normalize]
    _aug = meta.get("aug_speeds", [1.0])                                   # [ADDED]
    _at = "_spd" if len(_aug) > 1 else ""
    tag = RUN_NAME or f"{MODEL}_{variant}" + _nt + _at + ("_cw" if USE_CLASS_WEIGHTS else "")
    print(f"Run: {tag} | classes={labels} | input={X_train.shape[1:]} | note={NOTE}")

    train_dataset = TensorDataset(
        torch.tensor(X_train, dtype=torch.float32),
        torch.tensor(y_train, dtype=torch.long)
    )
    val_dataset = TensorDataset(
        torch.tensor(X_val, dtype=torch.float32),
        torch.tensor(y_val, dtype=torch.long)
    )

    train_loader = DataLoader(
        train_dataset, batch_size=BATCH_SIZE, shuffle=True
    )
    val_loader = DataLoader(
        val_dataset, batch_size=BATCH_SIZE
    )

    # Create model
    model = build_model(MODEL, seq_length, num_classes).to(device)    # [MODIFIED] ActionMLP(num_classes=3) 고정 -> build_model

    # [ADDED] 클래스 불균형 보정 (선택)
    weight = None
    if USE_CLASS_WEIGHTS:
        counts = np.bincount(y_train, minlength=num_classes).astype(np.float32)
        weight = torch.tensor(counts.sum() / (num_classes * counts), dtype=torch.float32).to(device)
        print("class weights:", weight.cpu().numpy().round(3))
    criterion = nn.CrossEntropyLoss(weight=weight)
    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=LEARNING_RATE,
        weight_decay=WEIGHT_DECAY                  # [ADDED]
    )

    best_val_acc = -1.0
    best_val_loss = float("inf")                   # [ADDED]
    best_epoch, best_train_acc = 0, 0.0            # [ADDED]
    history = []                                   # [ADDED]

    for epoch in range(EPOCHS):

        # Training
        model.train()
        train_loss = 0.0
        train_correct = 0

        for X, y in train_loader:
            X, y = X.to(device), y.to(device)

            optimizer.zero_grad()

            logits = model(X)
            loss = criterion(logits, y)

            loss.backward()
            optimizer.step()

            train_loss += loss.item() * len(y)
            train_correct += (
                logits.argmax(dim=1) == y
            ).sum().item()

        # Validation
        model.eval()
        val_loss = 0.0
        val_correct = 0

        with torch.no_grad():
            for X, y in val_loader:
                X, y = X.to(device), y.to(device)

                logits = model(X)
                loss = criterion(logits, y)

                val_loss += loss.item() * len(y)
                val_correct += (
                    logits.argmax(dim=1) == y
                ).sum().item()

        train_loss /= len(train_dataset)
        val_loss /= len(val_dataset)

        train_acc = train_correct / len(train_dataset)
        val_acc = val_correct / len(val_dataset)

        print(
            f"Epoch {epoch + 1:02d}/{EPOCHS} | "
            f"Train Loss: {train_loss:.4f} | "
            f"Train Acc: {train_acc:.3f} | "
            f"Val Loss: {val_loss:.4f} | "
            f"Val Acc: {val_acc:.3f}"
        )
        history.append([epoch + 1, train_loss, train_acc, val_loss, val_acc])     # [ADDED]

        # [MODIFIED] 검증 정확도가 같으면 검증 loss 가 낮은 쪽을 best 로 (검증 셋이 작아 동점이 잦음)
        if val_acc > best_val_acc or (val_acc == best_val_acc and val_loss < best_val_loss):
            best_val_acc = val_acc
            best_val_loss = val_loss
            best_epoch, best_train_acc = epoch + 1, train_acc

            torch.save(
                model.state_dict(),
                MODEL_DIR / f"best_{tag}.pth"      # [MODIFIED] best_mlp.pth -> best_<tag>.pth
            )

    print("\nTraining completed.")
    print(f"Best validation accuracy: {best_val_acc:.3f} (epoch {best_epoch})")

    # ===================== [ADDED] 기록 =====================
    cfg = dict(tag=tag, model=MODEL, variant=variant, normalize=normalize, seq_length=seq_length,
               stride=meta.get("stride"), classes=labels, epochs=EPOCHS, lr=LEARNING_RATE,
               batch_size=BATCH_SIZE, weight_decay=WEIGHT_DECAY, class_weights=USE_CLASS_WEIGHTS,
               seed=SEED, best_epoch=best_epoch, best_val_acc=round(best_val_acc, 4),
               best_val_loss=round(best_val_loss, 4), note=NOTE)
    with open(MODEL_DIR / f"best_{tag}.json", "w", encoding="utf-8") as f:
        json.dump(cfg, f, indent=2, ensure_ascii=False)
    with open(MODEL_DIR / "last_run.json", "w", encoding="utf-8") as f:   # p4 가 가장 최근 실행을 찾는 용도
        json.dump({"tag": tag}, f)
    save_curve(history, tag)
    log_experiment(dict(
        time=time.strftime("%Y-%m-%d %H:%M"), tag=tag, model=MODEL, variant=variant,
        seq_length=seq_length, stride=meta.get("stride"), epochs=EPOCHS, lr=LEARNING_RATE,
        weight_decay=WEIGHT_DECAY, class_weights=USE_CLASS_WEIGHTS,
        n_train=len(train_dataset), n_val=len(val_dataset),
        best_epoch=best_epoch, train_acc_at_best=round(best_train_acc, 4),
        best_val_acc=round(best_val_acc, 4), best_val_loss=round(best_val_loss, 4), note=NOTE))
    print(f"기록 -> {RESULT_DIR / 'experiments.csv'}, 곡선 -> {RESULT_DIR / ('curve_' + tag + '.png')}")
    # =========================================================


if __name__ == "__main__":
    main()
