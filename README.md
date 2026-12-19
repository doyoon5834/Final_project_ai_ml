# 격투 동작 인식 (Guard / Kick / Punch) — MediaPipe 3D 키포인트 + PyTorch

MediaPipe BlazePose 의 3D 키포인트(33 landmarks × xyz)를 입력으로, 30프레임 윈도우를 **guard / kick / punch** 중 하나로 분류합니다.
제공된 베이스라인 MLP 와 GRU / 1D-CNN 을 비교하고, 학습 영상(YouTube)과 직접 촬영한 테스트 영상 사이의 도메인 차이를 분석했습니다.

## 1. 환경
- Python 3.10
```bash
pip install -r requirements.txt
```
(conda 사용 시: `conda create -n ai_ml python=3.10` → 활성화 후 위 명령)

## 2. 폴더 구조
```
final_project/
├─ scripts/        p1_create_raw_keypoints.py, p1_2_post_processing.py, p2_create_dataset.py, p3_train_mlp.py, p4_predict.py
├─ utils/          viser_test.py (3D 시각화)
├─ data/
│  ├─ sources.csv            영상 출처 목록 (split, class, source, start, end, note)
│  ├─ dataset_summary.csv    영상별 fps, 프레임 수, 검출률, 출처, 제목
│  ├─ raw_keypoints/         학습 영상 키포인트 (.npz)
│  ├─ test_keypoints/        테스트 영상 키포인트 (.npz)
│  ├─ processed/             후처리 결과 (raw / provided / improved)
│  └─ dataset/               윈도우 데이터셋 (X, y, labels.json, meta.json)
├─ checkpoints/    학습된 모델 (best_<tag>.pth, best_<tag>.json)
└─ results/        실험 기록(experiments.csv, test_results.csv), 혼동 행렬, 학습 곡선
```
원본 영상(mp4)은 저장소에 포함하지 않습니다. 학습 영상은 `data/sources.csv` 의 YouTube 링크에서 `p1` 이 내려받고, 테스트 영상은 직접 촬영한 것으로 `data/test_videos/<class>/` 에 두면 됩니다 (저장소에 미포함).

## 3. 재실행 순서
각 스크립트 상단의 설정 상수를 바꾼 뒤 순서대로 실행합니다.
```bash
cd final_project/scripts
python p1_create_raw_keypoints.py   # sources.csv 읽어 키포인트 추출 (이미 처리된 영상은 건너뜀, --force 로 재처리)
python p1_2_post_processing.py      # raw / provided / improved 3종 후처리
python p2_create_dataset.py         # VARIANT, NORMALIZE 설정 → 윈도우 데이터셋 생성
python p3_train_mlp.py              # MODEL = "mlp" | "gru" | "cnn", 실험 1회 = 실행 1회
python p4_predict.py                # MODE = "eval" | "video" | "demo"
```
- 키포인트(`data/raw_keypoints`, `data/test_keypoints`)가 이미 있으면 **p1 을 건너뛰고 p1_2 부터** 실행해도 재현됩니다.
- 학습된 모델이 `checkpoints/` 에 있으므로 p4 만으로 평가할 수 있습니다. `RUN_TAG = "mlp_improved_scale_cw"` 로 지정하면 최종 모델이 쓰이고, `None` 이면 `checkpoints/last_run.json` 의 가장 최근 학습 모델이 쓰입니다.

### 설정 상수
| 파일 | 상수 | 값 |
|---|---|---|
| p2 | `VARIANT` | `"raw"` / `"provided"` / `"improved"` |
| p2 | `NORMALIZE` | `"none"` / `"scale"` / `"yaw+scale"` |
| p3 | `MODEL` | `"mlp"` / `"gru"` / `"cnn"` |
| p3 | `USE_CLASS_WEIGHTS` | `True` / `False` |
| p3 | `NOTE` | 실험 한 줄 메모 (진단 → 변경) — `results/experiments.csv` 에 기록됨 |
| p4 | `MODE` | `"eval"` (혼동 행렬·오분류 구간) / `"video"` (예측 라벨을 영상에 표시) / `"demo"` (viser 재생) |

## 4. 데모 실행
```bash
# p4_predict.py 에서 MODE = "video", DEMO_CLIPS 에 시연할 테스트 클립 이름 지정
python p4_predict.py
# -> results/demo.mp4 (예측 라벨, 정답, 확신도 표시)
```
데모 영상(mp4)은 저장소에 포함하지 않고 별도로 제출했습니다. 원본 테스트 영상이 `data/test_videos/<class>/` 에 있어야 영상 모드가 동작합니다.

## 4-2. 최종 모델 재현 설정
최종 모델(`mlp_improved_scale_cw`)을 처음부터 다시 만들려면 아래처럼 설정한 뒤 p1_2 → p2 → p3 → p4 순서로 실행합니다.

| 파일 | 상수 | 값 |
|---|---|---|
| p2 | `VARIANT` | `"improved"` |
| p2 | `NORMALIZE` | `"scale"` |
| p2 | `AUG_SPEEDS` | `[1.0]` (속도 증강 없음) |
| p3 | `MODEL` | `"mlp"` |
| p3 | `USE_CLASS_WEIGHTS` | `True` |
| p3 | `SEED` | 42 (기본값) |
| p4 | `MODE` / `RUN_TAG` | `"eval"` / `"mlp_improved_scale_cw"` |

윈도우는 30프레임(stride 15), 검증은 클래스당 영상 1개(영상 단위 분할)입니다. GPU 연산의 비결정성 때문에 값이 소수점 셋째 자리 정도 달라질 수 있습니다.

## 5. 결과 요약
test = 직접 촬영한 7개 클립(guard 3, kick 2, punch 2 / 416 윈도우). 2명이 12/10·12/11 이틀에 걸쳐 같은 기숙사 건물의 각자 방에서, 낮은 위치에서 정면으로 촬영했습니다. 주 지표는 macro-F1 (정확도는 한 클래스로만 찍어도 높게 나올 수 있음).

| 실험 | 변경 | clip acc | window acc | macro-F1 |
|---|---|---|---|---|
| baseline | MLP, improved 후처리 | 0.286 | 0.243 | 0.219 |
| 1 | 회전+크기 정규화 (폐기: val 0.80→0.30) | 0.286 | 0.353 | 0.198 |
| 2 | 크기 정규화만 | 0.143 | 0.322 | 0.253 |
| **3 (최종)** | **+ 클래스 가중치** | 0.286 | 0.298 | **0.259** |
| 4 | GRU | 0.143 | 0.219 | 0.192 |
| 5 | GRU, raw 입력 | 0.286 | 0.322 | 0.251 |
| 6 | MLP + 속도 증강 | 0.143 | 0.296 | 0.238 |

- 최종 모델: MLP + 크기 정규화(`NORMALIZE="scale"`) + 클래스 가중치 (`mlp_improved_scale_cw`)
- 주요 실패 원인: 학습 영상은 비스듬한 시범 영상, 테스트는 정면의 일반인 영상(촬영 각도·속도·킥 높이 차이), 그리고 테스트 라벨이 클립 단위라 동작 없는 구간이 섞임. 자세한 분석은 보고서 참고.

## 6. 데이터 출처
학습 영상은 YouTube Shorts 로, 제목·채널·URL 은 `data/dataset_summary.csv` 에 기록되어 있습니다. 테스트 영상은 직접 촬영했습니다.
