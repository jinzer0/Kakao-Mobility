# Kakao Mobility: 택시 수요 예측 및 동적 배차 디지털 트윈

가상 3×3 블록 도시에서 **합성 호출 데이터 생성 → 시공간 전처리 → PyTorch LSTM/GRU 30분 다중 시점 수요 예측 → 동적 배차·재배치·인센티브 폐루프 시뮬레이션 → Unity HDRP 3D 시각화 및 HUD 재생**까지 전 과정을 재현 가능하게 구현한 프로젝트입니다.

---

## 1. 시스템 아키텍처 및 단일 상태 관리

- **단일 진실 공급원(Single Source of Truth)**: 차량 이동, 신호 대기, 앞차 간격, 장애물 회피, 승객 승하차, 배차·재배치 예약, 인센티브 지급 및 예산 잔액은 모두 Python 엔진(`module1_simulation/engine/`)에서만 계산합니다.
- **Unity 시각화 분리**: Unity(`module1_simulation/unity/`)는 Python 엔진이 내보낸 `common.replay` JSONL 로그를 읽어 3D 차량·승객·신호·구역 수요/인센티브 HUD를 재생합니다(비-Kinematic 물리 이중 계산 금지).
- **시간 누출 방지(Causal Integrity)**: 모든 시계열 피처와 추론은 `issued_at` 이전에 완료·공개(`available_at <= issued_at`)된 관측치만 사용하며, 스케일러와 결측 대체 통계는 학습 구간(처음 12주)에서만 추정합니다.

---

## 2. 디렉터리 구조

```text
Kakao-Mobility/
├── common/                    # 동결 공통 계약 (공간/좌표/Geohash, 피처 스키마, 프로토콜, 재생 로그, 난수)
├── configs/                   # city.yaml, synthetic_data.yaml, features.yaml, prediction.yaml, dispatch.yaml
├── data/                      # 합성 데이터 생성기(full/smoke/sample/stress), 검증기, 소규모 커밋 샘플(data/samples/)
├── module1_simulation/
│   ├── engine/                # Python 교통 시뮬레이션 엔진 (도로 그래프, 신호, 차량, 승객, 재생 로그)
│   └── unity/                 # Unity 6000.6.7f1 HDRP 프로젝트 (TaxiCity.unity, C# 재생기/HUD, 에디터 검증기)
├── module2_preprocessing/     # 3×3 격자·Geohash 공간 인덱싱, 결측 처리, 인과 피처, 12/3/3주 분할
├── module3_prediction/        # 기준 모델 3종, PyTorch LSTM/GRU, 동일 예산 튜닝, 3-seed 학습·평가, CPU 추론
├── module4_dispatch/          # 기본 배차(A), 예측 기반 재배치(B), 동적 인센티브(C), 기사 반응, KPI/신뢰구간
├── scripts/                   # 계약 검사(check_contracts.py), 매니페스트 계약, G3/G4 정책 실험 실행기(run_experiments.py)
├── tests/                     # contracts, data, preprocessing, prediction, simulation, dispatch, integration 테스트
├── notebooks/                 # 01_synthetic_eda.ipynb, 02_prediction_comparison.ipynb, 03_dispatch_comparison.ipynb
├── docs/                      # DEVELOPMENT_PLAN.md, DATASET.md, PREDICTION.md, SIMULATION.md, DISPATCH.md, ASSET_MANIFEST.md, UNITY_SETUP.md
├── outputs/                   # 실행 산출물 및 서버 결과(Git 제외)
├── pyproject.toml             # 프로젝트 의존성 및 ruff/mypy/pytest 설정
├── README.md                  # 실행 및 재현 가이드 (본 문서)
└── REPORT.md                  # 최종 실험 결과 및 분석 보고서
```

---

## 3. 환경 구성

### 3.1 Mac 로컬 환경 (개발 · 통합 테스트 · Unity HDRP)

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install -e ".[dev]"
```

- Python `3.10–3.12`, `pandas>=2.2,<3.0`, `pyarrow>=16.0,<21.0`, `torch>=2.3,<3.0`
- Unity Editor: `6000.6.7f1` (HDRP `17.6.0`, uGUI `2.6.0`, Linear Color Space)

### 3.2 Linux GPU 서버 (`tml-server`, RTX 5090 Blackwell CUDA 12.8)

기존 Conda 환경(`KJY` 등)을 변경하지 않고 프로젝트 전용 `.venv`를 생성합니다:

```bash
uv venv --python 3.11 .venv
uv pip install --python .venv/bin/python torch --index-url https://download.pytorch.org/whl/cu128
uv pip install --python .venv/bin/python \
  "numpy>=1.26,<3.0" "pandas>=2.2,<3.0" "pyarrow>=16.0,<21.0" \
  "pydantic>=2.7,<3.0" "pygeohash>=1.2,<4.0" "PyYAML>=6.0,<7.0" "scipy>=1.13,<2.0"
```

---

## 4. 빠른 소규모 재현 실행 (V15, CPU ~30초)

새 환경에서 **데이터 생성 → 검증 → 전처리 → GRU 소규모 학습 → CPU 추론 → 실제 체크포인트 기반 A/B/C 폐루프 시뮬레이션 및 Replay JSONL 내보내기** 전 파이프라인을 한 번에 재현할 수 있습니다:

```bash
export PYTHONPATH=.

# 1) 소규모(smoke) 합성 데이터 생성 및 검증
.venv/bin/python -m data.generate --mode smoke --output-dir outputs/repro/data --run-id repro_data
.venv/bin/python -m data.validate --data-dir outputs/repro/data --expected-bins 288

# 2) 인과 전처리 및 분할
.venv/bin/python -m module2_preprocessing.pipeline \
  --data-dir outputs/repro/data --output-dir outputs/repro/prep --run-id repro_prep

# 3) GRU 소규모 학습 (CPU) 및 체크포인트 저장
.venv/bin/python -m module3_prediction.train \
  --preprocessed-dir outputs/repro/prep --output-dir outputs/repro/train \
  --config configs/prediction.yaml --model-type gru --seeds 42 \
  --device cpu --run-id repro_train --max-epochs 2

# 4) CPU 체크포인트 로드 및 추론 검증
.venv/bin/python -m module3_prediction.predict \
  --checkpoint-dir outputs/repro/train/checkpoints/gru_seed42 \
  --preprocessed-dir outputs/repro/prep --output-dir outputs/repro/cpu_pred --device cpu

# 5) 실제 체크포인트 연결 A/B/C 폐루프 시뮬레이션 및 Replay JSONL 내보내기
.venv/bin/python -m scripts.run_experiments \
  --checkpoint-dir outputs/repro/train/checkpoints/gru_seed42 \
  --output-dir outputs/repro/exp --run-id repro_exp --device cpu \
  --scenarios normal concentrated_demand --seeds 101 102 --duration-s 600 \
  --skip-driver-sensitivity --skip-supply-sensitivity --replay-scenarios concentrated_demand
```

---

## 5. 전체 18주 학습 · 100만 호출 스트레스 · G3/G4 반복 실험 (GPU 서버)

```bash
export PYTHONPATH=.

# G2-1: 18주(36,288 bins, 326,592 rows) 합성 데이터 생성 및 결정성 검증
.venv/bin/python -m data.generate --mode full --output-dir outputs/server/full_data --run-id server_full_data
.venv/bin/python -m data.validate --data-dir outputs/server/full_data --expected-bins 36288 --check-determinism-config configs/synthetic_data.yaml

# G2-2: 1,000,000 호출 대규모 처리 스트레스 벤치마크
.venv/bin/python -m data.generate --mode stress --output-dir outputs/server/stress_1m --run-id server_stress_1m

# G2-3: 전체 전처리 (12/3/3주 분할, 경계 앵커 제외, 학습 전용 스케일러)
.venv/bin/python -m module2_preprocessing.pipeline --data-dir outputs/server/full_data --output-dir outputs/server/full_prep --run-id server_full_prep

# G2-4: 동일 예산 LSTM vs GRU 검증 튜닝 (CUDA)
.venv/bin/python -m module3_prediction.tune --preprocessed-dir outputs/server/full_prep --output-dir outputs/server/full_tune --config configs/prediction.yaml --device cuda --run-id server_full_tune

# G2-5: 다중 시드(42, 123, 456) LSTM/GRU 학습 및 평가 (CUDA)
.venv/bin/python -m module3_prediction.train --preprocessed-dir outputs/server/full_prep --output-dir outputs/server/full_train --config configs/prediction.yaml --model-type both --seeds 42 123 456 --device cuda --run-id server_full_train

# G2-6: 선정 모델 CPU 로드 및 추론 검증
.venv/bin/python -m module3_prediction.predict --checkpoint-dir outputs/server/full_train/checkpoints/gru_seed123 --preprocessed-dir outputs/server/full_prep --output-dir outputs/server/cpu_predict --device cpu

# G3/G4: 6개 기본 시나리오 × 10 seeds × A/B/C + 기사 반응·공급 민감도 스윕 (총 600 runs)
.venv/bin/python -m scripts.run_experiments --checkpoint-dir outputs/server/full_train/checkpoints/gru_seed123 --output-dir outputs/server/experiments --run-id g4_exp --device cpu
```

---

## 6. 정적 검사 및 자동 테스트

```bash
.venv/bin/python scripts/check_contracts.py
.venv/bin/python -m ruff check .
.venv/bin/python -m mypy common data module1_simulation module2_preprocessing module3_prediction module4_dispatch scripts tests
PYTHONPATH=. .venv/bin/python -m pytest tests/contracts tests/data tests/preprocessing tests/prediction tests/simulation tests/dispatch tests/integration
```

---

## 7. Unity 3D 에셋 복원 · 장면 검증 · 실제 로그 재생 (Mac)

상세 절차는 [docs/UNITY_SETUP.md](docs/UNITY_SETUP.md)와 [docs/ASSET_MANIFEST.md](docs/ASSET_MANIFEST.md)를 참고하십시오.

```bash
UNITY_BIN="/Applications/Unity/Hub/Editor/6000.6.7f1/Unity.app/Contents/MacOS/Unity"
PROJ="$(pwd)/module1_simulation/unity"

# 1) 제공 8개 .unitypackage 순차 복원
"$UNITY_BIN" -batchmode -nographics -quit -projectPath "$PROJ" \
  -executeMethod KakaoMobility.Editor.AssetRestorer.RestoreAllPackages \
  -logFile /tmp/unity_restore.log

# 2) V01 객체 수·참조·ReplayLoader 계약 자동 검증
"$UNITY_BIN" -batchmode -nographics -quit -projectPath "$PROJ" \
  -executeMethod KakaoMobility.Editor.SceneValidator.ValidateAll \
  -logFile /tmp/unity_validate.log

# 3) 실제 Mac Metal GPU HDRP 화면 캡처 (-nographics 미사용)
"$UNITY_BIN" -batchmode -quit -projectPath "$PROJ" \
  -executeMethod KakaoMobility.Editor.SceneValidator.CaptureVerificationScreenshots \
  -logFile /tmp/unity_screenshots.log
```

- 실제 엔진 로그 재생 시 Unity Editor에서 `Assets/Scenes/TaxiCity.unity`의 `SimulationManager` → `ReplayController.replayFilePath`에 `outputs/server/experiments/replays/concentrated_demand_C_dynamic_incentive_s101.jsonl` 경로를 지정하거나 CLI 인자 `-replayLog <path>`를 전달합니다.

---

## 8. 에셋 및 라이선스 출처

- **제공 원본 에셋 (`Modeling/`)**: 지도(`street_main`), 환경(`MapSetting_2`), 택시(`car_taxi`), 일반 차량 2종(`obs_car_1` Porter, `obs_car_2` Sportage), 장애물(`obs_kickboard`), 애니메이션(`carwheel_move`, `kickboard_fall`). 대형 `.unitypackage`는 Git에서 제외하며 로컬 `Modeling/`에서 복원합니다.
- **추가 일반 차량 2종**: [Kenney Car Kit 3.1](https://kenney.nl/assets/car-kit) (`sedan.fbx`, `van.fbx`), **CC0 1.0 Universal (Public Domain)** 라이선스 (`module1_simulation/unity/Assets/ThirdParty/KenneyCarKit/License.txt`).
