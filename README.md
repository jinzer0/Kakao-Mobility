# Kakao Mobility: 택시 수요 예측 및 동적 배차 디지털 트윈

## 코디세이 AI 프로젝트 제출 정보

| 항목 | 내용 |
|---|---|
| 교과목명 | 전공심화프로젝트 |
| 소속 | 건국대학교 컴퓨터공학부 |
| 팀 | 5팀 |
| 팀장 | 김진영 |
| 팀원 | 김진영, 아나르, 바트바야르, 앵흐멘드 |
| 수행 연도 및 학기 | 2026년도 2학기 |
| GitHub 저장소 | https://github.com/jinzer0/Kakao-Mobility (공개 저장소) |

### 감사의 글

멘토링과 AI Agent 사용료를 지원해 주신 것에 대해 ANCHROR 사업단에 감사드립니다.

### 프로젝트 소개: 목적, 결과, 평가

- **목적:** 택시 수요와 공급의 시공간 불균형을 줄이기 위해 30분 수요 예측을 배차·재배치·선택적 인센티브와 연결하고, Unity 3D 화면에서 동작을 확인한다.
- **결과:** NYC TLC Yellow Taxi 2025의 18주 실제 운행 기록 4,237,619건과 기상 데이터를 전처리하고, LSTM·GRU 비교를 거쳐 GRU 예측기와 SMDP 가치 기반 배차 Policy D v2를 구현하였다. Python 시뮬레이션 엔진과 Unity HDRP 재생 화면을 통합하였다.
- **수요 예측 평가:** 3개 시드 평균 GRU 테스트 MAE는 3.3016, RMSE는 5.0409, WAPE는 23.30%이다. 전주 동일 시각 기준선의 MAE 4.4213 대비 약 25.3% 낮다. 모델은 검증 MAE로 선정하였다.
- **배차 평가:** 후속 1,200회 정책 비교의 기본 60개 조건(6개 시나리오 × 10개 시드, 정책별 택시 5대)에서 D v2는 평균 대기 107.44초, 완료 74.80건, 미서비스율 9.04%, 인센티브 9,132를 기록하였다. 기본 배차 A 대비 대기시간은 약 21.8% 감소했고, 인센티브 정책 C 대비 지급액은 약 73.6% 감소했다. 지급액은 30분 실행당 시뮬레이터 포인트이며 실제 영업 실증 결과는 아니다.
- **후속 비교:** 공유 DQN 정책 G는 D v2보다 인센티브를 37.3% 줄였으나 공차거리 비율이 1.05%p 증가했다. 최종 기준 정책은 대기시간과 비용의 균형을 고려한 D v2로 유지하였다.

평가 조건과 수치는 [상세 보고서](REPORT.md), [F/G 후속 벤치마크](docs/research/NYC_REPOSITION_FG_BENCHMARK.md)를 참고한다. 원시 운행 데이터의 수집 연도는 2025년이며, 본 교과목 프로젝트의 수행 시기는 2026년도 2학기이다.

---

**실제 NYC TLC Yellow Taxi 2025(Manhattan 3×3 9개 구역, 18주 423만 건) 및 Open-Meteo 실측 기상 데이터 수집 → 시공간 인과 전처리 → PyTorch LSTM/GRU 30분 다중 시점 수요 예측 → 동적 배차·재배치·인센티브 및 SMDP TD(0) RL 가치 기반 배차(Policy A/B/C/D v2) 폐루프 시뮬레이션(확장 KPI/ROI) → Unity HDRP 3D 시각화 및 HUD 재생**까지 전 과정을 재현 가능하게 구현한 프로젝트입니다.

> [!NOTE]
> 구 합성 실험 산출물(`outputs/server/`)은 실제 NYC TLC 2025 기반 산출물(`outputs/nyc_real/`)로 대체되었으며, 빠른 CPU 스모크 재현(`outputs/repro/`) 및 전체 계약·단위·통합 테스트는 그대로 유지됩니다.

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
├── configs/                   # city.yaml, nyc_real_data.yaml, features_nyc.yaml, synthetic_data.yaml, features.yaml, prediction.yaml, dispatch.yaml
├── data/                      # NYC TLC 실데이터 빌더(nyc_tlc.py), 합성 데이터 생성기(generate.py), 검증기(validate.py), 샘플(data/samples/)
├── module1_simulation/
│   ├── engine/                # Python 교통 시뮬레이션 엔진 (도로 그래프, 신호, 차량, 승객, 재생 로그)
│   └── unity/                 # Unity 6000.6.7f1 HDRP 프로젝트 (TaxiCity.unity, C# 재생기/HUD, 에디터 검증기)
├── module2_preprocessing/     # 3×3 격자·Geohash 공간 인덱싱, 결측 처리, 인과 피처, 12/3/3주 분할
├── module3_prediction/        # 기준 모델 3종, PyTorch LSTM/GRU, 동일 예산 튜닝, 3-seed 학습·평가, CPU 추론
├── module4_dispatch/          # 기본 배차(A), 예측 재배치(B), 동적 인센티브(C), SMDP RL 가치 기반 이분 매칭·재배치(D: rl_value.py), 확장 KPI/ROI
├── scripts/                   # 계약 검사(check_contracts.py), Policy D SMDP 학습(train_rl_value.py), 병렬 A/B/C/D 실험(run_experiments.py)
├── tests/                     # contracts, data, preprocessing, prediction, simulation, dispatch, integration 테스트
├── notebooks/                 # 01_synthetic_eda.ipynb, 02_prediction_comparison.ipynb, 03_dispatch_comparison.ipynb
├── docs/                      # DEVELOPMENT_PLAN.md, DATASET.md, PREDICTION.md, SIMULATION.md, DISPATCH.md, ASSET_MANIFEST.md, UNITY_SETUP.md
├── outputs/                   # 실행 산출물 및 실데이터 결과(outputs/nyc_real/, Git 제외)
├── pyproject.toml             # 프로젝트 의존성 및 ruff/mypy/pytest 설정
├── README.md                  # 실행 및 재현 가이드 (본 문서)
└── REPORT.md                  # 최종 실험 결과 및 분석 보고서 (NYC TLC 2025)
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

### 3.2 Linux GPU 서버 (RTX 5090 Blackwell CUDA 12.8; `.env`에 `GPU_SERVER_HOST` · `REMOTE_REPO_DIR` 설정)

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

네트워크 다운로드 없이 **스모크 합성 데이터 생성 → 검증 → 전처리 → GRU 소규모 학습 → CPU 추론 → 실제 체크포인트 기반 A/B/C 폐루프 시뮬레이션 및 Replay JSONL 내보내기** 전 파이프라인을 한 번에 재현할 수 있습니다:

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

## 5. 실제 NYC TLC 2025 전체 파이프라인 실행 (GPU 서버)

`data/nyc_tlc.py`, `configs/nyc_real_data.yaml`, `configs/features_nyc.yaml`을 사용하여 실제 2025년 1–5월 뉴욕 황색 택시(`2025-01-06` ~ `2025-05-12`, 18주 `4,237,619`건)와 Open-Meteo NYC Central Park 시간별 기상 데이터를 수집하고, 학습 및 확장 KPI 폐루프 실험을 실행합니다.

```bash
export PYTHONPATH=.

# 1) NYC TLC 2025-01..2025-05 + Open-Meteo 실측 기상 다운로드 및 18주(36,288 bins) 빌드
#    (원본 파일은 outputs/nyc_raw/에 캐시; 캐시 재사용 시 --skip-download 추가 가능)
.venv/bin/python -m data.nyc_tlc \
  --config configs/nyc_real_data.yaml --output-dir outputs/nyc_real/full_data \
  --mode full --run-id nyc_real_full_01

# 2) 실데이터 무결성 및 계약 검증 (is_synthetic=False, America/New_York, 36,288 bins)
.venv/bin/python -m data.validate \
  --data-dir outputs/nyc_real/full_data --expected-bins 36288 --sample-record-limit 5000

# 3) 18주 인과 전처리 (configs/features_nyc.yaml, 12/3/3주 분할, 학습 전용 스케일러)
.venv/bin/python -m module2_preprocessing.pipeline \
  --data-dir outputs/nyc_real/full_data --output-dir outputs/nyc_real/full_prep \
  --features-config configs/features_nyc.yaml --run-id nyc_prep_full_01

# 4) 동일 예산 LSTM vs GRU 검증 튜닝 (CUDA)
.venv/bin/python -m module3_prediction.tune \
  --preprocessed-dir outputs/nyc_real/full_prep --output-dir outputs/nyc_real/full_tune \
  --config configs/prediction.yaml --device cuda --run-id nyc_tune_full_01

# 5) 다중 시드(42, 123, 456) LSTM/GRU 학습 및 평가 (CUDA)
.venv/bin/python -m module3_prediction.train \
  --preprocessed-dir outputs/nyc_real/full_prep --output-dir outputs/nyc_real/full_train \
  --config configs/prediction.yaml --model-type both --seeds 42 123 456 \
  --device cuda --run-id nyc_train_full_01

# 6) 선정 모델(gru_seed456) CPU 로드 및 추론 검증
.venv/bin/python -m module3_prediction.predict \
  --checkpoint-dir outputs/nyc_real/full_train/checkpoints/gru_seed456 \
  --preprocessed-dir outputs/nyc_real/full_prep \
  --output-dir outputs/nyc_real/cpu_predict --device cpu

# 7) Policy D v2 시공간 가치함수(ZoneValueNetwork) SMDP TD(0) 학습
#    - module4_dispatch/rl_value.py (11->64->64->1 MLP, 정확 이분 매칭 + 에이징 보너스 + value_diff 클리핑 + 저수요 게이팅)
#    - scripts/train_rl_value.py (평가 시드 101..110 및 test split 완전 분리)
.venv/bin/python -m scripts.train_rl_value \
  --checkpoint-dir outputs/nyc_real/full_train/checkpoints/gru_seed456 \
  --nyc-data-dir outputs/nyc_real/full_data \
  --output-dir outputs/nyc_real/rl_value_v2 \
  --train-seed-start 1 --train-seed-end 96 \
  --iterations 10 --episodes-per-iter 96 \
  --max-replay-size 250000 --workers 16

# 8) 실수요 기반 6개 시나리오 × 10 seeds × A/B/C/D(v2) + 민감도 스윕 병렬 벤치마크 (총 800 runs)
.venv/bin/python -m scripts.run_experiments \
  --checkpoint-dir outputs/nyc_real/full_train/checkpoints/gru_seed456 \
  --rl-checkpoint-dir outputs/nyc_real/rl_value_v2 \
  --nyc-data-dir outputs/nyc_real/full_data \
  --output-dir outputs/nyc_real/experiments_abcd_v2 \
  --run-id nyc_experiments_abcd_v2 --device cpu \
  --default-taxis 5 --fleet-sizes 3 5 10 --workers 8
```

### 5.1 Policy D (`D_rl_value_dispatch`) 구조 요약

- **`module4_dispatch/rl_value.py`**:
  - `ZoneValueNetwork`: 9개 구역별 11차원 정규화 상태(`demand_30m_norm`, `capacity_30m_norm`, `pressure_norm`, `waiting_calls_norm`, `neighbor_avg_demand_norm`, `neighbor_avg_capacity_norm`, `remaining_budget_ratio`, `sin_hour`, `cos_hour`, `zone_row_norm`, `zone_col_norm`)로부터 구역 미래 가치 $V(z, t)$를 예측하는 경량 MLP(`11 → 64 → 64 → 1`).
  - `solve_value_bipartite_dispatch`: `scipy.optimize.linear_sum_assignment` 기반 호출-차량 최대 가중치 이분 매칭(대기시간 선형/제곱 에이징 보너스 + `value_diff` 클리핑 포함).
  - `plan_value_gated_repositions` / `allocate_selective_incentives`: 명시적 `Hold_i` 열을 포함한 확장 이분 매칭으로 순이득이 양수일 때만 재배치·인센티브를 제안(저수요 구간 임계치 보정 + Policy B/C와 동일한 `IncentiveLedger`·기사 반응 계약 공유).
- **`scripts/train_rl_value.py`**:
  - 학습 구간(`pre-test-split`) NYC TLC 창 및 비겹침 학습 시드(`1..96`)에서 폐루프 롤아웃 전이(`SMDPTransition`)를 병렬 수집하여 Huber TD(0) 손실과 소프트 타깃 업데이트로 학습(`outputs/nyc_real/rl_value_v2/value_net.pt`, `value_meta.json`).

---

## 6. 정적 검사 및 자동 테스트

```bash
.venv/bin/python -m scripts.check_contracts
.venv/bin/python -m ruff check .
.venv/bin/python -m mypy common data module1_simulation module2_preprocessing module3_prediction module4_dispatch scripts tests
PYTHONPATH=. .venv/bin/python -m pytest -q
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

# 3) 실제 Mac Metal GPU HDRP 화면 캡처 (-nographics 미사용, -replayLog로 NYC 실수요 로그 지정 가능)
"$UNITY_BIN" -batchmode -quit -projectPath "$PROJ" \
  -executeMethod KakaoMobility.Editor.SceneValidator.CaptureVerificationScreenshots \
  -replayLog "$(pwd)/outputs/nyc_real/experiments/replays/concentrated_demand_C_dynamic_incentive_s101.jsonl" \
  -screenshotOutDir "$(pwd)/outputs/w3/nyc_replay_verify" \
  -logFile /tmp/unity_screenshots.log
```

- Unity Editor에서 직접 재생할 때는 `Assets/Scenes/TaxiCity.unity`의 `SimulationManager` → `ReplayController.replayFilePath`에 `outputs/nyc_real/experiments/replays/concentrated_demand_C_dynamic_incentive_s101.jsonl` 경로를 지정하거나 CLI 인자 `-replayLog <path>`를 전달합니다.

---

## 8. 에셋 및 라이선스 출처

- **제공 원본 에셋 (`Modeling/`)**: 지도(`street_main`), 환경(`MapSetting_2`), 택시(`car_taxi`), 일반 차량 2종(`obs_car_1` Porter, `obs_car_2` Sportage), 장애물(`obs_kickboard`), 애니메이션(`carwheel_move`, `kickboard_fall`). 대형 `.unitypackage`는 Git에서 제외하며 로컬 `Modeling/`에서 복원합니다.
- **추가 일반 차량 2종**: [Kenney Car Kit 3.1](https://kenney.nl/assets/car-kit) (`sedan.fbx`, `van.fbx`), **CC0 1.0 Universal (Public Domain)** 라이선스 (`module1_simulation/unity/Assets/ThirdParty/KenneyCarKit/License.txt`).
- **실측 데이터 출처**: [NYC Taxi and Limousine Commission (TLC) Trip Record Data](https://www.nyc.gov/site/tlc/about/tlc-trip-record-data.page) (Yellow Taxi 2025-01..2025-05) 및 [Open-Meteo Historical Weather API](https://open-meteo.com/en/docs/historical-weather-api).
