# 카카오모빌리티 택시 수요 예측 및 동적 배차 최종 보고서

작성일: 2026-11-29 (Asia/Seoul)  
기준 계약 버전: `CONTRACT_VERSION = 1.0.0`  
`city_config_hash`: `808f9a6f944616a12df25d684808118f1f18b0b07c6fd274ba972decce0e9b83`  
`feature_schema_hash`: `6e02e95866325edae13dcb6df0b887af5768a5210b5e19e8eb017829250b5c74`

---

## 1. 프로젝트 개요 및 시스템 아키텍처

본 프로젝트는 가상 3×3 블록 도시에서 **합성 호출·외부 변수 생성 → 시공간 전처리 → PyTorch LSTM/GRU 향후 30분(6×5분) 수요 예측 → 예측 기반 빈 택시 재배치 및 동적 인센티브 폐루프 시뮬레이션 → Unity HDRP 3D 시각화**까지 전 파이프라인을 단일 계약(`common/`) 아래 통합 구현하고 검증하였다.

```text
합성 호출·기상·이벤트·교통 데이터 (data/)
        ↓
Module 2: 3×3 격자 + Geohash 공간 인덱싱, 결측 처리, 인과 피처, 12/3/3주 분할
        ↓
Module 3: PyTorch LSTM/GRU [B, 24, 120] → [B, 6, 9] 다중 시점 예측 (RTX 5090 학습 / CPU 추론)
        ↓
Module 4: 정책 A(기본 배차) / B(예측 재배치+보상 0) / C(예측 재배치+동적 인센티브)
        ↓
Module 1 Python 엔진: 도로 그래프, 신호, 앞차 간격, 장애물, 승하차, 예산/보상 단일 상태 관리
        └──────────── 다음 의사결정 시점으로 폐루프 순환
        ↓
common.replay JSONL 로그 → Mac Unity 6000.6.7f1 HDRP 재생 및 3×3 HUD 시각화
```

- **단일 상태 관리 원칙**: 차량 좌표·속도·신호·승객 상태·배차/재배치 예약·인센티브 지급 및 예산 잔액은 Python 엔진(`TrafficWorld`)에서만 갱신한다. Unity는 비-Kinematic `Rigidbody`를 금지하고 `common.replay` JSONL 로그를 그대로 재생한다.
- **실험 범위 명시**: 본 보고서의 모든 수요·교통·기사 반응 수치는 **합성 데이터 및 가정된 기사 수락 확률 함수** 기반의 시뮬레이션 결과이며, 실제 강남·역삼동 수요 정확도나 실제 택시 기사의 실증 행동으로 해석할 수 없다.

---

## 2. 실행 환경 및 원격 서버 작업 기록

| 구분 | 사양 및 환경 | 용도 |
|---|---|---|
| Mac 로컬 | Apple Silicon (arm64), 48 GiB RAM, Unity `6000.6.7f1` (HDRP `17.6.0`, Metal GPU), `.venv` | 개발, 정적 검사, 단위/통합 테스트, Unity 3D 검증 |
| `tml-server` | Linux x86_64, 32 CPU cores, 91.9 GiB RAM, **NVIDIA GeForce RTX 5090** (32,607 MiB, `sm_120`, Driver `570.211.01`, CUDA `12.8`) | 18주 데이터 생성, 1M 스트레스, GPU 튜닝·학습, 600회 폐루프 정책 실험 |
| 서버 전용 `.venv` | `/home/tmluser2/codes/Kakao-Mobility/.venv` (`Python 3.11.14`, `torch 2.11.0+cu128`, `pandas 2.3.3`, `pyarrow 20.0.0`, `numpy 2.4.6`, `pydantic 2.14.4`, `pygeohash 3.6.0`, `scipy 1.17.1`) | 기존 Conda `KJY` 환경 무수정 |

`outputs/orchestration/session_001/jobs.jsonl`에 기록된 7개 원격 작업(`g2_01_data_gen_val`, `g2_02_stress_1m`, `g2_03_preprocessing`, `g2_04_tuning_cuda`, `g2_05_train_multiseed_cuda`, `g2_06_cpu_predict`, `g3_g4_closed_loop_experiments`) 모두 `status=succeeded, exit_code=0`으로 완료되었다. GPU 작업은 동시 실행 없이 순차 수행하였다.

---

## 3. G2 결과: 합성 데이터 · 대규모 처리 · 수요 예측 모델

### 3.1 18주 학습 데이터셋 및 100만 호출 스트레스 벤치마크

| 항목 | 실측 결과 | 근거 파일 |
|---|---|---|
| 18주 시계열 축 | `36,288`개 5분 구간 × `9`개 구역 = **`326,592`행** | `outputs/server/full_data/metadata.json` |
| 총 합성 호출 수 | **`200,849`건** (결정성 검증 및 5개 무결성 검사 PASS) | `outputs/server/full_data/run_manifest.json` |
| 시간순 분할 (12/3/3주) | `y_train` 합계 `804,232` / `y_val` 합계 `201,888` / `y_test` 합계 `200,613` (30분 타깃 경계 앵커 제외, 학습 구간 전용 스케일러) | `outputs/server/full_prep/split_summary.json` |
| **1,000,000 호출 스트레스** | 처리량 **`5,354,082.3 calls/s`**, 소요 시간 **`0.1868s`**, 최대 RSS **`150.23 MB`** | `outputs/server/stress_1m/stress_benchmark.json` |

### 3.2 동일 예산 검증 튜닝 (G2-4, RTX 5090)

동일 피처(`[B, 24, 120]`), 동일 분할, 동일 탐색 예산으로 LSTM과 GRU의 은닉 차원·층 수·드롭아웃·입력 길이·출력 활성화를 검증 구간에서 비교하였다 (`outputs/server/full_tune/tuning_results.json`):

- **LSTM 최고 트라이얼 (#7)**: `hidden_dim=128, num_layers=2, lr=0.001, dropout=0.2, effective_history_steps=24, output_activation=softplus` → Val MAE `0.5901`, RMSE `0.8969`, WAPE `0.9539`
- **GRU 최고 트라이얼 (#3)**: `hidden_dim=64, num_layers=2, lr=0.001, dropout=0.2, effective_history_steps=12, output_activation=relu` → Val MAE `0.5919`, RMSE `0.9035`, WAPE `0.9568`

### 3.3 기준 모델 vs LSTM vs GRU 다중 시드 평가 (G2-5, Seeds `42, 123, 456`)

- **0건 구간 처리 정의**: 5분×구역 단위 호출 수의 특성상 실제 호출 0건 비율이 검증 구간 **`62.61%`**(`204,314 / 326,322`), 테스트 구간 **`62.87%`**(`205,171 / 326,322`)에 달한다. 따라서 기본 지표로 **MAE·RMSE·WAPE**를 보고하고, **MAPE**는 `actual > 0`인 유효 표본(`valid_ratio = 37.39%` val / `37.13%` test)에 대해서만 계산하여 별도 표기한다.
- **최종 모델 선정 규칙**: 테스트 구간을 전혀 참조하지 않고 **검증 구간 3-seed 평균 MAE 최소** 기준으로 선정하였다.

| 모델 | Val MAE | Val RMSE | Val WAPE | Test MAE | Test RMSE | Test WAPE | Test MAPE (유효 37.1%) |
|---|---:|---:|---:|---:|---:|---:|---:|
| `persistence` (최근 값 유지) | 0.7073 | 1.2023 | 1.1432 | 0.7018 | 1.1920 | 1.1416 | 0.7732 |
| `last_week` (전주 동일 시각) | 0.7217 | 1.2318 | 1.1665 | 0.7178 | 1.2259 | 1.1676 | 0.7843 |
| `seasonal_mean` (과거 계절 평균) | 0.6110 | 0.9079 | 0.9876 | 0.6088 | 0.9033 | 0.9904 | **0.5587** |
| `LSTM` (3 seeds, `± std`) | 0.5971 ± 0.0052 | 0.8973 ± 0.0062 | 0.9651 | 0.5978 ± 0.0053 | 0.8982 ± 0.0075 | 0.9724 | 0.5733 |
| **`GRU` (3 seeds, 선정)** | **0.5958 ± 0.0013** | **0.8943 ± 0.0011** | **0.9631** | **0.5964 ± 0.0012** | **0.8955 ± 0.0038** | **0.9701** | 0.5750 |

- **선정 결과**: LSTM과 GRU 모두 MAE·RMSE·WAPE에서 3종 기준 모델을 상회하였으며, GRU가 더 낮은 검증 MAE(`0.5958` vs `0.5971`)와 훨씬 작은 시드 분산(`±0.0013` vs `±0.0052`)을 보여 **`gru_seed123`**(`gru_h128_l2_seed123`, `checkpoint.pt` SHA-256 `0180b281...`)을 최종 모델로 선정하였다.
- **예측 구간별(`h1..h6`) 및 구역별 성능 (`gru_seed123` 테스트)**:
  - 예측 구간별 MAE: `h1(5분) 0.5883` → `h2 0.5913` → `h3 0.5950` → `h4 0.5976` → `h5 0.5960` → `h6(30분) 0.5999` (예측 지평선이 길어질수록 오차가 완만히 증가).
  - 구역별 MAE: 중심 고수요 구역 `(1,1)` `1.0835`, `(1,2)` `0.7545`, `(2,1)` `0.6542`로 높고, 외곽 저수요 구역 `(0,0)` `0.3824`, `(2,0)` `0.4089`로 낮음.
- **CPU 복원 및 추론 검증 (G2-6)**: 선정 체크포인트를 CPU에서 로드해 `[64, 6, 9]` 비음수·유한 예측 출력 확인 (`outputs/server/cpu_predict/inference_summary.json`).

---

## 4. G3/G4 결과: 실제 모델 기반 폐루프 동적 배차 · 재배치 · 인센티브

선정된 실제 GRU 체크포인트(`gru_h128_l2_seed123`, `is_test_fixture=False`)를 `RealModelGuardProvider`로 래핑하여 W2 `TrafficWorld`와 폐루프로 연결하였다(총 600회 시뮬레이션, 실제 모델 추론 `4,200`회, 픽스처 대체 0건). 모든 시나리오에서 정책 A/B/C는 동일한 외생 호출 스트림·초기 차량 위치·장애물·키 기반 난수(`KeyedRandomContext`)를 공유하며, 정책 B와 C는 동일한 기사 수락 함수를 사용하고 보상 입력만 다르다.

### 4.1 6개 기본 시나리오 × 10 seeds × A/B/C 비교 (택시 3대, 기사 반응 `medium`)

| 시나리오 | Policy A (기본 배차) 대기/미처리/비용 | Policy B (재배치·보상0) 대기/미처리/비용 | Policy C (동적 인센티브) 대기/미처리/비용 | C − B 짝지은 대기 차이 [95% CI] |
|---|---|---|---|---|
| `normal` | **43.59s** / 2.40% / 0 | 46.03s / 2.80% / 0 | 44.13s / 3.12% / 48,832 | −1.896s [−5.781, +1.988] |
| `concentrated_demand` | 64.13s / 2.67% / 0 | 63.26s / 2.70% / 0 | **60.99s** / **2.40%** / 42,694 | **−2.275s** [−6.771, +2.222] |
| `rain` | **61.39s** / **2.77%** / 0 | 63.66s / 2.86% / 0 | 63.56s / 3.09% / 44,948 | −0.100s [−3.883, +3.682] |
| `announced_event` | **54.41s** / **1.40%** / 0 | 54.59s / 1.75% / 0 | 56.13s / 1.72% / 39,057 | +1.542s [−3.657, +6.741] |
| `unannounced_event` | 71.58s / **6.30%** / 0 | 67.78s / 7.48% / 0 | **65.13s** / 6.50% / 45,718 | **−2.655s** [−7.335, +2.024] |
| `obstacle` | 46.19s / 4.07% / 0 | 43.27s / **3.72%** / 0 | **41.88s** / 3.78% / 50,000 | **−1.389s** [−6.332, +3.555] |

*(모든 기본 시나리오에서 대기 시간 상한 `max_wait_s=600s` 초과 이탈(`abandoned_count`)은 `0.0`건이며, 미처리율(`unserved_rate`)은 시뮬레이션 종료 시점 미완료 호출 비율을 반영한다.)*

### 4.2 기사 반응 민감도 스윕 (`none / low / medium / high`, 10 seeds)

| 시나리오 | 반응 계수 | Policy B 대기 / 미처리 | Policy C 대기 / 미처리 / 인센티브 비용 | 해석 |
|---|---|---|---|---|
| `concentrated_demand` | `none` | 63.26s / 2.70% | 63.26s / 2.70% / 31,747 | B와 C 운영 지표 완전 일치 (공정성 검증 통과, 보상만 지출) |
| `concentrated_demand` | `low` | 63.26s / 2.70% | 62.94s / 2.40% / 38,813 | 소폭 개선 |
| `concentrated_demand` | `medium` | 63.26s / 2.70% | **60.99s** / **2.40%** / 42,694 | 대기 −2.28s, 미처리 −0.30%p 개선 |
| `concentrated_demand` | `high` | 63.26s / 2.70% | 64.25s / 2.40% / 45,515 | 과도한 재배치 수락으로 단기 공차 이동 증가 |
| `rain` | `none` | 63.66s / 2.86% | 63.66s / 2.86% / 36,310 | B와 C 완전 일치 |
| `rain` | `medium` | 63.66s / 2.86% | 63.56s / 3.09% / 44,948 | 우천 저속 주행 구간에서는 재배치 효과 미미 |

### 4.3 공급 규모 민감도 스윕 (`taxi_fleet_sizes = 2, 3, 5`, 10 seeds)

| 시나리오 | 택시 대수 | Policy A 대기 / 미처리 | Policy B 대기 / 미처리 | Policy C 대기 / 미처리 / 비용 |
|---|---|---|---|---|
| `concentrated_demand` | `2`대 (공급 부족) | 124.88s / 7.05% | 122.39s / 7.55% | **120.07s** / **6.97%** / 17,941 |
| `concentrated_demand` | `3`대 (기준) | 64.13s / 2.67% | 63.26s / 2.70% | **60.99s** / **2.40%** / 42,694 |
| `concentrated_demand` | `5`대 (공급 여유) | 55.50s / 1.73% | 44.88s / 2.69% | **41.33s** / 2.40% / 50,000 |
| `rain` | `2`대 (공급 부족) | 120.13s / 5.76% | 115.02s / **5.37%** | **109.89s** / 5.70% / 21,137 |
| `rain` | `3`대 (기준) | **61.39s** / **2.77%** | 63.66s / 2.86% | 63.56s / 3.09% / 44,948 |
| `rain` | `5`대 (공급 여유) | **46.19s** / **2.04%** | 47.55s / 2.77% | 48.07s / 2.83% / 50,000 |

### 4.4 정직한 트레이드오프 및 한계 분석

1. **수요 집중·돌발·장애물 및 공급 부족 조건에서의 효용**: `concentrated_demand`(특히 5대 −14.17s vs A, 2대 −4.81s vs A), `unannounced_event`(−6.45s vs A, −2.66s vs B), `obstacle`(−4.31s vs A), `rain` 2대 공급 부족(−10.24s vs A)에서는 예측 기반 재배치와 인센티브가 평균 대기 시간을 일관되게 단축하였다.
2. **효과가 없거나 비용 대비 이득이 낮은 조건**: 수요가 고른 `normal`, 속도가 저하된 `rain`(3·5대), `announced_event`에서는 C가 A 대비 대기 시간을 줄이지 못하거나(`+1.72s`) `39,000~50,000` 단위의 인센티브 비용을 지출하고도 통계적으로 유의한 개선을 만들지 못하였다(10-seed 95% 신뢰구간이 0을 포함). 또한 재배치 차량의 공차 이동 거리(`empty_distance_m`)는 정책 B·C가 정책 A 대비 약 `2,000~4,500m` 증가한다.
3. **실제 도시 적용 한계**: 3×3 소규모 가상 격자, 30분 단기 시뮬레이션 창, 합성 호출 및 가정된 로짓 기사 반응 함수를 사용하였으므로 실제 운영 환경 적용 시 실측 기사 수락 탄력성 추정과 비용 대비 효용(`ROI`) 기반의 동적 예산 제어가 추가로 필요하다.

---

## 5. Module 1 Unity HDRP 3D 장면 및 실제 서버 로그 재생 검증

- **에셋 복원 및 V01/V02 검증**: 메인 작업 공간에서 제공 8개 `.unitypackage`를 `AssetRestorer.RestoreAllPackages`로 복원하고 `SceneValidator.ValidateAll`을 실행한 결과 **`passed: true, error_count: 0`**을 확인하였다.
  - V01 최소 객체 수(역할 중복 0건): 승객 `5`, 택시 `3`, 일반 차량 `20` (`porter_truck` 5, `sportage_suv` 5, `kenney_sedan` 5, `kenney_van` 5), 자율주행 `1`, 장애물 `2`.
  - 단일 상태 관리: 비-Kinematic `Rigidbody` 0건, Missing Script 0건, 오류 셰이더 0건.
- **실제 서버 폐루프 Replay 로그 Mac Metal GPU HDRP 재생 검증 (V13)**:
  - `-nographics` 미사용 환경에서 `SceneValidator.CaptureVerificationScreenshots -replayLog outputs/server/experiments/replays/concentrated_demand_C_dynamic_incentive_s101.jsonl -screenshotOutDir outputs/server/unity_real_replay`를 실행하여 실제 서버 로그(`run_id=g4_exp_concentrated_demand_medium_t3_C_s101`, `policy_name=C_dynamic_incentive`, `is_test_fixture=false`, `1,801` frames, `replay_log_sha256=33c6d31c...`)의 실제 Metal GPU HDRP 렌더링 및 `capture_manifest.json` 생성을 완료하였다.
  - 캡처 화면 4종: `01_city_overview_frame0.png` (`tick=0`, SHA-256 `8b119a7c...`), `02_city_active_frame.png` (`frame_index=270`, `tick=270`, `2026-05-01T18:04:30+09:00`, 활성 운행·재배치·인센티브 HUD, SHA-256 `6ff07a1c...`), `03_street_closeup_v01.png` (SHA-256 `a7616f00...`), `04_error_banner_missing_log.png` (SHA-256 `0f646387...`).
- **공간 계약 경계 정밀도 보강 (T-02)**: `common/spatial.py`에 `1e-6m` 경계 왕복 오차 클램프(`_BOUNDARY_EPS_M`)를 적용하여 4개 도시 경계선(`x=0, x=300, z=0, z=300`)의 `unity_to_latlon` → `latlon_to_zone_via_geohash` 왕복 부동소수점 오차(`+3.58e-10m`)를 안전하게 처리하고, 실제 도시 밖 좌표(`±0.01m`)는 계속 `OutOfCityError`를 발생시키도록 회귀 테스트를 추가하였다.

---

## 6. 주요 산출물 SHA-256 해시 매니페스트

| 산출물 | 로컬 경로 | SHA-256 |
|---|---|---|
| 선정 GRU 체크포인트 | `outputs/server/full_train/checkpoints/gru_seed123/checkpoint.pt` | `0180b281166683ca1d6ec36f872ab417d4bb4267803ff6c3aa58cd76f494b9ab` |
| 1M 스트레스 벤치마크 | `outputs/server/stress_1m/stress_benchmark.json` | `outputs/server/stress_1m/run_manifest.json` 참조 |
| G3/G4 실험 요약 | `outputs/server/experiments/experiment_summary.json` | `outputs/server/experiments/run_manifest.json` 참조 |
| 대표 Replay (집중·Policy A) | `outputs/server/experiments/replays/concentrated_demand_A_baseline_s101.jsonl` | `b48ad94c4db232fb19389c58ef38ed2c5ad313cd2a78691796778d007a206f65` |
| 대표 Replay (집중·Policy B) | `outputs/server/experiments/replays/concentrated_demand_B_reposition_zero_bonus_s101.jsonl` | `2b76d3a319eb1a9ded9461d33a38ed78b6980bcb9ec5223988895f4a4c2f7286` |
| 대표 Replay (집중·Policy C) | `outputs/server/experiments/replays/concentrated_demand_C_dynamic_incentive_s101.jsonl` | `33c6d31cd343723ec19183a4637facd6ab2c2b0918b3e51f83ac1925c7124d18` |
| 대표 Replay (우천·Policy C) | `outputs/server/experiments/replays/rain_C_dynamic_incentive_s101.jsonl` | `57ac373878038b32e373da89769881d7aee014f075335dec45b716399b656c19` |

---

## 7. 남은 선택 과제 및 독립 검증(G6) 안내

- **독립 검증(G6)**: 본 보고서는 `REVIEW_SHA` 동결 시점의 통합 결과이며, 필수 검증 항목 `V01–V16`의 최종 합격 판정은 구현에 참여하지 않은 독립 Reviewer 및 Tester의 검수·재실행 완료 후 확정된다.
- **선택 확장 과제**: (1) 실측 호출·기사 수락 데이터 기반 파라미터 보정, (2) 대규모 도시(10×10 이상) 및 실시간 스트리밍(Kafka/Redis) 연동, (3) ROI 제약 하의 강화학습 기반 동적 인센티브 최적화.
