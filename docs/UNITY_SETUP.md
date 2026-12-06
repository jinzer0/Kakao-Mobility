# Unity 3D Setup, Asset Restoration & Replay Guide

작성일: 2026-12-07 (Asia/Seoul)  
기준 환경: macOS (arm64), Unity Editor `6000.6.7f1` (HDRP `17.6.0`, uGUI `2.6.0`, Linear Color Space)

---

## 0. 1분 Mac Unity Play 실행 가이드 (10-Taxi Policy D v2 라이브 데모)

`TaxiCity.unity`는 정적 V01 씬 무결성(`taxis=3, passengers=5, general=20, autonomous=1, obstacles=2`)을 유지하면서, Play 시 `outputs/unity_demo_10taxis/demo_catalog.json`을 자동 로드하여 **10대 택시 + 확장 승객 풀(최대 60)** 을 런타임에 동적 생성합니다.

1. **재생 로그 준비 (최초 1회)**
   - **로컬 스모크 (합성 수요, Mac 단독)**:
     ```bash
     PYTHONPATH=. .venv/bin/python -m scripts.generate_unity_demo_replays --duration-s 300 --num-taxis 10 --seed 101
     ```
   - **실제 NYC TLC 2025 30분 리플레이 (GPU 서버 생성 후 로컬로 rsync — `.env` 설정 활용)**:
     ```bash
     # 로컬 .env 로드 (cp .env.example .env 후 경로 기입)
     source .env

     # 원격 GPU 서버에서 실행
     ssh "$GPU_SERVER_HOST" "cd \"$REMOTE_REPO_DIR\" && PYTHONPATH=. .venv/bin/python -m scripts.generate_unity_demo_replays \
       --checkpoint-dir outputs/nyc_real/full_train/checkpoints/gru_seed456 \
       --rl-checkpoint-dir outputs/nyc_real/rl_value_v2 \
       --nyc-data-dir outputs/nyc_real/full_data \
       --output-dir outputs/unity_demo_10taxis \
       --num-taxis 10 --duration-s 1800 --seed 101"

     # 로컬에서 결과 동기화
     rsync -avz "$GPU_SERVER_HOST:$REMOTE_REPO_DIR/outputs/unity_demo_10taxis/" \
       "$LOCAL_REPO_DIR/outputs/unity_demo_10taxis/"
     ```
2. **Unity 열기 & Play**
   - Unity Hub에서 `module1_simulation/unity` 프로젝트를 Unity `6000.6.7f1`로 엽니다(열기 전 `Temp/UnityLockfile` 부재 확인, batchmode 작업과 동시 실행 금지).
   - Project 창에서 `Assets/Scenes/TaxiCity.unity`를 열고 상단 **Play ▶** 버튼을 누릅니다.
   - 기본값으로 **`Concentrated Peak` + `Policy D (RL v2)` (10 taxis)** 가 자동 재생됩니다.
3. **Play 모드 실시간 조작**
   - **우측 하단 스위처**: `Policy D (RL v2)` / `Policy C (Incentive)` / `Policy A (Baseline)` 및 `Concentrated Peak` / `Normal` / `Rain` / `Obstacle` 원클릭 전환
   - **카메라 뷰**: `Cam: Overview` (3×3 전체 조감), `Cam: Follow Taxi` (활성 택시 추적, 재클릭 시 다음 택시 순환), `Cam: Street` (교차로 근접 뷰)
   - **재생 제어**: `Play / Pause`, `< Prev` / `Next >`, 배속(`1x`, `2x`, `5x`, `10x`), 타임라인 스크럽 슬라이더
   - **택시 루프 비콘 색상**: `Green = Idle`, `Amber = ToPickup`, `Blue = Occupied`, `Magenta = Repositioning`
4. **종료 시**: Play 중지 후 Unity Editor를 깔끔히 종료합니다.

---

## 1. 디렉터리 구조 및 Git 추적 정책

- `module1_simulation/unity/`가 Unity HDRP 프로젝트 루트다.
- Git에는 장면(`Assets/Scenes/TaxiCity.unity`), C# 스크립트(`Assets/Scripts/**`, `Assets/Editor/**`), 커스텀 프리팹·머티리얼(`Assets/Materials/**`, `Assets/Settings/**`), CC0 추가 차체(`Assets/ThirdParty/KenneyCarKit/**`), `Packages/`, `ProjectSettings/`, `.meta` 파일만 커밋한다.
- 대용량 제공 패키지 원본(`Modeling/*.unitypackage`)과 추출 폴더(`Assets/00_Model/`, `Assets/Map/`, `Assets/animation/`, `Assets/effect/`, `Assets/object/`) 및 Unity 캐시(`Library/`, `Temp/`, `Logs/`, `UserSettings/`)는 `.gitignore`로 제외된다.

---

## 2. 새 작업 공간 / 독립 검증(Tester) 복원 절차

새 Worktree 또는 클론 직후에는 제공된 8개 `.unitypackage`를 순서대로 복원해야 `TaxiCity.unity`의 참조가 모두 연결된다.

### 방법 A: 원클릭 에디터 스크립트 복원 (권장)

```bash
/Applications/Unity/Hub/Editor/6000.6.7f1/Unity.app/Contents/MacOS/Unity \
  -batchmode -nographics -quit \
  -projectPath "$(pwd)/module1_simulation/unity" \
  -executeMethod KakaoMobility.Editor.AssetRestorer.RestoreAllPackages \
  -logFile /tmp/unity_restore.log
```

`AssetRestorer.RestoreAllPackages`는 [ASSET_MANIFEST.md](ASSET_MANIFEST.md)에 정의된 순서 `1 → 8`대로 저장소 루트 `Modeling/`(또는 `-modelingDir <경로>`, 환경변수 `KAKAO_MOBILITY_MODELING_DIR`)에서 `.unitypackage` 8개를 임포트한 뒤 HDRP 설정과 `KenneyCarKit` 프리팹을 검증한다.

### 방법 B: 순차 CLI 임포트

```bash
PROJECT_PATH="$(pwd)/module1_simulation/unity"
MODELING_ROOT="${KAKAO_MOBILITY_MODELING_DIR:-$(pwd)/Modeling}"
UNITY_BIN="/Applications/Unity/Hub/Editor/6000.6.7f1/Unity.app/Contents/MacOS/Unity"

for pkg in \
  "$MODELING_ROOT/map/street_main.unitypackage" \
  "$MODELING_ROOT/effect/MapSetting_2.unitypackage" \
  "$MODELING_ROOT/object/car_taxi.unitypackage" \
  "$MODELING_ROOT/object/obs_car_1.unitypackage" \
  "$MODELING_ROOT/object/obs_car_2.unitypackage" \
  "$MODELING_ROOT/object/obs_kickboard.unitypackage" \
  "$MODELING_ROOT/animation/carwheel_move.unitypackage" \
  "$MODELING_ROOT/animation/kickboard_fall.unitypackage"
do
  "$UNITY_BIN" -batchmode -nographics -quit -projectPath "$PROJECT_PATH" -importPackage "$pkg"
done
```

---

## 3. 자동 검증 및 Mac HDRP 스크린샷 재현

> **중요**: 동시에 두 Unity 프로세스에서 같은 `module1_simulation/unity/` 프로젝트를 열지 않는다. 작업 완료 후 Unity Editor를 반드시 종료한다.

### 3.1 장면·객체 수·참조·재생 계약 자동 검증 (Exit 0 확인)

```bash
/Applications/Unity/Hub/Editor/6000.6.7f1/Unity.app/Contents/MacOS/Unity \
  -batchmode -nographics -quit \
  -projectPath "$(pwd)/module1_simulation/unity" \
  -executeMethod KakaoMobility.Editor.SceneValidator.ValidateAll \
  -logFile /tmp/unity_validate.log
```

검증 항목:
- **V01 최소 객체 수 (역할 중복 0건)**: 승객 `5`, 택시 `3`, 일반 차량 `20` (`porter_truck` 5, `sportage_suv` 5, `kenney_sedan` 5, `kenney_van` 5), 자율주행 `1` (`av_01`), 장애물 `2` (`obs_01`, `obs_02`).
- **단일 상태 관리**: 비-Kinematic `Rigidbody` 0건.
- **참조 무결성**: Missing Script 0건, Null Material / `Hidden/InternalErrorShader` 0건.
- **재생 계약 (`ReplayLoader`)**: `tests/contracts/fixtures/replay_sample.jsonl` 정상 파싱 + 누락 파일 / `schema_version` 불일치 / `city_config_hash` 불일치 / 손상 JSON / 역순·중복 로그 오류 거부 및 정렬·중복 제거 모드 검증.
- 결과 리포트 저장 위치: `outputs/w3/validation/scene_validation_report.json`.

### 3.2 실제 Mac Metal GPU HDRP 화면 캡처 (`-nographics` 미사용)

```bash
/Applications/Unity/Hub/Editor/6000.6.7f1/Unity.app/Contents/MacOS/Unity \
  -batchmode -quit \
  -projectPath "$(pwd)/module1_simulation/unity" \
  -executeMethod KakaoMobility.Editor.SceneValidator.CaptureVerificationScreenshots \
  -replayLog "<재생_JSONL_경로>" \
  -screenshotOutDir "outputs/w3/real_replay_verify" \
  -logFile /tmp/unity_screenshots.log
```

`-replayLog`·`-screenshotOutDir`를 생략하면 기본값(`tests/contracts/fixtures/replay_sample.jsonl`, `outputs/w3/hdrp_verify_001/`)을 사용한다. 출력 디렉터리에는 PNG 4장(`01_city_overview_frame0.png`, `02_city_active_frame.png`, `03_street_closeup_v01.png`, `04_error_banner_missing_log.png`)과 로그·프레임 SHA-256을 기록한 `capture_manifest.json`이 저장된다.

---

## 4. `common.replay` JSONL 로그 재생 및 HUD

1. `Assets/Scenes/TaxiCity.unity`의 `SimulationManager` → `ReplayController` 컴포넌트가 로그를 읽는다.
2. 실행 인자 `-replayLog <절대/상대경로>`가 없으면 `../../outputs/unity_demo_10taxis/demo_catalog.json`을 우선 자동 로드해 기본 데모(`concentrated_demand` + `D_rl_value_dispatch`, 10대)를 재생하며, 카탈로그가 없을 때는 `../../tests/contracts/fixtures/replay_sample.jsonl`(`[TEST FIXTURE]`)로 폴백한다.
3. **HUD 표시 항목**:
   - 상단 바: 모드(`[TEST FIXTURE]`/`[ENGINE LOG]`), 시나리오·정책명, `run_id`, Asia/Seoul 타임스탬프, `tick`
   - 좌측 패널: 택시 상태별 대수(`Idle`/`Pickup`/`Occ`/`Repo`) 및 비콘 범례, 일반 차량(`20`), 자율주행(`1`), 동적 승객 마커(`visible/pool`), 대기/배차/탑승/큐 수, 누적 완료·취소 호출 수, 평균 대기시간, 인센티브 지출·잔여 예산, 최근 인센티브 이벤트 이력
   - 우측 상단 3×3 매트릭스: `(0,0)`..`(2,2)` 구역별 `D_30m`, `S_30m`, `Idle`, `Pressure`, `Bonus` 히트맵
   - 우측 하단 스위처 패널: `Policy D (RL v2)` / `Policy C` / `Policy A` 버튼, 시나리오(`Concentrated Peak` / `Normal` / `Rain` / `Obstacle`) 버튼, 카메라 뷰(`Overview` / `Follow Taxi` / `Street`) 버튼, 카탈로그 요약 KPI
   - 하단 제어 바: `Play / Pause`, `< Prev`, `Next >`, 배속(`1x`, `2x`, `5x`, `10x`), 뷰 전환 버튼, 타임라인 슬라이더
4. **오류 처리**: 파일 미존재, `schema_version` 불일치, `city_config_hash` 불일치, 손상된 JSON 라인, 엄격 모드의 역순/중복 프레임 시 성공 화면 대신 상단 적색 `REPLAY ERROR` 배지와 오류 메시지를 명시적으로 출력한다.
