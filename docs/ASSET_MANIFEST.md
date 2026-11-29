# Asset Manifest & Restoration Guide

작성일: 2026-11-29 (Asia/Seoul)  
기준 단계: G0 (Wave 0 Foundation) — W3 소유권 이관 대상 문서

이 문서는 `module1_simulation/unity/` 장면을 재현하기 위해 필요한 제공 원본 `.unitypackage` 8개와 추가 확보 일반 차량 차체 2종의 출처, 라이선스, SHA-256 해시, 핵심 프리팹/애니메이션 GUID, 가져오기 순서를 기록한다.

> **원본 보존 규칙**: `Guide/`, `Modeling/`, `Sample/` 디렉터리는 Git 추적에서 제외하며 수정·삭제하지 않는다. 새 Worktree 또는 독립 검증 공간에서는 아래 절차에 따라 프로젝트 루트의 `Modeling/`(또는 공식 배포 패키지)에서 에셋을 복원한다.

---

## 1. Unity Editor 기준 환경

| 항목 | 값 |
|---|---|
| 로컬 확인 Editor 경로 | `/Applications/Unity/Hub/Editor/6000.6.7f1/Unity.app/Contents/MacOS/Unity` |
| 로컬 확인 Editor 버전 | `6000.6.7f1` (macOS arm64, HDRP/Metal) |
| 가이드 명시 버전 | `6000.0.68f1` (High Definition 3D / HDRP) |
| 호환성 정책 | `6000.6.7f1`에서 우선 가져오기·머티리얼·애니메이션을 확인하고, 해결 불가한 HDRP 불일치 시에만 `6000.0.68f1` 별도 프로젝트로 재현한다. |
| G0 Editor 상태 | G0에서는 `.unitypackage` 메타데이터·프리팹 YAML을 직접 검사했으며 Unity Editor 프로세스를 열어두지 않음(종료 상태). W3가 `module1_simulation/unity/` 전체 소유권을 단독으로 인수한다. |

---

## 2. 제공 원본 `.unitypackage` 목록 (8개)

공식 배포 주소(과제 원문 L47): `https://download.codyssey.kr/Kakaomobility.zip`  
재배포 정책: 제공 원본 패키지는 Git에 커밋하지 않고 로컬 `Modeling/`에서 순서대로 가져온다.

| 순서 | 원본 경로 | 크기 (bytes) | SHA-256 | 포함 에셋 수 | 핵심 에셋 경로 및 GUID |
|---:|---|---:|---|---:|---|
| 1 | `Modeling/map/street_main.unitypackage` | `1,009,007,106` | `500d245e5469e4b9993ef77bef5f7676171cb0707b9073001120a5a600e55958` | 645 | `Assets/Map/street_main_1.prefab` (`f8ba4c29a49e99240b25b57f7b21ae0d`), `Assets/00_Model/02_Kakao/02_Model/Kakao_08_PanGyo.fbx` (`89c23ad2d9bf91a408d0eda13a35713b`), `RoadTrafficLight_03.fbx` (`d7e710870aa45e7409cb1b15463fe0af`), `RoadTrafficLight_04.fbx` (`375481d7c09914c49a03ebfec14ab41e`), `Sign_50_01.fbx` (`632c0ce87893cc6419c8b9823629b18d`) |
| 2 | `Modeling/effect/MapSetting_2.unitypackage` | `3,875,989` | `4be005eb3b55f943e7e5030e591ad95a640d49d05a796242f67692d859fb4852` | 3 | `Assets/effect/Kakao_MapSetting.prefab` (`25682507a38774048a7f835dfdca3653`) |
| 3 | `Modeling/object/car_taxi.unitypackage` | `10,386,811` | `60df4cefeb149074d9cc1c9142a83055c0f7b60f627dcd3f52c06842f3fca79d` | 16 | `Assets/object/car_taxi_1.prefab` (`1f12fb69f2953934999501002643d8e8`), `Sonata_Taxi_01.fbx` (`8c91b8463e35f15418044078350a7139`), `Sonata_Taxi_01.controller` (`9076ce5d2d0562b459c3626008fd853f`) |
| 4 | `Modeling/object/obs_car_1.unitypackage` | `4,341,814` | `30699e7aa2d0a5cf489491d316dd2e674f809fb2df473ee01b1dbb47bf1fd447` | 14 | `Assets/object/obs_car_1.prefab` (`ad7918253be5c7c46a19aeab2a6c9f73`), `Porter_01.fbx` (`28478760f9cb7d242876dde7f6967c6b`), `Porter_01.controller` (`781d8847c2d39784ab902ff6a414e763`) |
| 5 | `Modeling/object/obs_car_2.unitypackage` | `40,838,836` | `509c02e03563759344efe1f5c86e7b5bda0971f9e5c431ad94f9c3b3f78c3fbd` | 16 | `Assets/object/obs_car_2.prefab` (`de1bb4c23250d9248824c4c279a07413`), `Sportage_01.fbx` (`cd2a4143a5700da47aab31b5e28009bf`), `Sportage_01.controller` (`c0ded67ef8f23674bb5ada4e43824b1f`) |
| 6 | `Modeling/object/obs_kickboard.unitypackage` | `81,270,883` | `5aaeaa7636537c5395f4b7023aa63039662470c0909f5dfdd891184f412482f3` | 19 | `Assets/object/obs_kickboard_q.prefab` (`49132ce036e1f614e8009952841a95c4`), `Electric_Kickboard_Boy_01.fbx` (`e010a45925aa5974e8d18571ffae9c8a`), `Electric_Kickboard_Boy_01.controller` (`c689b8f5e3e4cac46acd4ced7e09cfa8`) |
| 7 | `Modeling/animation/carwheel_move.unitypackage` | `1,468` | `76c4e58813090d987518854d6b02e87e6c334756a45a9723055c5f17e61ddbcd` | 1 | `Assets/animation/carwheel_move_1.anim` (`2b39acbfb613f9b41bab7d68e24a09a4`) |
| 8 | `Modeling/animation/kickboard_fall.unitypackage` | `42,297` | `c4e41c2c2e9ae0efb4258f0a60e32bc62c2cef6aaad1bcce61ba1048333baaaf` | 1 | `Assets/animation/kickboard_fall_1.anim` (`2654097b58c7715458d0fc4113626fb4`) |

### `street_main_1.prefab` 좌표계 조사 요약 (G0)

- 프리팹 로컬 좌표 범위: `X ∈ [-506.50, 377.14]`, `Y ∈ [-18.23, 59.40]`, `Z ∈ [-430.99, 422.27]` (1 Unity unit = 1m).
- 밀집 도로·신호 구간 분포(10%~90% 분위): `X ∈ [-274.2, 11.6]`, `Z ∈ [-171.7, 48.6]`, `TrafficLight` 트랜스폼 63개 확인.
- `configs/city.yaml`에서 논리 3×3 도시 영역은 `X ∈ [0.0, 300.0]`, `Z ∈ [0.0, 300.0]`(블록 1개 100m × 100m)로 고정하고, Unity 배치 시 `street_main_1.prefab`의 루트 오프셋을 `prefab_offset_m: [250.0, 0.0, 200.0]`로 두어 도로 영역을 정렬한다.

---

## 3. 추가 일반 차량 차체 2종 확보 및 복원 계획 (V01 / V02)

필수 객체 요구사항(원문 L115, V01)은 **일반 차량 4종 각 5대(총 20대)**다. 제공 원본에는 일반 차량 차체 2종(`Porter_01`, `Sportage_01`)만 있으므로 서로 다른 실루엣의 차체 2종을 추가한다. 동일 차체의 색상만 바꾼 변형은 다른 차종으로 집계하지 않는다.

| 역할 / 차체 ID | 출처 | 라이선스 | 모델 파일(목표) | 수량 | Unity 배치 경로 (W3 확정) |
|---|---|---|---|---:|---|
| `porter_truck` | 제공 원본 (`obs_car_1`) | 교육 제공 원본 | `Porter_01.fbx` | 5 | `Assets/object/obs_car_1.prefab` |
| `sportage_suv` | 제공 원본 (`obs_car_2`) | 교육 제공 원본 | `Sportage_01.fbx` | 5 | `Assets/object/obs_car_2.prefab` |
| `kenney_sedan` | Kenney Car Kit (`https://kenney.nl/assets/car-kit`) | CC0 1.0 Universal (Public Domain) | `Models/FBX format/sedan.fbx` | 5 | `Assets/ThirdParty/KenneyCarKit/Prefabs/KenneySedan.prefab` |
| `kenney_van` | Kenney Car Kit (`https://kenney.nl/assets/car-kit`) | CC0 1.0 Universal (Public Domain) | `Models/FBX format/van.fbx` | 5 | `Assets/ThirdParty/KenneyCarKit/Prefabs/KenneyVan.prefab` |

### 추가 2종 복원·검증 절차 (W3 수행 및 해시 갱신)

1. `https://kenney.nl/assets/car-kit`에서 `kenney_car-kit.zip`을 내려받아 `LICENSE.txt`(CC0 1.0)를 확인하고 ZIP 및 선택한 `sedan.fbx`, `van.fbx`의 SHA-256 해시를 본 문서의 아래 표에 기록한다.
2. FBX 임포트 후 스케일(길이 약 4.2~4.8m, `Sonata_Taxi_01`·`Sportage_01`과 일관된 실제 미터 단위)과 전방 축(`+Z` forward, `+Y` up)을 확인한다.
3. HDRP Lit 머티리얼로 변환해 분홍색(Missing/Incompatible Shader)이 없음을 확인하고, 프리팹과 `.meta`(GUID)를 `module1_simulation/unity/Assets/ThirdParty/KenneyCarKit/`에 고정한다.
4. 오프라인 환경으로 외부 다운로드가 불가한 경우에만, W3가 서로 다른 기하 구조(세단형 3-box vs 박스형 밴/미니버스)의 고유 메쉬 2종을 CC0/자체 제작 에셋으로 생성해 동일 경로·해시·GUID를 본 문서에 기록하고 Coordinator 승인을 받는다.

| 추가 에셋 파일 | 출처 / 라이선스 | SHA-256 (W3 복원 완료) | Unity GUID (W3 복원 완료) | 스케일 / 전방 축 |
|---|---|---|---|---|
| `sedan.fbx` (`kenney_sedan`) | Kenney Car Kit 3.1 (`https://kenney.nl/assets/car-kit`, `kenney_car-kit.zip` SHA-256 `fac7dacac5c7874348cf19729af3ef205f3d366493edaf0a827d93f4fdf3d0c4`) / CC0 1.0 (`License.txt` SHA-256 `c33b7f6453d134deae7b1b8493717d9ccfa754c25ab97f6de89b88f8fda19b00`) | `0affa82e6b09440844b2d69dfccfa1ec962e5915b08c2740efe9abe3964ac579` | FBX: `f608e841a5da44e41b977d2d77ad3306` / Prefab (`KenneySedan.prefab`): `f855787820e104363b778c7fd3ae465e` | `scaleFactor=1.706`, 최종 `(2.56m, 2.22m, 4.35m)`, `+Z` 전방 / `+Y` 상방, `HDRP/Lit` (`KenneyCarKit_HDRP.mat` + `colormap.png` SHA-256 `f3622a03a20c6696065cae9cbe391351be873508af190c2ebd1d420c055787a5`) |
| `van.fbx` (`kenney_van`) | Kenney Car Kit 3.1 / CC0 1.0 | `0717a81e7770300e96faa0a52910bea287f591ec8d0b956667f74819c5df0bbb` | FBX: `fe61426c6e9504f9785560fe55f717cd` / Prefab (`KenneyVan.prefab`): `9dd6adae2212d4c52990700ccf09d0f3` | `scaleFactor=1.691`, 최종 `(2.54m, 2.28m, 4.65m)`, `+Z` 전방 / `+Y` 상방, `HDRP/Lit` (`KenneyCarKit_HDRP.mat`) |

### W3 HDRP 검증 결과 (2026-11-29)

- **HDRP 파이프라인**: `com.unity.render-pipelines.high-definition` `17.6.0`, `com.unity.ugui` `2.6.0`, `PlayerSettings.colorSpace = Linear`, `Assets/Settings/HDRenderPipelineAsset.asset` (GUID `3213acf450a9846e39bb49f05cd813f1`).
- **제공 원본 `.unitypackage` 8개 호환성**: Unity `6000.6.7f1` HDRP에서 전 패키지 임포트, `HDRP/Lit` 셰이더, `carwheel_move_1.anim`·`kickboard_fall_1.anim` 및 `street_main_1.prefab` (`missingScripts=0`, `renderers=6802`) 정상 확인. (`obs_car_1`/`obs_car_2`는 FBX `-90° X` 로컬 회전을 유지해 도로면에 수직 정렬.)
- **자동 검증 (`SceneValidator.ValidateAll`)**: `error_count=0`, 승객 `5` · 택시 `3` · 일반차량 `20` (`porter_truck` 5, `sportage_suv` 5, `kenney_sedan` 5, `kenney_van` 5) · 자율주행 `1` · 장애물 `2`, 역할 중복 0건, 비-Kinematic `Rigidbody` 0건, 누락 스크립트/오류 셰이더 0건.

---

## 4. 필수 객체 수 및 역할 비중복 규칙 (V01)

| 역할 | 필수 수량 | 사용 프리팹 / 외형 | 중복 집계 금지 규칙 |
|---|---:|---|---|
| 택시 (`taxi`) | 3 | `Assets/object/car_taxi_1.prefab` (`Sonata_Taxi_01`) | 일반 차량·자율주행 차량과 별도 집계 |
| 일반 차량 (`general`) | 20 (4종 × 5) | `porter_truck`×5, `sportage_suv`×5, `kenney_sedan`×5, `kenney_van`×5 | 색상 변형 중복 금지, 자율주행 차량 제외 |
| 자율주행 역할 (`autonomous`) | 1 | `obs_car_2` 외형 재사용 + 별도 `Autonomous` 태그/표식 | 일반 차량 20대·택시 3대에 포함하지 않음 |
| 승객 (`passenger`) | 5 | Unity 단순 도형(Capsule + 상태 색상 머티리얼) | 전체 호출 큐 수와 화면 객체 풀(5명) 구분 표시 |
| 장애물 (`obstacle`) | 2 | `obs_kickboard_q.prefab` 1개 + 도로 콘/바리케이드(`Con_01_01.prefab` 등) 1개 | 정적/점유 장애물로 도로 에지에 고정 |

---

## 5. 새 작업 공간 / 검증 공간 복원 순서

1. Unity 6000.6.7f1로 `module1_simulation/unity/` HDRP 프로젝트를 연다(동시에 두 프로세스에서 열지 않는다).
2. 위 2절의 순서 1→8대로 `Modeling/`의 `.unitypackage` 8개를 임포트한다(기존 `.meta` GUID 보존).
3. 위 3절의 절차대로 추가 차체 2종과 HDRP 머티리얼을 복원한다.
4. `Assets/Scenes/TaxiCity.unity`를 열고 W3가 제공하는 자동 참조/객체 수 검사 스크립트로 Missing Script / Missing Reference 0건 및 V01 객체 수를 확인한다.
5. 작업 완료 후 Unity Editor를 완전히 종료해 잠금 파일을 남기지 않는다.
