# 택시 배차·재배치·수요예측 오픈소스 모델 조사

> 조사일: 2026-12-05. 모든 GitHub 저장소는 이 날짜에 GitHub REST API(`/repos/{owner}/{repo}`)로 존재·스타·라이선스·최근 push를 확인했다 (79/79 존재). 스타 수는 조사 시점 값이다.
> Hugging Face 항목은 HF Hub API(`/api/models|datasets|spaces?search=`) 검색 결과에서 확인했다.
> **라이선스 `none`** 은 LICENSE 파일이 없다는 뜻이다. 이 경우 코드 복사·재배포 권리가 없으므로 **알고리즘 참고용으로만** 써야 한다.

## 0. 요약 (결론 먼저)

1. **"택시 배차용 사전학습 RL 모델"을 Hugging Face에서 내려받아 바로 쓰는 생태계는 사실상 없다.** HF의 `taxi` 검색 결과 중 RL 모델은 `coding-kelps/dqn-taxi-v3`, `Vladprime/q-learning-Taxi-v3` 같은 Gym `Taxi-v3` 장난감 에이전트뿐이다. 배차 정책은 도시·구역·수요 분포에 종속적이어서, 논문 코드 + 시뮬레이터를 받아 **자기 데이터로 재학습**하는 것이 표준이다.
2. 현재 레포의 Policy D v2(이분 매칭 + SMDP TD(0) 구역 가치)는 **KDD Cup 2020 DiDi RL 트랙 1위 해법과 구조가 거의 같다** (`maybeluo/KDDCup2020-RL-1st-solution`: top-K 이분그래프 → 헝가리안 매칭 → TD(0) 상태가치 갱신). 방향은 업계·대회 표준과 맞다.
3. 레포에 가장 이득이 큰 외부 아이디어 3가지:
   - **재배치(reposition)**: GNN-RL + 최소비용흐름 LP (`DanieleGammelli/gnn-rl-for-amod`, MIT) → 현재 `Hold_i` 게이팅을 "목표 차량분포 + LP 리밸런싱"으로 대체/보강.
   - **불확실성 기반 게이팅**: 확률적 예측 (`wenhaomin/DiffSTG` MIT, `ermongroup/CSDI` MIT, 또는 Chronos-2 분위 예측) → 런북의 다음 과제인 conformal/quantile gating에 직접 대응. `unannounced_event` P99 약점 개선 후보.
   - **예측 베이스라인 강화**: `GestaltCogTeam/BasicTS`(Apache-2.0), `TorchSpatiotemporal/tsl`(MIT)로 GRU 대비 STGCN/AGCRN/STAEformer를 같은 분할에서 비교. 단, 3×3=9개 노드에선 그래프 모델 이득이 작을 가능성이 높다.

---

## 1. 강화학습 배차 (주문-차량 매칭, 가치함수 계열)

| 저장소 | 방법 | 라이선스 | ★ / 최근 push | 데이터 | 레포 적합도 |
|---|---|---|---|---|---|
| [maybeluo/KDDCup2020-RL-1st-solution](https://github.com/maybeluo/KDDCup2020-RL-1st-solution) | top-K 이분그래프 + 헝가리안 + **TD(0) 상태가치** | none | 63 / 2020-08 | DiDi KDD Cup 2020 | ★★★ Policy D v2와 동형. 비교 기준선으로 이상적 (참고용) |
| [dingyuan-shi/KDDCup-2020-RL-Track-Champion-Code](https://github.com/dingyuan-shi/KDDCup-2020-RL-Track-Champion-Code) | 같은 팀 챔피언 코드 + 대회 설명 | none | 9 / 2022-04 | DiDi | ★★ 대회 환경 명세 참고 |
| [callmespring/MDPOD](https://github.com/callmespring/MDPOD) | Xu et al. KDD'18 "Learning and Planning": 과거 데이터 TD 정책평가 → 가치 보정 매칭 | none | 22 / 2024-03 | 합성 시장 | ★★★ DiDi 원조 MDP 배차의 깔끔한 재현. Policy D의 이론적 근거 |
| [dingyuan-shi/Learning-To-Dispatch](https://github.com/dingyuan-shi/Learning-To-Dispatch) | 조합최적화 + RL (LTA, TKDE'22), 베이스라인 다수 포함 | none | 26 / 2022-04 | DiDi | ★★ 베이스라인 모음으로 유용 |
| [szlhl1040/Vehicles-Dispatch-Simulator](https://github.com/szlhl1040/Vehicles-Dispatch-Simulator) | 컨텍스트 인지 DRL 배차 (COX, T-ITS'22) + 시뮬레이터 | MIT | 77 / 2023-08 | 도시 택시 | ★★ MIT라 코드 차용 가능 |
| [RS2002/OSPO](https://github.com/RS2002/OSPO) | MARL One-Step Policy Optimization 주문 배차 (NeurIPS 2026) | none | 10 / 2026-09 | 대규모 합승 | ★★ 최신. 참고용 |
| [UMich-ML-Group/RL-Ridesharing](https://github.com/UMich-ML-Group/RL-Ridesharing) | MARL 배차 (수업 프로젝트) | none | 50 / 2020-05 | 그리드 | ★ 교육용 |

## 2. 다중에이전트 RL 재배치 / 플릿 관리

| 저장소 | 방법 | 라이선스 | ★ / 최근 push | 레포 적합도 |
|---|---|---|---|---|
| [illidanlab/Simulator](https://github.com/illidanlab/Simulator) | cA2C / cDQN (Lin et al. KDD'18, DiDi) 그리드 플릿관리 | GPL-3.0 | 219 / 2019-07 | ★★ 그리드 재배치 원조. Python 2, GPL이라 차용 시 전염성 주의 |
| [Jinjiarui/CoRide](https://github.com/Jinjiarui/CoRide) | 배차+플릿관리 계층형 MARL (CIKM'19, DiDi) | Apache-2.0 | 65 / 2025-08 | ★★ 배차·재배치 공동 최적화 구조 참고 |
| [mingyxu/MAMR](https://github.com/mingyxu/MAMR) | 매칭+재배치 통합 MARL | none | 25 / 2022-09 | ★★ DiDi 데이터 사용 |
| [juhyeonkim95/TaxiSimulatorOnGraph](https://github.com/juhyeonkim95/TaxiSimulatorOnGraph) | 도로망 그래프 GNN + MARL (ITSC'21, 서울 도로망) | MIT | 39 / 2022-04 | ★★ 한국 연구진, DGL+OSMnx |
| [Haoyang-Chen/i-Rebalance](https://github.com/Haoyang-Chen/i-Rebalance) | 기사 선호를 반영한 순차 재배치 DRL | MIT | 8 / 2026-08 | ★★ 인센티브·기사 수락 모델과 연결 가능 |
| [marco-yue/T-ITS2021-Repositioning](https://github.com/marco-yue/T-ITS2021-Repositioning) | 다중에이전트 MDP 택시 재배치 | none | 3 / 2020-10 | ★ |

## 3. 그래프 RL 기반 AMoD 리밸런싱 (구역 단위 재배치에 가장 잘 맞는 계열)

| 저장소 | 방법 | 라이선스 | ★ / 최근 push | 레포 적합도 |
|---|---|---|---|---|
| [DanieleGammelli/gnn-rl-for-amod](https://github.com/DanieleGammelli/gnn-rl-for-amod) | **A2C-GNN이 목표 차량분포 출력 → 최소비용흐름 LP로 리밸런싱** | MIT | 84 / 2021-04 | ★★★ 구역 그래프(9노드)에 그대로 맞는 구조. CPLEX 의존 → `scipy.optimize.linprog`/OR-Tools로 대체 필요 |
| [DanieleGammelli/graph-meta-rl-for-amod](https://github.com/DanieleGammelli/graph-meta-rl-for-amod) | 도시 간 전이 가능한 메타 RL | MIT | 16 / 2022-03 | ★★ |
| [StanfordASL/graph-rl-for-eamod](https://github.com/StanfordASL/graph-rl-for-eamod) | 전기 AMoD 실시간 제어 (Gurobi) | MIT | 11 / 2024-06 | ★ EV 확장 시 |
| [amodeus-science/amodeus](https://github.com/amodeus-science/amodeus) | AMoD 시뮬레이션 (MATSim 기반, Java) | GPL-2.0 | 51 / 2024-10 | ★ |
| [StanfordASL/matsim-AMoD](https://github.com/StanfordASL/matsim-AMoD) | MATSim DVRP 리밸런싱 포크 | GPL-2.0 | 14 / 2022-01 | ★ |

## 4. 합승(Ride-pooling) 배차 / 근사 동적계획

| 저장소 | 방법 | 라이선스 | ★ / 최근 push | 레포 적합도 |
|---|---|---|---|---|
| [sanketkshah/NeurADP-for-Ride-Pooling](https://github.com/sanketkshah/NeurADP-for-Ride-Pooling) | 신경망 가치함수 ADP + ILP 매칭 (AAAI'20) | none | 36 / 2021-06 | ★★ "가치함수 + 매칭"이라는 점에서 Policy D와 철학 동일 |
| [marina-haliem/Dynamic-RideSharing-Pooling-Simulator](https://github.com/marina-haliem/Dynamic-RideSharing-Pooling-Simulator) | DeepPool 계열 DQN 매칭·가격·배차 (NYC 택시) | MIT | 41 / 2023-11 | ★★ NYC 데이터 사용 |
| [marina-haliem/AdaPool](https://github.com/marina-haliem/AdaPool) / [RS_Pricing](https://github.com/marina-haliem/RS_Pricing) | 적응형 합승 DQN / 가격 결합 | none | 4 / 2 | ★ |
| [Leot6/AMoD2](https://github.com/Leot6/AMoD2) | 고용량 합승 시뮬레이터 + 배차 알고리즘 3종 (C++) | MIT | 18 / 2022-01 | ★ |
| [umnilab/RL_pricing](https://github.com/umnilab/RL_pricing) | 동적 가격 RL | none | 5 / 2024-12 | ★ 인센티브/가격 연구 시 |

## 5. 시뮬레이터 · 벤치마크 · 서베이

| 저장소 | 내용 | 라이선스 | ★ / 최근 push |
|---|---|---|---|
| [TUM-VT/FleetPy](https://github.com/TUM-VT/FleetPy) | 가장 활발한 MoD 플릿 시뮬레이터 (배차·재배치·충전, SUMO/MATSim 연동) | MIT | 124 / 2026-12 |
| [RS2002/RideGym](https://github.com/RS2002/RideGym) | 대규모 합승·배차 Gym 유사 인터페이스 (`pip install ride-gym`, README상 KDD 2027) | NOASSERTION | 5 / 2026-11 |
| [tommaso-schettini/openhail](https://github.com/tommaso-schettini/openhail) | RL 연구용 라이드헤일링 시뮬레이터 | MIT | 1 / 2026-09 |
| [emliang/RL-for-Transportation](https://github.com/emliang/RL-for-Transportation) | 배차·재배치 RL 논문 목록 (문제 정식화 요약 포함) | MIT | 110 / 2021-10 |
| [thu-ml/tianshou](https://github.com/thu-ml/tianshou) / [DLR-RM/stable-baselines3](https://github.com/DLR-RM/stable-baselines3) | 범용 PyTorch RL 라이브러리 (PPO/SAC/DQN) | MIT | 11,062 / 14,107 |

> 현재 레포는 자체 `TrafficWorld`가 단일 진실원천이라는 불변식이 있으므로, 외부 시뮬레이터는 **정책 아이디어 검증·크로스체크용**이지 교체 대상이 아니다.

## 6. 수요 예측 — RNN / LSTM / GRU / CNN

| 저장소 | 방법 | 라이선스 | ★ / 최근 push | 데이터 |
|---|---|---|---|---|
| [topazape/ST-ResNet](https://github.com/topazape/ST-ResNet) | ST-ResNet (근접·주기·추세 잔차 CNN) | Unlicense | 50 / 2022-11 | TaxiBJ |
| [liulingbo918/CSTN](https://github.com/liulingbo918/CSTN) | 택시 OD 수요 예측 (ConvLSTM 계열) | none | 54 / 2020-07 | NYC 택시 |
| [Tinsae/Yellow-Taxi-Demand-Prediction](https://github.com/Tinsae/Yellow-Taxi-Demand-Prediction) | LSTM 맨해튼 위치별 수요 | none | 15 / 2021-03 | **NYC Yellow (맨해튼)** |
| [NDavisK/Grids-versus-Graphs](https://github.com/NDavisK/Grids-versus-Graphs) | 그리드 vs 그래프 LSTM 비교 | none | 9 / 2020-04 | NYC |
| [LevinJ/Supply-demand-forecasting](https://github.com/LevinJ/Supply-demand-forecasting) | 수급 격차 예측 (DiDi 대회) | MIT | 79 / 2018-04 | DiDi |

## 7. 수요 예측 — 그래프 / Transformer / 파운데이션 모델

| 저장소 | 방법 | 라이선스 | ★ / 최근 push |
|---|---|---|---|
| [GestaltCogTeam/BasicTS](https://github.com/GestaltCogTeam/BasicTS) | **공정 비교 벤치마크 툴킷** (STGCN/GWNet/AGCRN/STAEformer 등 일괄) | Apache-2.0 | 1,847 / 2026-11 |
| [LibCity/Bigscity-LibCity](https://github.com/LibCity/Bigscity-LibCity) | 도시 시공간 라이브러리 (NYC 택시 데이터셋 포함) | Apache-2.0 | 1,178 / 2024-12 |
| [TorchSpatiotemporal/tsl](https://github.com/TorchSpatiotemporal/tsl) | PyTorch 시공간 라이브러리 | MIT | 395 / 2026-11 |
| [underdoc-wang/ST-MGCN](https://github.com/underdoc-wang/ST-MGCN) | 다중그래프 GCN 라이드헤일링 수요 (AAAI'19, DiDi) | MIT | 99 / 2021-05 |
| [liyaguang/DCRNN](https://github.com/liyaguang/DCRNN) / [chnsh/DCRNN_PyTorch](https://github.com/chnsh/DCRNN_PyTorch) | 확산 합성곱 + GRU | MIT | 1,461 / 559 |
| [nnzhan/Graph-WaveNet](https://github.com/nnzhan/Graph-WaveNet) | 적응형 인접행렬 + dilated TCN | MIT | 830 |
| [hazdzz/stgcn](https://github.com/hazdzz/stgcn) | STGCN PyTorch | LGPL-2.1 | 706 |
| [LeiBAI/AGCRN](https://github.com/LeiBAI/AGCRN) | 적응형 그래프 GRU | MIT | 446 |
| [zhengchuanpan/GMAN](https://github.com/zhengchuanpan/GMAN) | 그래프 다중 어텐션 | Apache-2.0 | 542 |
| [BUAABIGSCity/PDFormer](https://github.com/BUAABIGSCity/PDFormer) | 전파지연 인지 Transformer (NYC 택시 실험 포함) | MIT | 306 |
| [XDZhelheim/STAEformer](https://github.com/XDZhelheim/STAEformer) | 적응 임베딩 Vanilla Transformer | none | 250 |
| [panzheyi/ST-MetaNet](https://github.com/panzheyi/ST-MetaNet) | 메타러닝 도시 교통 예측 | MIT | 215 |
| [thuml/Time-Series-Library](https://github.com/thuml/Time-Series-Library) | Informer/Autoformer/PatchTST/iTransformer 등 통합 | MIT | 13,151 |
| [yuqinie98/PatchTST](https://github.com/yuqinie98/PatchTST) · [thuml/iTransformer](https://github.com/thuml/iTransformer) · [zhouhaoyi/Informer2020](https://github.com/zhouhaoyi/Informer2020) | 장기 시계열 Transformer | Apache-2.0 / MIT / Apache-2.0 | 2,754 / 2,257 / 6,543 |
| [tsinghua-fib-lab/UniST](https://github.com/tsinghua-fib-lab/UniST) · [HKUDS/OpenCity](https://github.com/HKUDS/OpenCity) · [HKUDS/UrbanGPT](https://github.com/HKUDS/UrbanGPT) | 도시 시공간 파운데이션 모델 | none / MIT / Apache-2.0 | 233 / 189 / 465 |

**Hugging Face 사전학습 시계열 파운데이션 모델** (제로샷 베이스라인으로 바로 사용 가능):
- [amazon/chronos-2](https://huggingface.co/amazon/chronos-2) (코드: [amazon-science/chronos-forecasting](https://github.com/amazon-science/chronos-forecasting), Apache-2.0) — **분위(quantile) 예측**을 기본 출력하므로 quantile gating 실험에 바로 사용 가능.
- [google/timesfm-2.5-200m-pytorch](https://huggingface.co/google/timesfm-2.5-200m-pytorch) (코드: [google-research/timesfm](https://github.com/google-research/timesfm), Apache-2.0).
- Moirai: [SalesforceAIResearch/uni2ts](https://github.com/SalesforceAIResearch/uni2ts) (Apache-2.0).

## 8. Diffusion · 생성 모델

| 저장소 | 방법 | 라이선스 | ★ | 레포 활용 |
|---|---|---|---|---|
| [wenhaomin/DiffSTG](https://github.com/wenhaomin/DiffSTG) | 확률적 시공간 그래프 예측 (SIGSPATIAL'23) | MIT | 90 | ★★ 예측분포 → 상위분위 수요 기반 게이팅 |
| [ermongroup/CSDI](https://github.com/ermongroup/CSDI) | 조건부 score 기반 확산 (보간·확률예측) | MIT | 470 | ★★ |
| [LMZZML/PriSTI](https://github.com/LMZZML/PriSTI) | 시공간 보간 확산 | none | 95 | ★ |
| [tsinghua-fib-lab/NPDiff](https://github.com/tsinghua-fib-lab/NPDiff) | 노이즈 사전분포 확산 트래픽 예측 | none | 21 | ★ |
| [Yasoz/DiffTraj](https://github.com/Yasoz/DiffTraj) | GPS 궤적 생성 확산 | MIT | 111 | ★ 합성 시나리오 생성 시 |
| [Edward-Sun/DIFUSCO](https://github.com/Edward-Sun/DIFUSCO) | 그래프 확산 조합최적화 (TSP/MIS) | MIT | 269 | ✗ 9구역 규모에선 과잉 |
| [yyysjz1997/Awesome-TimeSeries-SpatioTemporal-Diffusion-Model](https://github.com/yyysjz1997/Awesome-TimeSeries-SpatioTemporal-Diffusion-Model) | 확산 시계열·시공간 논문 목록 | none | 1,013 | 탐색용 |

> 배차 **정책** 자체를 diffusion으로 학습한 공개 코드는 이번 조사에서 확인되지 않았다. diffusion은 현재 "확률적 수요 예측"과 "시나리오 생성" 쪽에서 쓸모가 있다.

## 9. 신경 조합최적화 · OR

| 저장소 | 방법 | 라이선스 | ★ |
|---|---|---|---|
| [ai4co/rl4co](https://github.com/ai4co/rl4co) | RL 조합최적화 통합 라이브러리 (VRP/PDP 등) | MIT | 927 |
| [wouterkool/attention-learn-to-route](https://github.com/wouterkool/attention-learn-to-route) | Attention Model (Kool et al.) | MIT | 1,391 |
| [yd-kwon/POMO](https://github.com/yd-kwon/POMO) | POMO | none | 268 |
| [obitoquilt/Online-Vehicle-Routing-DRL](https://github.com/obitoquilt/Online-Vehicle-Routing-DRL) | 온라인 차량 라우팅 DRL | none | 65 |
| [hbenedek/dial](https://github.com/hbenedek/dial) | Dial-a-Ride Transformer + 지도/강화학습 | none | 4 |
| [google/or-tools](https://github.com/google/or-tools) | 최소비용흐름·할당·VRP 솔버 | Apache-2.0 | 14,504 |

> 현재 레포는 택시 1대 1승객이고 구역이 9개라, 매칭은 `linear_sum_assignment`로 이미 최적이다. 신경 조합최적화는 합승·다중정차로 확장할 때만 의미가 있다.

## 10. Hugging Face 현황

- **모델**: 배차·재배치 RL 모델 없음. `taxi` 검색 결과는 `Taxi-v3` 장난감 RL(`coding-kelps/dqn-taxi-v3`, `simonescaccia/dqn-Taxi-v3`)과 무관한 LoRA 모델뿐이고, `dispatch` 검색 결과는 LLM 툴콜링 모델들이다. `ride-hailing` 검색 결과는 0건이다. 참고할 만한 것은 OpenSTL TaxiBJ 체크포인트 미러(`dronefreak/OpenSTL-taxibj_*`, PredRNN++/SimVP/TAU)와 Chronos/TimesFM 정도다.
- **데이터셋**: [tjtrans/Traffic-Demand-Bench](https://huggingface.co/datasets/tjtrans/Traffic-Demand-Bench) (구역별 택시·자전거 수요 예측 벤치마크), [crif-geodata/NYC_Taxi_Zones_2025](https://huggingface.co/datasets/crif-geodata/NYC_Taxi_Zones_2025), [kraina/porto_taxi](https://huggingface.co/datasets/kraina/porto_taxi). 이미 TLC 원천 데이터를 쓰고 있으므로 필수는 아니다.
- **Spaces**: `Saisrivanth/Taxi-Dispatch-OpenEnv` 1건 (데모 수준).

---

## 11. 현재 레포 적용 추천 (우선순위)

| # | 제안 | 근거 저장소 | 건드릴 위치 | 기대 효과 / 리스크 |
|---|---|---|---|---|
| 1 | **분위 예측 기반 게이팅**: GRU에 quantile head(또는 conformal 잔차 보정)를 달고, `Hold_i`/인센티브 판단을 평균 대신 상위 분위(p90) 수요로 수행 | Chronos-2(제로샷 비교), DiffSTG/CSDI(확률 예측) | `module3_prediction`, `module4_dispatch` 게이팅 | `unannounced_event` P99 완화 후보. 런북의 다음 실험과 일치. `available_at <= as_of`와 train-only 보정 분할 유지 필요 |
| 2 | **LP 리밸런싱 정책(E안)**: 구역 가치/예측으로 목표 유휴차량 분포를 정하고 최소비용흐름으로 재배치 | gnn-rl-for-amod (MIT, 9노드 그래프에 직접 대응) | `module4_dispatch` 신규 정책 | 휴리스틱 게이팅보다 원리적. 솔버는 `scipy.optimize.linprog`로 충분 (CPLEX 불필요) |
| 3 | **KDD Cup 1위 해법 재현을 비교군으로**: top-K 간선 가지치기 + TD(0)를 동일 시뮬레이터에서 재현해 Policy D v2와 비교 | KDDCup2020-RL-1st-solution, MDPOD | `scripts.run_experiments` 정책 추가 | 보고서 신뢰도 상승. 두 저장소 모두 라이선스가 없어 코드는 복사하지 말고 재구현할 것 |
| 4 | **예측 모델 벤치마크**: GRU vs AGCRN/STGCN/STAEformer/PatchTST를 같은 12/3/3주 분할에서 비교 | BasicTS, tsl, Time-Series-Library | `module3_prediction` (평가 전용) | 9노드에선 GRU가 경쟁력 있을 가능성이 높다. 결과가 좋지 않아도 "GRU 선택" 근거가 된다 |
| 5 | (장기) 배차+재배치 공동 MARL | CoRide, MAMR, illidanlab/Simulator | — | 차량 3~10대 규모에선 이득 대비 복잡도가 크다. 비추천 |

## 12. 한계

- GitHub 검색 API 레이트리밋 때문에 일부 쿼리(FleetPy, DPDP, mean-field 배차, 궤적 diffusion, rl4co)는 검색 대신 직접 지정·검증으로 보완했다. 그래서 스타 수가 낮은 최신 저장소는 누락됐을 수 있다.
- 논문은 유명하지만 공식 코드가 확인되지 않은 것: DiDi CVNet (Tang et al. KDD'19), Mean-field MARL 배차 (Li et al. WWW'19), MOVI (Oda & Joe-Wong; 공개 구현 요청 이슈만 존재). 이들은 표에 넣지 않았다.
- 스타·라이선스는 조사 시점의 GitHub API 값이고, 성능 수치는 이번 조사에서 재현하지 않았다.
