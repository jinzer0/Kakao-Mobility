using System;
using System.Collections.Generic;
using System.IO;
using KakaoMobility.Replay;
using UnityEngine;

namespace KakaoMobility.City
{
    public enum CameraViewMode
    {
        Overview = 0,
        FollowTaxi = 1,
        Street = 2
    }

    public struct ReplayStatsSnapshot
    {
        public int ActiveTaxis;
        public int CompletedCalls;
        public int AbandonedCalls;
        public float MeanWaitS;
        public float IncentiveSpent;
    }

    /// <summary>
    /// Loads common.replay JSONL logs and demo_catalog.json, dynamically spawns runtime taxis/passengers
    /// up to the replay fleet/queue size, and drives Vehicles, Passengers, Signals, Camera, and SimulationHUD
    /// without recomputing dispatch or physics inside Unity.
    /// </summary>
    public sealed class ReplayController : MonoBehaviour
    {
        [Header("Replay Configuration")]
        public string replayFilePath = "../../tests/contracts/fixtures/replay_sample.jsonl";
        public string demoCatalogPath = "../../outputs/unity_demo_10taxis/demo_catalog.json";
        public string expectedCityConfigHash = ReplayLoader.DefaultCityConfigHash;
        public bool allowSortAndDeduplicate = false;
        public bool autoPlayOnStart = true;
        public float playbackSpeed = 1.0f;
        public float roadBaseY = 0f;
        public int maxDynamicPassengerPool = 300;

        [Header("Scene References")]
        public SimulationHUD hud;

        public ReplayLogData LoadedLog { get; private set; }
        public string LastError { get; private set; }
        public bool IsPlaying { get; private set; }
        public int CurrentFrameIndex { get; private set; }
        public float CurrentSimTick { get; private set; }

        public DemoCatalogData Catalog { get; private set; }
        public IReadOnlyList<DemoCatalogEntry> CatalogEntries => _catalogEntries;
        public int SelectedCatalogIndex { get; private set; } = -1;
        public string CurrentScenarioName { get; private set; } = string.Empty;
        public string CurrentPolicyName { get; private set; } = string.Empty;
        public int CurrentFleetSize { get; private set; } = 10;
        public CameraViewMode CurrentCameraMode { get; private set; } = CameraViewMode.Overview;
        public string FollowedTaxiId { get; private set; } = "taxi_01";

        private readonly Dictionary<string, VehicleView> _vehicleMap = new(StringComparer.Ordinal);
        private readonly List<string> _taxiIdsInLog = new();
        private readonly Dictionary<string, PassengerView> _fixedPassengerMap = new(StringComparer.Ordinal);
        private readonly List<PassengerView> _passengerPool = new();
        private readonly Dictionary<string, SignalView> _signalMap = new(StringComparer.Ordinal);
        private readonly List<Vector3> _standbyPassengerPositions = new();
        private readonly List<GameObject> _runtimeSpawnedObjects = new();
        private readonly List<DemoCatalogEntry> _catalogEntries = new();

        private VehicleView _taxiTemplateView;
        private PassengerView _passengerTemplateView;
        private int _sceneGeneralCount;
        private int _sceneAutonomousCount;
        private int _activeTaxiCount;

        private int[] _cumCompletedPerFrame = Array.Empty<int>();
        private int[] _cumAbandonedPerFrame = Array.Empty<int>();
        private float[] _cumMeanWaitPerFrame = Array.Empty<float>();
        private float[] _cumIncentiveSpentPerFrame = Array.Empty<float>();

        private static readonly float[] SpeedPresets = { 1.0f, 2.0f, 5.0f, 10.0f };
        private int _speedPresetIndex = 0;

        private void Awake()
        {
            RegisterSceneEntities();
        }

        private void Start()
        {
            if (hud != null) hud.controller = this;

            string cliPath = TryGetCliArg("-replayLog");
            if (!string.IsNullOrEmpty(cliPath))
            {
                LoadCatalogIfExists();
                if (LoadReplayFile(ResolvePath(cliPath)))
                {
                    IsPlaying = autoPlayOnStart;
                    ApplyFrameImmediate(0);
                }
                return;
            }

            if (LoadCatalogIfExists() && _catalogEntries.Count > 0)
            {
                int defaultIdx = FindDefaultCatalogIndex();
                if (SelectCatalogEntry(defaultIdx, startPlaying: autoPlayOnStart))
                    return;
            }

            string fallbackPath = ResolvePath(replayFilePath);
            if (LoadReplayFile(fallbackPath))
            {
                IsPlaying = autoPlayOnStart;
                ApplyFrameImmediate(0);
            }
        }

        private void Update()
        {
            if (!Application.isPlaying || !IsPlaying || LoadedLog == null || LoadedLog.Frames.Count == 0)
                return;

            List<ReplayFrame> frames = LoadedLog.Frames;
            if (frames.Count == 1)
            {
                ApplyFrameImmediate(0);
                return;
            }

            float minTick = frames[0].tick;
            float maxTick = frames[frames.Count - 1].tick;
            CurrentSimTick += Time.deltaTime * playbackSpeed;
            if (CurrentSimTick > maxTick)
            {
                CurrentSimTick = maxTick;
                IsPlaying = false;
                ApplyInterpolatedAtTick(CurrentSimTick);
                StopAllVehicleWheelAnimations();
                return;
            }
            if (CurrentSimTick < minTick) CurrentSimTick = minTick;

            ApplyInterpolatedAtTick(CurrentSimTick);
        }

        private void LateUpdate()
        {
            if (!Application.isPlaying) return;
            if (CurrentCameraMode == CameraViewMode.FollowTaxi)
            {
                ApplyFollowCameraImmediate(smooth: true);
            }
        }

        public bool LoadCatalogIfExists()
        {
            _catalogEntries.Clear();
            Catalog = null;
            SelectedCatalogIndex = -1;

            string resolved = ResolvePath(demoCatalogPath);
            if (string.IsNullOrEmpty(resolved) || !File.Exists(resolved))
                return false;

            try
            {
                string json = File.ReadAllText(resolved);
                Dictionary<string, object> root = StrictJson.ParseObject(json);
                var catalog = new DemoCatalogData
                {
                    dataSource = root.TryGetValue("data_source", out object ds) && ds is string dss ? dss : "unknown",
                    numTaxis = root.TryGetValue("num_taxis", out object nt) && nt is long ntl ? (int)ntl : 10,
                    durationS = root.TryGetValue("duration_s", out object dur) && dur is long durl ? (int)durl : 1800,
                    seed = root.TryGetValue("seed", out object sd) && sd is long sdl ? sdl : 101,
                    defaultId = root.TryGetValue("default_id", out object did) && did is string dids ? dids : null
                };

                if (root.TryGetValue("entries", out object rawEntries) && rawEntries is List<object> list)
                {
                    foreach (object item in list)
                    {
                        if (item is not Dictionary<string, object> obj) continue;
                        var entry = new DemoCatalogEntry
                        {
                            id = GetStr(obj, "id"),
                            scenario = GetStr(obj, "scenario"),
                            policy = GetStr(obj, "policy"),
                            numTaxis = GetInt(obj, "num_taxis", catalog.numTaxis),
                            durationS = GetInt(obj, "duration_s", catalog.durationS),
                            seed = GetLong(obj, "seed", catalog.seed),
                            path = GetStr(obj, "path"),
                            sha256 = GetStr(obj, "sha256"),
                            totalCalls = GetInt(obj, "total_calls", 0),
                            completedCalls = GetInt(obj, "completed_calls", 0),
                            abandonedCount = GetInt(obj, "abandoned_count", 0),
                            meanWaitS = GetFloat(obj, "mean_wait_s", 0f),
                            unservedRate = GetFloat(obj, "unserved_rate", 0f),
                            incentiveCost = GetFloat(obj, "incentive_cost", 0f),
                            remainingBudget = GetFloat(obj, "remaining_budget", 0f),
                            isDefault = obj.TryGetValue("is_default", out object b) && b is bool bv && bv
                        };
                        catalog.entries.Add(entry);
                        _catalogEntries.Add(entry);
                    }
                }

                Catalog = catalog;
                Debug.Log($"[ReplayController] Loaded demo catalog ({_catalogEntries.Count} entries, source={catalog.dataSource}) from '{resolved}'.");
                return _catalogEntries.Count > 0;
            }
            catch (Exception ex)
            {
                Debug.LogWarning($"[ReplayController] Failed to parse demo catalog '{resolved}': {ex.Message}");
                return false;
            }
        }

        private int FindDefaultCatalogIndex()
        {
            for (int i = 0; i < _catalogEntries.Count; i++)
            {
                if (_catalogEntries[i].isDefault) return i;
            }
            for (int i = 0; i < _catalogEntries.Count; i++)
            {
                if (_catalogEntries[i].scenario == "concentrated_demand" &&
                    _catalogEntries[i].policy == "D_rl_value_dispatch")
                    return i;
            }
            return 0;
        }

        public bool SelectCatalogEntry(int index, bool startPlaying = true)
        {
            if (index < 0 || index >= _catalogEntries.Count)
                return false;

            DemoCatalogEntry entry = _catalogEntries[index];
            SelectedCatalogIndex = index;
            CurrentScenarioName = entry.scenario ?? string.Empty;
            CurrentPolicyName = entry.policy ?? string.Empty;
            CurrentFleetSize = entry.numTaxis > 0 ? entry.numTaxis : CurrentFleetSize;

            string resolvedPath = ResolveCatalogEntryPath(entry.path);
            if (!LoadReplayFile(resolvedPath))
                return false;

            SelectedCatalogIndex = index;
            CurrentScenarioName = entry.scenario ?? CurrentScenarioName;
            CurrentPolicyName = entry.policy ?? CurrentPolicyName;
            CurrentFleetSize = entry.numTaxis > 0 ? entry.numTaxis : CurrentFleetSize;
            IsPlaying = startPlaying;
            ApplyFrameImmediate(0);
            return true;
        }

        public bool SelectByFleetScenarioPolicy(int numTaxis, string scenario, string policy)
        {
            // 1. Exact (fleet, scenario, policy)
            for (int i = 0; i < _catalogEntries.Count; i++)
            {
                if (_catalogEntries[i].numTaxis == numTaxis &&
                    string.Equals(_catalogEntries[i].scenario, scenario, StringComparison.Ordinal) &&
                    string.Equals(_catalogEntries[i].policy, policy, StringComparison.Ordinal))
                {
                    return SelectCatalogEntry(i, startPlaying: true);
                }
            }

            // 2. Fallback: exact (fleet, scenario)
            for (int i = 0; i < _catalogEntries.Count; i++)
            {
                if (_catalogEntries[i].numTaxis == numTaxis &&
                    string.Equals(_catalogEntries[i].scenario, scenario, StringComparison.Ordinal))
                {
                    return SelectCatalogEntry(i, startPlaying: true);
                }
            }

            // 3. Fallback: exact (scenario, policy) across any fleet
            for (int i = 0; i < _catalogEntries.Count; i++)
            {
                if (string.Equals(_catalogEntries[i].scenario, scenario, StringComparison.Ordinal) &&
                    string.Equals(_catalogEntries[i].policy, policy, StringComparison.Ordinal))
                {
                    return SelectCatalogEntry(i, startPlaying: true);
                }
            }

            // 4. Fallback: scenario alone
            for (int i = 0; i < _catalogEntries.Count; i++)
            {
                if (string.Equals(_catalogEntries[i].scenario, scenario, StringComparison.Ordinal))
                    return SelectCatalogEntry(i, startPlaying: true);
            }
            return false;
        }

        public bool SelectByScenarioAndPolicy(string scenario, string policy)
        {
            return SelectByFleetScenarioPolicy(CurrentFleetSize, scenario, policy);
        }

        public bool SelectFleetSize(int numTaxis)
        {
            string targetScenario = !string.IsNullOrEmpty(CurrentScenarioName)
                ? CurrentScenarioName
                : "concentrated_demand";
            string targetPolicy = !string.IsNullOrEmpty(CurrentPolicyName)
                ? CurrentPolicyName
                : "D_rl_value_dispatch";
            if (SelectByFleetScenarioPolicy(numTaxis, targetScenario, targetPolicy))
                return true;

            for (int i = 0; i < _catalogEntries.Count; i++)
            {
                if (_catalogEntries[i].numTaxis == numTaxis)
                    return SelectCatalogEntry(i, startPlaying: true);
            }
            return false;
        }

        public bool SelectPolicy(string policy)
        {
            string targetScenario = !string.IsNullOrEmpty(CurrentScenarioName)
                ? CurrentScenarioName
                : "concentrated_demand";
            if (SelectByScenarioAndPolicy(targetScenario, policy))
                return true;

            for (int i = 0; i < _catalogEntries.Count; i++)
            {
                if (string.Equals(_catalogEntries[i].policy, policy, StringComparison.Ordinal))
                    return SelectCatalogEntry(i, startPlaying: true);
            }
            return false;
        }

        public bool SelectScenario(string scenario)
        {
            string targetPolicy = !string.IsNullOrEmpty(CurrentPolicyName)
                ? CurrentPolicyName
                : "D_rl_value_dispatch";
            return SelectByScenarioAndPolicy(scenario, targetPolicy);
        }

        public DemoCatalogEntry GetSelectedCatalogEntry()
        {
            if (SelectedCatalogIndex >= 0 && SelectedCatalogIndex < _catalogEntries.Count)
                return _catalogEntries[SelectedCatalogIndex];
            return null;
        }

        public void RegisterSceneEntities()
        {
            HashSet<GameObject> doomed = CleanupRuntimeSpawnedObjects();

            _vehicleMap.Clear();
            _taxiIdsInLog.Clear();
            _fixedPassengerMap.Clear();
            _passengerPool.Clear();
            _signalMap.Clear();
            _taxiTemplateView = null;
            _passengerTemplateView = null;
            _sceneGeneralCount = 0;
            _sceneAutonomousCount = 0;
            _activeTaxiCount = 0;

            foreach (CityEntityTag tag in FindObjectsByType<CityEntityTag>(FindObjectsInactive.Include, FindObjectsSortMode.None))
            {
                if (IsInDoomedHierarchy(tag, doomed)) continue;
                if (tag.role == EntityRole.GeneralVehicle) _sceneGeneralCount++;
                else if (tag.role == EntityRole.AutonomousVehicle) _sceneAutonomousCount++;
            }

            foreach (VehicleView vv in FindObjectsByType<VehicleView>(FindObjectsInactive.Include, FindObjectsSortMode.None))
            {
                if (IsInDoomedHierarchy(vv, doomed)) continue;
                if (string.IsNullOrEmpty(vv.vehicleId)) continue;
                _vehicleMap[vv.vehicleId] = vv;
                vv.roadBaseY = roadBaseY;
                vv.showDebugLines = false;
                vv.ApplyVisualSettings();
                if (vv.role == "taxi")
                {
                    _activeTaxiCount++;
                    if (_taxiTemplateView == null || vv.vehicleId == "taxi_01")
                        _taxiTemplateView = vv;
                }
            }

            foreach (PassengerView pv in FindObjectsByType<PassengerView>(FindObjectsInactive.Include, FindObjectsSortMode.None))
            {
                if (IsInDoomedHierarchy(pv, doomed)) continue;
                CityEntityTag paxTag = pv.GetComponent<CityEntityTag>();
                if (paxTag != null && !string.IsNullOrEmpty(paxTag.entityId))
                    pv.passengerId = paxTag.entityId;
                if (!string.IsNullOrEmpty(pv.passengerId))
                    _fixedPassengerMap[pv.passengerId] = pv;
                _passengerPool.Add(pv);
            }
            _passengerPool.Sort((a, b) => string.CompareOrdinal(a.passengerId, b.passengerId));
            bool captureStandbyPositions = _standbyPassengerPositions.Count == 0;
            foreach (PassengerView pv in _passengerPool)
            {
                if (captureStandbyPositions)
                    _standbyPassengerPositions.Add(pv.transform.position);
                if (_passengerTemplateView == null)
                    _passengerTemplateView = pv;
            }

            foreach (SignalView sv in FindObjectsByType<SignalView>(FindObjectsInactive.Include, FindObjectsSortMode.None))
            {
                if (IsInDoomedHierarchy(sv, doomed)) continue;
                if (!string.IsNullOrEmpty(sv.signalId))
                    _signalMap[sv.signalId] = sv;
            }
        }

        private HashSet<GameObject> CleanupRuntimeSpawnedObjects()
        {
            var doomed = new HashSet<GameObject>();

            for (int i = 0; i < _runtimeSpawnedObjects.Count; i++)
            {
                ScheduleDestroy(_runtimeSpawnedObjects[i], doomed);
            }
            _runtimeSpawnedObjects.Clear();

            // Also clean any leftover runtime clones by naming convention if re-initialized
            foreach (VehicleView vv in FindObjectsByType<VehicleView>(FindObjectsInactive.Include, FindObjectsSortMode.None))
            {
                if (doomed.Contains(vv.gameObject)) continue;
                if (vv.GetComponent<CityEntityTag>() == null && vv.name.StartsWith("taxi_", StringComparison.Ordinal))
                {
                    ScheduleDestroy(vv.gameObject, doomed);
                }
            }
            foreach (PassengerView pv in FindObjectsByType<PassengerView>(FindObjectsInactive.Include, FindObjectsSortMode.None))
            {
                if (doomed.Contains(pv.gameObject)) continue;
                if (pv.GetComponent<CityEntityTag>() == null && pv.name.StartsWith("pax_dyn_", StringComparison.Ordinal))
                {
                    ScheduleDestroy(pv.gameObject, doomed);
                }
            }

            return doomed;
        }

        private static void ScheduleDestroy(GameObject go, HashSet<GameObject> doomed)
        {
            if (go == null) return;
            doomed.Add(go);
            go.SetActive(false);
            if (Application.isPlaying) Destroy(go);
            else DestroyImmediate(go);
        }

        private static bool IsInDoomedHierarchy(Component comp, HashSet<GameObject> doomed)
        {
            if (comp == null) return true;
            if (doomed == null || doomed.Count == 0) return false;
            Transform t = comp.transform;
            while (t != null)
            {
                if (doomed.Contains(t.gameObject)) return true;
                t = t.parent;
            }
            return false;
        }

        public bool LoadReplayFile(string path)
        {
            RegisterSceneEntities();
            try
            {
                string resolved = ResolvePath(path);
                LoadedLog = ReplayLoader.LoadFromFile(resolved, expectedCityConfigHash, allowSortAndDeduplicate);
                LastError = null;
                CurrentFrameIndex = 0;
                CurrentSimTick = LoadedLog.Frames.Count > 0 ? LoadedLog.Frames[0].tick : 0f;

                CurrentPolicyName = LoadedLog.Header.policyName ?? string.Empty;
                SyncScenarioAndCatalogFromPath(resolved, LoadedLog.Header);

                EnsureVehiclesForReplay(LoadedLog);
                if (_activeTaxiCount > 0)
                    CurrentFleetSize = _activeTaxiCount;
                EnsurePassengerPoolForReplay(LoadedLog);
                BuildCumulativeStats(LoadedLog);

                if (hud != null)
                {
                    hud.controller = this;
                    hud.ClearError();
                    hud.ClearIncentiveLog();
                }

                Debug.Log(
                    $"[ReplayController] Loaded {LoadedLog.Frames.Count} frames from '{resolved}' " +
                    $"(run_id={LoadedLog.Header.runId}, policy={LoadedLog.Header.policyName}, taxis={_activeTaxiCount}, pax_pool={_passengerPool.Count}).");
                return true;
            }
            catch (Exception ex)
            {
                LoadedLog = null;
                LastError = ex.Message;
                IsPlaying = false;
                _cumCompletedPerFrame = Array.Empty<int>();
                _cumAbandonedPerFrame = Array.Empty<int>();
                _cumMeanWaitPerFrame = Array.Empty<float>();
                _cumIncentiveSpentPerFrame = Array.Empty<float>();
                if (hud != null)
                {
                    hud.controller = this;
                    hud.ShowError(ex.Message);
                }
                Debug.LogError($"[ReplayController] Failed to load replay log: {ex.Message}");
                return false;
            }
        }

        private void SyncScenarioAndCatalogFromPath(string resolvedPath, ReplayHeader header)
        {
            string normResolved = resolvedPath.Replace('\\', '/');
            for (int i = 0; i < _catalogEntries.Count; i++)
            {
                DemoCatalogEntry e = _catalogEntries[i];
                string ep = ResolveCatalogEntryPath(e.path).Replace('\\', '/');
                if (string.Equals(ep, normResolved, StringComparison.OrdinalIgnoreCase))
                {
                    SelectedCatalogIndex = i;
                    CurrentScenarioName = e.scenario ?? string.Empty;
                    CurrentPolicyName = e.policy ?? CurrentPolicyName;
                    if (e.numTaxis > 0) CurrentFleetSize = e.numTaxis;
                    return;
                }
            }

            // Infer scenario name from filename or run_id if loaded via -replayLog
            string probe = (Path.GetFileNameWithoutExtension(resolvedPath) + " " + (header.runId ?? "")).ToLowerInvariant();
            if (probe.Contains("concentrated_demand")) CurrentScenarioName = "concentrated_demand";
            else if (probe.Contains("obstacle")) CurrentScenarioName = "obstacle";
            else if (probe.Contains("rain")) CurrentScenarioName = "rain";
            else if (probe.Contains("normal")) CurrentScenarioName = "normal";
            else if (probe.Contains("announced_event")) CurrentScenarioName = "announced_event";
            else if (probe.Contains("unannounced_event")) CurrentScenarioName = "unannounced_event";
        }

        private void EnsureVehiclesForReplay(ReplayLogData log)
        {
            if (log == null || log.Frames.Count == 0) return;

            var seenTaxis = new HashSet<string>(StringComparer.Ordinal);
            foreach (ReplayFrame frame in log.Frames)
            {
                foreach (VehicleReplayState vState in frame.vehicles)
                {
                    if (vState.role == "taxi")
                        seenTaxis.Add(vState.vehicleId);

                    if (_vehicleMap.ContainsKey(vState.vehicleId))
                        continue;

                    if (vState.role == "taxi" && _taxiTemplateView != null)
                    {
                        VehicleView cloned = SpawnRuntimeTaxi(_taxiTemplateView, vState);
                        _vehicleMap[vState.vehicleId] = cloned;
                    }
                }
            }

            _taxiIdsInLog.Clear();
            _taxiIdsInLog.AddRange(seenTaxis);
            _taxiIdsInLog.Sort(StringComparer.Ordinal);
            _activeTaxiCount = _taxiIdsInLog.Count > 0 ? _taxiIdsInLog.Count : _activeTaxiCount;
            if (_taxiIdsInLog.Count > 0 && !_taxiIdsInLog.Contains(FollowedTaxiId))
                FollowedTaxiId = _taxiIdsInLog[0];
        }

        private VehicleView SpawnRuntimeTaxi(VehicleView template, VehicleReplayState initialState)
        {
            GameObject cloneGo = Instantiate(template.gameObject, template.transform.parent);
            cloneGo.name = initialState.vehicleId;

            // Keep TaxiCity V01 tag invariants untouched at runtime
            foreach (CityEntityTag tag in cloneGo.GetComponentsInChildren<CityEntityTag>(true))
            {
                if (Application.isPlaying) Destroy(tag);
                else DestroyImmediate(tag);
            }
            foreach (Rigidbody rb in cloneGo.GetComponentsInChildren<Rigidbody>(true))
            {
                rb.isKinematic = true;
                rb.useGravity = false;
            }
            foreach (Collider col in cloneGo.GetComponentsInChildren<Collider>(true))
            {
                col.isTrigger = true;
            }

            VehicleView vv = cloneGo.GetComponent<VehicleView>();
            vv.vehicleId = initialState.vehicleId;
            vv.role = initialState.role;
            vv.bodyType = initialState.bodyType;
            vv.roadBaseY = roadBaseY;
            vv.showDebugLines = false;
            vv.ClearTrail();
            vv.CacheAnimatorsAndWheels();
            vv.ApplyVisualSettings();

            _runtimeSpawnedObjects.Add(cloneGo);
            return vv;
        }

        private void EnsurePassengerPoolForReplay(ReplayLogData log)
        {
            if (log == null || log.Frames.Count == 0 || _passengerTemplateView == null) return;

            int maxPaxInFrames = 0;
            foreach (ReplayFrame frame in log.Frames)
            {
                if (frame.passengers.Count > maxPaxInFrames)
                    maxPaxInFrames = frame.passengers.Count;
            }

            int targetPool = Mathf.Clamp(Mathf.Max(maxPaxInFrames, _passengerPool.Count), _passengerPool.Count, maxDynamicPassengerPool);
            for (int i = _passengerPool.Count; i < targetPool; i++)
            {
                GameObject cloneGo = Instantiate(_passengerTemplateView.gameObject, _passengerTemplateView.transform.parent);
                cloneGo.name = $"pax_dyn_{i + 1:D2}";

                foreach (CityEntityTag tag in cloneGo.GetComponentsInChildren<CityEntityTag>(true))
                {
                    if (Application.isPlaying) Destroy(tag);
                    else DestroyImmediate(tag);
                }
                foreach (Collider col in cloneGo.GetComponentsInChildren<Collider>(true))
                {
                    col.isTrigger = true;
                }

                PassengerView pv = cloneGo.GetComponent<PassengerView>();
                pv.passengerId = $"pax_dyn_{i + 1:D2}";
                pv.roadBaseY = roadBaseY;
                cloneGo.SetActive(false);

                _passengerPool.Add(pv);
                _runtimeSpawnedObjects.Add(cloneGo);
            }
        }

        private void BuildCumulativeStats(ReplayLogData log)
        {
            int n = log.Frames.Count;
            _cumCompletedPerFrame = new int[n];
            _cumAbandonedPerFrame = new int[n];
            _cumMeanWaitPerFrame = new float[n];
            _cumIncentiveSpentPerFrame = new float[n];

            var completedIds = new HashSet<string>(StringComparer.Ordinal);
            var abandonedIds = new HashSet<string>(StringComparer.Ordinal);
            var waitByCall = new Dictionary<string, float>(StringComparer.Ordinal);
            double spent = 0.0;

            for (int i = 0; i < n; i++)
            {
                ReplayFrame f = log.Frames[i];
                for (int pIdx = 0; pIdx < f.passengers.Count; pIdx++)
                {
                    PassengerReplayState p = f.passengers[pIdx];
                    string key = !string.IsNullOrEmpty(p.callId) ? p.callId : p.passengerId;
                    if (!string.IsNullOrEmpty(key))
                    {
                        waitByCall[key] = p.waitS;
                        if (p.status == "completed") completedIds.Add(key);
                        else if (p.status == "cancelled") abandonedIds.Add(key);
                    }
                }

                for (int eIdx = 0; eIdx < f.incentiveEvents.Count; eIdx++)
                {
                    IncentiveReplayEvent ev = f.incentiveEvents[eIdx];
                    if (ev.eventType == "paid")
                        spent += ev.amount;
                }

                float meanWait = 0f;
                if (waitByCall.Count > 0)
                {
                    double sumW = 0.0;
                    foreach (float w in waitByCall.Values) sumW += w;
                    meanWait = (float)(sumW / waitByCall.Count);
                }

                _cumCompletedPerFrame[i] = completedIds.Count;
                _cumAbandonedPerFrame[i] = abandonedIds.Count;
                _cumMeanWaitPerFrame[i] = meanWait;
                _cumIncentiveSpentPerFrame[i] = (float)spent;
            }
        }

        public ReplayStatsSnapshot GetCurrentStats()
        {
            int idx = LoadedLog != null && LoadedLog.Frames.Count > 0
                ? Mathf.Clamp(CurrentFrameIndex, 0, LoadedLog.Frames.Count - 1)
                : -1;
            if (idx < 0 || idx >= _cumCompletedPerFrame.Length)
            {
                return new ReplayStatsSnapshot { ActiveTaxis = _activeTaxiCount };
            }

            return new ReplayStatsSnapshot
            {
                ActiveTaxis = _activeTaxiCount,
                CompletedCalls = _cumCompletedPerFrame[idx],
                AbandonedCalls = _cumAbandonedPerFrame[idx],
                MeanWaitS = _cumMeanWaitPerFrame[idx],
                IncentiveSpent = _cumIncentiveSpentPerFrame[idx]
            };
        }

        public void ApplyFrameImmediate(int frameIndex)
        {
            if (LoadedLog == null || LoadedLog.Frames.Count == 0) return;

            CurrentFrameIndex = Mathf.Clamp(frameIndex, 0, LoadedLog.Frames.Count - 1);
            ReplayFrame frame = LoadedLog.Frames[CurrentFrameIndex];
            CurrentSimTick = frame.tick;

            foreach (VehicleReplayState vState in frame.vehicles)
            {
                if (_vehicleMap.TryGetValue(vState.vehicleId, out VehicleView vv))
                {
                    vv.roadBaseY = roadBaseY;
                    vv.ApplyReplayState(vState, 1f, immediate: true);
                }
            }

            ApplyPassengers(frame);
            ApplySignals(frame);
            if (hud != null) hud.RebuildIncentiveLogUpTo(LoadedLog.Frames, CurrentFrameIndex);
            UpdateHud(frame);
        }

        private void ApplyInterpolatedAtTick(float simTick)
        {
            List<ReplayFrame> frames = LoadedLog.Frames;
            int idx = 0;
            while (idx + 1 < frames.Count && frames[idx + 1].tick <= simTick)
                idx++;

            bool frameAdvanced = idx != CurrentFrameIndex;
            CurrentFrameIndex = idx;
            ReplayFrame from = frames[idx];
            ReplayFrame to = idx + 1 < frames.Count ? frames[idx + 1] : null;
            float alpha = 0f;
            if (to != null && to.tick > from.tick)
            {
                alpha = Mathf.Clamp01((simTick - from.tick) / (to.tick - from.tick));
            }

            var toVehicles = new Dictionary<string, VehicleReplayState>(StringComparer.Ordinal);
            if (to != null)
            {
                foreach (VehicleReplayState tv in to.vehicles)
                    toVehicles[tv.vehicleId] = tv;
            }

            foreach (VehicleReplayState fv in from.vehicles)
            {
                if (_vehicleMap.TryGetValue(fv.vehicleId, out VehicleView vv))
                {
                    vv.roadBaseY = roadBaseY;
                    toVehicles.TryGetValue(fv.vehicleId, out VehicleReplayState tv);
                    vv.ApplyInterpolatedState(fv, tv, alpha);
                }
            }

            ReplayFrame activeFrame = alpha < 0.5f || to == null ? from : to;
            ApplyPassengers(activeFrame);
            ApplySignals(activeFrame);
            if (frameAdvanced && hud != null)
                hud.RebuildIncentiveLogUpTo(frames, CurrentFrameIndex);
            UpdateHud(activeFrame);
        }

        private void ApplyPassengers(ReplayFrame frame)
        {
            var used = new HashSet<PassengerView>();
            for (int i = 0; i < frame.passengers.Count; i++)
            {
                PassengerReplayState pState = frame.passengers[i];
                PassengerView pv = null;
                if (_fixedPassengerMap.TryGetValue(pState.passengerId, out PassengerView matched) && !used.Contains(matched))
                {
                    pv = matched;
                }
                else
                {
                    foreach (PassengerView candidate in _passengerPool)
                    {
                        if (!used.Contains(candidate))
                        {
                            pv = candidate;
                            break;
                        }
                    }
                }

                if (pv == null) continue;
                used.Add(pv);
                pv.roadBaseY = roadBaseY;
                Transform attachedVehicle = null;
                if (!string.IsNullOrEmpty(pState.assignedVehicleId) &&
                    _vehicleMap.TryGetValue(pState.assignedVehicleId, out VehicleView vv))
                {
                    attachedVehicle = vv.transform;
                }
                pv.ApplyReplayState(pState, attachedVehicle);
            }

            // First 5 V01 slots stay in standby; extra runtime slots hide when unused
            for (int i = 0; i < _passengerPool.Count; i++)
            {
                PassengerView pv = _passengerPool[i];
                if (used.Contains(pv)) continue;
                if (i < _standbyPassengerPositions.Count)
                {
                    pv.ResetToStandby(_standbyPassengerPositions[i]);
                }
                else
                {
                    pv.gameObject.SetActive(false);
                }
            }
        }

        private void ApplySignals(ReplayFrame frame)
        {
            foreach (SignalReplayState sState in frame.signals)
            {
                if (_signalMap.TryGetValue(sState.signalId, out SignalView sv))
                    sv.ApplyReplayState(sState);
            }
        }

        private void UpdateHud(ReplayFrame frame)
        {
            if (hud == null || LoadedLog == null) return;
            hud.UpdateDisplay(
                LoadedLog.Header,
                frame,
                CurrentFrameIndex,
                LoadedLog.Frames.Count,
                IsPlaying,
                playbackSpeed,
                _passengerPool.Count,
                _sceneGeneralCount,
                _sceneAutonomousCount);
        }

        public void TogglePlayPause()
        {
            if (LoadedLog == null || LoadedLog.Frames.Count == 0) return;
            IsPlaying = !IsPlaying;
            if (!IsPlaying)
            {
                StopAllVehicleWheelAnimations();
                UpdateHud(LoadedLog.Frames[CurrentFrameIndex]);
            }
            else if (CurrentFrameIndex >= LoadedLog.Frames.Count - 1)
            {
                CurrentSimTick = LoadedLog.Frames[0].tick;
                ApplyFrameImmediate(0);
            }
            else
            {
                UpdateHud(LoadedLog.Frames[CurrentFrameIndex]);
            }
        }

        private void StopAllVehicleWheelAnimations()
        {
            foreach (VehicleView vv in _vehicleMap.Values)
            {
                if (vv != null) vv.StopWheelAnimation();
            }
        }

        public void StepFrame(int delta)
        {
            if (LoadedLog == null || LoadedLog.Frames.Count == 0) return;
            IsPlaying = false;
            ApplyFrameImmediate(CurrentFrameIndex + delta);
        }

        public void CycleSpeed()
        {
            _speedPresetIndex = (_speedPresetIndex + 1) % SpeedPresets.Length;
            SetPlaybackSpeed(SpeedPresets[_speedPresetIndex]);
        }

        public void SetPlaybackSpeed(float speed)
        {
            playbackSpeed = Mathf.Max(0.25f, speed);
            for (int i = 0; i < SpeedPresets.Length; i++)
            {
                if (Mathf.Approximately(SpeedPresets[i], playbackSpeed))
                {
                    _speedPresetIndex = i;
                    break;
                }
            }
            if (LoadedLog != null && LoadedLog.Frames.Count > 0)
                UpdateHud(LoadedLog.Frames[CurrentFrameIndex]);
        }

        public void ScrubToFraction(float fraction)
        {
            if (LoadedLog == null || LoadedLog.Frames.Count == 0) return;
            IsPlaying = false;
            int idx = Mathf.RoundToInt(Mathf.Clamp01(fraction) * (LoadedLog.Frames.Count - 1));
            ApplyFrameImmediate(idx);
        }

        public void SetCameraMode(CameraViewMode mode)
        {
            if (mode == CameraViewMode.FollowTaxi && CurrentCameraMode == CameraViewMode.FollowTaxi)
            {
                CycleFollowedTaxi();
            }
            CurrentCameraMode = mode;

            Camera cam = Camera.main;
            if (cam != null)
            {
                switch (mode)
                {
                    case CameraViewMode.Overview:
                        cam.transform.position = new Vector3(330f, roadBaseY + 250f, -85f);
                        cam.transform.LookAt(new Vector3(145f, roadBaseY, 150f));
                        break;
                    case CameraViewMode.Street:
                        cam.transform.position = new Vector3(222f, roadBaseY + 17f, 42f);
                        cam.transform.LookAt(new Vector3(145f, roadBaseY + 1.5f, 145f));
                        break;
                    case CameraViewMode.FollowTaxi:
                        SelectBestActiveTaxiIfNeeded();
                        ApplyFollowCameraImmediate(smooth: false);
                        break;
                }
            }

            if (LoadedLog != null && LoadedLog.Frames.Count > 0)
                UpdateHud(LoadedLog.Frames[CurrentFrameIndex]);
        }

        public void CycleCameraMode()
        {
            int next = ((int)CurrentCameraMode + 1) % 3;
            SetCameraMode((CameraViewMode)next);
        }

        public void CycleFollowedTaxi()
        {
            if (_taxiIdsInLog.Count == 0) return;
            int cur = _taxiIdsInLog.IndexOf(FollowedTaxiId);
            int next = (cur + 1) % _taxiIdsInLog.Count;
            FollowedTaxiId = _taxiIdsInLog[next];
            if (CurrentCameraMode == CameraViewMode.FollowTaxi)
                ApplyFollowCameraImmediate(smooth: false);
            if (LoadedLog != null && LoadedLog.Frames.Count > 0)
                UpdateHud(LoadedLog.Frames[CurrentFrameIndex]);
        }

        private void SelectBestActiveTaxiIfNeeded()
        {
            if (_taxiIdsInLog.Count == 0) return;
            if (!string.IsNullOrEmpty(FollowedTaxiId) && _vehicleMap.ContainsKey(FollowedTaxiId))
                return;
            FollowedTaxiId = _taxiIdsInLog[0];
        }

        private void ApplyFollowCameraImmediate(bool smooth)
        {
            Camera cam = Camera.main;
            if (cam == null) return;

            VehicleView target = null;
            if (string.IsNullOrEmpty(FollowedTaxiId) || !_vehicleMap.TryGetValue(FollowedTaxiId, out target))
            {
                if (_taxiIdsInLog.Count > 0)
                    _vehicleMap.TryGetValue(_taxiIdsInLog[0], out target);
            }
            if (target == null) return;

            Vector3 desiredPos = target.transform.position + new Vector3(24f, 24f, -28f);
            Vector3 lookTarget = target.transform.position + new Vector3(0f, 1.5f, 0f);
            if (smooth)
                cam.transform.position = Vector3.Lerp(cam.transform.position, desiredPos, Mathf.Clamp01(Time.deltaTime * 6f));
            else
                cam.transform.position = desiredPos;
            cam.transform.LookAt(lookTarget);
        }

        public string ResolveCatalogEntryPath(string entryPath)
        {
            if (string.IsNullOrEmpty(entryPath)) return entryPath;
            if (Path.IsPathRooted(entryPath)) return entryPath;

            string repoRoot = GetRepoRoot();
            string repoCandidate = Path.GetFullPath(Path.Combine(repoRoot, entryPath));
            if (File.Exists(repoCandidate)) return repoCandidate;

            string catalogResolved = ResolvePath(demoCatalogPath);
            if (!string.IsNullOrEmpty(catalogResolved))
            {
                string catDir = Path.GetDirectoryName(catalogResolved);
                if (!string.IsNullOrEmpty(catDir))
                {
                    string catCandidate = Path.GetFullPath(Path.Combine(catDir, Path.GetFileName(entryPath)));
                    if (File.Exists(catCandidate)) return catCandidate;
                }
            }
            return ResolvePath(entryPath);
        }

        public static string ResolvePath(string path)
        {
            if (string.IsNullOrEmpty(path)) return path;
            if (Path.IsPathRooted(path)) return path;
            string projectRoot = Path.GetFullPath(Path.Combine(Application.dataPath, ".."));
            string unityCandidate = Path.GetFullPath(Path.Combine(projectRoot, path));
            if (File.Exists(unityCandidate)) return unityCandidate;

            string repoRoot = GetRepoRoot();
            string repoCandidate = Path.GetFullPath(Path.Combine(repoRoot, path));
            if (File.Exists(repoCandidate)) return repoCandidate;

            return unityCandidate;
        }

        private static string GetRepoRoot() =>
            Path.GetFullPath(Path.Combine(Application.dataPath, "..", "..", ".."));

        private static string TryGetCliArg(string flag)
        {
            string[] args = Environment.GetCommandLineArgs();
            for (int i = 0; i < args.Length - 1; i++)
            {
                if (args[i] == flag) return args[i + 1];
            }
            return null;
        }

        private static string GetStr(Dictionary<string, object> obj, string key) =>
            obj.TryGetValue(key, out object v) && v is string s ? s : string.Empty;

        private static int GetInt(Dictionary<string, object> obj, string key, int fallback) =>
            obj.TryGetValue(key, out object v) && v is long l ? (int)l : fallback;

        private static long GetLong(Dictionary<string, object> obj, string key, long fallback) =>
            obj.TryGetValue(key, out object v) && v is long l ? l : fallback;

        private static float GetFloat(Dictionary<string, object> obj, string key, float fallback)
        {
            if (!obj.TryGetValue(key, out object v) || v == null) return fallback;
            if (v is double d) return (float)d;
            if (v is long l) return l;
            return fallback;
        }
    }
}
