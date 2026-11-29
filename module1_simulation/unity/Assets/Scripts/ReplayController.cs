using System;
using System.Collections.Generic;
using System.IO;
using KakaoMobility.Replay;
using UnityEngine;

namespace KakaoMobility.City
{
    /// <summary>
    /// Loads common.replay JSONL logs and drives Vehicles, Passengers, Signals, and SimulationHUD
    /// without recomputing dispatch or physics inside Unity.
    /// </summary>
    public sealed class ReplayController : MonoBehaviour
    {
        [Header("Replay Configuration")]
        public string replayFilePath = "../../tests/contracts/fixtures/replay_sample.jsonl";
        public string expectedCityConfigHash = ReplayLoader.DefaultCityConfigHash;
        public bool allowSortAndDeduplicate = false;
        public bool autoPlayOnStart = true;
        public float playbackSpeed = 1.0f;
        public float roadBaseY = 0f;

        [Header("Scene References")]
        public SimulationHUD hud;

        public ReplayLogData LoadedLog { get; private set; }
        public string LastError { get; private set; }
        public bool IsPlaying { get; private set; }
        public int CurrentFrameIndex { get; private set; }
        public float CurrentSimTick { get; private set; }

        private readonly Dictionary<string, VehicleView> _vehicleMap = new(StringComparer.Ordinal);
        private readonly Dictionary<string, PassengerView> _fixedPassengerMap = new(StringComparer.Ordinal);
        private readonly List<PassengerView> _passengerPool = new();
        private readonly Dictionary<string, SignalView> _signalMap = new(StringComparer.Ordinal);
        private readonly List<Vector3> _standbyPassengerPositions = new();

        private int _sceneGeneralCount;
        private int _sceneAutonomousCount;
        private static readonly float[] SpeedPresets = { 0.5f, 1.0f, 2.0f, 5.0f, 10.0f };
        private int _speedPresetIndex = 1;

        private void Awake()
        {
            RegisterSceneEntities();
        }

        private void Start()
        {
            if (hud != null) hud.controller = this;
            string cliPath = TryGetCliArg("-replayLog");
            string pathToLoad = !string.IsNullOrEmpty(cliPath) ? cliPath : ResolvePath(replayFilePath);
            if (LoadReplayFile(pathToLoad))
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
            }
            if (CurrentSimTick < minTick) CurrentSimTick = minTick;

            ApplyInterpolatedAtTick(CurrentSimTick);
        }

        public void RegisterSceneEntities()
        {
            _vehicleMap.Clear();
            _fixedPassengerMap.Clear();
            _passengerPool.Clear();
            _signalMap.Clear();
            _standbyPassengerPositions.Clear();
            _sceneGeneralCount = 0;
            _sceneAutonomousCount = 0;

            foreach (CityEntityTag tag in FindObjectsByType<CityEntityTag>(FindObjectsInactive.Include, FindObjectsSortMode.None))
            {
                if (tag.role == EntityRole.GeneralVehicle) _sceneGeneralCount++;
                else if (tag.role == EntityRole.AutonomousVehicle) _sceneAutonomousCount++;
            }

            foreach (VehicleView vv in FindObjectsByType<VehicleView>(FindObjectsInactive.Include, FindObjectsSortMode.None))
            {
                if (!string.IsNullOrEmpty(vv.vehicleId))
                    _vehicleMap[vv.vehicleId] = vv;
            }

            foreach (PassengerView pv in FindObjectsByType<PassengerView>(FindObjectsInactive.Include, FindObjectsSortMode.None))
            {
                if (!string.IsNullOrEmpty(pv.passengerId))
                    _fixedPassengerMap[pv.passengerId] = pv;
                _passengerPool.Add(pv);
                _standbyPassengerPositions.Add(pv.transform.position);
            }
            _passengerPool.Sort((a, b) => string.CompareOrdinal(a.passengerId, b.passengerId));

            foreach (SignalView sv in FindObjectsByType<SignalView>(FindObjectsInactive.Include, FindObjectsSortMode.None))
            {
                if (!string.IsNullOrEmpty(sv.signalId))
                    _signalMap[sv.signalId] = sv;
            }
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
                if (hud != null)
                {
                    hud.controller = this;
                    hud.ClearError();
                    hud.ClearIncentiveLog();
                }
                Debug.Log($"[ReplayController] Loaded {LoadedLog.Frames.Count} frames from '{resolved}' (run_id={LoadedLog.Header.runId}, policy={LoadedLog.Header.policyName}).");
                return true;
            }
            catch (Exception ex)
            {
                LoadedLog = null;
                LastError = ex.Message;
                IsPlaying = false;
                if (hud != null)
                {
                    hud.controller = this;
                    hud.ShowError(ex.Message);
                }
                Debug.LogError($"[ReplayController] Failed to load replay log: {ex.Message}");
                return false;
            }
        }

        public void ApplyFrameImmediate(int frameIndex)
        {
            if (LoadedLog == null || LoadedLog.Frames.Count == 0) return;

            CurrentFrameIndex = Mathf.Clamp(frameIndex, 0, LoadedLog.Frames.Count - 1);
            if (CurrentFrameIndex == 0 && hud != null) hud.ClearIncentiveLog();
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
            UpdateHud(frame);
        }

        private void ApplyInterpolatedAtTick(float simTick)
        {
            List<ReplayFrame> frames = LoadedLog.Frames;
            int idx = 0;
            while (idx + 1 < frames.Count && frames[idx + 1].tick <= simTick)
                idx++;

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

            // Unused pool slots stay visible in standby when demonstrating 5-pax minimum scene
            for (int i = 0; i < _passengerPool.Count; i++)
            {
                PassengerView pv = _passengerPool[i];
                if (!used.Contains(pv) && i < _standbyPassengerPositions.Count)
                {
                    pv.ResetToStandby(_standbyPassengerPositions[i]);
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
            if (IsPlaying && CurrentFrameIndex >= LoadedLog.Frames.Count - 1)
            {
                CurrentSimTick = LoadedLog.Frames[0].tick;
                ApplyFrameImmediate(0);
            }
            else
            {
                UpdateHud(LoadedLog.Frames[CurrentFrameIndex]);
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
            playbackSpeed = SpeedPresets[_speedPresetIndex];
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

        public static string ResolvePath(string path)
        {
            if (string.IsNullOrEmpty(path)) return path;
            if (Path.IsPathRooted(path)) return path;
            string projectRoot = Path.GetFullPath(Path.Combine(Application.dataPath, ".."));
            return Path.GetFullPath(Path.Combine(projectRoot, path));
        }

        private static string TryGetCliArg(string flag)
        {
            string[] args = Environment.GetCommandLineArgs();
            for (int i = 0; i < args.Length - 1; i++)
            {
                if (args[i] == flag) return args[i + 1];
            }
            return null;
        }
    }
}
