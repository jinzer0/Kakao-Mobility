using System;
using System.Collections.Generic;
using System.Text;
using KakaoMobility.Replay;
using UnityEngine;
using UnityEngine.EventSystems;
using UnityEngine.UI;

namespace KakaoMobility.City
{
    /// <summary>
    /// Displays simulation clock (Asia/Seoul), run metadata, live fleet/call/incentive KPIs,
    /// 3x3 demand/supply/incentive matrix, Policy D/C/A + Scenario switchers, Camera controls,
    /// playback speed buttons (1x/2x/5x/10x), and explicit validation error banner.
    /// </summary>
    public sealed class SimulationHUD : MonoBehaviour
    {
        public ReplayController controller;

        private Canvas _canvas;
        private Text _headerText;
        private Text _errorText;
        private GameObject _errorBanner;
        private Text _fleetSummaryText;
        private Text _incentiveLogText;
        private Text _playbackStatusText;
        private Text _catalogSummaryText;
        private Text _cameraCycleBtnText;
        private Text _playPauseBtnText;
        private Slider _timelineSlider;
        private bool _suppressSliderCallback;

        private readonly Image[] _zoneCellBg = new Image[9];
        private readonly Text[] _zoneCellHeaderText = new Text[9];
        private readonly Text[] _zoneCellText = new Text[9];
        private readonly List<string> _recentIncentives = new();
        private Font _uiFont;

        private readonly Dictionary<int, Image> _fleetButtonBg = new();
        private readonly Dictionary<string, Image> _policyButtonBg = new(StringComparer.Ordinal);
        private readonly Dictionary<string, Image> _scenarioButtonBg = new(StringComparer.Ordinal);
        private readonly Dictionary<CameraViewMode, Image> _cameraButtonBg = new();
        private readonly Dictionary<float, Image> _speedButtonBg = new();

        private static readonly Color BtnDefaultColor = new(0.16f, 0.24f, 0.38f, 0.95f);
        private static readonly Color BtnActiveColor = new(0.11f, 0.58f, 0.72f, 1.0f);
        private static readonly Color BtnPolicyDActiveColor = new(0.12f, 0.62f, 0.44f, 1.0f);

        private static readonly string[] CanonicalZones =
        {
            "(0,0)", "(0,1)", "(0,2)",
            "(1,0)", "(1,1)", "(1,2)",
            "(2,0)", "(2,1)", "(2,2)"
        };

        private void Awake()
        {
            EnsureUiBuilt();
        }

        public void EnsureUiBuilt()
        {
            if (_canvas != null) return;

            _uiFont = Resources.GetBuiltinResource<Font>("LegacyRuntime.ttf");
            if (_uiFont == null)
            {
                _uiFont = Font.CreateDynamicFontFromOSFont("Helvetica", 14);
            }

            var canvasGo = new GameObject("SimulationHUDCanvas");
            canvasGo.transform.SetParent(transform, false);
            _canvas = canvasGo.AddComponent<Canvas>();
            if (Camera.main != null)
            {
                _canvas.renderMode = RenderMode.ScreenSpaceCamera;
                _canvas.worldCamera = Camera.main;
                _canvas.planeDistance = 0.6f;
            }
            else
            {
                _canvas.renderMode = RenderMode.ScreenSpaceOverlay;
            }

            var scaler = canvasGo.AddComponent<CanvasScaler>();
            scaler.uiScaleMode = CanvasScaler.ScaleMode.ScaleWithScreenSize;
            scaler.referenceResolution = new Vector2(1920f, 1080f);
            scaler.matchWidthOrHeight = 0.5f;
            canvasGo.AddComponent<GraphicRaycaster>();

            if (Application.isPlaying && FindFirstObjectByType<EventSystem>() == null)
            {
                var esGo = new GameObject("EventSystem");
                esGo.AddComponent<EventSystem>();
                esGo.AddComponent<StandaloneInputModule>();
            }

            BuildTopHeaderBar(canvasGo.transform);
            BuildErrorBanner(canvasGo.transform);
            BuildLeftFleetPanel(canvasGo.transform);
            BuildRightZoneMatrix(canvasGo.transform);
            BuildRightControlPanel(canvasGo.transform);
            BuildBottomPlaybackBar(canvasGo.transform);
        }

        private void BuildTopHeaderBar(Transform parent)
        {
            GameObject bar = CreatePanel("TopHeaderBar", parent, new Vector2(0f, 1f), new Vector2(1f, 1f),
                new Vector2(0f, -56f), new Vector2(0f, 0f), new Color(0.05f, 0.08f, 0.13f, 0.90f));
            _headerText = CreateText("HeaderText", bar.transform, new Vector2(16f, 4f), new Vector2(-16f, -4f),
                17, TextAnchor.MiddleLeft, Color.white, FontStyle.Bold);
            _headerText.text = "Kakao Mobility 3x3 Digital Twin | Waiting for replay log...";
        }

        private void BuildErrorBanner(Transform parent)
        {
            // Keep cleanly between LeftFleetPanel (396px = 0.206) and RightZonePanel (1464px = 0.762) and below TopHeaderBar
            _errorBanner = CreatePanel("ErrorBanner", parent, new Vector2(0.216f, 0.855f), new Vector2(0.748f, 0.935f),
                Vector2.zero, Vector2.zero, new Color(0.75f, 0.12f, 0.12f, 0.95f));
            _errorText = CreateText("ErrorText", _errorBanner.transform, new Vector2(16f, 4f), new Vector2(-16f, -4f),
                17, TextAnchor.MiddleCenter, Color.white, FontStyle.Bold);
            _errorBanner.SetActive(false);
        }

        private void BuildLeftFleetPanel(Transform parent)
        {
            GameObject panel = CreatePanel("LeftFleetPanel", parent, new Vector2(0f, 0.105f), new Vector2(0f, 0.935f),
                new Vector2(16f, 0f), new Vector2(396f, 0f), new Color(0.05f, 0.08f, 0.13f, 0.84f));

            Text title = CreateText("FleetTitle", panel.transform, Vector2.zero, Vector2.zero,
                15, TextAnchor.MiddleLeft, new Color(0.40f, 0.85f, 1.0f), FontStyle.Bold);
            title.rectTransform.anchorMin = new Vector2(0f, 0.945f);
            title.rectTransform.anchorMax = new Vector2(1f, 0.99f);
            title.rectTransform.offsetMin = new Vector2(14f, 0f);
            title.rectTransform.offsetMax = new Vector2(-14f, 0f);
            title.text = "FLEET, LIVE KPI & BUDGET";

            _fleetSummaryText = CreateText("FleetBody", panel.transform, Vector2.zero, Vector2.zero,
                14, TextAnchor.UpperLeft, new Color(0.93f, 0.95f, 0.99f), FontStyle.Normal);
            _fleetSummaryText.rectTransform.anchorMin = new Vector2(0f, 0.44f);
            _fleetSummaryText.rectTransform.anchorMax = new Vector2(1f, 0.94f);
            _fleetSummaryText.rectTransform.offsetMin = new Vector2(14f, 4f);
            _fleetSummaryText.rectTransform.offsetMax = new Vector2(-14f, -4f);

            Text incTitle = CreateText("IncentiveTitle", panel.transform, Vector2.zero, Vector2.zero,
                14, TextAnchor.MiddleLeft, new Color(1.0f, 0.82f, 0.28f), FontStyle.Bold);
            incTitle.rectTransform.anchorMin = new Vector2(0f, 0.375f);
            incTitle.rectTransform.anchorMax = new Vector2(1f, 0.43f);
            incTitle.rectTransform.offsetMin = new Vector2(14f, 0f);
            incTitle.rectTransform.offsetMax = new Vector2(-14f, 0f);
            incTitle.text = "RECENT INCENTIVE EVENTS";

            _incentiveLogText = CreateText("IncentiveBody", panel.transform, Vector2.zero, Vector2.zero,
                12, TextAnchor.UpperLeft, new Color(0.90f, 0.91f, 0.89f), FontStyle.Normal);
            _incentiveLogText.rectTransform.anchorMin = new Vector2(0f, 0.02f);
            _incentiveLogText.rectTransform.anchorMax = new Vector2(1f, 0.37f);
            _incentiveLogText.rectTransform.offsetMin = new Vector2(14f, 6f);
            _incentiveLogText.rectTransform.offsetMax = new Vector2(-14f, -2f);
        }

        private void BuildRightZoneMatrix(Transform parent)
        {
            GameObject panel = CreatePanel("RightZonePanel", parent, new Vector2(1f, 0.455f), new Vector2(1f, 0.935f),
                new Vector2(-456f, 0f), new Vector2(-16f, 0f), new Color(0.05f, 0.08f, 0.13f, 0.88f));

            Text title = CreateText("ZoneTitle", panel.transform, Vector2.zero, Vector2.zero,
                14, TextAnchor.MiddleLeft, new Color(0.40f, 0.85f, 1.0f), FontStyle.Bold);
            title.rectTransform.anchorMin = new Vector2(0f, 0.925f);
            title.rectTransform.anchorMax = new Vector2(1f, 0.99f);
            title.rectTransform.offsetMin = new Vector2(14f, 0f);
            title.rectTransform.offsetMax = new Vector2(-14f, 0f);
            title.text = "3x3 ZONE FORECAST & SHORTAGE MAP";

            // Self-explanatory legend strip for first-time demo viewers
            GameObject legendBar = CreatePanel("ZoneLegendBar", panel.transform,
                new Vector2(0.025f, 0.835f), new Vector2(0.975f, 0.920f),
                Vector2.zero, Vector2.zero, new Color(0.09f, 0.13f, 0.20f, 0.95f));
            Text legendText = CreateText("ZoneLegendText", legendBar.transform,
                new Vector2(8f, 2f), new Vector2(-8f, -2f), 11, TextAnchor.MiddleLeft,
                new Color(0.84f, 0.90f, 0.96f), FontStyle.Normal);
            legendText.text =
                "Color: [Blue] Balanced   [Amber] Busy   [Red] Shortage (Surge)\n" +
                "Dmd: 30m GRU Calls | Sup: Taxis (Idle) | Bonus: Reposition Incentive";

            // Render row 2 at top, row 0 at bottom to match North (+Z) up
            for (int r = 0; r < 3; r++)
            {
                for (int c = 0; c < 3; c++)
                {
                    int idx = r * 3 + c;
                    float xMin = 0.025f + c * 0.320f;
                    float xMax = xMin + 0.310f;
                    float yMin = 0.025f + r * 0.268f;
                    float yMax = yMin + 0.256f;

                    var cellGo = new GameObject($"ZoneCell_{r}_{c}");
                    cellGo.transform.SetParent(panel.transform, false);
                    var rt = cellGo.AddComponent<RectTransform>();
                    rt.anchorMin = new Vector2(xMin, yMin);
                    rt.anchorMax = new Vector2(xMax, yMax);
                    rt.offsetMin = Vector2.zero;
                    rt.offsetMax = Vector2.zero;

                    var img = cellGo.AddComponent<Image>();
                    img.color = new Color(0.11f, 0.28f, 0.40f, 0.94f);
                    _zoneCellBg[idx] = img;

                    // Top header bar inside each zone card
                    GameObject cardHeader = CreatePanel("CardHeader", cellGo.transform,
                        new Vector2(0f, 0.72f), new Vector2(1f, 1f),
                        Vector2.zero, Vector2.zero, new Color(0f, 0f, 0f, 0.28f));
                    Text headerText = CreateText($"ZoneHeader_{r}_{c}", cardHeader.transform,
                        new Vector2(6f, 0f), new Vector2(-6f, 0f), 12, TextAnchor.MiddleLeft,
                        Color.white, FontStyle.Bold);
                    headerText.text = $"Zone {CanonicalZones[idx]}  [OK]";
                    _zoneCellHeaderText[idx] = headerText;

                    // Body metrics inside each zone card
                    Text cellText = CreateText($"ZoneText_{r}_{c}", cellGo.transform,
                        new Vector2(7f, 4f), new Vector2(-5f, -2f), 11, TextAnchor.UpperLeft,
                        new Color(0.95f, 0.97f, 1.0f), FontStyle.Normal);
                    cellText.rectTransform.anchorMin = new Vector2(0f, 0f);
                    cellText.rectTransform.anchorMax = new Vector2(1f, 0.71f);
                    cellText.text = "Dmd: 0.0 calls\nSup: 0.0 (Idle 0)\nRatio: 0.0\nBonus: --";
                    _zoneCellText[idx] = cellText;
                }
            }
        }

        private void BuildRightControlPanel(Transform parent)
        {
            GameObject panel = CreatePanel("RightControlPanel", parent, new Vector2(1f, 0.105f), new Vector2(1f, 0.445f),
                new Vector2(-456f, 0f), new Vector2(-16f, 0f), new Color(0.05f, 0.08f, 0.13f, 0.88f));

            Text title = CreateText("DemoCtrlTitle", panel.transform, Vector2.zero, Vector2.zero,
                14, TextAnchor.MiddleLeft, new Color(0.40f, 0.85f, 1.0f), FontStyle.Bold);
            title.rectTransform.anchorMin = new Vector2(0f, 0.90f);
            title.rectTransform.anchorMax = new Vector2(1f, 0.99f);
            title.rectTransform.offsetMin = new Vector2(14f, 0f);
            title.rectTransform.offsetMax = new Vector2(-14f, 0f);
            title.text = "FLEET, POLICY & SCENARIO SWITCHER";

            // Fleet scale switcher row (10 / 20 / 30 taxis)
            _fleetButtonBg.Clear();
            _fleetButtonBg[10] = CreateButton("BtnFleet10", panel.transform,
                new Vector2(0.03f, 0.76f), new Vector2(0.34f, 0.88f),
                "10 Taxis (~100)", 11, () => controller?.SelectFleetSize(10)).bg;
            _fleetButtonBg[20] = CreateButton("BtnFleet20", panel.transform,
                new Vector2(0.35f, 0.76f), new Vector2(0.66f, 0.88f),
                "20 Taxis (~300)", 11, () => controller?.SelectFleetSize(20)).bg;
            _fleetButtonBg[30] = CreateButton("BtnFleet30", panel.transform,
                new Vector2(0.67f, 0.76f), new Vector2(0.97f, 0.88f),
                "30 Taxis (~600)", 11, () => controller?.SelectFleetSize(30)).bg;

            // Policy switcher row
            _policyButtonBg.Clear();
            _policyButtonBg["D_rl_value_dispatch"] = CreateButton("BtnPolicyD", panel.transform,
                new Vector2(0.03f, 0.62f), new Vector2(0.34f, 0.74f),
                "Policy D (RL v2)", 11, () => controller?.SelectPolicy("D_rl_value_dispatch")).bg;
            _policyButtonBg["C_dynamic_incentive"] = CreateButton("BtnPolicyC", panel.transform,
                new Vector2(0.35f, 0.62f), new Vector2(0.66f, 0.74f),
                "Policy C (Incentive)", 11, () => controller?.SelectPolicy("C_dynamic_incentive")).bg;
            _policyButtonBg["A_baseline"] = CreateButton("BtnPolicyA", panel.transform,
                new Vector2(0.67f, 0.62f), new Vector2(0.97f, 0.74f),
                "Policy A (Baseline)", 11, () => controller?.SelectPolicy("A_baseline")).bg;

            // Scenario switcher row
            _scenarioButtonBg.Clear();
            _scenarioButtonBg["concentrated_demand"] = CreateButton("BtnScenConc", panel.transform,
                new Vector2(0.03f, 0.48f), new Vector2(0.32f, 0.60f),
                "Concentrated Peak", 11, () => controller?.SelectScenario("concentrated_demand")).bg;
            _scenarioButtonBg["normal"] = CreateButton("BtnScenNorm", panel.transform,
                new Vector2(0.33f, 0.48f), new Vector2(0.53f, 0.60f),
                "Normal", 11, () => controller?.SelectScenario("normal")).bg;
            _scenarioButtonBg["rain"] = CreateButton("BtnScenRain", panel.transform,
                new Vector2(0.54f, 0.48f), new Vector2(0.74f, 0.60f),
                "Rain", 11, () => controller?.SelectScenario("rain")).bg;
            _scenarioButtonBg["obstacle"] = CreateButton("BtnScenObs", panel.transform,
                new Vector2(0.75f, 0.48f), new Vector2(0.97f, 0.60f),
                "Obstacle", 11, () => controller?.SelectScenario("obstacle")).bg;

            // Camera view toggle row
            _cameraButtonBg.Clear();
            _cameraButtonBg[CameraViewMode.Overview] = CreateButton("BtnCamOverview", panel.transform,
                new Vector2(0.03f, 0.34f), new Vector2(0.33f, 0.46f),
                "Cam: Overview", 11, () => controller?.SetCameraMode(CameraViewMode.Overview)).bg;
            _cameraButtonBg[CameraViewMode.FollowTaxi] = CreateButton("BtnCamFollow", panel.transform,
                new Vector2(0.34f, 0.34f), new Vector2(0.66f, 0.46f),
                "Cam: Follow Taxi", 11, () => controller?.SetCameraMode(CameraViewMode.FollowTaxi)).bg;
            _cameraButtonBg[CameraViewMode.Street] = CreateButton("BtnCamStreet", panel.transform,
                new Vector2(0.67f, 0.34f), new Vector2(0.97f, 0.46f),
                "Cam: Street", 11, () => controller?.SetCameraMode(CameraViewMode.Street)).bg;

            _catalogSummaryText = CreateText("CatalogSummary", panel.transform, Vector2.zero, Vector2.zero,
                12, TextAnchor.UpperLeft, new Color(0.88f, 0.92f, 0.97f), FontStyle.Normal);
            _catalogSummaryText.rectTransform.anchorMin = new Vector2(0.03f, 0.03f);
            _catalogSummaryText.rectTransform.anchorMax = new Vector2(0.97f, 0.32f);
            _catalogSummaryText.rectTransform.offsetMin = new Vector2(4f, 2f);
            _catalogSummaryText.rectTransform.offsetMax = new Vector2(-4f, -2f);
            _catalogSummaryText.text = "Catalog: standby";
        }

        private void BuildBottomPlaybackBar(Transform parent)
        {
            GameObject bar = CreatePanel("BottomPlaybackBar", parent, new Vector2(0f, 0f), new Vector2(1f, 0f),
                new Vector2(16f, 14f), new Vector2(-16f, 84f), new Color(0.05f, 0.08f, 0.13f, 0.90f));

            var playBtn = CreateButton("BtnPlayPause", bar.transform, new Vector2(0.01f, 0.16f), new Vector2(0.09f, 0.84f),
                "Play / Pause", 13, () => controller?.TogglePlayPause());
            _playPauseBtnText = playBtn.label;

            CreateButton("BtnPrev", bar.transform, new Vector2(0.095f, 0.16f), new Vector2(0.145f, 0.84f),
                "< Prev", 12, () => controller?.StepFrame(-1));
            CreateButton("BtnNext", bar.transform, new Vector2(0.15f, 0.16f), new Vector2(0.20f, 0.84f),
                "Next >", 12, () => controller?.StepFrame(1));

            _speedButtonBg.Clear();
            _speedButtonBg[1.0f] = CreateButton("BtnSpeed1x", bar.transform, new Vector2(0.21f, 0.16f), new Vector2(0.245f, 0.84f),
                "1x", 12, () => controller?.SetPlaybackSpeed(1.0f)).bg;
            _speedButtonBg[2.0f] = CreateButton("BtnSpeed2x", bar.transform, new Vector2(0.25f, 0.16f), new Vector2(0.285f, 0.84f),
                "2x", 12, () => controller?.SetPlaybackSpeed(2.0f)).bg;
            _speedButtonBg[5.0f] = CreateButton("BtnSpeed5x", bar.transform, new Vector2(0.29f, 0.16f), new Vector2(0.325f, 0.84f),
                "5x", 12, () => controller?.SetPlaybackSpeed(5.0f)).bg;
            _speedButtonBg[10.0f] = CreateButton("BtnSpeed10x", bar.transform, new Vector2(0.33f, 0.16f), new Vector2(0.368f, 0.84f),
                "10x", 12, () => controller?.SetPlaybackSpeed(10.0f)).bg;

            var camBtn = CreateButton("BtnCameraCycle", bar.transform, new Vector2(0.376f, 0.16f), new Vector2(0.476f, 0.84f),
                "View: Overview", 12, () => controller?.CycleCameraMode());
            _cameraCycleBtnText = camBtn.label;

            _playbackStatusText = CreateText("PlaybackStatus", bar.transform, Vector2.zero, Vector2.zero,
                13, TextAnchor.MiddleLeft, Color.white, FontStyle.Bold);
            _playbackStatusText.rectTransform.anchorMin = new Vector2(0.486f, 0.15f);
            _playbackStatusText.rectTransform.anchorMax = new Vector2(0.65f, 0.85f);
            _playbackStatusText.rectTransform.offsetMin = Vector2.zero;
            _playbackStatusText.rectTransform.offsetMax = Vector2.zero;
            _playbackStatusText.text = "Frame 0/0 | 1.0x";

            _timelineSlider = CreateSlider(bar.transform, new Vector2(0.66f, 0.25f), new Vector2(0.988f, 0.75f));
            _timelineSlider.onValueChanged.AddListener(v =>
            {
                if (_suppressSliderCallback || controller == null) return;
                controller.ScrubToFraction(v);
            });
        }

        public void ShowError(string message)
        {
            EnsureUiBuilt();
            _errorBanner.SetActive(true);
            _errorText.text = $"REPLAY ERROR: {message}";
            if (_headerText != null)
                _headerText.text = "Kakao Mobility 3x3 Digital Twin | LOAD FAILED";
            if (_fleetSummaryText != null)
                _fleetSummaryText.text = "No valid replay loaded.\nVerify schema_version, city_config_hash, and JSONL integrity.";
            if (_incentiveLogText != null)
                _incentiveLogText.text = "Unavailable (replay load failed).";
            if (_catalogSummaryText != null)
                _catalogSummaryText.text = "Catalog: replay load failed.";
            for (int i = 0; i < 9; i++)
            {
                if (_zoneCellBg[i] != null)
                    _zoneCellBg[i].color = new Color(0.15f, 0.22f, 0.32f, 0.9f);
                if (_zoneCellHeaderText[i] != null)
                    _zoneCellHeaderText[i].text = $"Zone {CanonicalZones[i]}  [--]";
                if (_zoneCellText[i] != null)
                    _zoneCellText[i].text = "--";
            }
            if (_playbackStatusText != null)
                _playbackStatusText.text = "ERROR | 0/0";
        }

        public void ClearError()
        {
            EnsureUiBuilt();
            if (_errorBanner != null) _errorBanner.SetActive(false);
        }

        public void ClearIncentiveLog()
        {
            _recentIncentives.Clear();
            if (_incentiveLogText != null)
                _incentiveLogText.text = "No incentive events yet at this timestamp.";
        }

        public void RebuildIncentiveLogUpTo(List<ReplayFrame> frames, int frameIndex)
        {
            EnsureUiBuilt();
            _recentIncentives.Clear();
            if (frames == null || frames.Count == 0) return;

            int end = Mathf.Clamp(frameIndex, 0, frames.Count - 1);
            for (int i = end; i >= 0 && _recentIncentives.Count < 7; i--)
            {
                ReplayFrame f = frames[i];
                for (int j = f.incentiveEvents.Count - 1; j >= 0 && _recentIncentives.Count < 7; j--)
                {
                    IncentiveReplayEvent ev = f.incentiveEvents[j];
                    string entry = $"[t={f.tick}] {ev.vehicleId} -> {ev.targetZoneId} {ev.eventType} ({ev.amount:N0}, rem={ev.budgetRemaining:N0})";
                    _recentIncentives.Add(entry);
                }
            }

            if (_incentiveLogText != null)
            {
                _incentiveLogText.text = _recentIncentives.Count > 0
                    ? string.Join("\n", _recentIncentives)
                    : "No incentive events yet at this timestamp.";
            }
        }

        public void UpdateDisplay(
            ReplayHeader header,
            ReplayFrame frame,
            int frameIndex,
            int totalFrames,
            bool isPlaying,
            float speedMultiplier,
            int scenePassengerPoolCount,
            int sceneGeneralCount,
            int sceneAutonomousCount)
        {
            EnsureUiBuilt();
            if (header == null || frame == null) return;

            string modeTag = header.isTestFixture ? "TEST FIXTURE" : "ENGINE LOG";
            string scenLabel = FormatScenarioLabel(controller != null ? controller.CurrentScenarioName : "");
            string polLabel = FormatPolicyLabel(header.policyName);
            _headerText.text =
                $"[{modeTag}] {scenLabel} | {polLabel} | Run: {header.runId} | KST: {frame.timestamp} | Tick: {frame.tick}";

            UpdateFleetSummary(frame, scenePassengerPoolCount, sceneGeneralCount, sceneAutonomousCount);
            UpdateZoneMatrix(frame);
            UpdateButtonHighlights(header.policyName, speedMultiplier);
            UpdateCatalogSummary();

            if (_playPauseBtnText != null)
                _playPauseBtnText.text = isPlaying ? "Pause" : "Play";

            if (_cameraCycleBtnText != null && controller != null)
            {
                _cameraCycleBtnText.text = controller.CurrentCameraMode switch
                {
                    CameraViewMode.FollowTaxi => $"View: Follow",
                    CameraViewMode.Street => "View: Street",
                    _ => "View: Overview"
                };
            }

            _playbackStatusText.text =
                $"{(isPlaying ? "PLAYING" : "PAUSED")} | {frameIndex + 1}/{totalFrames} | {speedMultiplier:0.#}x";

            if (_timelineSlider != null && totalFrames > 1)
            {
                _suppressSliderCallback = true;
                _timelineSlider.value = (float)frameIndex / (totalFrames - 1);
                _suppressSliderCallback = false;
            }
        }

        private void UpdateFleetSummary(
            ReplayFrame frame,
            int scenePassengerPoolCount,
            int sceneGeneralCount,
            int sceneAutonomousCount)
        {
            int idle = 0, toPickup = 0, occupied = 0, repo = 0;
            foreach (VehicleReplayState v in frame.vehicles)
            {
                if (v.role != "taxi") continue;
                switch (v.status)
                {
                    case "idle": idle++; break;
                    case "to_pickup": toPickup++; break;
                    case "occupied": occupied++; break;
                    case "repositioning": repo++; break;
                }
            }

            int waiting = 0, assigned = 0, onboard = 0;
            foreach (PassengerReplayState p in frame.passengers)
            {
                if (p.status == "waiting") waiting++;
                else if (p.status == "assigned") assigned++;
                else if (p.status == "onboard") onboard++;
            }

            ReplayStatsSnapshot stats = controller != null
                ? controller.GetCurrentStats()
                : default;

            int taxiTotal = idle + toPickup + occupied + repo;
            var sb = new StringBuilder();
            sb.AppendLine($"Taxis: {taxiTotal} (Idle:{idle} Pickup:{toPickup} Occ:{occupied} Repo:{repo})");
            sb.AppendLine($"Beacons: Green=Idle  Amber=Pickup  Blue=Occ  Magenta=Repo");
            sb.AppendLine($"General Traffic: {sceneGeneralCount} | AV: {sceneAutonomousCount} | Pax Markers: {frame.passengers.Count}/{scenePassengerPoolCount}");
            sb.AppendLine($"Active Calls: Wait={waiting}  Asg={assigned}  Onboard={onboard}  Queue={frame.totalWaitingCalls}");
            sb.AppendLine($"Cumulative: Completed={stats.CompletedCalls}  Abandoned={stats.AbandonedCalls}");
            sb.AppendLine($"Mean Wait (to date): {stats.MeanWaitS:F1}s");
            sb.AppendLine($"Incentive Spent: {stats.IncentiveSpent:N0} pts | Rem: {frame.remainingBudget:N0} pts");

            if (frame.signals.Count > 0)
            {
                SignalReplayState sig = frame.signals[0];
                sb.AppendLine($"Signal ({sig.signalId}): EW={sig.ewState.ToUpper()} NS={sig.nsState.ToUpper()} ({sig.remainingS}s)");
            }

            _fleetSummaryText.text = sb.ToString();
        }

        private void UpdateZoneMatrix(ReplayFrame frame)
        {
            var map = new Dictionary<string, ZoneHudReplayState>(StringComparer.Ordinal);
            foreach (ZoneHudReplayState z in frame.zoneHud)
                map[z.zoneId] = z;

            for (int i = 0; i < 9; i++)
            {
                string zid = CanonicalZones[i];
                if (map.TryGetValue(zid, out ZoneHudReplayState z))
                {
                    Color lowCol = new Color(0.10f, 0.30f, 0.44f, 0.94f);
                    Color midCol = new Color(0.58f, 0.36f, 0.09f, 0.95f);
                    Color highCol = new Color(0.68f, 0.15f, 0.16f, 0.96f);

                    string badge;
                    Color bg;
                    if (z.pressureScore >= 10f)
                    {
                        badge = "SURGE";
                        float t = Mathf.Clamp01((z.pressureScore - 10f) / 15f);
                        bg = Color.Lerp(midCol, highCol, 0.55f + 0.45f * t);
                    }
                    else if (z.pressureScore >= 4f)
                    {
                        badge = "BUSY";
                        float t = Mathf.Clamp01((z.pressureScore - 4f) / 6f);
                        bg = Color.Lerp(lowCol, midCol, 0.45f + 0.55f * t);
                    }
                    else
                    {
                        badge = "OK";
                        bg = lowCol;
                    }

                    _zoneCellBg[i].color = bg;
                    if (_zoneCellHeaderText[i] != null)
                    {
                        _zoneCellHeaderText[i].text = $"Zone {zid}  [{badge}]";
                    }

                    string bonusStr = z.incentiveBonus >= 1f
                        ? $"+{z.incentiveBonus:N0} pts"
                        : "--";
                    _zoneCellText[i].text =
                        $"Dmd: {z.predictedDemand30m:F1} calls\n" +
                        $"Sup: {z.estimatedSupply30m:F1} (Idle {z.idleTaxis})\n" +
                        $"Ratio: {z.pressureScore:F1}x\n" +
                        $"Bonus: {bonusStr}";
                }
            }
        }

        private void UpdateButtonHighlights(string activePolicy, float activeSpeed)
        {
            int activeFleet = controller != null ? controller.CurrentFleetSize : 10;
            foreach (var kv in _fleetButtonBg)
            {
                kv.Value.color = kv.Key == activeFleet ? BtnActiveColor : BtnDefaultColor;
            }

            foreach (var kv in _policyButtonBg)
            {
                bool active = string.Equals(kv.Key, activePolicy, StringComparison.Ordinal);
                kv.Value.color = active
                    ? (kv.Key == "D_rl_value_dispatch" ? BtnPolicyDActiveColor : BtnActiveColor)
                    : BtnDefaultColor;
            }

            string activeScenario = controller != null ? controller.CurrentScenarioName : string.Empty;
            foreach (var kv in _scenarioButtonBg)
            {
                bool active = string.Equals(kv.Key, activeScenario, StringComparison.Ordinal);
                kv.Value.color = active ? BtnActiveColor : BtnDefaultColor;
            }

            CameraViewMode camMode = controller != null ? controller.CurrentCameraMode : CameraViewMode.Overview;
            foreach (var kv in _cameraButtonBg)
            {
                kv.Value.color = kv.Key == camMode ? BtnActiveColor : BtnDefaultColor;
            }

            foreach (var kv in _speedButtonBg)
            {
                kv.Value.color = Mathf.Approximately(kv.Key, activeSpeed) ? BtnActiveColor : BtnDefaultColor;
            }
        }

        private void UpdateCatalogSummary()
        {
            if (_catalogSummaryText == null || controller == null) return;
            DemoCatalogEntry entry = controller.GetSelectedCatalogEntry();
            string src = controller.Catalog != null ? controller.Catalog.dataSource : "direct_log";
            string camInfo = controller.CurrentCameraMode == CameraViewMode.FollowTaxi
                ? $"Follow ({controller.FollowedTaxiId})"
                : controller.CurrentCameraMode.ToString();

            if (entry != null)
            {
                _catalogSummaryText.text =
                    $"Source: {src} | Taxis: {entry.numTaxis} | Duration: {entry.durationS}s | Cam: {camInfo}\n" +
                    $"Run Summary -> Completed: {entry.completedCalls}/{entry.totalCalls} | Abandoned: {entry.abandonedCount}\n" +
                    $"Mean Wait: {entry.meanWaitS:F1}s | Unserved: {entry.unservedRate * 100f:F1}% | Cost: {entry.incentiveCost:N0} pts";
            }
            else
            {
                _catalogSummaryText.text =
                    $"Source: {src} | Cam: {camInfo}\n" +
                    $"Catalog entries loaded: {controller.CatalogEntries.Count}";
            }
        }

        private static string FormatPolicyLabel(string policy) => policy switch
        {
            "D_rl_value_dispatch" => "Policy D (RL v2)",
            "C_dynamic_incentive" => "Policy C (Incentive)",
            "A_baseline" => "Policy A (Baseline)",
            "B_reposition_zero_bonus" => "Policy B (Zero-Bonus)",
            _ => string.IsNullOrEmpty(policy) ? "Unknown Policy" : policy
        };

        private static string FormatScenarioLabel(string scenario) => scenario switch
        {
            "concentrated_demand" => "Concentrated Peak",
            "normal" => "Normal",
            "rain" => "Rain",
            "obstacle" => "Obstacle",
            "announced_event" => "Announced Event",
            "unannounced_event" => "Unannounced Event",
            _ => string.IsNullOrEmpty(scenario) ? "Demo" : scenario
        };

        private GameObject CreatePanel(string name, Transform parent, Vector2 anchorMin, Vector2 anchorMax,
            Vector2 offsetMin, Vector2 offsetMax, Color bgColor)
        {
            var go = new GameObject(name);
            go.transform.SetParent(parent, false);
            var rt = go.AddComponent<RectTransform>();
            rt.anchorMin = anchorMin;
            rt.anchorMax = anchorMax;
            rt.offsetMin = offsetMin;
            rt.offsetMax = offsetMax;
            var img = go.AddComponent<Image>();
            img.color = bgColor;
            return go;
        }

        private Text CreateText(string name, Transform parent, Vector2 offsetMin, Vector2 offsetMax,
            int fontSize, TextAnchor alignment, Color color, FontStyle style)
        {
            var go = new GameObject(name);
            go.transform.SetParent(parent, false);
            var rt = go.AddComponent<RectTransform>();
            rt.anchorMin = Vector2.zero;
            rt.anchorMax = Vector2.one;
            rt.offsetMin = offsetMin;
            rt.offsetMax = offsetMax;
            var txt = go.AddComponent<Text>();
            txt.font = _uiFont;
            txt.fontSize = fontSize;
            txt.alignment = alignment;
            txt.color = color;
            txt.fontStyle = style;
            txt.horizontalOverflow = HorizontalWrapMode.Wrap;
            txt.verticalOverflow = VerticalWrapMode.Overflow;
            return txt;
        }

        private (Image bg, Text label) CreateButton(string name, Transform parent, Vector2 anchorMin, Vector2 anchorMax,
            string label, int fontSize, Action onClick)
        {
            var go = new GameObject(name);
            go.transform.SetParent(parent, false);
            var rt = go.AddComponent<RectTransform>();
            rt.anchorMin = anchorMin;
            rt.anchorMax = anchorMax;
            rt.offsetMin = Vector2.zero;
            rt.offsetMax = Vector2.zero;
            var img = go.AddComponent<Image>();
            img.color = BtnDefaultColor;
            var btn = go.AddComponent<Button>();
            btn.onClick.AddListener(() => onClick?.Invoke());
            Text txt = CreateText("Label", go.transform, new Vector2(3f, 2f), new Vector2(-3f, -2f),
                fontSize, TextAnchor.MiddleCenter, Color.white, FontStyle.Bold);
            txt.text = label;
            return (img, txt);
        }

        private Slider CreateSlider(Transform parent, Vector2 anchorMin, Vector2 anchorMax)
        {
            var go = new GameObject("TimelineSlider");
            go.transform.SetParent(parent, false);
            var rt = go.AddComponent<RectTransform>();
            rt.anchorMin = anchorMin;
            rt.anchorMax = anchorMax;
            rt.offsetMin = Vector2.zero;
            rt.offsetMax = Vector2.zero;

            CreatePanel("Background", go.transform, new Vector2(0f, 0.35f), new Vector2(1f, 0.65f),
                Vector2.zero, Vector2.zero, new Color(0.25f, 0.28f, 0.35f, 1f));
            var fillArea = CreatePanel("FillArea", go.transform, new Vector2(0f, 0.35f), new Vector2(1f, 0.65f),
                Vector2.zero, Vector2.zero, Color.clear);
            var fill = CreatePanel("Fill", fillArea.transform, Vector2.zero, Vector2.one,
                Vector2.zero, Vector2.zero, new Color(0.20f, 0.75f, 0.95f, 1f));
            var handleArea = CreatePanel("HandleSlideArea", go.transform, Vector2.zero, Vector2.one,
                Vector2.zero, Vector2.zero, Color.clear);
            var handle = CreatePanel("Handle", handleArea.transform, new Vector2(0f, 0f), new Vector2(0f, 1f),
                new Vector2(-8f, 0f), new Vector2(8f, 0f), Color.white);

            var slider = go.AddComponent<Slider>();
            slider.fillRect = fill.GetComponent<RectTransform>();
            slider.handleRect = handle.GetComponent<RectTransform>();
            slider.minValue = 0f;
            slider.maxValue = 1f;
            slider.direction = Slider.Direction.LeftToRight;
            return slider;
        }
    }
}
