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
    /// Displays simulation clock (Asia/Seoul), run metadata, 3x3 demand/supply/incentive matrix,
    /// fleet & queue summary, playback controls, and explicit validation error banner.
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
        private Slider _timelineSlider;
        private bool _suppressSliderCallback;
        private readonly Image[] _zoneCellBg = new Image[9];
        private readonly Text[] _zoneCellText = new Text[9];
        private readonly List<string> _recentIncentives = new();
        private Font _uiFont;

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
            BuildBottomPlaybackBar(canvasGo.transform);
        }

        private void BuildTopHeaderBar(Transform parent)
        {
            GameObject bar = CreatePanel("TopHeaderBar", parent, new Vector2(0f, 1f), new Vector2(1f, 1f),
                new Vector2(0f, -64f), new Vector2(0f, 0f), new Color(0.06f, 0.08f, 0.13f, 0.88f));
            _headerText = CreateText("HeaderText", bar.transform, new Vector2(16f, 4f), new Vector2(-16f, -4f),
                18, TextAnchor.MiddleLeft, Color.white, FontStyle.Bold);
            _headerText.text = "Kakao Mobility 3x3 Digital Twin | Waiting for replay log...";
        }

        private void BuildErrorBanner(Transform parent)
        {
            _errorBanner = CreatePanel("ErrorBanner", parent, new Vector2(0.15f, 0.84f), new Vector2(0.85f, 0.92f),
                Vector2.zero, Vector2.zero, new Color(0.75f, 0.12f, 0.12f, 0.95f));
            _errorText = CreateText("ErrorText", _errorBanner.transform, new Vector2(16f, 4f), new Vector2(-16f, -4f),
                17, TextAnchor.MiddleCenter, Color.white, FontStyle.Bold);
            _errorBanner.SetActive(false);
        }

        private void BuildLeftFleetPanel(Transform parent)
        {
            GameObject panel = CreatePanel("LeftFleetPanel", parent, new Vector2(0f, 0.18f), new Vector2(0f, 0.92f),
                new Vector2(16f, 0f), new Vector2(390f, -12f), new Color(0.06f, 0.08f, 0.13f, 0.82f));

            Text title = CreateText("FleetTitle", panel.transform, new Vector2(14f, -38f), new Vector2(-14f, -8f),
                16, TextAnchor.UpperLeft, new Color(0.40f, 0.85f, 1.0f), FontStyle.Bold);
            title.rectTransform.anchorMin = new Vector2(0f, 1f);
            title.rectTransform.anchorMax = new Vector2(1f, 1f);
            title.rectTransform.offsetMin = new Vector2(14f, -38f);
            title.rectTransform.offsetMax = new Vector2(-14f, -8f);
            title.text = "FLEET, QUEUE & BUDGET";

            _fleetSummaryText = CreateText("FleetBody", panel.transform, Vector2.zero, Vector2.zero,
                14, TextAnchor.UpperLeft, new Color(0.92f, 0.94f, 0.98f), FontStyle.Normal);
            _fleetSummaryText.rectTransform.anchorMin = new Vector2(0f, 0.42f);
            _fleetSummaryText.rectTransform.anchorMax = new Vector2(1f, 0.93f);
            _fleetSummaryText.rectTransform.offsetMin = new Vector2(14f, 6f);
            _fleetSummaryText.rectTransform.offsetMax = new Vector2(-14f, -6f);

            Text incTitle = CreateText("IncentiveTitle", panel.transform, Vector2.zero, Vector2.zero,
                15, TextAnchor.UpperLeft, new Color(1.0f, 0.80f, 0.25f), FontStyle.Bold);
            incTitle.rectTransform.anchorMin = new Vector2(0f, 0.36f);
            incTitle.rectTransform.anchorMax = new Vector2(1f, 0.42f);
            incTitle.rectTransform.offsetMin = new Vector2(14f, 0f);
            incTitle.rectTransform.offsetMax = new Vector2(-14f, 0f);
            incTitle.text = "RECENT INCENTIVE EVENTS";

            _incentiveLogText = CreateText("IncentiveBody", panel.transform, Vector2.zero, Vector2.zero,
                13, TextAnchor.UpperLeft, new Color(0.90f, 0.90f, 0.88f), FontStyle.Normal);
            _incentiveLogText.rectTransform.anchorMin = new Vector2(0f, 0.02f);
            _incentiveLogText.rectTransform.anchorMax = new Vector2(1f, 0.36f);
            _incentiveLogText.rectTransform.offsetMin = new Vector2(14f, 6f);
            _incentiveLogText.rectTransform.offsetMax = new Vector2(-14f, -4f);
        }

        private void BuildRightZoneMatrix(Transform parent)
        {
            GameObject panel = CreatePanel("RightZonePanel", parent, new Vector2(1f, 0.44f), new Vector2(1f, 0.92f),
                new Vector2(-430f, 0f), new Vector2(-16f, -12f), new Color(0.06f, 0.08f, 0.13f, 0.82f));

            Text title = CreateText("ZoneTitle", panel.transform, Vector2.zero, Vector2.zero,
                16, TextAnchor.MiddleLeft, new Color(0.40f, 0.85f, 1.0f), FontStyle.Bold);
            title.rectTransform.anchorMin = new Vector2(0f, 0.90f);
            title.rectTransform.anchorMax = new Vector2(1f, 1f);
            title.rectTransform.offsetMin = new Vector2(14f, 0f);
            title.rectTransform.offsetMax = new Vector2(-14f, -4f);
            title.text = "3x3 ZONE DEMAND / SUPPLY / INCENTIVE";

            // Render row 2 at top, row 0 at bottom to match North (+Z) up
            for (int r = 0; r < 3; r++)
            {
                for (int c = 0; c < 3; c++)
                {
                    int idx = r * 3 + c;
                    int visualRowFromBottom = r;
                    float xMin = 0.03f + c * 0.315f;
                    float xMax = xMin + 0.305f;
                    float yMin = 0.04f + visualRowFromBottom * 0.285f;
                    float yMax = yMin + 0.27f;

                    var cellGo = new GameObject($"ZoneCell_{r}_{c}");
                    cellGo.transform.SetParent(panel.transform, false);
                    var rt = cellGo.AddComponent<RectTransform>();
                    rt.anchorMin = new Vector2(xMin, yMin);
                    rt.anchorMax = new Vector2(xMax, yMax);
                    rt.offsetMin = Vector2.zero;
                    rt.offsetMax = Vector2.zero;

                    var img = cellGo.AddComponent<Image>();
                    img.color = new Color(0.15f, 0.22f, 0.32f, 0.9f);
                    _zoneCellBg[idx] = img;

                    Text cellText = CreateText($"ZoneText_{r}_{c}", cellGo.transform,
                        new Vector2(6f, 4f), new Vector2(-6f, -4f), 12, TextAnchor.MiddleLeft, Color.white, FontStyle.Normal);
                    cellText.text = $"{CanonicalZones[idx]}\nD:0.0 S:0.0\nIdle:0 P:0.0\nBonus:0";
                    _zoneCellText[idx] = cellText;
                }
            }
        }

        private void BuildBottomPlaybackBar(Transform parent)
        {
            GameObject bar = CreatePanel("BottomPlaybackBar", parent, new Vector2(0f, 0f), new Vector2(1f, 0f),
                new Vector2(16f, 14f), new Vector2(-16f, 82f), new Color(0.06f, 0.08f, 0.13f, 0.88f));

            CreateButton("BtnPlayPause", bar.transform, new Vector2(0.01f, 0.16f), new Vector2(0.10f, 0.84f),
                "Play / Pause", () => controller?.TogglePlayPause());
            CreateButton("BtnPrev", bar.transform, new Vector2(0.11f, 0.16f), new Vector2(0.16f, 0.84f),
                "< Prev", () => controller?.StepFrame(-1));
            CreateButton("BtnNext", bar.transform, new Vector2(0.17f, 0.16f), new Vector2(0.22f, 0.84f),
                "Next >", () => controller?.StepFrame(1));
            CreateButton("BtnSpeed", bar.transform, new Vector2(0.23f, 0.16f), new Vector2(0.30f, 0.84f),
                "Speed", () => controller?.CycleSpeed());

            _playbackStatusText = CreateText("PlaybackStatus", bar.transform, Vector2.zero, Vector2.zero,
                14, TextAnchor.MiddleLeft, Color.white, FontStyle.Bold);
            _playbackStatusText.rectTransform.anchorMin = new Vector2(0.315f, 0.15f);
            _playbackStatusText.rectTransform.anchorMax = new Vector2(0.55f, 0.85f);
            _playbackStatusText.rectTransform.offsetMin = Vector2.zero;
            _playbackStatusText.rectTransform.offsetMax = Vector2.zero;
            _playbackStatusText.text = "Frame 0 / 0 | 1.0x";

            _timelineSlider = CreateSlider(bar.transform, new Vector2(0.56f, 0.25f), new Vector2(0.985f, 0.75f));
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
            _headerText.text =
                $"[{modeTag}] Run: {header.runId}  |  Policy: {header.policyName}  |  " +
                $"KST: {frame.timestamp}  |  Tick: {frame.tick}";

            UpdateFleetSummary(frame, scenePassengerPoolCount, sceneGeneralCount, sceneAutonomousCount);
            UpdateZoneMatrix(frame);
            UpdateIncentiveFeed(frame);

            _playbackStatusText.text =
                $"{(isPlaying ? "PLAYING" : "PAUSED")}  |  Frame {frameIndex + 1}/{totalFrames}  |  {speedMultiplier:0.0}x";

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

            float avgWait = 0f;
            int waitingOrAssigned = 0;
            int onboard = 0;
            foreach (PassengerReplayState p in frame.passengers)
            {
                avgWait += p.waitS;
                if (p.status == "waiting" || p.status == "assigned") waitingOrAssigned++;
                else if (p.status == "onboard") onboard++;
            }
            if (frame.passengers.Count > 0) avgWait /= frame.passengers.Count;

            var sb = new StringBuilder();
            sb.AppendLine($"Taxis in Frame: {idle + toPickup + occupied + repo} (Idle:{idle} Pickup:{toPickup} Occ:{occupied} Repo:{repo})");
            sb.AppendLine($"General Vehicles: {sceneGeneralCount} (4 types x 5) | AV Role: {sceneAutonomousCount}");
            sb.AppendLine($"Visible Pax Pool: {frame.passengers.Count}/{Mathf.Max(frame.visiblePassengerPoolCount, scenePassengerPoolCount)}");
            sb.AppendLine($"Active Pax: Wait/Asg={waitingOrAssigned}, Onboard={onboard}");
            sb.AppendLine($"Total Queue Calls: {frame.totalWaitingCalls}");
            sb.AppendLine($"Mean Sample Wait: {avgWait:F1}s");
            sb.AppendLine($"Remaining Budget: {frame.remainingBudget:N0} pts");

            if (frame.signals.Count > 0)
            {
                SignalReplayState sig = frame.signals[0];
                sb.AppendLine($"Sample Signal ({sig.signalId}): EW={sig.ewState.ToUpper()} NS={sig.nsState.ToUpper()} ({sig.remainingS}s)");
            }

            _fleetSummaryText.text = sb.ToString();
        }

        private void UpdateZoneMatrix(ReplayFrame frame)
        {
            var map = new Dictionary<string, ZoneHudReplayState>(StringComparer.Ordinal);
            foreach (ZoneHudReplayState z in frame.zoneHud)
            {
                map[z.zoneId] = z;
            }

            for (int i = 0; i < 9; i++)
            {
                string zid = CanonicalZones[i];
                if (map.TryGetValue(zid, out ZoneHudReplayState z))
                {
                    float norm = Mathf.Clamp01(z.pressureScore / 15f);
                    _zoneCellBg[i].color = Color.Lerp(
                        new Color(0.12f, 0.30f, 0.42f, 0.92f),
                        new Color(0.82f, 0.22f, 0.16f, 0.95f),
                        norm);
                    _zoneCellText[i].text =
                        $"{zid}\nD:{z.predictedDemand30m:F1} S:{z.estimatedSupply30m:F1}\n" +
                        $"Idle:{z.idleTaxis} P:{z.pressureScore:F2}\nBonus:{z.incentiveBonus:N0}";
                }
            }
        }

        private void UpdateIncentiveFeed(ReplayFrame frame)
        {
            foreach (IncentiveReplayEvent ev in frame.incentiveEvents)
            {
                string entry = $"[t={frame.tick}] {ev.vehicleId} -> {ev.targetZoneId} {ev.eventType} ({ev.amount:N0}, rem={ev.budgetRemaining:N0})";
                if (_recentIncentives.Count == 0 || _recentIncentives[0] != entry)
                {
                    _recentIncentives.Insert(0, entry);
                    if (_recentIncentives.Count > 6) _recentIncentives.RemoveAt(_recentIncentives.Count - 1);
                }
            }

            _incentiveLogText.text = _recentIncentives.Count > 0
                ? string.Join("\n", _recentIncentives)
                : "No incentive events yet at this timestamp.";
        }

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

        private void CreateButton(string name, Transform parent, Vector2 anchorMin, Vector2 anchorMax,
            string label, Action onClick)
        {
            var go = new GameObject(name);
            go.transform.SetParent(parent, false);
            var rt = go.AddComponent<RectTransform>();
            rt.anchorMin = anchorMin;
            rt.anchorMax = anchorMax;
            rt.offsetMin = Vector2.zero;
            rt.offsetMax = Vector2.zero;
            var img = go.AddComponent<Image>();
            img.color = new Color(0.18f, 0.34f, 0.56f, 0.95f);
            var btn = go.AddComponent<Button>();
            btn.onClick.AddListener(() => onClick?.Invoke());
            Text txt = CreateText("Label", go.transform, Vector2.zero, Vector2.zero, 13, TextAnchor.MiddleCenter, Color.white, FontStyle.Bold);
            txt.text = label;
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

            var bg = CreatePanel("Background", go.transform, new Vector2(0f, 0.35f), new Vector2(1f, 0.65f),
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
