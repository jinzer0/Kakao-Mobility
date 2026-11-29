using KakaoMobility.Replay;
using UnityEngine;

namespace KakaoMobility.City
{
    /// <summary>
    /// Visual representation of a passenger capsule (simple figure) driven by replay state.
    /// Supports both fixed 5-passenger demo pool and dynamic experiment pool slots.
    /// </summary>
    public sealed class PassengerView : MonoBehaviour
    {
        public string passengerId;
        public string callId;
        public string currentStatus = "waiting";
        public string assignedVehicleId;
        public float waitSeconds;
        public float roadBaseY;

        public Renderer bodyRenderer;
        public Renderer haloRenderer;

        private MaterialPropertyBlock _mpb;
        private static readonly int BaseColorId = Shader.PropertyToID("_BaseColor");
        private static readonly int EmissiveColorId = Shader.PropertyToID("_EmissiveColor");

        private void Awake()
        {
            if (bodyRenderer == null) bodyRenderer = GetComponentInChildren<Renderer>();
            _mpb = new MaterialPropertyBlock();
        }

        public void ApplyReplayState(PassengerReplayState state, Transform attachedVehicle = null)
        {
            if (state == null)
            {
                gameObject.SetActive(false);
                return;
            }

            passengerId = state.passengerId;
            callId = state.callId;
            currentStatus = state.status;
            assignedVehicleId = state.assignedVehicleId;
            waitSeconds = state.waitS;

            bool visible = true;
            Vector3 targetPos = new Vector3(state.xM, roadBaseY + state.yM + 0.95f, state.zM);

            switch (state.status)
            {
                case "waiting":
                case "assigned":
                    visible = true;
                    break;
                case "onboard":
                    visible = true;
                    if (attachedVehicle != null)
                        targetPos = attachedVehicle.position + new Vector3(0f, 2.35f, 0f);
                    else
                        targetPos += new Vector3(0f, 1.4f, 0f);
                    break;
                case "completed":
                    visible = true; // Keep visible at dropoff marker in static/final frame inspection
                    targetPos = new Vector3(state.xM, roadBaseY + state.yM + 0.95f, state.zM);
                    break;
                case "cancelled":
                    visible = false;
                    break;
            }

            gameObject.SetActive(visible);
            transform.position = targetPos;
            UpdateVisualColor();
        }

        public void ResetToStandby(Vector3 standbyPosition)
        {
            currentStatus = "standby";
            callId = null;
            assignedVehicleId = null;
            waitSeconds = 0f;
            gameObject.SetActive(true);
            transform.position = standbyPosition;
            UpdateVisualColor();
        }

        public void UpdateVisualColor()
        {
            Color c = currentStatus switch
            {
                "waiting" => new Color(0.95f, 0.77f, 0.06f, 1.0f),   // Yellow
                "assigned" => new Color(0.90f, 0.49f, 0.13f, 1.0f),  // Orange
                "onboard" => new Color(0.0f, 0.85f, 0.95f, 1.0f),    // Cyan
                "completed" => new Color(0.18f, 0.80f, 0.44f, 1.0f), // Green
                "cancelled" => new Color(0.91f, 0.30f, 0.24f, 1.0f), // Red
                _ => new Color(0.85f, 0.85f, 0.90f, 1.0f)            // Standby light gray
            };

            if (_mpb == null) _mpb = new MaterialPropertyBlock();
            ApplyColorToRenderer(bodyRenderer, c, 0.8f);
            ApplyColorToRenderer(haloRenderer, c, 2.0f);
        }

        private void ApplyColorToRenderer(Renderer r, Color c, float emissiveBoost)
        {
            if (r == null) return;
            r.GetPropertyBlock(_mpb);
            _mpb.SetColor(BaseColorId, c);
            _mpb.SetColor(EmissiveColorId, c * emissiveBoost);
            r.SetPropertyBlock(_mpb);
        }
    }
}
