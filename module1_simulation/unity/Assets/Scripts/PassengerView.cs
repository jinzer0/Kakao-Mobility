using KakaoMobility.Replay;
using UnityEngine;

namespace KakaoMobility.City
{
    /// <summary>
    /// Visual representation of a 3D humanoid passenger driven by replay state.
    /// Supports both fixed 5-passenger demo pool and dynamic experiment pool slots.
    /// Raises and waves right arm when waiting/assigned to hail a taxi; hides humanoid body while onboard.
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
        public Renderer[] statusTintRenderers;
        public Transform humanoidVisualRoot;
        public Transform rightArmPivot;

        private MaterialPropertyBlock _mpb;
        private float _wavePhase;
        private static readonly int BaseColorId = Shader.PropertyToID("_BaseColor");
        private static readonly int EmissiveColorId = Shader.PropertyToID("_EmissiveColor");

        private void Awake()
        {
            if (bodyRenderer == null) bodyRenderer = GetComponentInChildren<Renderer>();
            if (humanoidVisualRoot == null)
            {
                Transform found = transform.Find("HumanoidVisual");
                if (found != null) humanoidVisualRoot = found;
            }
            if (rightArmPivot == null && humanoidVisualRoot != null)
            {
                rightArmPivot = humanoidVisualRoot.Find("RightArmPivot");
            }
            _mpb = new MaterialPropertyBlock();
            _wavePhase = ((passengerId ?? gameObject.name).GetHashCode() & 0xFF) * 0.13f;
        }

        private void Update()
        {
            if (!Application.isPlaying || rightArmPivot == null) return;
            if (currentStatus == "waiting" || currentStatus == "assigned")
            {
                float wave = Mathf.Sin(Time.time * 6.5f + _wavePhase) * 14f;
                rightArmPivot.localRotation = Quaternion.Euler(0f, 0f, 148f + wave);
            }
            else
            {
                rightArmPivot.localRotation = Quaternion.Euler(0f, 0f, -8f);
            }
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
            bool showHumanoidBody = true;
            Vector3 targetPos = new Vector3(state.xM, roadBaseY + state.yM, state.zM);

            switch (state.status)
            {
                case "waiting":
                case "assigned":
                    visible = true;
                    showHumanoidBody = true;
                    break;
                case "onboard":
                    visible = true;
                    // Seated inside the taxi: hide standing pedestrian mesh so nobody stands on the car roof
                    showHumanoidBody = false;
                    if (attachedVehicle != null)
                        targetPos = attachedVehicle.position + new Vector3(0f, 0.35f, 0f);
                    else
                        targetPos += new Vector3(0f, 0.35f, 0f);
                    break;
                case "completed":
                    visible = true;
                    showHumanoidBody = true;
                    targetPos = new Vector3(state.xM, roadBaseY + state.yM, state.zM);
                    break;
                case "cancelled":
                    visible = false;
                    showHumanoidBody = false;
                    break;
            }

            gameObject.SetActive(visible);
            transform.position = targetPos;

            if (humanoidVisualRoot != null)
            {
                humanoidVisualRoot.gameObject.SetActive(showHumanoidBody);
            }
            if (rightArmPivot != null)
            {
                rightArmPivot.localRotation = (currentStatus == "waiting" || currentStatus == "assigned")
                    ? Quaternion.Euler(0f, 0f, 148f)
                    : Quaternion.Euler(0f, 0f, -8f);
            }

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
            if (humanoidVisualRoot != null)
                humanoidVisualRoot.gameObject.SetActive(true);
            if (rightArmPivot != null)
                rightArmPivot.localRotation = Quaternion.Euler(0f, 0f, -8f);
            UpdateVisualColor();
        }

        public void UpdateVisualColor()
        {
            Color c = currentStatus switch
            {
                "waiting" => new Color(0.95f, 0.77f, 0.06f, 1.0f),   // Yellow jacket (hailing)
                "assigned" => new Color(0.95f, 0.48f, 0.10f, 1.0f),  // Orange jacket (taxi en route)
                "onboard" => new Color(0.0f, 0.85f, 0.95f, 1.0f),    // Cyan onboard marker
                "completed" => new Color(0.18f, 0.80f, 0.44f, 1.0f), // Green dropped off
                "cancelled" => new Color(0.91f, 0.30f, 0.24f, 1.0f), // Red
                _ => new Color(0.75f, 0.80f, 0.88f, 1.0f)            // Standby coat
            };

            if (_mpb == null) _mpb = new MaterialPropertyBlock();
            if (statusTintRenderers != null && statusTintRenderers.Length > 0)
            {
                foreach (Renderer r in statusTintRenderers)
                    ApplyColorToRenderer(r, c, 0.65f);
            }
            else
            {
                ApplyColorToRenderer(bodyRenderer, c, 0.65f);
            }
            ApplyColorToRenderer(haloRenderer, c, 2.2f);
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
