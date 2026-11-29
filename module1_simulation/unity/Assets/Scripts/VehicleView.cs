using System.Collections.Generic;
using KakaoMobility.Replay;
using UnityEngine;

namespace KakaoMobility.City
{
    /// <summary>
    /// Visual controller for a single vehicle driven exclusively by Python replay state.
    /// Handles position/yaw interpolation, wheel spin animation, status beacon, and optional trail.
    /// </summary>
    public sealed class VehicleView : MonoBehaviour
    {
        public string vehicleId;
        public string role = "general";
        public string bodyType = "sonata_taxi";
        public string currentStatus = "idle";
        public float currentSpeedMps;
        public float currentWheelSpinDps;
        public float roadBaseY;

        [Header("Visual Indicators")]
        public Renderer statusIndicatorRenderer;
        public LineRenderer trailRenderer;

        private readonly List<Transform> _wheelTransforms = new();
        private Animator[] _animators;
        private MaterialPropertyBlock _mpb;
        private Vector3 _targetPosition;
        private Quaternion _targetRotation;
        private bool _hasTarget;
        private readonly List<Vector3> _trailPoints = new();
        private const int MaxTrailPoints = 40;

        private static readonly int BaseColorId = Shader.PropertyToID("_BaseColor");
        private static readonly int EmissiveColorId = Shader.PropertyToID("_EmissiveColor");

        private void Awake()
        {
            CacheAnimatorsAndWheels();
            _mpb = new MaterialPropertyBlock();
            _targetPosition = transform.position;
            _targetRotation = transform.rotation;
        }

        public void CacheAnimatorsAndWheels()
        {
            _animators = GetComponentsInChildren<Animator>(true);
            _wheelTransforms.Clear();
            foreach (Transform t in GetComponentsInChildren<Transform>(true))
            {
                string n = t.name.ToLowerInvariant();
                if (n.Contains("wheel") || n.Contains("tire"))
                {
                    _wheelTransforms.Add(t);
                }
            }
        }

        public void ApplyReplayState(VehicleReplayState state, float interpFactor, bool immediate)
        {
            if (state == null) return;

            vehicleId = state.vehicleId;
            role = state.role;
            bodyType = state.bodyType;
            currentStatus = state.status;
            currentSpeedMps = state.speedMps;
            currentWheelSpinDps = state.wheelSpinDps;

            _targetPosition = new Vector3(state.xM, roadBaseY + state.yM, state.zM);
            _targetRotation = Quaternion.Euler(0f, state.yawDeg, 0f);
            _hasTarget = true;

            if (immediate)
            {
                transform.SetPositionAndRotation(_targetPosition, _targetRotation);
                RecordTrailPoint(_targetPosition);
            }
            else if (interpFactor >= 0f)
            {
                transform.position = Vector3.Lerp(transform.position, _targetPosition, Mathf.Clamp01(interpFactor));
                transform.rotation = Quaternion.Slerp(transform.rotation, _targetRotation, Mathf.Clamp01(interpFactor));
            }

            UpdateWheelAnimation(immediate ? 0f : Time.deltaTime);
            UpdateStatusColor();
        }

        public void ApplyInterpolatedState(VehicleReplayState from, VehicleReplayState to, float alpha)
        {
            if (from == null) return;
            if (to == null)
            {
                ApplyReplayState(from, 1f, true);
                return;
            }

            float t = Mathf.Clamp01(alpha);
            Vector3 p0 = new Vector3(from.xM, roadBaseY + from.yM, from.zM);
            Vector3 p1 = new Vector3(to.xM, roadBaseY + to.yM, to.zM);
            Quaternion r0 = Quaternion.Euler(0f, from.yawDeg, 0f);
            Quaternion r1 = Quaternion.Euler(0f, to.yawDeg, 0f);

            _targetPosition = Vector3.Lerp(p0, p1, t);
            _targetRotation = Quaternion.Slerp(r0, r1, t);
            transform.SetPositionAndRotation(_targetPosition, _targetRotation);

            var active = t < 0.5f ? from : to;
            currentStatus = active.status;
            currentSpeedMps = Mathf.Lerp(from.speedMps, to.speedMps, t);
            currentWheelSpinDps = Mathf.Lerp(from.wheelSpinDps, to.wheelSpinDps, t);

            RecordTrailPoint(_targetPosition);
            UpdateWheelAnimation(Time.deltaTime);
            UpdateStatusColor();
        }

        private void Update()
        {
            if (!Application.isPlaying || !_hasTarget) return;
            UpdateWheelAnimation(Time.deltaTime);
        }

        private void UpdateWheelAnimation(float dt)
        {
            float spinDps = currentWheelSpinDps > 0.01f
                ? currentWheelSpinDps
                : (currentSpeedMps > 0.05f ? currentSpeedMps * 36f : 0f);

            if (_animators != null)
            {
                float animSpeed = spinDps > 0.01f ? Mathf.Clamp(spinDps / 360f, 0.1f, 4f) : 0f;
                foreach (Animator anim in _animators)
                {
                    if (anim != null) anim.speed = animSpeed;
                }
            }

            if (dt > 0f && spinDps > 0.01f)
            {
                foreach (Transform wheel in _wheelTransforms)
                {
                    if (wheel != null)
                    {
                        wheel.Rotate(Vector3.right, spinDps * dt, Space.Self);
                    }
                }
            }
        }

        public void UpdateStatusColor()
        {
            if (statusIndicatorRenderer == null) return;
            if (_mpb == null) _mpb = new MaterialPropertyBlock();

            Color c = GetColorForRoleAndStatus(role, currentStatus);
            statusIndicatorRenderer.GetPropertyBlock(_mpb);
            _mpb.SetColor(BaseColorId, c);
            _mpb.SetColor(EmissiveColorId, c * 1.5f);
            statusIndicatorRenderer.SetPropertyBlock(_mpb);
        }

        public void ClearTrail()
        {
            _trailPoints.Clear();
            if (trailRenderer != null) trailRenderer.positionCount = 0;
        }

        private void RecordTrailPoint(Vector3 pos)
        {
            if (trailRenderer == null) return;
            Vector3 lifted = new Vector3(pos.x, pos.y + 0.35f, pos.z);
            if (_trailPoints.Count > 0 && Vector3.Distance(_trailPoints[_trailPoints.Count - 1], lifted) < 1.0f)
                return;
            _trailPoints.Add(lifted);
            if (_trailPoints.Count > MaxTrailPoints)
                _trailPoints.RemoveAt(0);
            trailRenderer.positionCount = _trailPoints.Count;
            trailRenderer.SetPositions(_trailPoints.ToArray());
        }

        public static Color GetColorForRoleAndStatus(string vehicleRole, string status)
        {
            if (vehicleRole == "autonomous")
                return new Color(0.0f, 0.90f, 1.0f, 1.0f); // Cyan for autonomous role
            if (vehicleRole == "general")
                return new Color(0.65f, 0.70f, 0.78f, 1.0f); // Neutral slate

            return status switch
            {
                "idle" => new Color(0.18f, 0.80f, 0.44f, 1.0f),         // Green
                "to_pickup" => new Color(0.95f, 0.61f, 0.07f, 1.0f),    // Amber
                "occupied" => new Color(0.20f, 0.60f, 0.86f, 1.0f),     // Blue
                "repositioning" => new Color(0.61f, 0.35f, 0.71f, 1.0f),// Purple
                _ => Color.white
            };
        }
    }
}
