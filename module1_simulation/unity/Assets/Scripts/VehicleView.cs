using System.Collections.Generic;
using KakaoMobility.Replay;
using UnityEngine;

namespace KakaoMobility.City
{
    /// <summary>
    /// Visual controller for a single vehicle driven exclusively by Python replay state.
    /// Handles position/yaw interpolation, wheel spin animation, status beacon/halo, and optional debug trail.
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
        public float rightLaneOffsetM = 3.5f;

        [Header("Visual Indicators")]
        public Renderer statusIndicatorRenderer;
        public LineRenderer trailRenderer;
        public bool showDebugLines = false;

        private readonly List<Transform> _wheelTransforms = new();
        private Animator[] _animators;
        private MaterialPropertyBlock _mpb;
        private Renderer _overviewHaloRenderer;
        private Vector3 _targetPosition;
        private Quaternion _targetRotation;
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
            ApplyVisualSettings();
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

        public void ApplyVisualSettings()
        {
            if (_mpb == null) _mpb = new MaterialPropertyBlock();

            if (trailRenderer != null)
            {
                trailRenderer.enabled = showDebugLines;
                if (!showDebugLines)
                {
                    _trailPoints.Clear();
                    trailRenderer.positionCount = 0;
                }
            }

            if (role == "taxi")
            {
                if (statusIndicatorRenderer != null)
                {
                    statusIndicatorRenderer.enabled = true;
                    statusIndicatorRenderer.transform.localPosition = new Vector3(0f, 2.05f, 0f);
                    statusIndicatorRenderer.transform.localScale = new Vector3(0.65f, 0.42f, 0.65f);
                }
                EnsureOverviewHalo(enabled: true);
            }
            else if (role == "autonomous")
            {
                if (statusIndicatorRenderer != null)
                {
                    statusIndicatorRenderer.enabled = true;
                    statusIndicatorRenderer.transform.localPosition = new Vector3(0f, 2.55f, 0f);
                    statusIndicatorRenderer.transform.localScale = new Vector3(1.25f, 0.95f, 1.25f);
                }
                EnsureOverviewHalo(enabled: false);
            }
            else
            {
                // Keep general traffic visually clean without floating status spheres
                if (statusIndicatorRenderer != null)
                    statusIndicatorRenderer.enabled = false;
                EnsureOverviewHalo(enabled: false);
            }

            UpdateStatusColor();
        }

        private void EnsureOverviewHalo(bool enabled)
        {
            Transform existing = transform.Find("OverviewHalo");
            if (existing != null)
            {
                _overviewHaloRenderer = existing.GetComponent<Renderer>();
                existing.gameObject.SetActive(enabled);
                return;
            }
            if (!enabled) return;

            var haloGo = GameObject.CreatePrimitive(PrimitiveType.Cylinder);
            haloGo.name = "OverviewHalo";
            haloGo.transform.SetParent(transform, false);
            haloGo.transform.localPosition = new Vector3(0f, 0.06f, 0f);
            haloGo.transform.localScale = new Vector3(2.8f, 0.02f, 5.2f);

            Collider col = haloGo.GetComponent<Collider>();
            if (col != null)
            {
                if (Application.isPlaying) Destroy(col);
                else DestroyImmediate(col);
            }

            _overviewHaloRenderer = haloGo.GetComponent<Renderer>();
            if (_overviewHaloRenderer != null && statusIndicatorRenderer != null && statusIndicatorRenderer.sharedMaterial != null)
            {
                _overviewHaloRenderer.sharedMaterial = statusIndicatorRenderer.sharedMaterial;
            }
        }

        public void ApplyReplayState(VehicleReplayState state, float interpFactor, bool immediate)
        {
            if (state == null) return;

            bool roleChanged = !string.Equals(role, state.role, System.StringComparison.Ordinal);
            vehicleId = state.vehicleId;
            role = state.role;
            bodyType = state.bodyType;
            currentStatus = state.status;
            currentSpeedMps = state.speedMps;
            currentWheelSpinDps = state.wheelSpinDps;

            if (roleChanged)
                ApplyVisualSettings();

            _targetPosition = ComputeVisualPosition(state.xM, state.yM, state.zM, state.yawDeg, state.speedMps);
            _targetRotation = Quaternion.Euler(0f, state.yawDeg, 0f);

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
            float interpSpeed = Mathf.Lerp(from.speedMps, to.speedMps, t);
            Vector3 p0 = ComputeVisualPosition(from.xM, from.yM, from.zM, from.yawDeg, from.speedMps);
            Vector3 p1 = ComputeVisualPosition(to.xM, to.yM, to.zM, to.yawDeg, to.speedMps);
            Quaternion r0 = Quaternion.Euler(0f, from.yawDeg, 0f);
            Quaternion r1 = Quaternion.Euler(0f, to.yawDeg, 0f);

            _targetPosition = Vector3.Lerp(p0, p1, t);
            _targetRotation = Quaternion.Slerp(r0, r1, t);
            transform.SetPositionAndRotation(_targetPosition, _targetRotation);

            var active = t < 0.5f ? from : to;
            currentStatus = active.status;
            currentSpeedMps = interpSpeed;
            currentWheelSpinDps = Mathf.Lerp(from.wheelSpinDps, to.wheelSpinDps, t);

            RecordTrailPoint(_targetPosition);
            UpdateWheelAnimation(Time.deltaTime);
            UpdateStatusColor();
        }

        private Vector3 ComputeVisualPosition(float xM, float yM, float zM, float yawDeg, float speedMps)
        {
            Quaternion rot = Quaternion.Euler(0f, yawDeg, 0f);
            Vector3 forward = rot * Vector3.forward;
            Vector3 right = rot * Vector3.right;
            Vector3 basePos = new Vector3(xM, roadBaseY + yM, zM);

            // Right-hand traffic lane offset (road is 16m wide: +-8m; +3.5m centers vehicles in right lane)
            Vector3 pos = basePos + right * rightLaneOffsetM;

            // Keep vehicles stopped at red-light stop lines (8m from intersection center) cleanly behind the crosswalk
            if (speedMps < 1.5f)
            {
                float nearestIxX = Mathf.Round(xM / 100f) * 100f;
                float nearestIxZ = Mathf.Round(zM / 100f) * 100f;
                Vector3 toIx = new Vector3(nearestIxX - xM, 0f, nearestIxZ - zM);
                float distToIx = toIx.magnitude;
                if (distToIx >= 4.0f && distToIx <= 12.0f && Vector3.Dot(toIx.normalized, forward) > 0.5f)
                {
                    float stopFactor = 1f - Mathf.Clamp01(speedMps / 1.5f);
                    pos -= forward * (3.2f * stopFactor);
                }
            }

            return pos;
        }

        public void StopWheelAnimation()
        {
            UpdateWheelAnimation(0f);
        }

        private void UpdateWheelAnimation(float dt)
        {
            float spinDps = currentWheelSpinDps > 0.01f
                ? currentWheelSpinDps
                : (currentSpeedMps > 0.05f ? currentSpeedMps * 36f : 0f);

            if (_animators != null)
            {
                float animSpeed = (dt > 0f && spinDps > 0.01f) ? Mathf.Clamp(spinDps / 360f, 0.1f, 4f) : 0f;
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
            if (_mpb == null) _mpb = new MaterialPropertyBlock();

            Color c = GetColorForRoleAndStatus(role, currentStatus);
            float emissiveBoost = role == "taxi" ? 3.2f : (role == "autonomous" ? 2.4f : 0.2f);

            if (statusIndicatorRenderer != null && statusIndicatorRenderer.enabled)
            {
                statusIndicatorRenderer.GetPropertyBlock(_mpb);
                _mpb.SetColor(BaseColorId, c);
                _mpb.SetColor(EmissiveColorId, c * emissiveBoost);
                statusIndicatorRenderer.SetPropertyBlock(_mpb);
            }

            if (_overviewHaloRenderer != null && _overviewHaloRenderer.gameObject.activeSelf)
            {
                _overviewHaloRenderer.GetPropertyBlock(_mpb);
                _mpb.SetColor(BaseColorId, c);
                _mpb.SetColor(EmissiveColorId, c * 3.5f);
                _overviewHaloRenderer.SetPropertyBlock(_mpb);
            }
        }

        public void ClearTrail()
        {
            _trailPoints.Clear();
            if (trailRenderer != null)
            {
                trailRenderer.positionCount = 0;
                trailRenderer.enabled = showDebugLines;
            }
        }

        private void RecordTrailPoint(Vector3 pos)
        {
            if (!showDebugLines || trailRenderer == null)
            {
                if (trailRenderer != null && trailRenderer.enabled)
                {
                    trailRenderer.enabled = false;
                    trailRenderer.positionCount = 0;
                }
                return;
            }

            trailRenderer.enabled = true;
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
                return new Color(0.0f, 0.92f, 1.0f, 1.0f); // Cyan for autonomous role
            if (vehicleRole == "general")
                return new Color(0.55f, 0.60f, 0.68f, 1.0f); // Neutral slate

            return status switch
            {
                "idle" => new Color(0.14f, 0.92f, 0.40f, 1.0f),         // Bright Green
                "to_pickup" => new Color(1.00f, 0.78f, 0.08f, 1.0f),    // Bright Amber / Yellow
                "occupied" => new Color(0.10f, 0.72f, 1.00f, 1.0f),     // Bright Blue / Cyan
                "repositioning" => new Color(0.95f, 0.20f, 0.90f, 1.0f),// Bright Magenta
                _ => Color.white
            };
        }
    }
}
