using KakaoMobility.Replay;
using UnityEngine;

namespace KakaoMobility.City
{
    /// <summary>
    /// Visualizes EW and NS signal phases at a signalized intersection from common.replay frames.
    /// </summary>
    public sealed class SignalView : MonoBehaviour
    {
        public string signalId;
        public string nodeId;
        public string ewState = "green";
        public string nsState = "red";
        public int remainingS;

        public Renderer ewBulbRenderer;
        public Renderer nsBulbRenderer;

        private MaterialPropertyBlock _mpb;
        private static readonly int BaseColorId = Shader.PropertyToID("_BaseColor");
        private static readonly int EmissiveColorId = Shader.PropertyToID("_EmissiveColor");

        private void Awake()
        {
            _mpb = new MaterialPropertyBlock();
            RefreshVisuals();
        }

        public void ApplyReplayState(SignalReplayState state)
        {
            if (state == null) return;
            ewState = state.ewState;
            nsState = state.nsState;
            remainingS = state.remainingS;
            RefreshVisuals();
        }

        public void RefreshVisuals()
        {
            if (_mpb == null) _mpb = new MaterialPropertyBlock();
            SetBulbColor(ewBulbRenderer, StateToColor(ewState));
            SetBulbColor(nsBulbRenderer, StateToColor(nsState));
        }

        private void SetBulbColor(Renderer r, Color c)
        {
            if (r == null) return;
            r.GetPropertyBlock(_mpb);
            _mpb.SetColor(BaseColorId, c);
            _mpb.SetColor(EmissiveColorId, c * 3.0f);
            r.SetPropertyBlock(_mpb);
        }

        private static Color StateToColor(string state) => state switch
        {
            "green" => new Color(0.15f, 0.95f, 0.35f, 1.0f),
            "yellow" => new Color(1.0f, 0.80f, 0.10f, 1.0f),
            "red" => new Color(0.95f, 0.18f, 0.18f, 1.0f),
            _ => Color.gray
        };
    }
}
