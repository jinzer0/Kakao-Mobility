using UnityEngine;

namespace KakaoMobility.City
{
    /// <summary>
    /// Renders logical 3x3 city grid boundaries, road axes (0..300m), and stop-line markers
    /// matching configs/city.yaml so Python coordinates can be visually compared against 3D map.
    /// Debug Gizmos are hidden by default to keep screenshots and play view clean.
    /// </summary>
    [ExecuteAlways]
    public sealed class CityGridOverlay : MonoBehaviour
    {
        public float gridOriginX = 0f;
        public float gridOriginZ = 0f;
        public float blockSizeM = 100f;
        public int rows = 3;
        public int cols = 3;
        public float overlayY = 0.15f;
        public bool drawInScene = false;
        public bool showDebugLines = false;

        private void OnDrawGizmos()
        {
            if (!showDebugLines || !drawInScene) return;

            float maxX = gridOriginX + cols * blockSizeM;
            float maxZ = gridOriginZ + rows * blockSizeM;

            Gizmos.color = new Color(0.1f, 0.85f, 1.0f, 0.85f);
            for (int r = 0; r <= rows; r++)
            {
                float z = gridOriginZ + r * blockSizeM;
                Gizmos.DrawLine(new Vector3(gridOriginX, overlayY, z), new Vector3(maxX, overlayY, z));
            }
            for (int c = 0; c <= cols; c++)
            {
                float x = gridOriginX + c * blockSizeM;
                Gizmos.DrawLine(new Vector3(x, overlayY, gridOriginZ), new Vector3(x, overlayY, maxZ));
            }

            // Draw stop lines (8m before each signalized intersection N_1_1..N_2_2)
            Gizmos.color = new Color(1.0f, 0.35f, 0.2f, 0.9f);
            float[] signalCoords = { 100f, 200f };
            foreach (float sx in signalCoords)
            {
                foreach (float sz in signalCoords)
                {
                    Gizmos.DrawWireSphere(new Vector3(sx, overlayY + 0.5f, sz), 2.5f);
                    Gizmos.DrawLine(new Vector3(sx - 8f, overlayY, sz - 4f), new Vector3(sx - 8f, overlayY, sz + 4f));
                    Gizmos.DrawLine(new Vector3(sx + 8f, overlayY, sz - 4f), new Vector3(sx + 8f, overlayY, sz + 4f));
                    Gizmos.DrawLine(new Vector3(sx - 4f, overlayY, sz - 8f), new Vector3(sx + 4f, overlayY, sz - 8f));
                    Gizmos.DrawLine(new Vector3(sx - 4f, overlayY, sz + 8f), new Vector3(sx + 4f, overlayY, sz + 8f));
                }
            }
        }
    }
}
