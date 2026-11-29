using System;
using System.IO;
using UnityEditor;
using UnityEngine;

namespace KakaoMobility.Editor
{
    public static class AssetRestorer
    {
        private static readonly string[] RelativePackagePaths =
        {
            "Modeling/map/street_main.unitypackage",
            "Modeling/effect/MapSetting_2.unitypackage",
            "Modeling/object/car_taxi.unitypackage",
            "Modeling/object/obs_car_1.unitypackage",
            "Modeling/object/obs_car_2.unitypackage",
            "Modeling/object/obs_kickboard.unitypackage",
            "Modeling/animation/carwheel_move.unitypackage",
            "Modeling/animation/kickboard_fall.unitypackage"
        };

        private const string FallbackMainRepoModeling = "/Users/kjy/Desktop/Codes/university/university_26-2/Kakao-Mobility";

        [MenuItem("KakaoMobility/0. Restore Provided Packages (Order 1->8)")]
        public static void RestoreAllPackages()
        {
            string repoRoot = Path.GetFullPath(Path.Combine(Application.dataPath, "..", "..", ".."));
            string modelingRoot = Directory.Exists(Path.Combine(repoRoot, "Modeling"))
                ? repoRoot
                : FallbackMainRepoModeling;

            foreach (string relPath in RelativePackagePaths)
            {
                string fullPath = Path.Combine(modelingRoot, relPath);
                if (!File.Exists(fullPath))
                {
                    throw new FileNotFoundException($"Provided unitypackage not found: {fullPath}");
                }
                Debug.Log($"[AssetRestorer] Importing {fullPath}...");
                AssetDatabase.ImportPackage(fullPath, false);
            }

            AssetDatabase.Refresh();
            AssetSetupAndInspect.SetupAll();
            Debug.Log("[AssetRestorer] Restored all 8 packages + HDRP + Kenney Car Kit.");
        }
    }
}
