using System;
using System.IO;
using UnityEditor;
using UnityEngine;

namespace KakaoMobility.Editor
{
    public static class AssetRestorer
    {
        private static readonly string[] PackageSubPaths =
        {
            "map/street_main.unitypackage",
            "effect/MapSetting_2.unitypackage",
            "object/car_taxi.unitypackage",
            "object/obs_car_1.unitypackage",
            "object/obs_car_2.unitypackage",
            "object/obs_kickboard.unitypackage",
            "animation/carwheel_move.unitypackage",
            "animation/kickboard_fall.unitypackage"
        };

        [MenuItem("KakaoMobility/0. Restore Provided Packages (Order 1->8)")]
        public static void RestoreAllPackages()
        {
            string modelingDir = ResolveModelingDirectory();

            foreach (string subPath in PackageSubPaths)
            {
                string fullPath = Path.Combine(modelingDir, subPath);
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

        private static string ResolveModelingDirectory()
        {
            string repoRoot = Path.GetFullPath(Path.Combine(Application.dataPath, "..", "..", ".."));
            string[] candidates =
            {
                TryGetCliArg("-modelingDir"),
                Environment.GetEnvironmentVariable("KAKAO_MOBILITY_MODELING_DIR"),
                Path.Combine(repoRoot, "Modeling")
            };

            foreach (string raw in candidates)
            {
                if (string.IsNullOrWhiteSpace(raw)) continue;
                string full = Path.IsPathRooted(raw) ? raw : Path.GetFullPath(Path.Combine(repoRoot, raw));
                if (Directory.Exists(full))
                {
                    if (File.Exists(Path.Combine(full, PackageSubPaths[0])))
                        return full;
                    string nested = Path.Combine(full, "Modeling");
                    if (Directory.Exists(nested) && File.Exists(Path.Combine(nested, PackageSubPaths[0])))
                        return nested;
                }
            }

            throw new DirectoryNotFoundException(
                "Could not locate Modeling/ directory. Provide -modelingDir <path>, set KAKAO_MOBILITY_MODELING_DIR, or place Modeling/ at repository root.");
        }

        private static string TryGetCliArg(string flag)
        {
            string[] args = Environment.GetCommandLineArgs();
            for (int i = 0; i < args.Length - 1; i++)
            {
                if (string.Equals(args[i], flag, StringComparison.Ordinal))
                    return args[i + 1];
            }
            return null;
        }
    }
}
