using System;
using System.Collections.Generic;
using System.IO;
using System.Text;
using KakaoMobility.City;
using KakaoMobility.Replay;
using UnityEditor;
using UnityEditor.SceneManagement;
using UnityEngine;
using UnityEngine.SceneManagement;

namespace KakaoMobility.Editor
{
    public static class SceneValidator
    {
        private const string ScenePath = TaxiCitySceneBuilder.ScenePath;
        private const string FixtureRelPath = "../../tests/contracts/fixtures/replay_sample.jsonl";

        [MenuItem("KakaoMobility/3. Run Automated Scene & Replay Validation")]
        public static void ValidateAll()
        {
            Scene scene = EditorSceneManager.OpenScene(ScenePath, OpenSceneMode.Single);
            if (!scene.IsValid())
                throw new InvalidOperationException($"Cannot open scene: {ScenePath}");

            var errors = new List<string>();
            var counts = ValidateV01Entities(scene, errors);
            ValidateSceneReferencesAndPhysics(scene, errors);
            ValidateReplayLoaderContracts(errors);

            string reportDir = Path.GetFullPath(Path.Combine(Application.dataPath, "../../../outputs/w3/validation"));
            Directory.CreateDirectory(reportDir);
            string reportPath = Path.Combine(reportDir, "scene_validation_report.json");

            string json = BuildReportJson(counts, errors);
            File.WriteAllText(reportPath, json, Encoding.UTF8);
            Debug.Log($"[SceneValidator] Report written to {reportPath}\n{json}");

            if (errors.Count > 0)
            {
                throw new InvalidOperationException($"SceneValidator failed with {errors.Count} error(s):\n- " + string.Join("\n- ", errors));
            }
            Debug.Log("[SceneValidator] ALL VALIDATIONS PASSED (exit 0).");
        }

        [MenuItem("KakaoMobility/4. Capture HDRP Verification Screenshots")]
        public static void CaptureVerificationScreenshots()
        {
            if (SystemInfo.graphicsDeviceType == UnityEngine.Rendering.GraphicsDeviceType.Null)
                throw new InvalidOperationException("Cannot capture real HDRP screenshots with -nographics (Null graphics device).");

            Scene scene = EditorSceneManager.OpenScene(ScenePath, OpenSceneMode.Single);
            var ctrl = UnityEngine.Object.FindFirstObjectByType<ReplayController>();
            var hud = UnityEngine.Object.FindFirstObjectByType<SimulationHUD>();
            Camera cam = Camera.main;
            if (ctrl == null || hud == null || cam == null)
                throw new InvalidOperationException("Missing ReplayController, SimulationHUD, or Main Camera.");

            string outDir = Path.GetFullPath(Path.Combine(Application.dataPath, "../../../outputs/w3/hdrp_verify_001"));
            Directory.CreateDirectory(outDir);

            string fixturePath = ReplayController.ResolvePath(FixtureRelPath);
            if (!ctrl.LoadReplayFile(fixturePath))
                throw new InvalidOperationException($"Failed to load fixture: {ctrl.LastError}");

            // Warmup HDRP shaders/volumes/decals with 3 render passes before capturing Shot 1
            ctrl.ApplyFrameImmediate(0);
            cam.transform.position = new Vector3(330f, 250f, -85f);
            cam.transform.LookAt(new Vector3(145f, 0f, 150f));
            var warmupRt = new RenderTexture(1920, 1080, 24, RenderTextureFormat.ARGB32, RenderTextureReadWrite.sRGB);
            cam.targetTexture = warmupRt;
            for (int w = 0; w < 3; w++) cam.Render();
            cam.targetTexture = null;
            warmupRt.Release();
            UnityEngine.Object.DestroyImmediate(warmupRt);

            // Shot 1: Overview frame 0 (tick=0)
            RenderCameraToPng(cam, Path.Combine(outDir, "01_city_overview_frame0.png"), 1920, 1080);

            // Shot 2: Overview frame 1 (tick=10, onboard + incentive)
            ctrl.ApplyFrameImmediate(1);
            RenderCameraToPng(cam, Path.Combine(outDir, "02_city_pickup_frame1.png"), 1920, 1080);

            // Shot 3: Street-level close-up along open Z=0 avenue showing Taxi, 4 General types, Passenger & Pangyo skyline
            ctrl.ApplyFrameImmediate(0);
            cam.transform.position = new Vector3(256f, 10f, -24f);
            cam.transform.LookAt(new Vector3(246f, 1.5f, 2f));
            RenderCameraToPng(cam, Path.Combine(outDir, "03_street_closeup_v01.png"), 1920, 1080);

            // Shot 4: Error banner verification (missing log never shows success)
            ctrl.LoadReplayFile("/nonexistent/missing_replay.jsonl");
            cam.transform.position = new Vector3(330f, 250f, -85f);
            cam.transform.LookAt(new Vector3(145f, 0f, 150f));
            RenderCameraToPng(cam, Path.Combine(outDir, "04_error_banner_missing_log.png"), 1920, 1080);

            Debug.Log($"[SceneValidator] Captured 4 HDRP screenshots in {outDir}");
        }

        private static void RenderCameraToPng(Camera cam, string filePath, int width, int height)
        {
            var rt = new RenderTexture(width, height, 24, RenderTextureFormat.ARGB32, RenderTextureReadWrite.sRGB);
            var prevTarget = cam.targetTexture;
            var prevActive = RenderTexture.active;
            try
            {
                cam.targetTexture = rt;
                cam.Render();
                RenderTexture.active = rt;
                var tex = new Texture2D(width, height, TextureFormat.RGB24, false);
                tex.ReadPixels(new Rect(0, 0, width, height), 0, 0);
                tex.Apply();
                byte[] bytes = tex.EncodeToPNG();
                File.WriteAllBytes(filePath, bytes);
                UnityEngine.Object.DestroyImmediate(tex);
                Debug.Log($"[Screenshot] Saved {filePath} ({bytes.Length} bytes)");
            }
            finally
            {
                cam.targetTexture = prevTarget;
                RenderTexture.active = prevActive;
                rt.Release();
                UnityEngine.Object.DestroyImmediate(rt);
            }
        }

        private static Dictionary<string, int> ValidateV01Entities(Scene scene, List<string> errors)
        {
            var counts = new Dictionary<string, int>
            {
                ["passengers"] = 0,
                ["taxis"] = 0,
                ["general_total"] = 0,
                ["porter_truck"] = 0,
                ["sportage_suv"] = 0,
                ["kenney_sedan"] = 0,
                ["kenney_van"] = 0,
                ["autonomous"] = 0,
                ["obstacles"] = 0
            };

            var seenIds = new HashSet<string>(StringComparer.Ordinal);
            foreach (GameObject root in scene.GetRootGameObjects())
            {
                foreach (CityEntityTag tag in root.GetComponentsInChildren<CityEntityTag>(true))
                {
                    if (string.IsNullOrEmpty(tag.entityId))
                        errors.Add($"Empty entityId on '{tag.gameObject.name}'.");
                    else if (!seenIds.Add(tag.entityId))
                        errors.Add($"Duplicate entityId '{tag.entityId}'.");

                    if (tag.GetComponents<CityEntityTag>().Length > 1)
                        errors.Add($"Multiple CityEntityTag components on '{tag.gameObject.name}'.");

                    switch (tag.role)
                    {
                        case EntityRole.Passenger:
                            counts["passengers"]++;
                            break;
                        case EntityRole.Taxi:
                            counts["taxis"]++;
                            break;
                        case EntityRole.AutonomousVehicle:
                            counts["autonomous"]++;
                            break;
                        case EntityRole.Obstacle:
                            counts["obstacles"]++;
                            break;
                        case EntityRole.GeneralVehicle:
                            counts["general_total"]++;
                            switch (tag.generalBodyType)
                            {
                                case GeneralBodyType.PorterTruck: counts["porter_truck"]++; break;
                                case GeneralBodyType.SportageSuv: counts["sportage_suv"]++; break;
                                case GeneralBodyType.KenneySedan: counts["kenney_sedan"]++; break;
                                case GeneralBodyType.KenneyVan: counts["kenney_van"]++; break;
                                default: errors.Add($"GeneralVehicle '{tag.entityId}' missing generalBodyType."); break;
                            }
                            break;
                    }
                }
            }

            void CheckExact(string key, int expected)
            {
                if (counts[key] != expected)
                    errors.Add($"V01 count mismatch for '{key}': got {counts[key]}, expected {expected}.");
            }

            CheckExact("passengers", 5);
            CheckExact("taxis", 3);
            CheckExact("general_total", 20);
            CheckExact("porter_truck", 5);
            CheckExact("sportage_suv", 5);
            CheckExact("kenney_sedan", 5);
            CheckExact("kenney_van", 5);
            CheckExact("autonomous", 1);
            CheckExact("obstacles", 2);

            return counts;
        }

        private static void ValidateSceneReferencesAndPhysics(Scene scene, List<string> errors)
        {
            int missingScripts = 0;
            int errorShaders = 0;
            int nonKinematicBodies = 0;

            foreach (GameObject root in scene.GetRootGameObjects())
            {
                foreach (Transform t in root.GetComponentsInChildren<Transform>(true))
                {
                    missingScripts += GameObjectUtility.GetMonoBehavioursWithMissingScriptCount(t.gameObject);
                }
                foreach (Renderer r in root.GetComponentsInChildren<Renderer>(true))
                {
                    foreach (Material m in r.sharedMaterials)
                    {
                        if (m == null)
                        {
                            errors.Add($"Null material on renderer '{r.gameObject.name}'.");
                            continue;
                        }
                        if (m.shader == null || m.shader.name == "Hidden/InternalErrorShader")
                        {
                            errorShaders++;
                            errors.Add($"Broken/Error shader on material '{m.name}' in '{r.gameObject.name}'.");
                        }
                    }
                }
                foreach (Rigidbody rb in root.GetComponentsInChildren<Rigidbody>(true))
                {
                    if (!rb.isKinematic) nonKinematicBodies++;
                }
            }

            if (missingScripts > 0) errors.Add($"Scene contains {missingScripts} missing script(s).");
            if (nonKinematicBodies > 0) errors.Add($"Scene contains {nonKinematicBodies} non-kinematic Rigidbody(s).");
        }

        private static void ValidateReplayLoaderContracts(List<string> errors)
        {
            string fixturePath = ReplayController.ResolvePath(FixtureRelPath);
            ReplayLogData data = ReplayLoader.LoadFromFile(fixturePath);
            if (data.Header.runId != "fixture_replay_001" || data.Frames.Count != 3 || !data.Header.isTestFixture)
                errors.Add("Fixture replay_sample.jsonl parsed with unexpected header/frame values.");

            // Negative contract tests
            ExpectThrows(() => ReplayLoader.LoadFromFile("/nonexistent/replay.jsonl"), "missing file", errors);
            ExpectThrows(() => ReplayLoader.LoadFromFile(fixturePath, expectedCityConfigHash: new string('0', 64)), "wrong city hash", errors);

            string tempDir = Path.Combine(Path.GetTempPath(), "w3_replay_tests");
            Directory.CreateDirectory(tempDir);
            string[] srcLines = File.ReadAllLines(fixturePath);

            // Corrupt JSON
            string corruptPath = Path.Combine(tempDir, "corrupt.jsonl");
            File.WriteAllLines(corruptPath, new[] { srcLines[0], "{bad json" });
            ExpectThrows(() => ReplayLoader.LoadFromFile(corruptPath), "corrupt JSON", errors);

            // Schema version mismatch
            string badSchemaPath = Path.Combine(tempDir, "bad_schema.jsonl");
            File.WriteAllLines(badSchemaPath, new[] { srcLines[0].Replace("\"1.0.0\"", "\"9.9.9\""), srcLines[1] });
            ExpectThrows(() => ReplayLoader.LoadFromFile(badSchemaPath), "schema_version mismatch", errors);

            // Out-of-order & duplicate: strict rejects, allowSortAndDeduplicate handles cleanly
            string oooDupPath = Path.Combine(tempDir, "ooo_dup.jsonl");
            File.WriteAllLines(oooDupPath, new[] { srcLines[0], srcLines[3], srcLines[1], srcLines[1] });
            ExpectThrows(() => ReplayLoader.LoadFromFile(oooDupPath, allowSortAndDeduplicate: false), "strict out-of-order", errors);

            ReplayLogData recovered = ReplayLoader.LoadFromFile(oooDupPath, allowSortAndDeduplicate: true);
            if (recovered.Frames.Count != 2 || !recovered.WasSorted || recovered.DeduplicatedCount != 1 || recovered.Frames[0].tick != 0 || recovered.Frames[1].tick != 30)
                errors.Add("allowSortAndDeduplicate failed to sort/dedup correctly.");
        }

        private static void ExpectThrows(Action action, string label, List<string> errors)
        {
            try
            {
                action();
                errors.Add($"Expected ReplayLoadException for {label}, but load succeeded.");
            }
            catch (ReplayLoadException)
            {
                // Expected
            }
        }

        private static string BuildReportJson(Dictionary<string, int> counts, List<string> errors)
        {
            var sb = new StringBuilder();
            sb.AppendLine("{");
            sb.AppendLine($"  \"passed\": {(errors.Count == 0 ? "true" : "false")},");
            sb.AppendLine($"  \"scene\": \"{ScenePath}\",");
            sb.AppendLine("  \"v01_counts\": {");
            int idx = 0;
            foreach (var kv in counts)
            {
                string comma = idx++ < counts.Count - 1 ? "," : "";
                sb.AppendLine($"    \"{kv.Key}\": {kv.Value}{comma}");
            }
            sb.AppendLine("  },");
            sb.AppendLine($"  \"error_count\": {errors.Count},");
            sb.Append("  \"errors\": [");
            for (int i = 0; i < errors.Count; i++)
            {
                string esc = errors[i].Replace("\\", "\\\\").Replace("\"", "\\\"").Replace("\n", " ");
                sb.Append($"\"{esc}\"");
                if (i < errors.Count - 1) sb.Append(", ");
            }
            sb.AppendLine("]");
            sb.AppendLine("}");
            return sb.ToString();
        }
    }
}
