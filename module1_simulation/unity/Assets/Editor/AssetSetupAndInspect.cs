using System;
using System.IO;
using UnityEditor;
using UnityEngine;
using UnityEngine.Rendering;
using UnityEngine.Rendering.HighDefinition;

namespace KakaoMobility.Editor
{
    public static class AssetSetupAndInspect
    {
        private const string HdrpAssetPath = "Assets/Settings/HDRenderPipelineAsset.asset";
        private const string KenneyMatPath = "Assets/ThirdParty/KenneyCarKit/Materials/KenneyCarKit_HDRP.mat";
        private const string KenneyTexturePath = "Assets/ThirdParty/KenneyCarKit/Textures/colormap.png";
        private const string KenneySedanFbxPath = "Assets/ThirdParty/KenneyCarKit/Models/sedan.fbx";
        private const string KenneyVanFbxPath = "Assets/ThirdParty/KenneyCarKit/Models/van.fbx";
        private const string KenneySedanPrefabPath = "Assets/ThirdParty/KenneyCarKit/Prefabs/KenneySedan.prefab";
        private const string KenneyVanPrefabPath = "Assets/ThirdParty/KenneyCarKit/Prefabs/KenneyVan.prefab";

        [MenuItem("KakaoMobility/1. Setup HDRP & Kenney Prefabs")]
        public static void SetupAll()
        {
            EnsureHdrpConfigured();
            SetupKenneyCarKit();
            InspectAllKeyAssets();
            AssetDatabase.SaveAssets();
            AssetDatabase.Refresh();
            Debug.Log("[AssetSetupAndInspect] SetupAll completed successfully.");
        }

        public static void EnsureHdrpConfigured()
        {
            if (!AssetDatabase.IsValidFolder("Assets/Settings"))
            {
                AssetDatabase.CreateFolder("Assets", "Settings");
            }

            var hdrpAsset = AssetDatabase.LoadAssetAtPath<HDRenderPipelineAsset>(HdrpAssetPath);
            if (hdrpAsset == null)
            {
                hdrpAsset = ScriptableObject.CreateInstance<HDRenderPipelineAsset>();
                AssetDatabase.CreateAsset(hdrpAsset, HdrpAssetPath);
                EditorUtility.SetDirty(hdrpAsset);
            }

            GraphicsSettings.defaultRenderPipeline = hdrpAsset;
            for (int i = 0; i < QualitySettings.names.Length; i++)
            {
                QualitySettings.SetQualityLevel(i, false);
                QualitySettings.renderPipeline = hdrpAsset;
            }
            if (PlayerSettings.colorSpace != ColorSpace.Linear)
            {
                PlayerSettings.colorSpace = ColorSpace.Linear;
                Debug.Log("[AssetSetupAndInspect] Switched PlayerSettings.colorSpace to Linear for HDRP.");
            }
            Debug.Log($"[AssetSetupAndInspect] HDRP Pipeline assigned: {HdrpAssetPath}, GUID={AssetDatabase.AssetPathToGUID(HdrpAssetPath)}");
        }

        public static void SetupKenneyCarKit()
        {
            var shader = Shader.Find("HDRP/Lit");
            if (shader == null)
            {
                throw new InvalidOperationException("HDRP/Lit shader not found. Is HDRP package loaded?");
            }

            var tex = AssetDatabase.LoadAssetAtPath<Texture2D>(KenneyTexturePath);
            if (tex == null)
            {
                throw new FileNotFoundException($"Missing texture: {KenneyTexturePath}");
            }

            var mat = AssetDatabase.LoadAssetAtPath<Material>(KenneyMatPath);
            if (mat == null)
            {
                mat = new Material(shader);
                AssetDatabase.CreateAsset(mat, KenneyMatPath);
            }
            else
            {
                mat.shader = shader;
            }
            mat.SetTexture("_BaseColorMap", tex);
            mat.SetColor("_BaseColor", Color.white);
            mat.SetFloat("_Smoothness", 0.45f);
            mat.SetFloat("_Metallic", 0.1f);
            EditorUtility.SetDirty(mat);

            CreateKenneyVehiclePrefab(KenneySedanFbxPath, KenneySedanPrefabPath, mat, targetLengthM: 4.35f);
            CreateKenneyVehiclePrefab(KenneyVanFbxPath, KenneyVanPrefabPath, mat, targetLengthM: 4.65f);
        }

        private static void CreateKenneyVehiclePrefab(string fbxPath, string prefabPath, Material hdrpMat, float targetLengthM)
        {
            var importer = AssetImporter.GetAtPath(fbxPath) as ModelImporter;
            if (importer != null)
            {
                bool changed = false;
                if (Math.Abs(importer.globalScale - 1.0f) > 0.001f)
                {
                    importer.globalScale = 1.0f;
                    changed = true;
                }
                if (changed)
                {
                    importer.SaveAndReimport();
                }
            }

            var fbx = AssetDatabase.LoadAssetAtPath<GameObject>(fbxPath);
            if (fbx == null)
            {
                throw new FileNotFoundException($"Missing FBX: {fbxPath}");
            }

            var root = new GameObject(Path.GetFileNameWithoutExtension(prefabPath));
            var instance = (GameObject)PrefabUtility.InstantiatePrefab(fbx);
            instance.transform.SetParent(root.transform, false);
            instance.transform.localPosition = Vector3.zero;
            instance.transform.localRotation = Quaternion.identity;
            instance.transform.localScale = Vector3.one;

            foreach (var mr in instance.GetComponentsInChildren<MeshRenderer>(true))
            {
                var mats = new Material[mr.sharedMaterials.Length];
                for (int i = 0; i < mats.Length; i++)
                {
                    mats[i] = hdrpMat;
                }
                mr.sharedMaterials = mats;
            }

            var bounds = ComputeWorldBounds(instance);
            float currentLength = Mathf.Max(bounds.size.z, 0.01f);
            float scaleFactor = targetLengthM / currentLength;
            instance.transform.localScale = Vector3.one * scaleFactor;

            // Snap bottom of bounding box to y=0
            var scaledBounds = ComputeWorldBounds(instance);
            instance.transform.localPosition = new Vector3(
                -scaledBounds.center.x,
                -scaledBounds.min.y,
                -scaledBounds.center.z
            );

            var finalBounds = ComputeWorldBounds(root);
            Debug.Log($"[KenneySetup] {prefabPath}: rawSize={bounds.size}, scaleFactor={scaleFactor:F3}, finalSize={finalBounds.size}, GUID_FBX={AssetDatabase.AssetPathToGUID(fbxPath)}");

            PrefabUtility.SaveAsPrefabAsset(root, prefabPath);
            UnityEngine.Object.DestroyImmediate(root);
            Debug.Log($"[KenneySetup] Saved prefab {prefabPath}, GUID={AssetDatabase.AssetPathToGUID(prefabPath)}");
        }

        public static void InspectAllKeyAssets()
        {
            string[] paths =
            {
                "Assets/Map/street_main_1.prefab",
                "Assets/effect/Kakao_MapSetting.prefab",
                "Assets/object/car_taxi_1.prefab",
                "Assets/object/obs_car_1.prefab",
                "Assets/object/obs_car_2.prefab",
                "Assets/object/obs_kickboard_q.prefab",
                "Assets/00_Model/02_Kakao/03_Prefabs/Con_01_01.prefab",
                "Assets/ThirdParty/KenneyCarKit/Models/sedan.fbx",
                "Assets/ThirdParty/KenneyCarKit/Models/van.fbx",
                KenneySedanPrefabPath,
                KenneyVanPrefabPath
            };

            foreach (var p in paths)
            {
                var go = AssetDatabase.LoadAssetAtPath<GameObject>(p);
                if (go == null)
                {
                    Debug.LogError($"[Inspect] Missing prefab/asset: {p}");
                    continue;
                }
                var inst = (GameObject)PrefabUtility.InstantiatePrefab(go);
                if (inst == null) inst = UnityEngine.Object.Instantiate(go);
                inst.transform.position = Vector3.zero;
                var b = ComputeWorldBounds(inst);
                int missingScripts = CountMissingScripts(inst);
                int rendererCount = inst.GetComponentsInChildren<Renderer>(true).Length;
                Debug.Log($"[Inspect] {p} | guid={AssetDatabase.AssetPathToGUID(p)} | boundsCenter={b.center} | boundsSize={b.size} | renderers={rendererCount} | missingScripts={missingScripts}");
                UnityEngine.Object.DestroyImmediate(inst);
            }

            // Check road Y height in street_main_1 at prefab_offset (250, 0, 200) across 0..300
            var mapPrefab = AssetDatabase.LoadAssetAtPath<GameObject>("Assets/Map/street_main_1.prefab");
            if (mapPrefab != null)
            {
                var mapInst = (GameObject)PrefabUtility.InstantiatePrefab(mapPrefab);
                mapInst.transform.position = new Vector3(250f, 0f, 200f);
                // Sample mesh renderers near y=0..10
                foreach (var mr in mapInst.GetComponentsInChildren<MeshRenderer>(true))
                {
                    string n = mr.gameObject.name.ToLowerInvariant();
                    if (n.Contains("road") || n.Contains("asphalt") || n.Contains("street") || n.Contains("ground") || n.Contains("floor"))
                    {
                        Debug.Log($"[MapSurface] name={mr.gameObject.name}, boundsMin={mr.bounds.min}, boundsMax={mr.bounds.max}");
                    }
                }
                UnityEngine.Object.DestroyImmediate(mapInst);
            }
        }

        public static void InspectCityLayout()
        {
            var mapPrefab = AssetDatabase.LoadAssetAtPath<GameObject>("Assets/Map/street_main_1.prefab");
            if (mapPrefab == null) return;
            var mapInst = (GameObject)PrefabUtility.InstantiatePrefab(mapPrefab);
            mapInst.transform.position = new Vector3(250f, 0f, 200f);

            int roadCount = 0;
            float minY = float.MaxValue, maxY = float.MinValue;
            foreach (var mr in mapInst.GetComponentsInChildren<MeshRenderer>(true))
            {
                string n = mr.gameObject.name.ToLowerInvariant();
                if (n.Contains("asphalt") || n.Contains("road") || n.Contains("crosswalk") || n.Contains("sidewalk"))
                {
                    if (mr.bounds.max.y < 10f && mr.bounds.min.y > -10f)
                    {
                        minY = Mathf.Min(minY, mr.bounds.min.y);
                        maxY = Mathf.Max(maxY, mr.bounds.max.y);
                        roadCount++;
                        if (roadCount <= 15)
                            Debug.Log($"[CityLayout] {mr.gameObject.name}: center={mr.bounds.center}, size={mr.bounds.size}");
                    }
                }
            }
            Debug.Log($"[CityLayout] road/asphalt count={roadCount}, Y range=[{minY:F2}, {maxY:F2}]");
            UnityEngine.Object.DestroyImmediate(mapInst);
        }

        private static Bounds ComputeWorldBounds(GameObject go)
        {
            var renderers = go.GetComponentsInChildren<Renderer>(true);
            if (renderers.Length == 0) return new Bounds(go.transform.position, Vector3.zero);
            var b = renderers[0].bounds;
            for (int i = 1; i < renderers.Length; i++) b.Encapsulate(renderers[i].bounds);
            return b;
        }

        private static int CountMissingScripts(GameObject go)
        {
            int count = GameObjectUtility.GetMonoBehavioursWithMissingScriptCount(go);
            foreach (Transform child in go.transform)
            {
                count += CountMissingScripts(child.gameObject);
            }
            return count;
        }
    }
}
