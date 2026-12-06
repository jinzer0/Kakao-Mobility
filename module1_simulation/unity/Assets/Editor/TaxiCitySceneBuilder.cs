using System;
using System.Collections.Generic;
using System.IO;
using KakaoMobility.City;
using UnityEditor;
using UnityEditor.SceneManagement;
using UnityEngine;
using UnityEngine.Rendering;
using UnityEngine.Rendering.HighDefinition;
using UnityEngine.SceneManagement;

namespace KakaoMobility.Editor
{
    public static class TaxiCitySceneBuilder
    {
        public const string ScenePath = "Assets/Scenes/TaxiCity.unity";

        private const string StreetMainPrefab = "Assets/Map/street_main_1.prefab";
        private const string MapSettingPrefab = "Assets/effect/Kakao_MapSetting.prefab";
        private const string TaxiPrefab = "Assets/object/car_taxi_1.prefab";
        private const string PorterPrefab = "Assets/object/obs_car_1.prefab";
        private const string SportagePrefab = "Assets/object/obs_car_2.prefab";
        private const string KenneySedanPrefab = "Assets/ThirdParty/KenneyCarKit/Prefabs/KenneySedan.prefab";
        private const string KenneyVanPrefab = "Assets/ThirdParty/KenneyCarKit/Prefabs/KenneyVan.prefab";
        private const string KickboardPrefab = "Assets/object/obs_kickboard_q.prefab";
        private const string ConePrefab = "Assets/00_Model/02_Kakao/03_Prefabs/Con_01_01.prefab";
        private const string TrafficLightPrefab = "Assets/00_Model/02_Kakao/02_Model/RoadTrafficLight_03.fbx";

        private const string MaterialsDir = "Assets/Materials";

        [MenuItem("KakaoMobility/2. Build TaxiCity Scene")]
        public static void BuildScene()
        {
            AssetSetupAndInspect.EnsureHdrpConfigured();
            EnsureDirectories();

            Scene scene = EditorSceneManager.NewScene(NewSceneSetup.EmptyScene, NewSceneMode.Single);

            // 1. Environment & Lighting (HDRP)
            SetupLightingAndSky();
            InstantiateMapSetting();

            // 2. Map & Logical 3x3 Road Network (0..300m, 100m blocks)
            var mapInst = InstantiateStreetMain();
            float roadY = DetectRoadBaseY(mapInst);
            BuildLogical3x3RoadDeck(roadY);

            // 3. Signals (4 intersections N_1_1..N_2_2)
            BuildSignals(roadY);

            // 4. V01 Minimum Entities (zero role overlap, strictly kinematic/display-only)
            var fleetRoot = new GameObject("Vehicles");
            BuildTaxis(fleetRoot.transform, roadY);
            BuildGeneralVehicles(fleetRoot.transform, roadY);
            BuildAutonomousVehicle(fleetRoot.transform, roadY);
            BuildPassengers(roadY);
            BuildObstacles(roadY);

            // 5. Camera, ReplayController, HUD, GridOverlay
            SetupCamera(roadY);
            SetupReplayAndHud(roadY);

            // Strip or neutralize any dynamic physics so Python remains single source of truth
            EnforceKinematicDisplayOnly(scene);

            EditorSceneManager.MarkSceneDirty(scene);
            bool saved = EditorSceneManager.SaveScene(scene, ScenePath);
            if (!saved)
                throw new InvalidOperationException($"Failed to save scene to {ScenePath}");

            // Register in EditorBuildSettings
            EditorBuildSettings.scenes = new[] { new EditorBuildSettingsScene(ScenePath, true) };
            AssetDatabase.SaveAssets();
            AssetDatabase.Refresh();
            Debug.Log($"[TaxiCitySceneBuilder] Saved {ScenePath} cleanly (roadY={roadY:F2}).");
        }

        private static void EnsureDirectories()
        {
            if (!AssetDatabase.IsValidFolder("Assets/Scenes")) AssetDatabase.CreateFolder("Assets", "Scenes");
            if (!AssetDatabase.IsValidFolder(MaterialsDir)) AssetDatabase.CreateFolder("Assets", "Materials");
        }

        private static void SetupLightingAndSky()
        {
            // High-priority daytime HDRP exposure & sky override so street_main_1 + 3x3 city are bright and clear
            var volGo = new GameObject("DaylightVolumeOverride");
            var vol = volGo.AddComponent<Volume>();
            vol.isGlobal = true;
            vol.priority = 100f;
            var profile = ScriptableObject.CreateInstance<VolumeProfile>();
            var exposure = profile.Add<Exposure>(true);
            exposure.mode.overrideState = true;
            exposure.mode.value = ExposureMode.Fixed;
            exposure.fixedExposure.overrideState = true;
            exposure.fixedExposure.value = 11.5f;
            exposure.compensation.overrideState = true;
            exposure.compensation.value = 0.0f;

            string profilePath = "Assets/Settings/DaylightVolumeProfile.asset";
            if (!AssetDatabase.IsValidFolder("Assets/Settings")) AssetDatabase.CreateFolder("Assets", "Settings");
            if (AssetDatabase.LoadAssetAtPath<VolumeProfile>(profilePath) != null)
                AssetDatabase.DeleteAsset(profilePath);
            AssetDatabase.CreateAsset(profile, profilePath);
            vol.sharedProfile = profile;

            // Gentle overhead fill light without shadows so deep street canyons stay legible alongside Kakao_MapSetting sun
            var fillGo = new GameObject("CityFillLight");
            var fill = fillGo.AddComponent<Light>();
            fill.type = LightType.Directional;
            fill.color = new Color(0.95f, 0.97f, 1.0f);
            fill.shadows = LightShadows.None;
            fillGo.transform.rotation = Quaternion.Euler(78f, 145f, 0f);
            var hdFill = fillGo.AddComponent<HDAdditionalLightData>();
            hdFill.SetIntensity(22000f, LightUnit.Lux);
        }

        private static void InstantiateMapSetting()
        {
            var prefab = AssetDatabase.LoadAssetAtPath<GameObject>(MapSettingPrefab);
            if (prefab != null)
            {
                var inst = (GameObject)PrefabUtility.InstantiatePrefab(prefab);
                inst.name = "Kakao_MapSetting";
            }
        }

        private static GameObject InstantiateStreetMain()
        {
            var prefab = AssetDatabase.LoadAssetAtPath<GameObject>(StreetMainPrefab);
            if (prefab == null)
                throw new FileNotFoundException($"Missing required map prefab: {StreetMainPrefab}");
            var inst = (GameObject)PrefabUtility.InstantiatePrefab(prefab);
            inst.name = "street_main_1";
            // Aligned with configs/city.yaml unity_map.prefab_offset_m: [250.0, 0.0, 200.0]
            inst.transform.position = new Vector3(250f, 0f, 200f);
            inst.transform.rotation = Quaternion.identity;
            ClearBuildingsOnLogicalRoads(inst);
            return inst;
        }

        private static void ClearBuildingsOnLogicalRoads(GameObject streetMainRoot)
        {
            if (streetMainRoot == null) return;

            float[] roadCenters = { 0f, 100f, 200f, 300f };
            const float corridorHalfWidth = 11.5f; // 8m asphalt + 3.5m sidewalk/clearance
            const float gridMin = -12f;
            const float gridMax = 312f;

            int hiddenCount = 0;
            foreach (Renderer r in streetMainRoot.GetComponentsInChildren<Renderer>(true))
            {
                if (r == null) continue;
                Bounds b = r.bounds;
                // Only filter elevated structures/buildings/trees above road deck
                if (b.max.y <= 0.5f) continue;

                // Must overlap the 3x3 logical city footprint
                if (b.max.x < gridMin || b.min.x > gridMax || b.max.z < gridMin || b.min.z > gridMax)
                    continue;

                bool overlapsRoad = false;
                for (int i = 0; i < roadCenters.Length; i++)
                {
                    float rc = roadCenters[i];
                    if (b.min.x < rc + corridorHalfWidth && b.max.x > rc - corridorHalfWidth)
                    {
                        overlapsRoad = true;
                        break;
                    }
                    if (b.min.z < rc + corridorHalfWidth && b.max.z > rc - corridorHalfWidth)
                    {
                        overlapsRoad = true;
                        break;
                    }
                }

                if (overlapsRoad)
                {
                    r.enabled = false;
                    hiddenCount++;
                }
            }
            Debug.Log($"[TaxiCitySceneBuilder] Cleared {hiddenCount} street_main_1 renderers overlapping 3x3 road corridors.");
        }

        private static float DetectRoadBaseY(GameObject mapInst)
        {
            // Keep logical road deck at Y = 0.0m matching common.replay default y_m=0.0,
            // while ensuring street_main_1 does not occlude the 0..300m road grid.
            // Check median Y of road meshes in street_main_1 if needed, and position logical deck cleanly above ground clutter or at 0.0m.
            return 0.0f;
        }

        private static void BuildLogical3x3RoadDeck(float roadY)
        {
            var root = new GameObject("LogicalCity3x3_Grid");
            var overlay = root.AddComponent<CityGridOverlay>();
            overlay.overlayY = roadY + 0.15f;

            Material roadMat = GetOrCreateLitMaterial("RoadAsphalt_HDRP", new Color(0.16f, 0.17f, 0.20f), 0.25f);
            Material blockMat = GetOrCreateLitMaterial("CityBlock_HDRP", new Color(0.24f, 0.27f, 0.30f), 0.15f);
            Material lineMat = GetOrCreateLitMaterial("LaneLine_HDRP", new Color(0.95f, 0.85f, 0.25f), 0.2f);
            Material stopMat = GetOrCreateLitMaterial("StopLine_HDRP", new Color(0.95f, 0.95f, 0.95f), 0.2f);

            // Base ground blocks (3x3 blocks of 100m x 100m, interior pad 84m x 84m so 16m wide roads are clear)
            for (int r = 0; r < 3; r++)
            {
                for (int c = 0; c < 3; c++)
                {
                    var block = GameObject.CreatePrimitive(PrimitiveType.Cube);
                    block.name = $"ZoneBlock_{r}_{c}";
                    block.transform.SetParent(root.transform, false);
                    block.transform.position = new Vector3(c * 100f + 50f, roadY - 0.15f, r * 100f + 50f);
                    block.transform.localScale = new Vector3(84f, 0.3f, 84f);
                    block.GetComponent<Renderer>().sharedMaterial = blockMat;
                }
            }

            // 4 EW roads at z = 0, 100, 200, 300
            for (int r = 0; r <= 3; r++)
            {
                var road = GameObject.CreatePrimitive(PrimitiveType.Cube);
                road.name = $"Road_EW_{r}";
                road.transform.SetParent(root.transform, false);
                road.transform.position = new Vector3(150f, roadY - 0.10f, r * 100f);
                road.transform.localScale = new Vector3(316f, 0.2f, 14f);
                road.GetComponent<Renderer>().sharedMaterial = roadMat;

                var centerLine = GameObject.CreatePrimitive(PrimitiveType.Cube);
                centerLine.name = $"CenterLine_EW_{r}";
                centerLine.transform.SetParent(root.transform, false);
                centerLine.transform.position = new Vector3(150f, roadY + 0.02f, r * 100f);
                centerLine.transform.localScale = new Vector3(300f, 0.02f, 0.25f);
                centerLine.GetComponent<Renderer>().sharedMaterial = lineMat;
            }

            // 4 NS roads at x = 0, 100, 200, 300
            for (int c = 0; c <= 3; c++)
            {
                var road = GameObject.CreatePrimitive(PrimitiveType.Cube);
                road.name = $"Road_NS_{c}";
                road.transform.SetParent(root.transform, false);
                road.transform.position = new Vector3(c * 100f, roadY - 0.09f, 150f);
                road.transform.localScale = new Vector3(14f, 0.2f, 316f);
                road.GetComponent<Renderer>().sharedMaterial = roadMat;

                var centerLine = GameObject.CreatePrimitive(PrimitiveType.Cube);
                centerLine.name = $"CenterLine_NS_{c}";
                centerLine.transform.SetParent(root.transform, false);
                centerLine.transform.position = new Vector3(c * 100f, roadY + 0.025f, 150f);
                centerLine.transform.localScale = new Vector3(0.25f, 0.02f, 300f);
                centerLine.GetComponent<Renderer>().sharedMaterial = lineMat;
            }

            // Stop lines 8m before the 4 signalized intersections (100,100), (200,100), (100,200), (200,200)
            float[] sigCoords = { 100f, 200f };
            foreach (float sx in sigCoords)
            {
                foreach (float sz in sigCoords)
                {
                    CreateStopBar(root.transform, new Vector3(sx - 8f, roadY + 0.03f, sz), new Vector3(0.5f, 0.02f, 12f), stopMat);
                    CreateStopBar(root.transform, new Vector3(sx + 8f, roadY + 0.03f, sz), new Vector3(0.5f, 0.02f, 12f), stopMat);
                    CreateStopBar(root.transform, new Vector3(sx, roadY + 0.03f, sz - 8f), new Vector3(12f, 0.02f, 0.5f), stopMat);
                    CreateStopBar(root.transform, new Vector3(sx, roadY + 0.03f, sz + 8f), new Vector3(12f, 0.02f, 0.5f), stopMat);
                }
            }
        }

        private static void CreateStopBar(Transform parent, Vector3 pos, Vector3 scale, Material mat)
        {
            var bar = GameObject.CreatePrimitive(PrimitiveType.Cube);
            bar.name = "StopLine";
            bar.transform.SetParent(parent, false);
            bar.transform.position = pos;
            bar.transform.localScale = scale;
            bar.GetComponent<Renderer>().sharedMaterial = mat;
        }

        private static void BuildSignals(float roadY)
        {
            var signalsRoot = new GameObject("TrafficSignals");
            var polePrefab = AssetDatabase.LoadAssetAtPath<GameObject>(TrafficLightPrefab);
            Material bulbMat = GetOrCreateLitMaterial("SignalBulb_HDRP", Color.green, 0.5f, emissive: true);

            (string sigId, string nodeId, float x, float z)[] defs =
            {
                ("SIG_N_1_1", "N_1_1", 100f, 100f),
                ("SIG_N_1_2", "N_1_2", 200f, 100f),
                ("SIG_N_2_1", "N_2_1", 100f, 200f),
                ("SIG_N_2_2", "N_2_2", 200f, 200f)
            };

            foreach (var d in defs)
            {
                var sigGo = new GameObject(d.sigId);
                sigGo.transform.SetParent(signalsRoot.transform, false);
                sigGo.transform.position = new Vector3(d.x + 8f, roadY, d.z + 8f);

                if (polePrefab != null)
                {
                    var pole = (GameObject)PrefabUtility.InstantiatePrefab(polePrefab);
                    pole.transform.SetParent(sigGo.transform, false);
                    pole.transform.localPosition = Vector3.zero;
                    pole.transform.localRotation = Quaternion.identity;
                }

                var ewBulb = GameObject.CreatePrimitive(PrimitiveType.Sphere);
                ewBulb.name = "EW_Bulb";
                ewBulb.transform.SetParent(sigGo.transform, false);
                ewBulb.transform.localPosition = new Vector3(-2.0f, 6.2f, 0f);
                ewBulb.transform.localScale = Vector3.one * 1.3f;
                ewBulb.GetComponent<Renderer>().sharedMaterial = bulbMat;

                var nsBulb = GameObject.CreatePrimitive(PrimitiveType.Sphere);
                nsBulb.name = "NS_Bulb";
                nsBulb.transform.SetParent(sigGo.transform, false);
                nsBulb.transform.localPosition = new Vector3(0f, 6.2f, -2.0f);
                nsBulb.transform.localScale = Vector3.one * 1.3f;
                nsBulb.GetComponent<Renderer>().sharedMaterial = bulbMat;

                var sv = sigGo.AddComponent<SignalView>();
                sv.signalId = d.sigId;
                sv.nodeId = d.nodeId;
                sv.ewBulbRenderer = ewBulb.GetComponent<Renderer>();
                sv.nsBulbRenderer = nsBulb.GetComponent<Renderer>();
                sv.RefreshVisuals();
            }
        }

        private static void BuildTaxis(Transform parent, float roadY)
        {
            Material beaconMat = GetOrCreateLitMaterial("Beacon_HDRP", Color.green, 0.3f, emissive: true);
            (string id, float x, float z, float yaw)[] taxis =
            {
                ("taxi_01", 100f, 100f, 90f),
                ("taxi_02", 226f, 0f, 90f),
                ("taxi_03", 0f, 200f, 90f)
            };

            foreach (var t in taxis)
            {
                CreateVehicle(parent, t.id, EntityRole.Taxi, GeneralBodyType.None, "sonata_taxi",
                    TaxiPrefab, new Vector3(t.x, roadY, t.z), t.yaw, beaconMat, addTrail: true);
            }
        }

        private static void BuildGeneralVehicles(Transform parent, float roadY)
        {
            Material beaconMat = GetOrCreateLitMaterial("Beacon_HDRP", Color.gray, 0.3f, emissive: true);

            // 4 distinct vehicle types x 5 each = 20 general vehicles
            (GeneralBodyType bodyEnum, string bodyKey, string prefabPath, Vector3[] coords, float[] yaws)[] groups =
            {
                (GeneralBodyType.PorterTruck, "porter_truck", PorterPrefab,
                    new[] { new Vector3(30f, roadY, 0f), new Vector3(236f, roadY, 0f), new Vector3(230f, roadY, 100f), new Vector3(70f, roadY, 200f), new Vector3(170f, roadY, 300f) },
                    new[] { 90f, 90f, 90f, 270f, 90f }),
                (GeneralBodyType.SportageSuv, "sportage_suv", SportagePrefab,
                    new[] { new Vector3(40f, roadY, 100f), new Vector3(246f, roadY, 0f), new Vector3(240f, roadY, 200f), new Vector3(0f, roadY, 60f), new Vector3(300f, roadY, 140f) },
                    new[] { 90f, 90f, 270f, 0f, 180f }),
                (GeneralBodyType.KenneySedan, "kenney_sedan", KenneySedanPrefab,
                    new[] { new Vector3(256f, roadY, 0f), new Vector3(160f, roadY, 100f), new Vector3(260f, roadY, 300f), new Vector3(100f, roadY, 45f), new Vector3(200f, roadY, 255f) },
                    new[] { 90f, 90f, 270f, 0f, 180f }),
                (GeneralBodyType.KenneyVan, "kenney_van", KenneyVanPrefab,
                    new[] { new Vector3(80f, roadY, 300f), new Vector3(266f, roadY, 0f), new Vector3(275f, roadY, 100f), new Vector3(100f, roadY, 155f), new Vector3(200f, roadY, 55f) },
                    new[] { 270f, 90f, 90f, 0f, 180f })
            };

            foreach (var grp in groups)
            {
                for (int i = 0; i < 5; i++)
                {
                    string vid = $"gen_{grp.bodyKey}_{i + 1:D2}";
                    CreateVehicle(parent, vid, EntityRole.GeneralVehicle, grp.bodyEnum, grp.bodyKey,
                        grp.prefabPath, grp.coords[i], grp.yaws[i], beaconMat, addTrail: false);
                }
            }
        }

        private static void BuildAutonomousVehicle(Transform parent, float roadY)
        {
            Material beaconMat = GetOrCreateLitMaterial("Beacon_HDRP", Color.cyan, 0.3f, emissive: true);
            // Distinct AutonomousVehicle role (NEVER counted as taxi or general)
            CreateVehicle(parent, "av_01", EntityRole.AutonomousVehicle, GeneralBodyType.None, "sportage_suv",
                SportagePrefab, new Vector3(200f, roadY, 100f), 0f, beaconMat, addTrail: true);
        }

        private static void CreateVehicle(
            Transform parent,
            string vehicleId,
            EntityRole role,
            GeneralBodyType bodyTypeEnum,
            string bodyTypeStr,
            string prefabPath,
            Vector3 worldPos,
            float yawDeg,
            Material beaconMat,
            bool addTrail)
        {
            var prefab = AssetDatabase.LoadAssetAtPath<GameObject>(prefabPath);
            if (prefab == null)
                throw new FileNotFoundException($"Missing vehicle prefab: {prefabPath}");

            var root = new GameObject(vehicleId);
            root.transform.SetParent(parent, false);
            root.transform.position = worldPos;
            root.transform.rotation = Quaternion.Euler(0f, yawDeg, 0f);

            var visual = (GameObject)PrefabUtility.InstantiatePrefab(prefab);
            visual.name = "BodyMesh";
            visual.transform.SetParent(root.transform, false);
            // Reset baked prefab scene offset while preserving baked FBX axis rotation (e.g. -90 X on Porter/Sportage)
            visual.transform.localPosition = Vector3.zero;
            SnapVisualBottomToZero(visual);

            var beacon = GameObject.CreatePrimitive(PrimitiveType.Sphere);
            beacon.name = "StatusBeacon";
            beacon.transform.SetParent(root.transform, false);
            beacon.transform.localPosition = new Vector3(0f, 2.45f, 0f);
            beacon.transform.localScale = role == EntityRole.AutonomousVehicle
                ? new Vector3(0.8f, 0.8f, 0.8f)
                : new Vector3(0.55f, 0.55f, 0.55f);
            beacon.GetComponent<Renderer>().sharedMaterial = beaconMat;

            var tag = root.AddComponent<CityEntityTag>();
            tag.entityId = vehicleId;
            tag.role = role;
            tag.generalBodyType = bodyTypeEnum;
            tag.sourceAssetPath = prefabPath;

            var vv = root.AddComponent<VehicleView>();
            vv.vehicleId = vehicleId;
            vv.role = role switch
            {
                EntityRole.Taxi => "taxi",
                EntityRole.AutonomousVehicle => "autonomous",
                _ => "general"
            };
            vv.bodyType = bodyTypeStr;
            vv.roadBaseY = worldPos.y;
            vv.statusIndicatorRenderer = beacon.GetComponent<Renderer>();
            vv.CacheAnimatorsAndWheels();
            vv.UpdateStatusColor();

            if (addTrail)
            {
                var lr = root.AddComponent<LineRenderer>();
                lr.useWorldSpace = true;
                lr.startWidth = 0.35f;
                lr.endWidth = 0.20f;
                lr.material = beaconMat;
                lr.positionCount = 0;
                vv.trailRenderer = lr;
            }
        }

        private static void BuildPassengers(float roadY)
        {
            var paxRoot = new GameObject("Passengers");
            Material jacketMat = GetOrCreateLitMaterial("PassengerBody_HDRP", new Color(0.95f, 0.77f, 0.06f), 0.35f, emissive: true);
            Material skinMat = GetOrCreateLitMaterial("PassengerSkin_HDRP", new Color(0.94f, 0.76f, 0.62f), 0.25f, emissive: false);
            Material pantsMat = GetOrCreateLitMaterial("PassengerPants_HDRP", new Color(0.16f, 0.22f, 0.34f), 0.20f, emissive: false);
            Material hairMat = GetOrCreateLitMaterial("PassengerHair_HDRP", new Color(0.12f, 0.10f, 0.09f), 0.30f, emissive: false);
            Material haloMat = GetOrCreateLitMaterial("PassengerHalo_HDRP", new Color(1.0f, 0.85f, 0.2f), 0.2f, emissive: true);

            (string id, Vector3 pos)[] passengers =
            {
                ("pax_01", new Vector3(150f, roadY, 100f)),
                ("pax_02", new Vector3(231f, roadY, 4.0f)),
                ("pax_03", new Vector3(250f, roadY, 100f)),
                ("pax_04", new Vector3(50f, roadY, 200f)),
                ("pax_05", new Vector3(150f, roadY, 200f))
            };

            foreach (var p in passengers)
            {
                var root = new GameObject(p.id);
                root.transform.SetParent(paxRoot.transform, false);
                root.transform.position = p.pos;

                var visual = new GameObject("HumanoidVisual");
                visual.transform.SetParent(root.transform, false);
                visual.transform.localPosition = Vector3.zero;
                // Slightly stylized 1.25x human scale (~2.25m) for crisp legibility in both Overview & Street views
                visual.transform.localScale = new Vector3(1.25f, 1.25f, 1.25f);

                // Shoes / feet
                CreateHumanoidPart("LeftFoot", PrimitiveType.Cube, visual.transform,
                    new Vector3(-0.13f, 0.06f, 0.04f), new Vector3(0.16f, 0.12f, 0.26f), hairMat);
                CreateHumanoidPart("RightFoot", PrimitiveType.Cube, visual.transform,
                    new Vector3(0.13f, 0.06f, 0.04f), new Vector3(0.16f, 0.12f, 0.26f), hairMat);

                // Legs / trousers
                CreateHumanoidPart("LeftLeg", PrimitiveType.Capsule, visual.transform,
                    new Vector3(-0.13f, 0.46f, 0f), new Vector3(0.19f, 0.38f, 0.19f), pantsMat);
                CreateHumanoidPart("RightLeg", PrimitiveType.Capsule, visual.transform,
                    new Vector3(0.13f, 0.46f, 0f), new Vector3(0.19f, 0.38f, 0.19f), pantsMat);

                // Torso / jacket (status-colored)
                Renderer torsoRend = CreateHumanoidPart("TorsoJacket", PrimitiveType.Capsule, visual.transform,
                    new Vector3(0f, 1.12f, 0f), new Vector3(0.46f, 0.40f, 0.28f), jacketMat);

                // Left arm (resting at side)
                Renderer leftArmRend = CreateHumanoidPart("LeftArm", PrimitiveType.Capsule, visual.transform,
                    new Vector3(-0.33f, 1.08f, 0f), new Vector3(0.14f, 0.32f, 0.14f), jacketMat);
                leftArmRend.transform.localRotation = Quaternion.Euler(0f, 0f, 8f);

                // Right arm pivot at shoulder (raises & waves when hailing a taxi)
                var rightArmPivot = new GameObject("RightArmPivot");
                rightArmPivot.transform.SetParent(visual.transform, false);
                rightArmPivot.transform.localPosition = new Vector3(0.31f, 1.36f, 0f);
                rightArmPivot.transform.localRotation = Quaternion.Euler(0f, 0f, 148f);
                Renderer rightArmRend = CreateHumanoidPart("RightArm", PrimitiveType.Capsule, rightArmPivot.transform,
                    new Vector3(0f, -0.26f, 0f), new Vector3(0.14f, 0.30f, 0.14f), jacketMat);
                CreateHumanoidPart("RightHand", PrimitiveType.Sphere, rightArmPivot.transform,
                    new Vector3(0f, -0.54f, 0f), new Vector3(0.13f, 0.13f, 0.13f), skinMat);

                // Head & hair
                CreateHumanoidPart("Head", PrimitiveType.Sphere, visual.transform,
                    new Vector3(0f, 1.66f, 0f), new Vector3(0.34f, 0.38f, 0.34f), skinMat);
                CreateHumanoidPart("HairCap", PrimitiveType.Sphere, visual.transform,
                    new Vector3(0f, 1.74f, -0.02f), new Vector3(0.36f, 0.24f, 0.36f), hairMat);

                // Compact status pin above head
                Renderer haloRend = CreateHumanoidPart("StatusHalo", PrimitiveType.Sphere, root.transform,
                    new Vector3(0f, 2.65f, 0f), new Vector3(0.42f, 0.42f, 0.42f), haloMat);

                var tag = root.AddComponent<CityEntityTag>();
                tag.entityId = p.id;
                tag.role = EntityRole.Passenger;
                tag.sourceAssetPath = "ProceduralHumanoid.Passenger";

                var pv = root.AddComponent<PassengerView>();
                pv.passengerId = p.id;
                pv.roadBaseY = roadY;
                pv.humanoidVisualRoot = visual.transform;
                pv.rightArmPivot = rightArmPivot.transform;
                pv.bodyRenderer = torsoRend;
                pv.statusTintRenderers = new[] { torsoRend, leftArmRend, rightArmRend };
                pv.haloRenderer = haloRend;
                pv.UpdateVisualColor();
            }
        }

        private static Renderer CreateHumanoidPart(
            string name,
            PrimitiveType primitiveType,
            Transform parent,
            Vector3 localPos,
            Vector3 localScale,
            Material mat)
        {
            var go = GameObject.CreatePrimitive(primitiveType);
            go.name = name;
            go.transform.SetParent(parent, false);
            go.transform.localPosition = localPos;
            go.transform.localScale = localScale;
            Collider col = go.GetComponent<Collider>();
            if (col != null)
                UnityEngine.Object.DestroyImmediate(col);
            Renderer r = go.GetComponent<Renderer>();
            r.sharedMaterial = mat;
            return r;
        }

        private static void BuildObstacles(float roadY)
        {
            var obsRoot = new GameObject("Obstacles");

            // obs_01: kickboard obstacle on E_N1_0_to_N1_1 offset 45m
            var kickPrefab = AssetDatabase.LoadAssetAtPath<GameObject>(KickboardPrefab);
            if (kickPrefab == null) throw new FileNotFoundException($"Missing obstacle prefab: {KickboardPrefab}");
            var obs1 = new GameObject("obs_01");
            obs1.transform.SetParent(obsRoot.transform, false);
            obs1.transform.position = new Vector3(45f, roadY, 98.0f);
            var kickInst = (GameObject)PrefabUtility.InstantiatePrefab(kickPrefab);
            kickInst.transform.SetParent(obs1.transform, false);
            kickInst.transform.localPosition = Vector3.zero;
            SnapVisualBottomToZero(kickInst);
            var tag1 = obs1.AddComponent<CityEntityTag>();
            tag1.entityId = "obs_01";
            tag1.role = EntityRole.Obstacle;
            tag1.sourceAssetPath = KickboardPrefab;

            // obs_02: road cone barrier on E_N2_2_to_N1_2 offset 55m (x=200, z=200-55=145)
            var conePrefab = AssetDatabase.LoadAssetAtPath<GameObject>(ConePrefab);
            if (conePrefab == null) throw new FileNotFoundException($"Missing cone prefab: {ConePrefab}");
            var obs2 = new GameObject("obs_02");
            obs2.transform.SetParent(obsRoot.transform, false);
            obs2.transform.position = new Vector3(201.8f, roadY, 145f);
            for (int i = -1; i <= 1; i++)
            {
                var cone = (GameObject)PrefabUtility.InstantiatePrefab(conePrefab);
                cone.transform.SetParent(obs2.transform, false);
                cone.transform.localPosition = new Vector3(0f, 0f, i * 1.4f);
                cone.transform.localScale = Vector3.one * 2.5f;
            }
            var tag2 = obs2.AddComponent<CityEntityTag>();
            tag2.entityId = "obs_02";
            tag2.role = EntityRole.Obstacle;
            tag2.sourceAssetPath = ConePrefab;
        }

        private static void SetupCamera(float roadY)
        {
            var camGo = new GameObject("Main Camera");
            camGo.tag = "MainCamera";
            var cam = camGo.AddComponent<Camera>();
            cam.fieldOfView = 45f;
            cam.nearClipPlane = 0.5f;
            cam.farClipPlane = 1500f;
            camGo.AddComponent<AudioListener>();
            camGo.AddComponent<HDAdditionalCameraData>();
            camGo.transform.position = new Vector3(330f, roadY + 250f, -85f);
            camGo.transform.LookAt(new Vector3(145f, roadY, 150f));
        }

        private static void SetupReplayAndHud(float roadY)
        {
            var mgr = new GameObject("SimulationManager");
            var hud = mgr.AddComponent<SimulationHUD>();
            var ctrl = mgr.AddComponent<ReplayController>();
            ctrl.hud = hud;
            ctrl.roadBaseY = roadY;
            hud.controller = ctrl;
        }

        private static void SnapVisualBottomToZero(GameObject visual)
        {
            var renderers = visual.GetComponentsInChildren<Renderer>(true);
            if (renderers.Length == 0) return;
            Bounds b = renderers[0].bounds;
            for (int i = 1; i < renderers.Length; i++) b.Encapsulate(renderers[i].bounds);
            Vector3 worldDelta = new Vector3(
                visual.transform.position.x - b.center.x,
                visual.transform.position.y - b.min.y,
                visual.transform.position.z - b.center.z
            );
            visual.transform.position += worldDelta;
        }

        private static void EnforceKinematicDisplayOnly(Scene scene)
        {
            foreach (GameObject root in scene.GetRootGameObjects())
            {
                foreach (Rigidbody rb in root.GetComponentsInChildren<Rigidbody>(true))
                {
                    rb.isKinematic = true;
                    rb.useGravity = false;
                }
                foreach (Collider col in root.GetComponentsInChildren<Collider>(true))
                {
                    if (root.name == "Vehicles" || root.name == "Passengers" || root.name == "Obstacles")
                    {
                        col.isTrigger = true;
                    }
                }
            }
        }

        private static Material GetOrCreateLitMaterial(string matName, Color baseColor, float smoothness, bool emissive = false)
        {
            string path = $"{MaterialsDir}/{matName}.mat";
            var mat = AssetDatabase.LoadAssetAtPath<Material>(path);
            Shader hdrpLit = Shader.Find("HDRP/Lit");
            if (hdrpLit == null) throw new InvalidOperationException("HDRP/Lit shader not found.");

            if (mat == null)
            {
                mat = new Material(hdrpLit);
                AssetDatabase.CreateAsset(mat, path);
            }
            else
            {
                mat.shader = hdrpLit;
            }
            mat.SetColor("_BaseColor", baseColor);
            mat.SetFloat("_Smoothness", smoothness);
            if (emissive)
            {
                mat.EnableKeyword("_EMISSION");
                mat.SetColor("_EmissiveColor", baseColor * 1.5f);
            }
            EditorUtility.SetDirty(mat);
            return mat;
        }
    }
}
