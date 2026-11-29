using UnityEngine;

namespace KakaoMobility.City
{
    public enum EntityRole
    {
        Taxi,
        GeneralVehicle,
        AutonomousVehicle,
        Passenger,
        Obstacle
    }

    public enum GeneralBodyType
    {
        None,
        PorterTruck,
        SportageSuv,
        KenneySedan,
        KenneyVan
    }

    /// <summary>
    /// Explicit role & body type metadata for V01 verification with zero role overlap.
    /// </summary>
    public sealed class CityEntityTag : MonoBehaviour
    {
        public string entityId;
        public EntityRole role;
        public GeneralBodyType generalBodyType = GeneralBodyType.None;
        public string sourceAssetPath;
    }
}
