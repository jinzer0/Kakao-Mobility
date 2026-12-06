using System;
using System.Collections.Generic;

namespace KakaoMobility.Replay
{
    [Serializable]
    public sealed class ReplayHeader
    {
        public string schemaVersion;
        public string contractVersion;
        public string runId;
        public string policyName;
        public string cityConfigHash;
        public bool isTestFixture;
        public string startTime;
        public int tickDurationS;
        public long masterSeed;
    }

    [Serializable]
    public sealed class VehicleReplayState
    {
        public string vehicleId;
        public string role;
        public string bodyType;
        public string status;
        public float xM;
        public float yM;
        public float zM;
        public float yawDeg;
        public float speedMps;
        public float wheelSpinDps;
        public string zoneId;
        public string assignedCallId;
        public string repositionTargetZone;
    }

    [Serializable]
    public sealed class PassengerReplayState
    {
        public string passengerId;
        public string callId;
        public string status;
        public float xM;
        public float yM;
        public float zM;
        public string zoneId;
        public string assignedVehicleId;
        public float waitS;
    }

    [Serializable]
    public sealed class SignalReplayState
    {
        public string signalId;
        public string nodeId;
        public string ewState;
        public string nsState;
        public int remainingS;
    }

    [Serializable]
    public sealed class ZoneHudReplayState
    {
        public string zoneId;
        public float predictedDemand30m;
        public float estimatedSupply30m;
        public int idleTaxis;
        public float pressureScore;
        public float incentiveBonus;
    }

    [Serializable]
    public sealed class IncentiveReplayEvent
    {
        public string eventId;
        public string vehicleId;
        public string targetZoneId;
        public string eventType;
        public float amount;
        public float budgetRemaining;
    }

    [Serializable]
    public sealed class ReplayFrame
    {
        public string eventId;
        public int tick;
        public string timestamp;
        public List<VehicleReplayState> vehicles = new();
        public List<PassengerReplayState> passengers = new();
        public List<SignalReplayState> signals = new();
        public List<ZoneHudReplayState> zoneHud = new();
        public List<IncentiveReplayEvent> incentiveEvents = new();
        public int totalWaitingCalls;
        public int visiblePassengerPoolCount;
        public float remainingBudget;
    }

    public sealed class ReplayLogData
    {
        public ReplayHeader Header { get; }
        public List<ReplayFrame> Frames { get; }
        public int DeduplicatedCount { get; }
        public bool WasSorted { get; }

        public ReplayLogData(ReplayHeader header, List<ReplayFrame> frames, int deduplicatedCount, bool wasSorted)
        {
            Header = header;
            Frames = frames;
            DeduplicatedCount = deduplicatedCount;
            WasSorted = wasSorted;
        }
    }

    [Serializable]
    public sealed class DemoCatalogEntry
    {
        public string id;
        public string scenario;
        public string policy;
        public int numTaxis;
        public int durationS;
        public long seed;
        public string path;
        public string sha256;
        public int totalCalls;
        public int completedCalls;
        public int abandonedCount;
        public float meanWaitS;
        public float unservedRate;
        public float incentiveCost;
        public float remainingBudget;
        public bool isDefault;
    }

    [Serializable]
    public sealed class DemoCatalogData
    {
        public string dataSource;
        public int numTaxis;
        public int durationS;
        public long seed;
        public string defaultId;
        public List<DemoCatalogEntry> entries = new();
    }
}
