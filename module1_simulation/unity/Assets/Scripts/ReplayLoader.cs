using System;
using System.Collections.Generic;
using System.Globalization;
using System.IO;
using System.Text.RegularExpressions;

namespace KakaoMobility.Replay
{
    public sealed class ReplayLoadException : Exception
    {
        public ReplayLoadException(string message) : base(message) { }
        public ReplayLoadException(string message, Exception inner) : base(message, inner) { }
    }

    /// <summary>
    /// Strict loader for common.replay JSONL logs.
    /// Validates schema_version, city_config_hash, JSON finiteness, duplicate event_ids, and tick ordering.
    /// </summary>
    public static class ReplayLoader
    {
        public const string ExpectedSchemaVersion = "1.0.0";
        public const string ExpectedContractVersion = "1.0.0";
        public const string DefaultCityConfigHash = "808f9a6f944616a12df25d684808118f1f18b0b07c6fd274ba972decce0e9b83";

        private static readonly Regex ZoneIdRegex = new(@"^\([0-2],[0-2]\)$", RegexOptions.Compiled);

        public static ReplayLogData LoadFromFile(
            string path,
            string expectedCityConfigHash = DefaultCityConfigHash,
            bool allowSortAndDeduplicate = false)
        {
            if (string.IsNullOrWhiteSpace(path))
                throw new ReplayLoadException("Replay log path is empty.");
            if (!File.Exists(path))
                throw new ReplayLoadException($"Replay log file not found: {path}");

            string[] lines = File.ReadAllLines(path);
            var nonEmptyLines = new List<(int lineNumber, string text)>();
            for (int i = 0; i < lines.Length; i++)
            {
                if (!string.IsNullOrWhiteSpace(lines[i]))
                    nonEmptyLines.Add((i + 1, lines[i]));
            }

            if (nonEmptyLines.Count == 0)
                throw new ReplayLoadException($"Replay log is empty: {path}");

            Dictionary<string, object> headerObj = ParseLineObject(nonEmptyLines[0].text, nonEmptyLines[0].lineNumber);
            if (GetRequiredString(headerObj, "record_type", nonEmptyLines[0].lineNumber) != "header")
                throw new ReplayLoadException("First record of replay log must have record_type='header'.");

            ReplayHeader header = ParseHeader(headerObj, nonEmptyLines[0].lineNumber);
            if (!string.Equals(header.schemaVersion, ExpectedSchemaVersion, StringComparison.Ordinal))
            {
                throw new ReplayLoadException(
                    $"Replay schema_version mismatch: got '{header.schemaVersion}', expected '{ExpectedSchemaVersion}'.");
            }
            if (!string.IsNullOrEmpty(expectedCityConfigHash) &&
                !string.Equals(header.cityConfigHash, expectedCityConfigHash, StringComparison.Ordinal))
            {
                throw new ReplayLoadException(
                    $"Replay city_config_hash mismatch: got '{header.cityConfigHash}', expected '{expectedCityConfigHash}'.");
            }

            var frames = new List<ReplayFrame>(nonEmptyLines.Count - 1);
            var seenEventIds = new HashSet<string>(StringComparer.Ordinal);
            int? prevTick = null;
            bool outOfOrderSeen = false;
            int dedupCount = 0;

            for (int i = 1; i < nonEmptyLines.Count; i++)
            {
                int lineNo = nonEmptyLines[i].lineNumber;
                Dictionary<string, object> obj = ParseLineObject(nonEmptyLines[i].text, lineNo);
                string recordType = GetRequiredString(obj, "record_type", lineNo);
                if (recordType != "frame")
                    throw new ReplayLoadException($"Record line {lineNo} must have record_type='frame', got '{recordType}'.");

                ReplayFrame frame = ParseFrame(obj, lineNo);
                if (!seenEventIds.Add(frame.eventId))
                {
                    if (!allowSortAndDeduplicate)
                        throw new ReplayLoadException($"Duplicate frame event_id at line {lineNo}: '{frame.eventId}'.");
                    dedupCount++;
                    continue;
                }

                if (prevTick.HasValue && frame.tick < prevTick.Value)
                {
                    if (!allowSortAndDeduplicate)
                    {
                        throw new ReplayLoadException(
                            $"Out-of-order replay frame at line {lineNo}: tick {frame.tick} < previous {prevTick.Value}.");
                    }
                    outOfOrderSeen = true;
                }

                prevTick = frame.tick;
                frames.Add(frame);
            }

            if (outOfOrderSeen)
            {
                frames.Sort((a, b) =>
                {
                    int c = a.tick.CompareTo(b.tick);
                    return c != 0 ? c : string.CompareOrdinal(a.eventId, b.eventId);
                });
            }

            return new ReplayLogData(header, frames, dedupCount, outOfOrderSeen);
        }

        private static Dictionary<string, object> ParseLineObject(string text, int lineNo)
        {
            try
            {
                return StrictJson.ParseObject(text);
            }
            catch (Exception ex)
            {
                throw new ReplayLoadException($"Corrupt JSON at line {lineNo}: {ex.Message}", ex);
            }
        }

        private static ReplayHeader ParseHeader(Dictionary<string, object> obj, int lineNo)
        {
            string startTime = GetRequiredString(obj, "start_time", lineNo);
            ValidateTimestamp(startTime, "start_time", lineNo);
            int tickDuration = GetOptionalInt(obj, "tick_duration_s", 1, lineNo);
            if (tickDuration <= 0)
                throw new ReplayLoadException($"Line {lineNo}: tick_duration_s must be > 0.");

            return new ReplayHeader
            {
                schemaVersion = GetRequiredString(obj, "schema_version", lineNo),
                contractVersion = GetOptionalString(obj, "contract_version", ExpectedContractVersion),
                runId = GetRequiredString(obj, "run_id", lineNo),
                policyName = GetRequiredString(obj, "policy_name", lineNo),
                cityConfigHash = GetRequiredString(obj, "city_config_hash", lineNo),
                isTestFixture = GetOptionalBool(obj, "is_test_fixture", false),
                startTime = startTime,
                tickDurationS = tickDuration,
                masterSeed = GetOptionalLong(obj, "master_seed", 0)
            };
        }

        private static ReplayFrame ParseFrame(Dictionary<string, object> obj, int lineNo)
        {
            string ts = GetRequiredString(obj, "timestamp", lineNo);
            ValidateTimestamp(ts, "timestamp", lineNo);
            int tick = GetRequiredInt(obj, "tick", lineNo);
            if (tick < 0)
                throw new ReplayLoadException($"Line {lineNo}: tick must be >= 0.");

            var frame = new ReplayFrame
            {
                eventId = GetRequiredString(obj, "event_id", lineNo),
                tick = tick,
                timestamp = ts,
                totalWaitingCalls = GetOptionalInt(obj, "total_waiting_calls", 0, lineNo),
                visiblePassengerPoolCount = GetOptionalInt(obj, "visible_passenger_pool_count", 5, lineNo),
                remainingBudget = GetOptionalFloat(obj, "remaining_budget", 0f, lineNo)
            };

            var vehicleIds = new HashSet<string>(StringComparer.Ordinal);
            foreach (Dictionary<string, object> vObj in GetRequiredObjectList(obj, "vehicles", lineNo))
            {
                var v = ParseVehicle(vObj, lineNo);
                if (!vehicleIds.Add(v.vehicleId))
                    throw new ReplayLoadException($"Line {lineNo}: duplicate vehicle_id '{v.vehicleId}'.");
                frame.vehicles.Add(v);
            }

            var paxIds = new HashSet<string>(StringComparer.Ordinal);
            foreach (Dictionary<string, object> pObj in GetRequiredObjectList(obj, "passengers", lineNo))
            {
                var p = ParsePassenger(pObj, lineNo);
                if (!paxIds.Add(p.passengerId))
                    throw new ReplayLoadException($"Line {lineNo}: duplicate passenger_id '{p.passengerId}'.");
                frame.passengers.Add(p);
            }

            var sigIds = new HashSet<string>(StringComparer.Ordinal);
            foreach (Dictionary<string, object> sObj in GetRequiredObjectList(obj, "signals", lineNo))
            {
                var s = ParseSignal(sObj, lineNo);
                if (!sigIds.Add(s.signalId))
                    throw new ReplayLoadException($"Line {lineNo}: duplicate signal_id '{s.signalId}'.");
                frame.signals.Add(s);
            }

            foreach (Dictionary<string, object> zObj in GetOptionalObjectList(obj, "zone_hud", lineNo))
                frame.zoneHud.Add(ParseZoneHud(zObj, lineNo));

            foreach (Dictionary<string, object> iObj in GetOptionalObjectList(obj, "incentive_events", lineNo))
                frame.incentiveEvents.Add(ParseIncentive(iObj, lineNo));

            return frame;
        }

        private static VehicleReplayState ParseVehicle(Dictionary<string, object> obj, int lineNo)
        {
            string zoneId = GetRequiredString(obj, "zone_id", lineNo);
            ValidateZoneId(zoneId, lineNo);
            float speed = GetRequiredFloat(obj, "speed_mps", lineNo);
            if (speed < 0f) throw new ReplayLoadException($"Line {lineNo}: negative speed_mps.");

            return new VehicleReplayState
            {
                vehicleId = GetRequiredString(obj, "vehicle_id", lineNo),
                role = GetRequiredString(obj, "role", lineNo),
                bodyType = GetRequiredString(obj, "body_type", lineNo),
                status = GetRequiredString(obj, "status", lineNo),
                xM = GetRequiredFloat(obj, "x_m", lineNo),
                yM = GetOptionalFloat(obj, "y_m", 0f, lineNo),
                zM = GetRequiredFloat(obj, "z_m", lineNo),
                yawDeg = GetRequiredFloat(obj, "yaw_deg", lineNo),
                speedMps = speed,
                wheelSpinDps = GetOptionalFloat(obj, "wheel_spin_dps", 0f, lineNo),
                zoneId = zoneId,
                assignedCallId = GetOptionalNullableString(obj, "assigned_call_id"),
                repositionTargetZone = GetOptionalNullableString(obj, "reposition_target_zone")
            };
        }

        private static PassengerReplayState ParsePassenger(Dictionary<string, object> obj, int lineNo)
        {
            string zoneId = GetRequiredString(obj, "zone_id", lineNo);
            ValidateZoneId(zoneId, lineNo);
            return new PassengerReplayState
            {
                passengerId = GetRequiredString(obj, "passenger_id", lineNo),
                callId = GetOptionalNullableString(obj, "call_id"),
                status = GetRequiredString(obj, "status", lineNo),
                xM = GetRequiredFloat(obj, "x_m", lineNo),
                yM = GetOptionalFloat(obj, "y_m", 0f, lineNo),
                zM = GetRequiredFloat(obj, "z_m", lineNo),
                zoneId = zoneId,
                assignedVehicleId = GetOptionalNullableString(obj, "assigned_vehicle_id"),
                waitS = GetOptionalFloat(obj, "wait_s", 0f, lineNo)
            };
        }

        private static SignalReplayState ParseSignal(Dictionary<string, object> obj, int lineNo)
        {
            return new SignalReplayState
            {
                signalId = GetRequiredString(obj, "signal_id", lineNo),
                nodeId = GetRequiredString(obj, "node_id", lineNo),
                ewState = GetRequiredString(obj, "ew_state", lineNo),
                nsState = GetRequiredString(obj, "ns_state", lineNo),
                remainingS = GetRequiredInt(obj, "remaining_s", lineNo)
            };
        }

        private static ZoneHudReplayState ParseZoneHud(Dictionary<string, object> obj, int lineNo)
        {
            string zoneId = GetRequiredString(obj, "zone_id", lineNo);
            ValidateZoneId(zoneId, lineNo);
            return new ZoneHudReplayState
            {
                zoneId = zoneId,
                predictedDemand30m = GetRequiredFloat(obj, "predicted_demand_30m", lineNo),
                estimatedSupply30m = GetRequiredFloat(obj, "estimated_supply_30m", lineNo),
                idleTaxis = GetRequiredInt(obj, "idle_taxis", lineNo),
                pressureScore = GetRequiredFloat(obj, "pressure_score", lineNo),
                incentiveBonus = GetRequiredFloat(obj, "incentive_bonus", lineNo)
            };
        }

        private static IncentiveReplayEvent ParseIncentive(Dictionary<string, object> obj, int lineNo)
        {
            string targetZone = GetRequiredString(obj, "target_zone_id", lineNo);
            ValidateZoneId(targetZone, lineNo);
            return new IncentiveReplayEvent
            {
                eventId = GetRequiredString(obj, "event_id", lineNo),
                vehicleId = GetRequiredString(obj, "vehicle_id", lineNo),
                targetZoneId = targetZone,
                eventType = GetRequiredString(obj, "event_type", lineNo),
                amount = GetRequiredFloat(obj, "amount", lineNo),
                budgetRemaining = GetRequiredFloat(obj, "budget_remaining", lineNo)
            };
        }

        private static void ValidateZoneId(string zoneId, int lineNo)
        {
            if (!ZoneIdRegex.IsMatch(zoneId))
                throw new ReplayLoadException($"Line {lineNo}: invalid zone_id '{zoneId}'.");
        }

        private static void ValidateTimestamp(string ts, string fieldName, int lineNo)
        {
            if (!DateTimeOffset.TryParse(ts, CultureInfo.InvariantCulture, DateTimeStyles.RoundtripKind, out _))
                throw new ReplayLoadException($"Line {lineNo}: invalid timestamp '{ts}' in '{fieldName}'.");
        }

        private static string GetRequiredString(Dictionary<string, object> obj, string key, int lineNo)
        {
            if (!obj.TryGetValue(key, out object val) || val is not string s || string.IsNullOrEmpty(s))
                throw new ReplayLoadException($"Line {lineNo}: missing or invalid string '{key}'.");
            return s;
        }

        private static string GetOptionalString(Dictionary<string, object> obj, string key, string fallback)
        {
            return obj.TryGetValue(key, out object val) && val is string s ? s : fallback;
        }

        private static string GetOptionalNullableString(Dictionary<string, object> obj, string key)
        {
            if (!obj.TryGetValue(key, out object val) || val == null) return null;
            return val as string;
        }

        private static bool GetOptionalBool(Dictionary<string, object> obj, string key, bool fallback)
        {
            return obj.TryGetValue(key, out object val) && val is bool b ? b : fallback;
        }

        private static int GetRequiredInt(Dictionary<string, object> obj, string key, int lineNo)
        {
            if (!obj.TryGetValue(key, out object val) || !TryToLong(val, out long l))
                throw new ReplayLoadException($"Line {lineNo}: missing or invalid integer '{key}'.");
            return checked((int)l);
        }

        private static int GetOptionalInt(Dictionary<string, object> obj, string key, int fallback, int lineNo)
        {
            if (!obj.TryGetValue(key, out object val) || val == null) return fallback;
            if (!TryToLong(val, out long l))
                throw new ReplayLoadException($"Line {lineNo}: invalid integer '{key}'.");
            return checked((int)l);
        }

        private static long GetOptionalLong(Dictionary<string, object> obj, string key, long fallback)
        {
            if (!obj.TryGetValue(key, out object val) || val == null) return fallback;
            return TryToLong(val, out long l) ? l : fallback;
        }

        private static float GetRequiredFloat(Dictionary<string, object> obj, string key, int lineNo)
        {
            if (!obj.TryGetValue(key, out object val) || !TryToDouble(val, out double d))
                throw new ReplayLoadException($"Line {lineNo}: missing or invalid float '{key}'.");
            return (float)d;
        }

        private static float GetOptionalFloat(Dictionary<string, object> obj, string key, float fallback, int lineNo)
        {
            if (!obj.TryGetValue(key, out object val) || val == null) return fallback;
            if (!TryToDouble(val, out double d))
                throw new ReplayLoadException($"Line {lineNo}: invalid float '{key}'.");
            return (float)d;
        }

        private static List<Dictionary<string, object>> GetRequiredObjectList(Dictionary<string, object> obj, string key, int lineNo)
        {
            if (!obj.TryGetValue(key, out object val) || val is not List<object> rawList)
                throw new ReplayLoadException($"Line {lineNo}: missing or invalid array '{key}'.");
            return ConvertObjectList(rawList, key, lineNo);
        }

        private static List<Dictionary<string, object>> GetOptionalObjectList(Dictionary<string, object> obj, string key, int lineNo)
        {
            if (!obj.TryGetValue(key, out object val) || val == null)
                return new List<Dictionary<string, object>>();
            if (val is not List<object> rawList)
                throw new ReplayLoadException($"Line {lineNo}: invalid array '{key}'.");
            return ConvertObjectList(rawList, key, lineNo);
        }

        private static List<Dictionary<string, object>> ConvertObjectList(List<object> rawList, string key, int lineNo)
        {
            var result = new List<Dictionary<string, object>>(rawList.Count);
            foreach (object item in rawList)
            {
                if (item is not Dictionary<string, object> dict)
                    throw new ReplayLoadException($"Line {lineNo}: non-object element inside '{key}'.");
                result.Add(dict);
            }
            return result;
        }

        private static bool TryToLong(object val, out long result)
        {
            switch (val)
            {
                case long l: result = l; return true;
                case double d when d == Math.Floor(d) && d >= long.MinValue && d <= long.MaxValue:
                    result = (long)d;
                    return true;
                default:
                    result = 0;
                    return false;
            }
        }

        private static bool TryToDouble(object val, out double result)
        {
            switch (val)
            {
                case double d when !double.IsNaN(d) && !double.IsInfinity(d):
                    result = d;
                    return true;
                case long l:
                    result = l;
                    return true;
                default:
                    result = 0;
                    return false;
            }
        }
    }
}
