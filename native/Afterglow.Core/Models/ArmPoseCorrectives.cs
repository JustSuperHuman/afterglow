using System.Numerics;
using System.Text.Json.Nodes;

namespace Afterglow.Core.Models;

/// <summary>Arm-elevation correctives measured in the moving torso's frame.</summary>
/// <remarks>
/// Two kinds are supported. Raised-arm sculpts (<c>ArmRaiseLeft/Right</c>) fade in above the bind pose. Keyed
/// correctives (node extras <c>afterglow_arm_correctives</c>) each hold the exact shape at one elevation, below the
/// bind pose (the arms-down sculpt) or above it (raised arms); neighbouring keys are blended linearly, the bind pose
/// itself being the zero key, and the outermost keys hold beyond their elevations. Deep-bend correctives (node extras
/// <c>afterglow_bend_correctives</c>) are keyed the same way by the bend of an elbow or knee. Forward-reach correctives
/// (node extras <c>afterglow_reach_correctives</c>) are keyed on a grid by the arm's azimuth round from sideways to
/// the front and its elevation above the level, both in the chest's frame, for an arm held in front of the chest; see
/// <see cref="ReachWeights"/>.
/// </remarks>
public sealed class ArmPoseCorrectives
{
    private sealed record Control(int Node, int Shape, int Arm, int Elbow, float RestElevation, float RaisedElevation);
    private sealed record Key(int Node, int Shape, float Elevation);
    private sealed record Side(int Arm, int Elbow, float RestElevation, Key[] Keys);
    /// <summary>A deep-bend corrective: shapes keyed by the angle between the limb's two bones (zero when straight).</summary>
    private sealed record Bend(int From, int Joint, int To, Key[] Keys);
    private sealed record ReachKey(int Node, int Shape, float Azimuth, float Elevation);
    /// <summary>Forward-reach correctives of one arm: shapes keyed by azimuth and elevation (radians); Out and Forward are the chest's axes at rest, in its own frame.</summary>
    private sealed record Reach(int Arm, int Elbow, Vector3 Out, Vector3 Forward, ReachKey[] Keys);
    private readonly Reach[] reaches = [];
    private readonly Bend[] bends = [];
    private readonly int chest;
    private readonly Vector3 localUp;
    private readonly Control[] controls = [];
    private readonly Side[] sides = [];

    public ArmPoseCorrectives(CharacterModel model, float leftDegrees, float rightDegrees)
    {
        chest = model.Rig["spine2"];
        var up = RestUp(model, out localUp);
        var result = new List<Control>();
        foreach (var (side, degrees) in new[] { ("left", leftDegrees), ("right", rightDegrees) })
        {
            var arm = model.Rig[side + "arm"]; var elbow = model.Rig[side + "forearm"];
            var rest = Elevation(model, arm, elbow, up);
            foreach (var (node, shape) in Shapes(model, "armraise" + side))
                result.Add(new(node, shape, arm, elbow, rest, Math.Clamp(degrees, 20, 80) * MathF.PI / 180));
        }
        controls = result.ToArray();
    }

    public ArmPoseCorrectives(CharacterModel model, JsonObject keyed, JsonArray? bent = null, JsonObject? reaching = null)
    {
        chest = model.Rig["spine2"];
        var up = RestUp(model, out localUp);
        var toChest = Quaternion.Inverse(MotionLibrary.Rotation(model.Nodes[chest].World));
        var forwards = new List<Reach>();
        foreach (var side in new[] { "left", "right" })
        {
            if (reaching?[side] is not JsonArray entries) continue;
            var arm = model.Rig[side + "arm"]; var elbow = model.Rig[side + "forearm"];
            var keys = new List<ReachKey>();
            foreach (var entry in entries.OfType<JsonObject>())
            {
                var name = entry["shape"]?.GetValue<string>(); var azimuth = entry["azimuth"]?.GetValue<float>(); var elevation = entry["elevation"]?.GetValue<float>() ?? 0;
                if (name == null || azimuth == null) continue;
                foreach (var (node, shape) in Shapes(model, CharacterModel.Canonical(name))) keys.Add(new(node, shape, azimuth.Value * MathF.PI / 180, elevation * MathF.PI / 180));
            }
            if (keys.Count == 0) continue;
            // The bind pose's sideways arm with its share of up removed; forward completes the frame.
            var outward = model.Nodes[elbow].World.Translation - model.Nodes[arm].World.Translation; outward = Vector3.Normalize(outward - up * Vector3.Dot(outward, up));
            var forward = Vector3.Normalize(side == "left" ? Vector3.Cross(outward, up) : Vector3.Cross(up, outward));
            forwards.Add(new(arm, elbow, Vector3.Transform(outward, toChest), Vector3.Transform(forward, toChest), keys.ToArray()));
        }
        reaches = forwards.ToArray();
        var result = new List<Side>();
        foreach (var side in new[] { "left", "right" })
        {
            if (keyed[side] is not JsonArray entries) continue;
            var arm = model.Rig[side + "arm"]; var elbow = model.Rig[side + "forearm"];
            var keys = new List<Key>();
            foreach (var entry in entries.OfType<JsonObject>())
            {
                var name = entry["shape"]?.GetValue<string>(); var elevation = entry["elevation"]?.GetValue<float>();
                if (name == null || elevation == null) continue;
                foreach (var (node, shape) in Shapes(model, CharacterModel.Canonical(name)))
                    keys.Add(new(node, shape, elevation.Value * MathF.PI / 180));
            }
            if (keys.Count > 0) result.Add(new(arm, elbow, Elevation(model, arm, elbow, up), keys.OrderByDescending(k => k.Elevation).ToArray()));
        }
        sides = result.ToArray();
        // Deep bends (node extras afterglow_bend_correctives): where forearm meets biceps and calf meets hamstring.
        var joints = new List<Bend>();
        foreach (var entry in (bent ?? []).OfType<JsonObject>())
        {
            string? from = entry["from"]?.GetValue<string>(), joint = entry["joint"]?.GetValue<string>(), to = entry["to"]?.GetValue<string>();
            if (from == null || joint == null || to == null || !model.Rig.ContainsKey(from) || !model.Rig.ContainsKey(joint) || !model.Rig.ContainsKey(to) || entry["keys"] is not JsonArray list) continue;
            var keys = new List<Key>();
            foreach (var key in list.OfType<JsonObject>())
            {
                var name = key["shape"]?.GetValue<string>(); var degrees = key["degrees"]?.GetValue<float>();
                if (name == null || degrees == null) continue;
                foreach (var (node, shape) in Shapes(model, CharacterModel.Canonical(name))) keys.Add(new(node, shape, degrees.Value * MathF.PI / 180));
            }
            if (keys.Count > 0) joints.Add(new(model.Rig[from], model.Rig[joint], model.Rig[to], keys.ToArray()));
        }
        bends = joints.ToArray();
    }

    /// <summary>Key angles of one joint's deep-bend correctives in degrees, lowest first (empty without keys). <paramref name="joint"/> is its rig key, e.g. leftforearm.</summary>
    public float[] BendAngles(CharacterModel model, string joint) =>
        model.Rig.TryGetValue(joint, out var index) ? bends.Where(b => b.Joint == index).SelectMany(b => b.Keys.Select(k => k.Elevation * 180 / MathF.PI)).Distinct().OrderBy(a => a).ToArray() : [];

    /// <summary>Key azimuths of one arm's forward-reach correctives in degrees, lowest first (empty without keys).</summary>
    public float[] ReachAzimuths(CharacterModel model, string side)
    {
        var arm = model.Rig[side + "arm"];
        return reaches.Where(r => r.Arm == arm).SelectMany(r => r.Keys.Select(k => MathF.Round(k.Azimuth * 180 / MathF.PI, 3))).Distinct().OrderBy(a => a).ToArray();
    }

    /// <summary>Key elevations of one arm's forward-reach correctives in degrees, lowest first (empty without keys).</summary>
    public float[] ReachElevations(CharacterModel model, string side)
    {
        var arm = model.Rig[side + "arm"];
        return reaches.Where(r => r.Arm == arm).SelectMany(r => r.Keys.Select(k => MathF.Round(k.Elevation * 180 / MathF.PI, 3))).Distinct().OrderBy(a => a).ToArray();
    }

    /// <summary>
    /// Blend weights of forward-reach correctives for an upper arm pointing along <paramref name="direction"/> (unit),
    /// given the chest's up, out (sideways, away from the body on this arm's side) and forward axes. The keys lie on a
    /// grid of azimuth (round from sideways to the front) by elevation (above the chest's level), given per key in
    /// radians. Along the azimuth they blend linearly from none at sideways and hold past the last; an arm behind the
    /// chest's plane gets none. Along the elevation they blend linearly between rows, and beyond the lowest and the
    /// highest row they fade with the square of how level the arm is against that row, because an arm that hangs or
    /// points overhead has no azimuth to speak of.
    /// </summary>
    public static float[] ReachWeights(float[] keyAzimuths, float[] keyElevations, Vector3 direction, Vector3 up, Vector3 outward, Vector3 forward)
    {
        var w = new float[keyAzimuths.Length];
        if (w.Length == 0) return w;
        var columns = keyAzimuths.Distinct().OrderBy(a => a).ToArray(); var rows = keyElevations.Distinct().OrderBy(e => e).ToArray();
        var across = KeyWeights(columns, MathF.Atan2(Vector3.Dot(direction, forward), Vector3.Dot(direction, outward)));
        var elevation = MathF.Asin(Math.Clamp(Vector3.Dot(direction, up), -1, 1)); var along = new float[rows.Length]; var last = rows.Length - 1;
        static float Level(float angle) { var c = MathF.Cos(angle); return c * c; }
        if (elevation <= rows[0]) along[0] = Math.Min(1, Level(elevation) / Math.Max(Level(rows[0]), 1e-6f));
        else if (elevation >= rows[last]) along[last] = Math.Min(1, Level(elevation) / Math.Max(Level(rows[last]), 1e-6f));
        else
        {
            var k = 1; while (elevation > rows[k]) k++;
            var t = (elevation - rows[k - 1]) / (rows[k] - rows[k - 1]); along[k - 1] = 1 - t; along[k] = t;
        }
        for (var i = 0; i < w.Length; i++) w[i] = across[Array.IndexOf(columns, keyAzimuths[i])] * along[Array.IndexOf(rows, keyElevations[i])];
        return w;
    }

    /// <summary>Key elevations of one arm's keyed correctives in degrees, highest first (empty without keys).</summary>
    public float[] KeyElevations(CharacterModel model, string side)
    {
        var arm = model.Rig[side + "arm"];
        return sides.Where(s => s.Arm == arm).SelectMany(s => s.Keys.Select(k => k.Elevation * 180 / MathF.PI)).Distinct().OrderByDescending(e => e).ToArray();
    }

    /// <summary>
    /// Blend weights of keyed correctives at an arm elevation (both relative to the bind pose). Keys may lie below the
    /// bind pose (arms down) and above it (arms raised), in any order; the bind pose is a key of its own at zero with
    /// no shape. Neighbouring keys blend linearly and the outermost keys hold beyond their elevations.
    /// </summary>
    public static float[] KeyWeights(float[] keyElevations, float elevation)
    {
        var w = new float[keyElevations.Length];
        // The nearest key at or below the elevation and the nearest above it; -1 stands for the bind pose.
        int low = -2, high = -2; float lowAt = float.NegativeInfinity, highAt = float.PositiveInfinity;
        void Consider(int index, float at)
        {
            if (at <= elevation && at >= lowAt) { low = index; lowAt = at; }
            if (at > elevation && at < highAt) { high = index; highAt = at; }
        }
        Consider(-1, 0);
        for (var i = 0; i < keyElevations.Length; i++) Consider(i, keyElevations[i]);
        if (low == -2) { if (high >= 0) w[high] = 1; return w; }
        if (high == -2) { if (low >= 0) w[low] = 1; return w; }
        var t = (elevation - lowAt) / (highAt - lowAt);
        if (low >= 0) w[low] = 1 - t;
        if (high >= 0) w[high] = t;
        return w;
    }

    public void Apply(CharacterModel model)
    {
        var turn = MotionLibrary.Rotation(model.Nodes[chest].World);
        var up = Vector3.Transform(localUp, turn);
        foreach (var reach in reaches)
        {
            var direction = Vector3.Normalize(model.Nodes[reach.Elbow].World.Translation - model.Nodes[reach.Arm].World.Translation);
            var weights = ReachWeights(reach.Keys.Select(k => k.Azimuth).ToArray(), reach.Keys.Select(k => k.Elevation).ToArray(), direction, up, Vector3.Transform(reach.Out, turn), Vector3.Transform(reach.Forward, turn));
            for (var i = 0; i < reach.Keys.Length; i++) model.Nodes[reach.Keys[i].Node].MorphWeights[reach.Keys[i].Shape] = weights[i];
        }
        foreach (var control in controls)
        {
            var elevation = Elevation(model, control.Arm, control.Elbow, up) - control.RestElevation;
            var t = Math.Clamp(elevation / control.RaisedElevation, 0, 1);
            model.Nodes[control.Node].MorphWeights[control.Shape] = t * t * (3 - 2 * t);
        }
        foreach (var side in sides)
        {
            var elevation = Elevation(model, side.Arm, side.Elbow, up) - side.RestElevation;
            var weights = KeyWeights(side.Keys.Select(k => k.Elevation).ToArray(), elevation);
            for (var i = 0; i < side.Keys.Length; i++) model.Nodes[side.Keys[i].Node].MorphWeights[side.Keys[i].Shape] = weights[i];
        }
        foreach (var bend in bends)
        {
            var at = model.Nodes[bend.Joint].World.Translation;
            var along = Vector3.Normalize(at - model.Nodes[bend.From].World.Translation); var onward = Vector3.Normalize(model.Nodes[bend.To].World.Translation - at);
            var weights = KeyWeights(bend.Keys.Select(k => k.Elevation).ToArray(), MathF.Acos(Math.Clamp(Vector3.Dot(along, onward), -1, 1)));
            for (var i = 0; i < bend.Keys.Length; i++) model.Nodes[bend.Keys[i].Node].MorphWeights[bend.Keys[i].Shape] = weights[i];
        }
    }

    private Vector3 RestUp(CharacterModel model, out Vector3 local)
    {
        var restChest = MotionLibrary.Rotation(model.Nodes[chest].World);
        var up = Vector3.Normalize(model.Nodes[model.Rig["neck"]].World.Translation - model.Nodes[model.Rig["spine1"]].World.Translation);
        local = Vector3.Transform(up, Quaternion.Inverse(restChest));
        return up;
    }

    private static float Elevation(CharacterModel model, int arm, int elbow, Vector3 up)
    {
        var direction = Vector3.Normalize(model.Nodes[elbow].World.Translation - model.Nodes[arm].World.Translation);
        return MathF.Asin(Math.Clamp(Vector3.Dot(direction, up), -1, 1));
    }

    private static IEnumerable<(int Node, int Shape)> Shapes(CharacterModel model, string canonical)
    {
        for (var index = 0; index < model.Nodes.Length; index++)
            for (var shape = 0; shape < model.Nodes[index].MorphNames.Length; shape++)
                if (CharacterModel.Canonical(model.Nodes[index].MorphNames[shape]) == canonical) yield return (index, shape);
    }
}
