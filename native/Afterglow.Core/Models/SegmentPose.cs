using System.Numerics;
using System.Text.Json;

namespace Afterglow.Core.Models;

/// <summary>Pose-dependent roll, bony hinge and skin responses on calibrated CC4 dancers.
/// Calibrated assets can also restore hand targets after arm-to-torso contact.
/// Local motion keys remain available for the next sample.
/// This object contains only bind-pose data and can be shared by CharacterModel clones.</summary>
public sealed class SegmentPose
{
    private readonly record struct Pivot(int Bone, int Anchor, Vector3 Offset);
    private readonly record struct Segment(int Start, int End, Vector3 Axis, Pivot First, Pivot Second,
                                             float[] Roll, float[] Distal);
    private readonly record struct Limb(int Root, Segment Upper, Segment Lower, Pivot Center,
                                         float[] Steering, Vector3 Forward);
    private readonly record struct Response(int Joint, int Parent, int Mesh, int Key, int Axis, int To, int Gate, int Along);
    private readonly record struct Toe(int Foot, int Tip, Pivot Share);

    // Keep the blend sharp only when all three gates agree. This is evaluated
    // on the final leg and pelvis transforms, with no cached per-frame state.
    private enum LegMode { Air, Pressure, Medial, Lateral }
    private readonly record struct CoupledLeg(int Mesh, int Key, int Root, int Hips, int Chest,
        int Thigh, int Knee, int Ankle, int Other, int LeftHip, int LeftKnee, float FemurMm, LegMode Mode)
    {
        private static float Ramp(float t)
        {
            t = Math.Clamp(t, 0, 1);
            return t * t * (3 - 2 * t);
        }

        public float Weight(ModelNode[] nodes, ReadOnlySpan<Quaternion> rotations)
        {
            Vector3 At(int i) => nodes[i].World.Translation;
            float size = Vector3.Distance(At(LeftHip), At(LeftKnee));
            if (size < 1e-8f) return 0;
            var leg = Vector3.Normalize(At(Knee) - At(Thigh));
            var shin = Vector3.Normalize(At(Ankle) - At(Knee));
            float fold = Vector3.Dot(leg, shin);
            if (Mode != LegMode.Air)
            {
                if (fold >= -.884f) return 0;
                var hipUp = Vector3.Transform(Vector3.UnitY, rotations[Hips]);
                float down = -Vector3.Dot(leg, hipUp);
                if (Mode == LegMode.Pressure)
                    return Ramp((-fold - .903f) / .035f) * Ramp((down - .11f) / .79f);
                if (down <= .41f) return 0;
                var z = -leg - shin;
                if (z.LengthSquared() < 1e-14f) return 0;
                var lateral = Vector3.Transform(Vector3.UnitX, rotations[Hips])
                    + .26f * Vector3.Transform(Vector3.UnitX, rotations[Thigh])
                    - .13f * Vector3.Transform(Vector3.UnitX, rotations[Knee]);
                float sign = (Thigh == LeftHip) == (Mode == LegMode.Medial) ? 1 : -1;
                float h = sign * Vector3.Dot(Vector3.Normalize(z), lateral);
                return Ramp((-fold - .884f) / .043f) * Ramp((down - .41f) / .54f) * Ramp(h / .42f);
            }
            var vertical = Vector3.Transform(Vector3.UnitY, rotations[Root]);
            float height = Vector3.Dot(At(Ankle) - At(Other), vertical) * FemurMm / size;
            if (height <= 285 || fold >= .18f) return 0;
            var up = Vector3.Normalize(At(Chest) - At(Hips));
            var lean = Vector3.Transform(new Vector3(Thigh == LeftHip ? .4f : -.4f, -1, 0), rotations[Hips]);
            float tuck = .36f + Vector3.Dot(up, leg + lean);
            return Ramp((height - 285) / 185) * Ramp((.18f - fold) / .51f) * Ramp(tuck / .21f);
        }
    }

    private readonly CoupledLeg[] coupledLegs;
    private readonly Quaternion[] rest;
    private readonly Limb[] limbs;
    private readonly Toe[] toes;
    private readonly Response[] responses;
    private readonly int[] controls;
    private readonly FingerPose? fingers;
    private readonly ShoulderContact[] shoulders;
    private readonly MotionFit? motionFit;

    public SegmentPose(CharacterModel model, string settings, string? drivers)
    {
        var nodes = model.Nodes;
        rest = nodes.Select(n => MotionLibrary.Rotation(n.World)).ToArray();
        var coefficients = JsonSerializer.Deserialize<Dictionary<string, float[][]>>(settings)
            ?? throw new InvalidDataException("Missing CC4 segment coefficients.");
        var required = new HashSet<int>();
        var chains = new List<Limb>();
        var feet = new List<Toe>();
        var keys = new List<Response>();
        var coupled = new List<CoupledLeg>();
        int Find(string name)
        {
            int i = Array.FindIndex(nodes, n => n.Name == name);
            if (i < 0) throw new InvalidDataException($"Missing CC4 pose node {name}.");
            return i;
        }
        int Control(string name)
        {
            int i = Find(name);
            required.Add(i);
            return i;
        }
        Pivot Helper(string name, int anchor)
        {
            int bone = Find(name);
            if (!Matrix4x4.Invert(nodes[anchor].World, out var inverse))
                throw new InvalidDataException($"Invalid bind matrix for {name}.");
            return new(bone, anchor, Vector3.Transform(nodes[bone].World.Translation, inverse));
        }

        foreach (string side in new[] { "Left", "Right" })
        {
            string prefix = $"CC_Base_{side[0]}_";
            Segment Part(string part, int a, int b)
            {
                var axis = Vector3.Normalize(nodes[b].World.Translation - nodes[a].World.Translation);
                var weights = coefficients[part];
                return new(a, b, axis, Helper(prefix + part + "Twist01", a),
                           Helper(prefix + part + "Twist02", a), weights[0], weights[1]);
            }
            int arm = Control(side + "Arm"), fore = Control(side + "ForeArm"), hand = Control(side + "Hand");
            int thigh = Control(side + "UpLeg"), leg = Control(side + "Leg"), foot = Control(side + "Foot");
            chains.Add(new(Control(side + "Shoulder"), Part("Upperarm", arm, fore), Part("Forearm", fore, hand),
                           Helper(prefix + "ElbowShareBone", fore), coefficients["bendPlane"][0], Vector3.UnitZ));
            chains.Add(new(Control("Hips"), Part("Thigh", thigh, leg), Part("Calf", leg, foot),
                           Helper(prefix + "KneeShareBone", leg), coefficients["bendPlane"][1], -Vector3.UnitZ));
            feet.Add(new(foot, Control(side + "ToeBase"), Helper(prefix + "ToeBaseShareBone", foot)));
        }
        if (drivers != null)
        {
            using var json = JsonDocument.Parse(drivers);
            foreach (var driver in json.RootElement.EnumerateArray())
            {
                var name = driver.GetProperty("shape").GetString()!;
                int mesh = Array.FindIndex(nodes, n => Array.IndexOf(n.MorphNames, name) >= 0);
                if (mesh < 0) throw new InvalidDataException($"Missing pose response {name}.");
                int joint = Control(driver.GetProperty("joint").GetString()!);
                if (driver.TryGetProperty("mode", out var mode))
                {
                    bool left = joint == Find("LeftUpLeg");
                    if (!left && joint != Find("RightUpLeg")) throw new InvalidDataException("Invalid folded hip joint.");
                    coupled.Add(new(mesh, Array.IndexOf(nodes[mesh].MorphNames, name), Control("CC_Base_BoneRoot"),
                        Control("Hips"), Control("Spine2"), joint, Control(left ? "LeftLeg" : "RightLeg"),
                        Control(left ? "LeftFoot" : "RightFoot"), Control(left ? "RightFoot" : "LeftFoot"),
                        Control("LeftUpLeg"), Control("LeftLeg"), coefficients["MotionFit"][0][1],
                        mode.GetString() switch
                        {
                            "hipAir" => LegMode.Air, "kneePressure" => LegMode.Pressure,
                            "kneeMedial" => LegMode.Medial, "kneeLateral" => LegMode.Lateral,
                            _ => throw new InvalidDataException("Unknown pose response mode.")
                        }));
                    continue;
                }
                int parent = nodes[joint].Parent;
                if (parent < 0) throw new InvalidDataException($"Pose control {name} requires a parent.");
                required.Add(parent);
                int gate = -1, along = 0;
                if (driver.TryGetProperty("gate", out var gateName))
                {
                    gate = Control(gateName.GetString()!);
                    required.Add(nodes[gate].Parent);
                    along = driver.GetProperty("along").GetInt32();
                }
                keys.Add(new(joint, parent, mesh, Array.IndexOf(nodes[mesh].MorphNames, name),
                             driver.GetProperty("axis").GetInt32(), driver.GetProperty("to").GetInt32(), gate, along));
            }
        }
        limbs = chains.ToArray();
        toes = feet.ToArray();
        responses = keys.ToArray();
        coupledLegs = coupled.ToArray();
        if (coefficients.TryGetValue("Thumb", out var matrix))
            fingers = new(matrix, Control, coefficients.GetValueOrDefault("Grip")?.FirstOrDefault(), coefficients);
        shoulders = coefficients.ContainsKey("ShoulderSettings")
            ? [new ShoulderContact(0, coefficients, Control), new ShoulderContact(1, coefficients, Control)] : [];
        if (coefficients.ContainsKey("MotionFit")) motionFit = new(coefficients, Control, nodes);
        controls = required.ToArray();
    }

    private static float Twist(Quaternion q, Vector3 axis)
    {
        float component = Vector3.Dot(new(q.X, q.Y, q.Z), axis);
        return 2 * MathF.Atan2(q.W < 0 ? -component : component, MathF.Abs(q.W));
    }
    private static Quaternion Relative(Quaternion child, Quaternion parent)
        => Quaternion.Normalize(Quaternion.Conjugate(parent) * child);

    private void Place(ModelNode[] nodes, Pivot pivot, Quaternion delta)
    {
        ModelNode node = nodes[pivot.Bone];
        var target = Quaternion.Normalize(delta * rest[pivot.Bone]);
        node.Rotation = Relative(target, MotionLibrary.Rotation(nodes[node.Parent].World));
        var world = Matrix4x4.CreateScale(node.Scale) * Matrix4x4.CreateFromQuaternion(node.Rotation)
                  * nodes[node.Parent].World;
        // Twist02 is nested under Twist01. Anchor its centre to the original shaft
        // even if the artist placed the secondary joint a few mm off its axis.
        world.Translation = Vector3.Transform(pivot.Offset, nodes[pivot.Anchor].World);
        node.World = world;
    }

    private void Distribute(ModelNode[] nodes, Segment s, Quaternion basis, float roll, float distal,
                            float steer, float[] plane, int offset)
    {
        for (int i = 0; i < 2; i++)
        {
            float angle = roll * (s.Roll[i] - 1) + distal * s.Distal[i] + steer * plane[offset + i];
            Place(nodes, i == 0 ? s.First : s.Second, basis * Quaternion.CreateFromAxisAngle(s.Axis, angle));
        }
    }

    public void Apply(CharacterModel model)
    {
        var nodes = model.Nodes;
        Span<Quaternion> delta = nodes.Length <= 512 ? stackalloc Quaternion[nodes.Length] : new Quaternion[nodes.Length];
        delta.Clear();
        foreach (var i in controls)
            delta[i] = Quaternion.Normalize(MotionLibrary.Rotation(nodes[i].World) * Quaternion.Inverse(rest[i]));
        if (model.RetargetedPose)
        {
            motionFit?.Knees(nodes, delta);
            motionFit?.Balance(nodes, delta);
            foreach (var reach in shoulders) reach.Apply(nodes, delta);
            motionFit?.Wrists(nodes, delta);
            motionFit?.ArmClearance(nodes, delta);
        }
        foreach (var limb in limbs)
        {
            var upper = limb.Upper;
            var lower = limb.Lower;
            var a = delta[upper.Start];
            var b = delta[lower.Start];
            var bend = Relative(b, a);
            var axis = lower.Axis;
            var direction = Vector3.Transform(axis, bend);
            float u = Vector3.Dot(direction, Vector3.Cross(axis, limb.Forward));
            float v = Vector3.Dot(direction, limb.Forward);
            float t = Math.Clamp((1 - Vector3.Dot(direction, axis)) / .24f, 0, 1);
            float turn = MathF.Atan2(u, Math.Max(v, .12f) + .03f) * t * t * (3 - 2 * t);
            float twist = Twist(bend, axis);
            var pole = limb.Steering;
            Distribute(nodes, upper, a, Twist(Relative(a, delta[limb.Root]), upper.Axis),
                       Twist(bend, upper.Axis), turn, pole, 0);
            Distribute(nodes, lower, b, twist, Twist(Relative(delta[lower.End], b), axis), turn, pole, 2);
            // Remove pronation before halving the swing. The visible point of
            // the elbow follows the bend plane while the palm turns freely.
            var swing = Quaternion.Normalize(bend * Quaternion.CreateFromAxisAngle(axis, -twist));
            var half = Quaternion.Slerp(Quaternion.Identity, swing, .5f);
            Place(nodes, limb.Center, a * half * Quaternion.CreateFromAxisAngle(axis, turn * pole[4] + twist * pole[5]));
        }
        foreach (var toe in toes)
            Place(nodes, toe.Share, Quaternion.Slerp(delta[toe.Foot], delta[toe.Tip], .5f));
        fingers?.Apply(nodes, rest, delta, model.RetargetedPose);
        foreach (var item in coupledLegs)
            nodes[item.Mesh].MorphWeights[item.Key] = item.Weight(nodes, delta);
        foreach (var response in responses)
        {
            var relative = Relative(delta[response.Joint], delta[response.Parent]);
            var axis = response.Axis == 0 ? Vector3.UnitX : response.Axis == 1 ? Vector3.UnitY : Vector3.UnitZ;
            float value = Vector3.Transform(axis, relative)[response.To];
            if (response.To == response.Axis) value = .5f * (1 - value);
            if (response.Gate >= 0)
            {
                int g = response.Gate, c = response.Along;
                var direction = c == 0 ? Vector3.UnitX : c == 1 ? Vector3.UnitY : Vector3.UnitZ;
                float load = .5f * (1 - Vector3.Transform(direction, Relative(delta[g], delta[nodes[g].Parent]))[c]);
                value *= load * load;
            }
            nodes[response.Mesh].MorphWeights[response.Key] = Math.Clamp(value, -1, 1);
        }
    }
}
