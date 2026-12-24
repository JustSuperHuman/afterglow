using System.Numerics;
using System.Text.Json;
using Afterglow.Core;
using Afterglow.Core.Models;

/// <summary>Measures arm cross sections, including depth that front silhouettes hide.</summary>
internal static class ColorArmVolumeChecks
{
    private sealed record Sample(ModelPrimitive Primitive, int Index)
    {
        public Vector3 Skin(CharacterModel model)
        {
            return ColorSkinning.Position(model, Primitive, Index);
        }
    }
    private sealed record Section(string Side, string Part, float Along, int First, int Second, Sample[] Points, float RestArea, float RestRoundness);

    private static (float Roundness, float Area, float Minor, float Major) Measure(Vector3[] points, Vector3 axis)
    {
        axis = Vector3.Normalize(axis);
        var u = Vector3.Normalize(Vector3.Cross(axis, Math.Abs(axis.Y) < .9f ? Vector3.UnitY : Vector3.UnitZ));
        var v = Vector3.Cross(axis, u);
        var center = points.Aggregate(Vector3.Zero, (sum, p) => sum + p) / points.Length;
        float xx = 0, yy = 0, xy = 0;
        foreach (var point in points)
        {
            var delta = point - center; var x = Vector3.Dot(delta, u); var y = Vector3.Dot(delta, v);
            xx += x * x; yy += y * y; xy += x * y;
        }
        xx /= points.Length; yy /= points.Length; xy /= points.Length;
        var d = MathF.Sqrt((xx - yy) * (xx - yy) + 4 * xy * xy);
        var major = MathF.Sqrt(Math.Max(0, (xx + yy + d) / 2));
        var minor = MathF.Sqrt(Math.Max(0, (xx + yy - d) / 2));
        return (minor / Math.Max(major, 1e-8f), minor * major, minor * 2.828427f, major * 2.828427f);
    }

    public static object Verify(CharacterModel model, RetargetedClip[] clips, string folder, bool enforce = true)
    {
        model.ResetPose(); model.UpdateWorld();
        var sections = new List<Section>(); var rows = new List<object>();
        foreach (var side in new[] { "left", "right" })
        foreach (var (part, first, second) in new[] { ("upper", "arm", "forearm"), ("lower", "forearm", "hand") })
        {
            var a = model.Rig[side + first]; var b = model.Rig[side + second];
            var start = model.Nodes[a].World.Translation; var end = model.Nodes[b].World.Translation;
            var axis = Vector3.Normalize(end - start); var length = Vector3.Distance(start, end);
            // A cross section is the limb's own skin. Chest and back folds beside the armpit lie within the sampling
            // radius of a muscular arm but belong to the torso: they stay behind when the arm moves and would read
            // as a flattened arm. Only skin that the arm's joints carry almost entirely is measured.
            var chain = new HashSet<int>(); var upper = model.Rig[side + "arm"];
            for (var n = 0; n < model.Nodes.Length; n++)
                for (var c = n; c >= 0; c = model.Nodes[c].Parent) if (c == upper) { chain.Add(n); break; }
            foreach (var along in new[] { .3f, .5f, .7f })
            {
                var center = Vector3.Lerp(start, end, along); var samples = new List<Sample>();
                foreach (var primitive in model.Primitives.Where(p => p.Joints.Length > 0))
                for (var i = 0; i < primitive.Vertices.Length; i++)
                {
                    var vertex = primitive.Vertices[i]; var owned = 0f;
                    for (var k = 0; k < 4; k++) if (vertex.Weights[k] > 0 && chain.Contains(primitive.Joints[(int)vertex.Joints[k]])) owned += vertex.Weights[k];
                    if (owned < .85f) continue;
                    var sample = new Sample(primitive, i); var p = sample.Skin(model); var delta = p - center;
                    if (Math.Abs(Vector3.Dot(delta, axis)) > length * .027f) continue;
                    var radial = delta - axis * Vector3.Dot(delta, axis);
                    if (radial.Length() > .13f) continue;
                    samples.Add(sample);
                }
                var measured = samples.Count < 30 ? default : Measure(samples.Select(p => p.Skin(model)).ToArray(), axis);
                // Close to the shoulder a muscular arm is not yet a free limb: the skin its joints own there is an
                // open arc, the rest of the ring being chest and back folds. Such a station is no cross section.
                // The same holds where the hanging arm loses over a fifth of the station's section to the body it is
                // pressed against: that skin is armpit, and how flat it lies depends on how the arm hangs, not on the arm.
                var pressed = false;
                if (part == "upper" && along < .4f && samples.Count >= 30 && model.ArmCorrectives?.KeyElevations(model, side) is { Length: > 0 } lowered)
                {
                    ArmPoseCorrectiveChecks.Turn(model, side + "arm", lowered[^1]);
                    pressed = Measure(samples.Select(p => p.Skin(model)).ToArray(), model.Nodes[b].World.Translation - model.Nodes[a].World.Translation).Area < .8f * measured.Area;
                    model.ResetPose(); model.UpdateWorld();
                }
                if (part == "upper" && along < .4f && (samples.Count < 30 || measured.Roundness < .6f || pressed))
                { rows.Add(new { pose = "bind", side, part, along, measured.Roundness, measured.Minor, measured.Major, areaRetention = 0f, skipped = "inside the shoulder" }); continue; }
                if (samples.Count < 30) throw new Exception($"{model.Name}: missing {side} {part} arm cross section");
                // Where a model keys an arms-down sculpt, the arm hangs pressed to the body and its bind pose is the
                // fuller, free arm. Retention is measured against the smaller of the two authored sections.
                var rest = measured.Area; var round = measured.Roundness;
                if (model.ArmCorrectives?.KeyElevations(model, side) is { Length: > 0 } keys)
                {
                    ArmPoseCorrectiveChecks.Turn(model, side + "arm", keys[^1]);
                    var hanging = Measure(samples.Select(p => p.Skin(model)).ToArray(), model.Nodes[b].World.Translation - model.Nodes[a].World.Translation);
                    rows.Add(new { pose = "arms-down", side, part, along, hanging.Roundness, hanging.Minor, hanging.Major, areaRetention = hanging.Area / measured.Area });
                    rest = Math.Min(rest, hanging.Area); round = Math.Min(round, hanging.Roundness); model.ResetPose(); model.UpdateWorld();
                }
                sections.Add(new(side, part, along, a, b, samples.ToArray(), rest, round));
                rows.Add(new { pose = "bind", side, part, along, measured.Roundness, measured.Minor, measured.Major, areaRetention = 1f });
            }
        }
        float minimumRoundness = 1, minimumArea = 1, minimumAgainstAuthored = 1;
        var worst = new List<object>();
        for (var motion = 0; motion < clips.Length; motion++)
        for (var frame = 0; frame < 13; frame++)
        {
            model.ResetPose(); clips[motion].Apply(model, frame / 12d); model.UpdateWorld();
            foreach (var section in sections)
            {
                var axis = model.Nodes[section.Second].World.Translation - model.Nodes[section.First].World.Translation;
                // Past the first deep-bend key the forearm lies against the biceps. Stations within the contact are then
                // pressed flesh, shaped by the deep-bend correctives, and say nothing about the arm's own section. Two
                // limbs of half-thickness r hinged at an opening of 2*phi touch out to r / tan(phi) from the joint (the
                // section's area is the product of its spreads, half the product of its half-axes), and
                // the flesh beside the contact gives for a few centimetres more.
                var elbowBend = 0f;
                if (model.ArmCorrectives?.BendAngles(model, section.Side + "forearm") is { Length: > 0 } bent)
                {
                    var elbow = model.Nodes[model.Rig[section.Side + "forearm"]].World.Translation;
                    var along = Vector3.Normalize(elbow - model.Nodes[model.Rig[section.Side + "arm"]].World.Translation); var onward = Vector3.Normalize(model.Nodes[model.Rig[section.Side + "hand"]].World.Translation - elbow);
                    var bend = MathF.Acos(Math.Clamp(Vector3.Dot(along, onward), -1, 1));
                    var fromElbow = (section.Part == "upper" ? 1 - section.Along : section.Along) * axis.Length();
                    var reach = 1.15f * MathF.Sqrt(2 * section.RestArea) / MathF.Tan(MathF.Max((MathF.PI - bend) / 2, .05f)) + .04f;
                    elbowBend = bend * 180 / MathF.PI;
                    if (elbowBend > bent[0] && fromElbow < reach) continue;
                }
                var m = Measure(section.Points.Select(p => p.Skin(model)).ToArray(), axis);
                var retention = m.Area / section.RestArea;
                if (m.Roundness < minimumRoundness || retention < minimumArea)
                    worst.Add(new { motion, phase = frame / 12d, section.Side, section.Part, section.Along, m.Roundness, m.Minor, m.Major, areaRetention = retention, elbowBend });
                minimumRoundness = Math.Min(minimumRoundness, m.Roundness); minimumArea = Math.Min(minimumArea, retention);
                minimumAgainstAuthored = Math.Min(minimumAgainstAuthored, m.Roundness / Math.Min(.70f, section.RestRoundness));
            }
        }
        var report = new { sections = sections.Count, motions = clips.Length, minimumRoundness, minimumRoundnessAgainstAuthored = minimumAgainstAuthored, minimumAreaRetention = minimumArea, rest = rows, worst };
        Directory.CreateDirectory(folder);
        File.WriteAllText(Path.Combine(folder, model.Name + "-arm-volume.json"), JsonSerializer.Serialize(report, Json.Options));
        Console.WriteLine($"  Arm volume: {sections.Count} sections, minimum minor/major={minimumRoundness:F3} ({minimumAgainstAuthored:F3} of the floor: 0.70, or the authored section where the sculpt is flatter), area retention={minimumArea:F3}");
        // An arm may be as flat as it was sculpted (the hanging arm presses against the body), never flatter.
        if (enforce && (minimumAgainstAuthored < .97f || minimumArea < .85f))
            throw new Exception($"{model.Name}: arm cross section flattened (roundness={minimumRoundness:F3}, area={minimumArea:F3})");
        model.ResetPose(); model.UpdateWorld();
        return report;
    }

    public static void Run()
    {
        var workspace = new Workspace();
        var library = new MotionLibrary(Path.Combine(workspace.Assets, "motions", "library.json.gz"));
        var folder = Path.GetFullPath("artifacts/color-arm-volume-" + (Environment.GetEnvironmentVariable("AFTERGLOW_VOLUME_LABEL") ?? "review"));
        foreach (var id in new[] { "mr-color", "ms-color" })
        {
            var path = Environment.GetEnvironmentVariable("AFTERGLOW_CHECK_MODELS") is { } root ? Path.Combine(root, id + ".glb") : workspace.ModelPath(workspace.Characters.Single(c => c.Id == id));
            var model = CharacterModel.Load(path);
            Verify(model, library.Retarget(model), folder, enforce: false);
            Console.WriteLine("MEASURED " + id);
        }
    }
}
