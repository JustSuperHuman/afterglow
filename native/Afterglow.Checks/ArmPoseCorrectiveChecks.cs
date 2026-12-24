using System.Numerics;
using Afterglow.Core.Models;

internal static class ArmPoseCorrectiveChecks
{
    public static void Verify(CharacterModel model)
    {
        if (model.ArmCorrectives == null) throw new Exception($"{model.Name}: arm corrective driver is missing");
        if (model.Nodes.Any(n => n.MorphNames.Contains("ArmPoseLeftDown"))) { VerifyKeyed(model); return; }
        var node = model.Nodes.Single(n => n.MorphNames.Contains("ArmRaiseLeft"));
        var left = Array.IndexOf(node.MorphNames, "ArmRaiseLeft"); var right = Array.IndexOf(node.MorphNames, "ArmRaiseRight");
        model.ResetPose(); model.UpdateWorld();
        if (node.MorphWeights[left] > .001f || node.MorphWeights[right] > .001f) throw new Exception("Correctives changed the neutral pose");
        Turn(model, "leftarm", 65);
        if (node.MorphWeights[left] < .95f || node.MorphWeights[right] > .01f) throw new Exception("Raised-arm shapes are not independent");
        var clone = model.Clone(); clone.ResetPose(); clone.UpdateWorld();
        var clonedNode = clone.Nodes.Single(n => n.MorphNames.Contains("ArmRaiseLeft"));
        if (clonedNode.MorphWeights[left] > .001f || node.MorphWeights[left] < .95f) throw new Exception("Cloned dancers share corrective weights");
        for (var repeat = 0; repeat < 3; repeat++)
        {
            model.ResetPose(); model.UpdateWorld(); Turn(model, "leftarm", 65);
            if (node.MorphWeights[left] < .95f) throw new Exception("Raised-arm shape depends on playback history");
        }
        TorsoTilt(model, node, left, right);
        Console.WriteLine("  Raised-arm correctives: independent sides, neutral rest, isolated clones and deterministic resets");
    }

    /// <summary>Keyed correctives, read from the model: below the bind pose the arms-down sculpt and, where a model has
    /// one, an A-pose key; above it the raised-arm shapes.
    /// Each is exact at its elevation, neighbours blend linearly, and the bind pose is the zero key.</summary>
    private static void VerifyKeyed(CharacterModel model)
    {
        var node = model.Nodes.Single(n => n.MorphNames.Contains("ArmPoseLeftDown"));
        int I(string name) => Array.IndexOf(node.MorphNames, name);
        int la = I("ArmPoseLeftA"), ld = I("ArmPoseLeftDown"), ra = I("ArmPoseRightA"), rd = I("ArmPoseRightDown");
        if (rd < 0) throw new Exception("missing corrective ArmPoseRightDown");
        var left = model.ArmCorrectives!.KeyElevations(model, "left"); var right = model.ArmCorrectives.KeyElevations(model, "right");
        // Keys below the bind pose are the authored sculpts; keys above it are the raised-arm shapes (ArmPose<Side>Up..).
        var lowered = left.Where(e => e < 0).ToArray(); var raised = left.Where(e => e > 0).Reverse().ToArray();
        if (lowered.Length != (la >= 0 ? 2 : 1) || right.Length != left.Length) throw new Exception($"unexpected corrective keys: left {left.Length} ({lowered.Length} lowered), right {right.Length}");
        var ups = node.MorphNames.Select((name, index) => (name, index)).Where(x => x.name.StartsWith("ArmPoseLeftUp")).Select(x => x.index).ToArray();
        if (ups.Length != raised.Length) throw new Exception($"{raised.Length} raised keys but {ups.Length} raised shapes");
        float down = left[^1], a = la >= 0 ? lowered[0] : 0;
        float W(int i) => i < 0 ? 0 : node.MorphWeights[i];
        model.ResetPose(); model.UpdateWorld();
        if (new[] { la, ld, ra, rd }.Any(i => W(i) > .001f)) throw new Exception("Correctives changed the bind pose");
        void Expect(float degrees, float atA, float atDown, string label)
        {
            model.ResetPose(); model.UpdateWorld(); Turn(model, "leftarm", degrees);
            if (Math.Abs(W(la) - atA) > .03f || Math.Abs(W(ld) - atDown) > .03f || W(ra) > .001f || W(rd) > .001f)
                throw new Exception($"{label}: left A {W(la):F3} (expected {atA:F2}), left down {W(ld):F3} (expected {atDown:F2}), right {W(ra):F3}/{W(rd):F3}");
        }
        if (la >= 0)
        {
            Expect(a, 1, 0, "A-pose key");
            Expect((a + down) / 2, .5f, .5f, "between the keys");
            Expect(a / 2, .5f, 0, "between the bind pose and the A pose");
        }
        else Expect(down / 2, 0, .5f, "between the bind pose and the arms-down key");
        Expect(down, 0, 1, "arms-down key");
        Expect(down - 14, 0, 1, "below the lowest key");
        Expect(65f, 0, 0, "raised arm");
        if (raised.Length > 0)
        {
            float Up() => ups.Sum(W); float Most() => ups.Max(W);
            void Raised(float degrees, float total, float most, string label)
            {
                model.ResetPose(); model.UpdateWorld(); Turn(model, "leftarm", degrees);
                if (Math.Abs(Up() - total) > .06f || Math.Abs(Most() - most) > .06f || W(ld) > .001f || node.MorphNames.Select((name, index) => (name, index)).Any(x => x.name.StartsWith("ArmPoseRightUp") && W(x.index) > .001f))
                    throw new Exception($"{label}: raised shapes sum {Up():F3} (expected {total:F2}), largest {Most():F3} (expected {most:F2}), arms-down {W(ld):F3}");
            }
            // Elevation is measured against the chest's own up axis, which leans a few degrees from the axis `Turn`
            // raises the arm about: a key is reached at the turn that gives its elevation, found here by bisection.
            var arm = model.Rig["leftarm"]; var elbow = model.Rig["leftforearm"];
            var up = Vector3.Normalize(model.Nodes[model.Rig["neck"]].World.Translation - model.Nodes[model.Rig["spine1"]].World.Translation);
            float Elevation(float degrees)
            {
                model.ResetPose(); model.UpdateWorld();
                var rest = MathF.Asin(Vector3.Dot(Vector3.Normalize(model.Nodes[elbow].World.Translation - model.Nodes[arm].World.Translation), up));
                Turn(model, "leftarm", degrees);
                return (MathF.Asin(Math.Clamp(Vector3.Dot(Vector3.Normalize(model.Nodes[elbow].World.Translation - model.Nodes[arm].World.Translation), up), -1, 1)) - rest) * 180 / MathF.PI;
            }
            float TurnFor(float elevation)
            {
                float low = 0, high = 88;
                for (var step = 0; step < 24; step++) { var mid = (low + high) / 2; if (Elevation(mid) < elevation) low = mid; else high = mid; }
                return (low + high) / 2;
            }
            Raised(TurnFor(raised[0] / 2), .5f, .5f, "between the bind pose and the first raised key");
            foreach (var key in raised) Raised(TurnFor(key), 1, 1, $"raised key at {key:F1} degrees");
            for (var i = 1; i < raised.Length; i++) Raised(TurnFor((raised[i - 1] + raised[i]) / 2), 1, .5f, "between two raised keys");
            Raised(88, 1, 1, "above the highest key");
        }
        model.ResetPose(); model.UpdateWorld(); Turn(model, "rightarm", right[^1]);
        if (W(rd) < .97f || W(ld) > .001f || W(la) > .001f) throw new Exception("Right arms-down key is not independent of the left arm");
        model.ResetPose(); model.UpdateWorld(); Turn(model, "leftarm", down);
        var clone = model.Clone(); clone.ResetPose(); clone.UpdateWorld();
        var clonedNode = clone.Nodes.Single(n => n.MorphNames.Contains("ArmPoseLeftDown"));
        if (clonedNode.MorphWeights[ld] > .001f || W(ld) < .97f) throw new Exception("Cloned dancers share corrective weights");
        for (var repeat = 0; repeat < 3; repeat++)
        {
            model.ResetPose(); model.UpdateWorld(); Turn(model, "leftarm", down);
            if (W(ld) < .97f) throw new Exception("Lowered-arm shape depends on playback history");
        }
        TorsoTilt(model, node, ld, rd);
        Console.WriteLine(la >= 0
            ? "  Lowered-arm correctives: exact A-pose and arms-down keys, linear between, independent sides, isolated clones"
            : $"  Arms-down corrective: exact at {down:F1} degrees, linear from the bind pose, held below, independent sides, isolated clones");
        // Deep bends: each key takes over at its own bend of the joint, the straight limb carries none of them.
        foreach (var (joint, upper) in new[] { ("leftforearm", "leftarm"), ("rightforearm", "rightarm"), ("leftleg", "leftupleg"), ("rightleg", "rightupleg") })
        {
            var angles = model.ArmCorrectives.BendAngles(model, joint); if (angles.Length == 0) continue;
            var prefix = "Bend" + (joint.StartsWith("left") ? "Left" : "Right") + (joint.EndsWith("forearm") ? "Elbow" : "Knee");
            var shapes = node.MorphNames.Select((name, index) => (name, index)).Where(x => x.name.StartsWith(prefix)).Select(x => x.index).ToArray();
            if (shapes.Length != angles.Length) throw new Exception($"{joint}: {angles.Length} bend keys but {shapes.Length} bend shapes");
            void Bent(float degrees, float total, float most, string label)
            {
                model.ResetPose(); model.UpdateWorld();
                var bone = model.Nodes[model.Rig[joint]]; var parent = MotionLibrary.Rotation(model.Nodes[bone.Parent].World);
                // bend about an axis square to the limb: which one does not matter to the key, only how far
                var limb = Vector3.Normalize(bone.World.Translation - model.Nodes[model.Rig[upper]].World.Translation);
                var axis = Vector3.Normalize(Vector3.Cross(limb, MathF.Abs(limb.Y) > .8f ? Vector3.UnitX : Vector3.UnitY));
                bone.Rotation = Quaternion.Inverse(parent) * (Quaternion.CreateFromAxisAngle(axis, degrees * MathF.PI / 180) * MotionLibrary.Rotation(bone.World)); model.UpdateWorld();
                float sum = shapes.Sum(W), top = shapes.Max(W);
                if (Math.Abs(sum - total) > .06f || Math.Abs(top - most) > .06f) throw new Exception($"{joint} {label}: bend shapes sum {sum:F3} (expected {total:F2}), largest {top:F3} (expected {most:F2})");
            }
            Bent(0, 0, 0, "straight"); Bent(angles[0] / 2, .5f, .5f, "half way to the first key");
            foreach (var angle in angles) Bent(angle, 1, 1, $"at {angle:F0} degrees");
            Bent(Math.Min(angles[^1] + 15, 175), 1, 1, "past the last key");
            model.ResetPose(); model.UpdateWorld();
        }
        // Forward reach: keyed on a grid by the arm's azimuth round to the front of the chest and its elevation above
        // the level. Nothing sideways or behind the chest's plane, linear between the keys both ways, held past the
        // last azimuth, and faded beyond the lowest and the highest elevation as the arm leaves the level.
        var reach = model.ArmCorrectives.ReachAzimuths(model, "left"); var rows = model.ArmCorrectives.ReachElevations(model, "left");
        if (reach.Length > 0)
        {
            int[] Named(string prefix) => node.MorphNames.Select((name, index) => (name, index)).Where(x => x.name.StartsWith(prefix)).Select(x => x.index).ToArray();
            var ahead = Named("ArmPoseLeftFwd"); var other = Named("ArmPoseRightFwd");
            if (ahead.Length != reach.Length * rows.Length || other.Length != ahead.Length) throw new Exception($"{reach.Length} x {rows.Length} reach keys but {ahead.Length} left and {other.Length} right reach shapes");
            void Reached(float azimuth, float elevation, float total, float most, string label)
            {
                model.ResetPose(); model.UpdateWorld(); Aim(model, "leftarm", azimuth, elevation);
                float sum = ahead.Sum(W), top = ahead.Max(W);
                if (Math.Abs(sum - total) > .06f || Math.Abs(top - most) > .06f || other.Any(i => W(i) > .001f))
                    throw new Exception($"{label}: reach shapes sum {sum:F3} (expected {total:F2}), largest {top:F3} (expected {most:F2}), right arm {other.Max(W):F3}");
            }
            static float Level(float degrees) { var c = MathF.Cos(degrees * MathF.PI / 180); return c * c; }
            var level = rows.OrderBy(Math.Abs).First();                     // the row nearest the level
            Reached(0, level, 0, 0, "arm out sideways"); Reached(-40, level, 0, 0, "arm behind the chest");
            Reached(reach[0] / 2, level, .5f, .5f, "half way to the first reach key");
            foreach (var row in rows) foreach (var key in reach) Reached(key, row, 1, 1, $"reach key at azimuth {key:F0}, elevation {row:F0} degrees");
            for (var i = 1; i < reach.Length; i++) Reached((reach[i - 1] + reach[i]) / 2, level, 1, .5f, "between two azimuths");
            for (var i = 1; i < rows.Length; i++) Reached(reach[^1], (rows[i - 1] + rows[i]) / 2, 1, .5f, "between two elevations");
            Reached(Math.Min(reach[^1] + 25, 150), level, 1, 1, "past the last azimuth");
            var below = Level(rows[0] - 25) / Level(rows[0]); Reached(reach[^1], rows[0] - 25, below, below, "below the lowest elevation");
            var above = Level(rows[^1] + 40) / Level(rows[^1]); Reached(reach[^1], rows[^1] + 40, above, above, "above the highest elevation");
            model.ResetPose(); model.UpdateWorld();
            Console.WriteLine($"  Forward-reach correctives: exact at azimuths {string.Join(", ", reach.Select(e => e.ToString("F0")))} by elevations {string.Join(", ", rows.Select(e => e.ToString("F0")))} degrees, none sideways or behind, faded as the arm hangs or rises, independent sides");
        }
        if (model.ArmCorrectives.BendAngles(model, "leftforearm").Length > 0) Console.WriteLine("  Deep-bend correctives: elbows and knees keyed by their bend, none on a straight limb, held past the last key");
        if (raised.Length > 0) Console.WriteLine($"  Raised-arm correctives: exact at {string.Join(", ", raised.Select(e => e.ToString("F1")))} degrees, linear between, held above, independent sides");
    }

    /// <summary>Turns an upper arm about the body's front axis: positive raises it, negative lowers it.</summary>
    internal static void Turn(CharacterModel target, string bone, float degrees)
    {
        var arm = target.Nodes[target.Rig[bone]];
        var sign = bone.StartsWith("left") ? 1 : -1;
        var rotation = Quaternion.CreateFromAxisAngle(Vector3.UnitZ, sign * degrees * MathF.PI / 180) * MotionLibrary.Rotation(arm.World);
        arm.Rotation = Quaternion.Inverse(MotionLibrary.Rotation(target.Nodes[arm.Parent].World)) * rotation;
        target.UpdateWorld();
    }

    /// <summary>Points an upper arm, from the bind pose, to an azimuth (round from sideways to the front) and an
    /// elevation (above the level) in the chest's frame, in degrees.</summary>
    internal static void Aim(CharacterModel target, string bone, float azimuth, float elevation)
    {
        var arm = target.Nodes[target.Rig[bone]]; var elbow = target.Nodes[target.Rig[bone.Replace("arm", "forearm")]];
        var up = Vector3.Normalize(target.Nodes[target.Rig["neck"]].World.Translation - target.Nodes[target.Rig["spine1"]].World.Translation);
        var rest = Vector3.Normalize(elbow.World.Translation - arm.World.Translation);
        var outward = Vector3.Normalize(rest - up * Vector3.Dot(rest, up));
        var forward = Vector3.Normalize(bone.StartsWith("left") ? Vector3.Cross(outward, up) : Vector3.Cross(up, outward));
        float a = azimuth * MathF.PI / 180, e = elevation * MathF.PI / 180;
        var aim = MathF.Cos(e) * (MathF.Cos(a) * outward + MathF.Sin(a) * forward) + MathF.Sin(e) * up;
        var axis = Vector3.Cross(rest, aim); var angle = MathF.Acos(Math.Clamp(Vector3.Dot(rest, aim), -1, 1));
        if (axis.Length() < 1e-6f) return;
        var rotation = Quaternion.CreateFromAxisAngle(Vector3.Normalize(axis), angle) * MotionLibrary.Rotation(arm.World);
        arm.Rotation = Quaternion.Inverse(MotionLibrary.Rotation(target.Nodes[arm.Parent].World)) * rotation;
        target.UpdateWorld();
    }

    private static void TorsoTilt(CharacterModel model, ModelNode node, int left, int right)
    {
        model.ResetPose(); model.UpdateWorld();
        var hips = model.Nodes[model.Rig["hips"]];
        hips.Rotation = Quaternion.CreateFromAxisAngle(Vector3.UnitX, .9f) * hips.RestRotation;
        model.UpdateWorld();
        if (node.MorphWeights[left] > .001f || node.MorphWeights[right] > .001f) throw new Exception("Torso tilt triggered an arm shape");
        model.ResetPose(); model.UpdateWorld();
    }
}
