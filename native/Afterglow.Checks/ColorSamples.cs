using System.Numerics;
using System.Runtime.InteropServices;
using System.Text.Json;
using Afterglow.Core;
using Afterglow.Core.Models;

internal static class ColorSamples
{
    // Exercise manually posed joints independently of the motion receiver.
    // Matrix inputs are in the skinning frame. Reconstruct local FK to test
    // the exact same update path as an edited skeleton.
    internal static void Direct(string source, string input, string output)
    {
        Directory.CreateDirectory(output);
        foreach (var id in new[] { "mr-color", "ms-color" })
        {
            var model = CharacterModel.Load(Path.Combine(source, id + ".glb"));
            var body = model.Primitives.First(p => model.Nodes[p.Node].Name == "Body");
            var path = Path.Combine(input, id + "-cycles");
            using var header = JsonDocument.Parse(File.ReadAllText(path + ".json"));
            var meta = header.RootElement;
            var names = body.Joints.Select(i => model.Nodes[i].Name).ToArray();
            if (!names.SequenceEqual(meta.GetProperty("joints").EnumerateArray().Select(n => n.GetString())))
                throw new InvalidDataException("Wrong joint order for direct pose test.");
            var steps = meta.GetProperty("frames").EnumerateArray().Select(n => n.GetInt32()).ToArray();
            var target = Path.Combine(output, id + "-cycles");
            File.WriteAllText(target + ".json", JsonSerializer.Serialize(new {
                joints = names, shapes = model.Nodes[body.Node].MorphNames, frames = steps
            }));
            using var file = File.Create(target + ".bin");
            using var data = File.OpenRead(path + ".bin");
            var shapeBytes = meta.GetProperty("shapes").GetArrayLength() * sizeof(float);
            var m = new Matrix4x4[names.Length];
            var bind = body.InverseBind.Select(b => Matrix4x4.Invert(b, out var v) ? v :
                throw new InvalidDataException("Singular bind.")).ToArray();
            var index = body.Joints.Select((j, i) => (j, i)).ToDictionary(p => p.j, p => p.i);
            var rest = model.Nodes.Select(n => n.World).ToArray();
            for (int f = 0; f < steps.Sum(); f++)
            {
                model.ResetPose();
                data.ReadExactly(MemoryMarshal.AsBytes(m.AsSpan()));
                data.Seek(shapeBytes, SeekOrigin.Current);
                for (int j = 0; j < m.Length; j++) m[j] = bind[j] * m[j];
                for (int j = 0; j < m.Length; j++)
                {
                    var node = model.Nodes[body.Joints[j]];
                    var parent = node.Parent < 0 ? Matrix4x4.Identity :
                        index.TryGetValue(node.Parent, out int k) ? m[k] : rest[node.Parent];
                    if (!Matrix4x4.Invert(parent, out var inverse)
                        || !Matrix4x4.Decompose(m[j] * inverse, out var scale, out var turn, out var location))
                        throw new InvalidDataException($"Unusable transform, sample {f}, bone {j}.");
                    node.Position = location;
                    node.Rotation = Quaternion.Normalize(turn);
                    node.Scale = scale;
                }
                model.UpdateWorld();
                for (int j = 0; j < m.Length; j++) m[j] = body.InverseBind[j] * model.Nodes[body.Joints[j]].World;
                file.Write(MemoryMarshal.AsBytes(m.AsSpan()));
                file.Write(MemoryMarshal.AsBytes(model.Nodes[body.Node].MorphWeights.AsSpan()));
            }
            if (data.Position != data.Length) throw new InvalidDataException("Frame count mismatch.");
            Console.WriteLine($"{id} | {steps.Sum()} direct FK poses");
        }
    }

    // Capture adjacent poses on the source clock for jerk and foot-slide checks.
    internal static void Cycles(string source, string output, int fps, int subdivision = 1)
    {
        if (fps is < 12 or > 240) throw new ArgumentOutOfRangeException(nameof(fps));
        if (subdivision < 1 || subdivision > 240 / fps) throw new ArgumentOutOfRangeException(nameof(subdivision));
        Directory.CreateDirectory(output);
        var library = new MotionLibrary(Path.Combine(new Workspace().Assets, "motions", "library.json.gz"));
        foreach (var id in new[] { "mr-color", "ms-color" })
        {
            var model = CharacterModel.Load(Path.Combine(source, id + ".glb"));
            var body = model.Primitives.First(p => model.Nodes[p.Node].Name == "Body");
            var clips = library.Retarget(model);
            // Keep the original grid and insert equally spaced subframes so
            // corrections can also be verified during fast hand crossings.
            var sizes = clips.Select(c => subdivision * (int)Math.Ceiling(c.Cycle * fps)).ToArray();
            var prefix = Path.Combine(output, id + "-cycles");
            var labels = new {
                joints = body.Joints.Select(i => model.Nodes[i].Name),
                shapes = model.Nodes[body.Node].MorphNames,
                clips = clips.Select(c => c.Id), frames = sizes,
                seconds = clips.Select(c => c.Cycle), rate = fps * subdivision, subdivision
            };
            File.WriteAllText(prefix + ".json", JsonSerializer.Serialize(labels));
            using var file = File.Create(prefix + ".bin");
            var matrices = new Matrix4x4[body.Joints.Length];
            for (int i = 0; i < clips.Length; i++)
            for (int k = 0; k < sizes[i]; k++)
            {
                model.ResetPose();
                clips[i].Apply(model, (double)k / sizes[i]);
                model.UpdateWorld();
                for (int j = 0; j < matrices.Length; j++)
                    matrices[j] = body.InverseBind[j] * model.Nodes[body.Joints[j]].World;
                file.Write(MemoryMarshal.AsBytes(matrices.AsSpan()));
                file.Write(MemoryMarshal.AsBytes(model.Nodes[body.Node].MorphWeights.AsSpan()));
            }
            Console.WriteLine($"{id} | {sizes.Sum()} poses across {clips.Length} motions");
        }
    }

    // Capture the exact deformation matrices and pose coefficients used by the shoulder checks.
    // No render surface or rest-pose normalization in this export.
    internal static void Write(string folder, bool validation = false)
    {
        Directory.CreateDirectory(folder);
        var workspace = new Workspace();
        var library = new MotionLibrary(Path.Combine(workspace.Assets, "motions", "library.json.gz"));
        foreach (var id in new[] { "mr-color", "ms-color" })
        {
            var model = CharacterModel.Load(Path.Combine(folder, id + ".glb"));
            var body = model.Primitives.First(p => model.Nodes[p.Node].Name == "Body");
            var clips = library.Retarget(model);
            var prefix = Path.Combine(folder, id + (validation ? "-holdout" : "-samples"));
            var labels = new {
                joints = body.Joints.Select(i => model.Nodes[i].Name),
                shapes = model.Nodes[body.Node].MorphNames,
                clips = clips.Select(c => c.Id), frames = validation ? 24 : 13
            };
            File.WriteAllText(prefix + ".json", JsonSerializer.Serialize(labels));
            using var file = File.Create(prefix + ".bin");
            var matrices = new Matrix4x4[body.Joints.Length];
            foreach (var clip in clips)
            for (int frame = 0; frame < labels.frames; frame++)
            {
                model.ResetPose();
                // Validation poses lie strictly between the fitting poses.
                clip.Apply(model, validation ? (frame + .5) / labels.frames : frame / 12d);
                model.UpdateWorld();
                for (int j = 0; j < matrices.Length; j++)
                    matrices[j] = body.InverseBind[j] * model.Nodes[body.Joints[j]].World;
                file.Write(MemoryMarshal.AsBytes(matrices.AsSpan()));
                file.Write(MemoryMarshal.AsBytes(model.Nodes[body.Node].MorphWeights.AsSpan()));
            }
            Console.WriteLine($"{id} · {clips.Length * labels.frames} poses");
        }
    }
}
