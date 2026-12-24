using System.Diagnostics;
using System.Numerics;
using System.Text.Json;
using Afterglow.Core;
using Afterglow.Core.Animation;
using Afterglow.Core.Audio;
using Afterglow.Core.Models;
using Afterglow.Rendering;

internal static class ColorDancerChecks
{
    /// <summary>Failed checks. A failure normally ends the run at once; with AFTERGLOW_CHECK_KEEP_GOING set the run carries on,
    /// so the checks after it (necklace, rendering, thumbnail) still report, and fails at the end.</summary>
    private static readonly List<string> Failures = new();
    internal static void Fail(string message)
    {
        if (Environment.GetEnvironmentVariable("AFTERGLOW_CHECK_KEEP_GOING") == null) throw new Exception(message);
        Failures.Add(message); Console.WriteLine("  FAIL " + message);
    }

    public static async Task Run()
    {
        var workspace = new Workspace();
        var library = new MotionLibrary(Path.Combine(workspace.Assets, "motions", "library.json.gz"));
        var folder = Path.GetFullPath(Environment.GetEnvironmentVariable("AFTERGLOW_CHECK_OUTPUT")??"artifacts/color-dancers");
        Directory.CreateDirectory(folder);
        var results = new List<object>();
        using var engine = new GraphicsEngine();
        using var surface = new RenderSurface(engine, true);
        surface.Resize(1000, 1000, "high");
        var settings = new StudioSettings { Camera = "locked", Quality = "high", OverlayPreset = "dancer",
            Bloom = 0, Effects = 0, HandTrails = false, Portal = false, Geometry = false,
            Foreground = false, Atmosphere = false, Finish = "off" };
        foreach (var id in new[] { "mr-color", "ms-color" }.Where(id=>Environment.GetEnvironmentVariable("AFTERGLOW_CHECK_CHARACTER") is not{} selected||selected==id))
        {
            var failedBefore = Failures.Count;
            var character = workspace.Characters.Single(c => c.Id == id);
            var model = CharacterModel.Load(Environment.GetEnvironmentVariable("AFTERGLOW_CHECK_MODELS") is{} modelFolder
                ? Path.Combine(modelFolder,id+".glb") : workspace.ModelPath(character));
            foreach (var bone in new[] { "hips", "spine2", "head", "leftarm", "rightarm", "leftfoot", "rightfoot", "lefthandindex3", "righthandpinky3" })
                if (!model.Rig.ContainsKey(bone)) throw new Exception($"{id}: missing dance joint {bone}");
            foreach(var (side, sign) in new[]{("left",1),("right",-1)})
                if((model.Nodes[model.Rig[side+"hand"]].World.Translation.X-model.Nodes[model.Rig[side+"arm"]].World.Translation.X)*sign<.4f)
                    throw new Exception($"{id}: arms must extend outward in the dance bind pose");
            if(model.Nodes.Any(n=>n.RestMorphWeights.Any(w=>Math.Abs(w)>.00001f)))
                throw new Exception($"{id}: facial morphs must be neutral in the bind pose");
            foreach (var p in model.Primitives)
            foreach (var v in p.Vertices)
                if (Math.Abs(v.Weights.X + v.Weights.Y + v.Weights.Z + v.Weights.W - 1) > .001)
                    throw new Exception($"{id}: unnormalized skin weights");
            var clips = library.Retarget(model);
            ArmPoseCorrectiveChecks.Verify(model);
            ColorShoulderChecks.Verify(model,clips,folder);
            ColorArmVolumeChecks.Verify(model,clips,folder);
            foreach (var clip in clips)
            foreach (var phase in new[] { .15, .5, .85 })
            {
                model.ResetPose(); clip.Apply(model, phase); model.UpdateWorld();
                if (model.Nodes.Any(n => !float.IsFinite(n.World.M41) || !float.IsFinite(n.Rotation.W)))
                    throw new Exception($"{id}: invalid pose in {clip.Id}");
            }
            model.ResetPose(); model.UpdateWorld();
            var anatomy=ColorAnatomyChecks.Verify(model,library,clips,settings,folder);
            model.ResetPose(); model.UpdateWorld();
            var director = new Choreographer(model, clips, workspace.Catalog.Motions);
            director.Plan(null, settings);
            var watch = Stopwatch.StartNew();
            Matrix4x4[]? remembered = null;
            float stretch = 0, displacement = 0, minimumClearance = float.PositiveInfinity;
            foreach (var time in new[] { 0d, .5, 1, 3.5, 7, 12, 22, 3.5, 3.5 })
            {
                director.UpdateAnimated(time, null, settings);
                if (model.Nodes.Any(n => !float.IsFinite(n.Position.Y) || !float.IsFinite(n.Rotation.W)))
                    throw new Exception($"{id}: non-finite secondary motion at {time}");
                if (director.Necklace is { } necklace)
                {
                    if (necklace.LinkCount != 42) throw new Exception("Authored necklace joints were lost");
                    stretch = Math.Max(stretch, necklace.MaxStretch);
                    displacement = Math.Max(displacement, necklace.MaxDisplacement);
                    minimumClearance = Math.Min(minimumClearance, necklace.MinimumClearance);
                    Console.WriteLine($"  Necklace {time:F2}s: stretch={necklace.MaxStretch:F5}m, clearance={necklace.MinimumClearance:F5}m, motion={necklace.MaxDisplacement:F5}m");
                }
                var pose = model.Nodes.Select(n => n.World).ToArray();
                if (time == 3.5)
                {
                    if (remembered == null) remembered = pose;
                    else for (var i = 0; i < pose.Length; i++)
                        if (Vector3.Distance(pose[i].Translation, remembered[i].Translation) > .000001f ||
                            Math.Abs(Quaternion.Dot(MotionLibrary.Rotation(pose[i]), MotionLibrary.Rotation(remembered[i]))) < .999999f)
                            throw new Exception($"{id}: pausing or seeking changed {model.Nodes[i].Name}: position error {Vector3.Distance(pose[i].Translation, remembered[i].Translation)}, rotation dot {Math.Abs(Quaternion.Dot(MotionLibrary.Rotation(pose[i]), MotionLibrary.Rotation(remembered[i])))}");
                }
            }
            var milliseconds = watch.Elapsed.TotalMilliseconds / 9;
            if(director.Necklace!=null)
            {
                foreach(var clip in clips)
                foreach(var phase in new[]{.3,.7})
                {
                    director.Routine=(director.Sampler(clip),clip.Cycle*phase,true,1);
                    director.UpdateAnimated(10+clip.Cycle*phase,null,settings);
                    var necklace=director.Necklace;
                    if(!float.IsFinite(necklace.MaxStretch)||necklace.MaxStretch>.012f||necklace.MinimumClearance<.0034f)
                        throw new Exception($"{id}: necklace failed during {clip.Id}: stretch={necklace.MaxStretch}, clearance={necklace.MinimumClearance}");
                }
                director.Routine=null;
            }
            if (director.Necklace != null && (stretch > .012f || minimumClearance < .0034f || displacement < .002f || displacement > .08f))
                throw new Exception($"Necklace constraint failure: stretch={stretch}, clearance={minimumClearance}, motion={displacement}");
            engine.Prepare(model);
            foreach (var time in new[] { 3.5, 7, 12 })
            {
                director.UpdateAnimated(time, null, settings);
                engine.Render(surface, [new() { Model = model, Position = director.Position, Turn = director.Facing }], settings, time, null, false);
                var pixels = engine.ReadPixels(surface);
                if (pixels.Where((_, i) => i % 4 == 3).Count(v => v > 100) < 10000)
                    throw new Exception($"{id}: dancer is missing from native render");
                var raw = Path.Combine(folder, $"{id}-{time:F1}.bgra");
                File.WriteAllBytes(raw, pixels);
                await MediaTools.RunAsync(["-v", "error", "-y", "-f", "rawvideo", "-pixel_format", "bgra", "-video_size", "1000x1000", "-i", raw, "-frames:v", "1", Path.ChangeExtension(raw, ".png")]);
            }
            // A real rendered thumbnail travels with the portable model library.
            // An evaluation of staged assets should never replace installed portraits.
            if (Environment.GetEnvironmentVariable("AFTERGLOW_CHECK_MODELS") == null)
            {
                Directory.CreateDirectory(Path.Combine(workspace.Assets, "models", "thumbs"));
                File.Copy(Path.Combine(folder, $"{id}-3.5.png"), Path.Combine(workspace.Assets, "models", "thumbs", id + ".png"), true);
            }
            engine.Release(model);
            results.Add(new { id, motions = clips.Length, meshes = model.Primitives.Length, joints = model.Rig.Count,
                milliseconds, anatomy, necklace = new { links = director.Necklace?.LinkCount ?? 0, stretch, displacement, minimumClearance = float.IsFinite(minimumClearance) ? minimumClearance : 0 } });
            Console.WriteLine(Failures.Count > failedBefore ? $"FAILED {character.Name}: {Failures.Count - failedBefore} check(s) above" :
                $"PASS {character.Name}: {clips.Length} shared dances, native rendering, normalized skin weights, deterministic pause/seek; update {milliseconds:F2}ms");
        }
        File.WriteAllText(Path.Combine(folder, "result.json"), JsonSerializer.Serialize(results, Json.Options));
        if (Failures.Count > 0) throw new Exception($"{Failures.Count} check(s) failed: {string.Join("; ", Failures)}");
    }
}
