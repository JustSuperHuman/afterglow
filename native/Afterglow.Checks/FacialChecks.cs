using System.Numerics;
using System.Text.Json;
using Afterglow.Core;
using Afterglow.Core.Animation;
using Afterglow.Core.Audio;
using Afterglow.Core.Models;
using Afterglow.Rendering;

internal static class FacialChecks
{
    public static async Task Run()
    {
        var folder = Path.GetFullPath("artifacts/faces");
        Directory.CreateDirectory(folder);
        var workspace = new Workspace();
        var library = new MotionLibrary(Path.Combine(workspace.Assets, "motions", "library.json.gz"));
        var settings = new StudioSettings { Camera = "locked", Quality = "high", OverlayPreset = "dancer",
            Bloom = 0, Effects = 0, HandTrails = false, Portal = false, Geometry = false,
            Foreground = false, Atmosphere = false, Finish = "off", ModelLighting = 1.7 };
        var reports = new List<object>();
        foreach (var seed in new uint[] { 1, 42, 1077, 93884 })
        {
            var starts = new List<double>();
            float previous = 0;
            var held = 0;
            var minimumSmile = 1f; var maximumSmile = 0f;
            var last = FacialAnimation.Sample(0, seed);
            for (var i = 0; i < 120 * 180; i++)
            {
                var time = i / 120d;
                var face = FacialAnimation.Sample(time, seed);
                if (face.Blink > .1 && previous <= .1) starts.Add(time);
                if (face.Blink < 0 || face.Blink > 1 || face.Gaze.Length() > .072 || !float.IsFinite(face.Smile))
                    throw new Exception("Facial motion exceeds its limits");
                if (Vector2.Distance(face.Gaze, last.Gaze) < .000001) held++;
                if (face != FacialAnimation.Sample(time, seed)) throw new Exception("Non-deterministic face sample");
                minimumSmile = Math.Min(minimumSmile, face.Smile); maximumSmile = Math.Max(maximumSmile, face.Smile);
                if (i > 0 && Math.Abs(face.Smile - last.Smile) * 120 > 1.3) throw new Exception("Smile changes abruptly");
                previous = face.Blink; last = face;
            }
            var rate = starts.Count / 3d;
            if (rate < 10 || rate > 24 || held < 120 * 180 * .85)
                throw new Exception($"Unnatural blink/fixation timing: {rate:F1}/min, {held} held frames");
            if (maximumSmile - minimumSmile < .5 || minimumSmile > .1) throw new Exception("Smile stays at one expression");
            reports.Add(new { seed, blinksPerMinute = rate, heldFraction = held / (120d * 180), minimumSmile, maximumSmile });
        }
        using var engine = new GraphicsEngine();
        using var surface = new RenderSurface(engine, true);
        surface.Resize(1000, 1000, "high");
        foreach (var id in new[] { "mr-color", "ms-color", "vixen", "grace", "debbie", "chibi-idle" })
        {
            var character = workspace.Characters.FirstOrDefault(c => c.Id == id);
            if (character == null) continue;
            var overrideFolder = Environment.GetEnvironmentVariable("AFTERGLOW_FACE_MODELS");
            var candidate = overrideFolder == null ? "" : Path.Combine(overrideFolder, character.FileName);
            var model = CharacterModel.Load(File.Exists(candidate) ? candidate : workspace.ModelPath(character));
            var face = new FacialAnimation(model);
            if (id is "mr-color" or "ms-color" or "vixen" or "grace" or "debbie")
                if (!face.CanBlink || !face.CanSmile || face.EyeCount != 2) throw new Exception($"{id}: missing blink/smile/eye controls");
            if (id == "chibi-idle" && (face.CanBlink || face.EyeCount != 0)) throw new Exception("Invented a facial rig for Chibi");
            var clone = model.Clone();
            foreach (var n in clone.Nodes.Where(n => n.MorphWeights.Length > 0)) n.MorphWeights[0] = .8f;
            if (model.Nodes.Any(n => n.MorphWeights.Where((v, i) => v != n.RestMorphWeights[i]).Any()))
                throw new Exception("Facial weights leaked between cloned dancers");
            engine.Prepare(model);
            try
            {
                var head = model.Rig.GetValueOrDefault("head", 0);
                var target = Vector3.Transform(model.Nodes[head].World.Translation, model.Transform(default)) + new Vector3(0, .13f, .04f);
                var placement = Matrix4x4.CreateTranslation(-target) * Matrix4x4.CreateScale(8) * Matrix4x4.CreateTranslation(0, 1.3f, -.2f);
                var actor = new RenderActor { Model = model, Placement = placement };
                byte[] Render() { engine.Render(surface, [actor], settings, 0, null, false); return engine.ReadPixels(surface); }
                async Task Save(string label, byte[] pixels)
                {
                    var raw = Path.Combine(folder, $"{id}-{label}.bgra");
                    File.WriteAllBytes(raw, pixels);
                    await MediaTools.RunAsync(["-v", "error", "-y", "-f", "rawvideo", "-pixel_format", "bgra", "-video_size", "1000x1000", "-i", raw, "-frames:v", "1", Path.ChangeExtension(raw, ".png")]);
                }
                model.ResetPose(); model.UpdateWorld();
                var open = Render(); await Save("open", open);
                var blinkTime = Enumerable.Range(0, 1200).Select(i => i / 240d).First(t => face.SampleAt(t).Blink > .999f);
                model.ResetPose(); model.UpdateWorld(); face.Apply(blinkTime);
                var closed = Render(); await Save("closed", closed);
                var difference = open.Where((v, i) => Math.Abs(v - closed[i]) > 10).Count();
                if (face.CanBlink && difference < 200) throw new Exception($"{id}: facial controls do not reach the native GPU");
                int EyeWhite(byte[] image)
                {
                    var count = 0;
                    for (var y = 485; y < 560; y++) for (var x = 350; x < 650; x++)
                    {
                        var offset = (y * 1000 + x) * 4;
                        var low = Math.Min(image[offset], Math.Min(image[offset+1], image[offset+2]));
                        var high = Math.Max(image[offset], Math.Max(image[offset+1], image[offset+2]));
                        if (low > 90 && high - low < 65) count++;
                    }
                    return count;
                }
                if (id is "mr-color" or "ms-color")
                {
                    var whiteOpen = EyeWhite(open); var whiteClosed = EyeWhite(closed);
                    Console.WriteLine($"  {id} eye closure: {whiteOpen} → {whiteClosed} visible white pixels");
                    if (whiteOpen < 50 || whiteClosed > whiteOpen * .3) throw new Exception($"{id}: eyelids do not cover the eyes");
                }
                if (face.EyeCount > 0)
                {
                    var glance = Enumerable.Range(0, 2400).Select(i => i / 120d).MaxBy(t => face.SampleAt(t).Gaze.Length());
                    model.ResetPose(); model.UpdateWorld(); face.Apply(glance);
                    await Save("glance", Render());
                }
                if (face.CanSmile)
                {
                    model.ResetPose(); model.UpdateWorld(); face.Apply(0);
                    var relaxed = Render(); await Save("relaxed", relaxed);
                    var smiling = Enumerable.Range(0, 696).Select(i=>i/60d).Where(t=>face.SampleAt(t).Blink<.01).MaxBy(t=>face.SampleAt(t).Smile);
                    model.ResetPose(); model.UpdateWorld(); face.Apply(smiling);
                    var smilePixels = Render(); await Save("smile", smilePixels);
                    var mouthDifference = 0;
                    for(var y=620;y<800;y++)for(var x=340;x<650;x++)
                    {var i=(y*1000+x)*4;if(Math.Abs(relaxed[i]-smilePixels[i])+Math.Abs(relaxed[i+1]-smilePixels[i+1])+Math.Abs(relaxed[i+2]-smilePixels[i+2])>15)mouthDifference++;}
                    if(id is "mr-color" or "ms-color" && mouthDifference<80)throw new Exception($"{id}: smile is not visible around the mouth");
                    Console.WriteLine($"  {id} smile: {mouthDifference} changed mouth pixels");
                }
                var clips = library.Retarget(model);
                var director = new Choreographer(model, clips, workspace.Catalog.Motions);
                director.Plan(null, settings);
                director.UpdateAnimated(3.5, null, settings);
                var remembered = model.Nodes.Select(n => (n.Position, n.Rotation, Weights: (float[])n.MorphWeights.Clone())).ToArray();
                director.UpdateAnimated(12, null, settings); director.UpdateAnimated(3.5, null, settings);
                for (var i = 0; i < model.Nodes.Length; i++)
                {
                    var n = model.Nodes[i]; var expected = remembered[i];
                    if (Vector3.Distance(n.Position, expected.Position) > .000001 || Math.Abs(Quaternion.Dot(n.Rotation, expected.Rotation)) < .999999 || !n.MorphWeights.SequenceEqual(expected.Weights))
                        throw new Exception($"{id}: face changed after a seek ({n.Name})");
                }
                foreach (var time in new[] { 0d, .1, 1.7, 7, 18.9, 2.3 })
                {
                    director.UpdateAnimated(time, null, settings);
                    if (model.Nodes.Any(n => !float.IsFinite(n.Rotation.W) || n.MorphWeights.Any(w => !float.IsFinite(w) || w < 0 || w > 1)))
                        throw new Exception($"{id}: invalid animated face at {time}");
                }
                reports.Add(new { id, face.CanBlink, face.EyeCount, difference, blinkTime, shapes = model.Nodes.Sum(n => n.MorphNames.Length) });
                Console.WriteLine($"PASS face {id}: {face.EyeCount} eyes, blink={face.CanBlink}, {difference} changed channels; repeatable dance/seek");
            }
            finally { engine.Release(model); }
        }
        File.WriteAllText(Path.Combine(folder, "result.json"), JsonSerializer.Serialize(reports, Json.Options));
        Console.WriteLine("PASS facial motion: irregular blinks, held glances, independent dancers, GPU shapes, finite poses and seek reconstruction");
    }
}
