using System.Numerics;
using Afterglow.Core;
using Afterglow.Core.Audio;
using Afterglow.Core.Models;
using Afterglow.Rendering;

/// <summary>Review the entire torso from both sides, including the flank and back ink.</summary>
internal static class ColorSurfaceReview
{
    public static async Task Run(string label)
    {
        var workspace = new Workspace();
        var path = Environment.GetEnvironmentVariable("AFTERGLOW_CHECK_MODELS") is { } root
            ? Path.Combine(root, "mr-color.glb") : workspace.ModelPath(workspace.Characters.Single(c => c.Id == "mr-color"));
        var model = CharacterModel.Load(path);
        var clips = new MotionLibrary(Path.Combine(workspace.Assets, "motions", "library.json.gz")).Retarget(model);
        var folder = Path.GetFullPath(Environment.GetEnvironmentVariable("AFTERGLOW_REVIEW_OUT") ?? "artifacts/color-side-repair/native-" + label);
        Directory.CreateDirectory(folder);
        using var engine = new GraphicsEngine();
        using var surface = new RenderSurface(engine, true);
        surface.Resize(1000, 1000, "high");
        var settings = new StudioSettings { Camera = "locked", Quality = "high", OverlayPreset = "dancer",
            ModelLighting = 1.7, Bloom = 0, Effects = 0, HandTrails = false, Portal = false, Geometry = false,
            Foreground = false, Atmosphere = false, Finish = "off" };
        engine.Prepare(model);
        // AFTERGLOW_REVIEW_FRAMES="15@0.58,46@0.42": dance frames (motion index @ phase) instead of the arm poses.
        var frames = (Environment.GetEnvironmentVariable("AFTERGLOW_REVIEW_FRAMES") ?? "").Split(',', StringSplitOptions.RemoveEmptyEntries)
            .Select(f => f.Split('@')).Select(f => (Motion: int.Parse(f[0]), Phase: double.Parse(f[1], System.Globalization.CultureInfo.InvariantCulture))).ToArray();
        var poses = frames.Length > 0 ? frames.Select(f => ($"motion{f.Motion}-{f.Phase:F2}", float.NaN)).ToArray()
            : new[] { ("tpose", 0f), ("lowered", -65f), ("raised", 55f), ("overhead", 0f) };
        for (var poseIndex = 0; poseIndex < poses.Length; poseIndex++)
        {
            var (pose, degrees) = poses[poseIndex];
            model.ResetPose(); model.UpdateWorld();
            if (float.IsNaN(degrees)) { clips[frames[poseIndex].Motion].Apply(model, frames[poseIndex].Phase); model.UpdateWorld(); }
            else if (pose == "overhead") { clips[40].Apply(model, 1.3 / clips[40].Cycle); model.UpdateWorld(); }
            else foreach (var (side, sign) in new[] { ("left", 1), ("right", -1) })
            {
                var arm = model.Nodes[model.Rig[side + "arm"]];
                var world = Quaternion.CreateFromAxisAngle(Vector3.UnitZ, sign * degrees * MathF.PI / 180) * MotionLibrary.Rotation(arm.World);
                arm.Rotation = Quaternion.Inverse(MotionLibrary.Rotation(model.Nodes[arm.Parent].World)) * world;
                model.UpdateWorld();
            }
            foreach (var (view, turn) in new[] { ("front", 0f), ("back", 180f), ("left", -90f), ("right", 90f), ("left45", -45f), ("right45", 45f) })
            {
                var target = new Vector3(0, 1.74f, 0);
                var placement = Matrix4x4.CreateTranslation(-target) * Matrix4x4.CreateRotationY(turn * MathF.PI / 180)
                    * Matrix4x4.CreateScale(3.2f) * Matrix4x4.CreateTranslation(0, 1.35f, -.2f);
                engine.Render(surface, [new() { Model = model, Placement = placement }], settings, 1.3, null, false);
                var raw = Path.Combine(folder, pose + "-" + view + ".bgra");
                File.WriteAllBytes(raw, engine.ReadPixels(surface));
                try { await MediaTools.RunAsync(["-v", "error", "-y", "-f", "rawvideo", "-pixel_format", "bgra", "-video_size", "1000x1000", "-i", raw, "-frames:v", "1", Path.ChangeExtension(raw, ".png")]); } catch (FileNotFoundException) { }     // without the bundled tools the raw frame is kept
            }
        }
        engine.Release(model);
        Console.WriteLine("Wrote full torso review: " + folder);
    }
}
