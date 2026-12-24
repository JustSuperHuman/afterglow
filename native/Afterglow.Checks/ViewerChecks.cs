using System.Numerics;
using Afterglow.Core;
using Afterglow.Core.Models;
using Afterglow.Rendering;

internal static class ViewerChecks
{
    public static void Run()
    {
        const float aspect = 1.6f;
        var camera = new ViewerCamera();
        var original = camera.Pose();
        var forward = Vector3.Normalize(original.Target - original.Eye);
        var right = Vector3.Normalize(Vector3.Cross(forward, Vector3.UnitY));
        var up = Vector3.Cross(right, forward);
        var half = Vector3.Distance(original.Eye, original.Target) * MathF.Tan(original.FieldOfView / 2);
        var cursor = new Vector2(.53f, .64f);
        var focus = original.Target + right * (cursor.X * half * aspect) + up * (cursor.Y * half);
        Vector2 Project(Vector3 point, ViewerCamera view)
        {
            var pose = view.Pose();
            var matrix = Matrix4x4.CreateLookAt(pose.Eye, pose.Target, Vector3.UnitY) * Matrix4x4.CreatePerspectiveFieldOfView(pose.FieldOfView, aspect, .05f, 150);
            var clip = Vector4.Transform(new Vector4(point, 1), matrix);
            return new(clip.X / clip.W, clip.Y / clip.W);
        }
        camera.ZoomAt(5, cursor, aspect);
        if (Vector2.Distance(Project(focus, camera), cursor) > .00001) throw new Exception("Wheel zoom loses the point under the cursor");
        var before = Project(focus, camera);
        camera.PanBy(new(120, -60), 800);
        var delta = Project(focus, camera) - before;
        if (Vector2.Distance(delta, new(2 * 120f / (800 * aspect), 2 * 60f / 800)) > .00001)
            throw new Exception("Panning does not follow the pointer");
        var frozen = camera.Pose();
        camera.Track(new(4, 2, 6), new(0, 1, 0));
        if (camera.Pose() != frozen) throw new Exception("Automatic camera fights manual inspection");
        var dpi = new ViewerCamera(); dpi.ZoomAt(5, cursor, aspect); dpi.PanBy(new(240, -120), 1600);
        if (Vector2.Distance(dpi.Pan, camera.Pan) > .00001) throw new Exception("Camera panning depends on display DPI");
        camera.ZoomAt(10000, cursor, aspect);
        if (camera.Zoom != 24 || !float.IsFinite(camera.Pan.X)) throw new Exception("Wheel zoom exceeds its upper limit");
        camera.ZoomAt(-10000, cursor, aspect);
        if (camera.Zoom != .35f) throw new Exception("Wheel zoom exceeds its lower limit");
        camera.Reset(); camera.Track(original.Eye, original.Target);
        if (camera.Active || camera.Zoom != 1 || camera.Pan != Vector2.Zero || camera.Pose() != original)
            throw new Exception("Reset does not restore the director camera");

        var workspace = new Workspace();
        var model = CharacterModel.Load(Path.Combine(workspace.Assets, "models", "chibi-dance.glb"));
        using var engine = new GraphicsEngine();
        using var surface = new RenderSurface(engine, true);
        using var other = new RenderSurface(engine, true);
        surface.Resize(800, 600, "balanced"); other.Resize(800, 600, "balanced");
        engine.Prepare(model);
        var settings = new StudioSettings { Quality = "balanced", Camera = "locked", OverlayPreset = "dancer", Bloom = 0,
            Effects = 0, HandTrails = false, Portal = false, Geometry = false, Atmosphere = false, Foreground = false, Finish = "off" };
        var actors = new RenderActor[] { new() { Model = model } };
        byte[] Render(RenderSurface view) { engine.Render(view, actors, settings, 0, null, false); return engine.ReadPixels(view); }
        (double X, double Y, int Count) Coverage(byte[] pixels)
        {
            double x = 0, y = 0; var count = 0;
            for (var i = 0; i < pixels.Length; i += 4)
                if (pixels[i+3] > 100) { x += i / 4 % 800; y += i / 4 / 800; count++; }
            return (x / count, y / count, count);
        }
        var baseline = Render(surface);
        var baseCoverage = Coverage(baseline);
        surface.ViewerCamera.ZoomAt(3, Vector2.Zero, 800f/600);
        var zoomed = Coverage(Render(surface));
        if (zoomed.Count < baseCoverage.Count * 1.5) throw new Exception("Viewer zoom is not applied by the native renderer");
        surface.ViewerCamera.PanBy(new(70, 35), 600);
        var panned = Coverage(Render(surface));
        if (Math.Abs(panned.X - zoomed.X - 70) > 7 || Math.Abs(panned.Y - zoomed.Y - 35) > 7)
            throw new Exception("Viewer pan is not applied by the native renderer");
        if (!Render(other).SequenceEqual(baseline)) throw new Exception("Viewer inspection changed another render surface");
        surface.ViewerCamera.Reset();
        if (!Render(surface).SequenceEqual(baseline)) throw new Exception("Reset leaves a camera offset in the native render");
        Console.WriteLine("PASS viewer: cursor-anchored wheel zoom, middle-drag pan, DPI scaling, stable inspection, limits, exact reset and independent render surfaces");
    }
}
