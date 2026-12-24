using System.Numerics;
using System.Runtime.InteropServices;
using Afterglow.Core;
using Afterglow.Core.Models;
using Afterglow.Rendering;

// Offscreen rendering with the production shader and identical pose/camera data on either side.
internal static class ColorComparison
{
    internal static void Render(string root, bool preview)
    {
        using var engine = new GraphicsEngine();
        using var surface = new RenderSurface(engine, true) { NeutralLighting = true };
        const int resolution = 1200;
        surface.Resize(resolution, resolution, "high");
        surface.ViewerCamera.Track(new(0,1.85f,7.8f),new(0,1.3f,-.2f));
        surface.ViewerCamera.ZoomAt(MathF.Log(3.1f)/.14f, Vector2.Zero, 1);
        var settings = new StudioSettings { Camera = "locked", Quality = "high", OverlayPreset = "dancer",
            ModelLighting = 1.45, Bloom = 0, Effects = 0, HandTrails = false, Portal = false, Geometry = false,
            Foreground = false, Atmosphere = false, Finish = "off" };
        foreach (var id in new[]{"mr-color","ms-color"})
        foreach (var tag in new[]{"before","after"})
        {
            var model = CharacterModel.Load(Path.Combine(root,tag,id+".glb"));
            var folder = Path.Combine(root,"demo",id);
            using var stream = File.OpenRead(Path.Combine(folder,tag+"-poses.bin"));
            var body = model.Primitives.First(p => model.Nodes[p.Node].Name == "Body");
            var inverses = body.InverseBind.Select(v => Matrix4x4.Invert(v,out var m) ? m : throw new InvalidDataException()).ToArray();
            var mats = new Matrix4x4[body.Joints.Length];
            var weights = model.Nodes[body.Node].MorphWeights;
            var camera = new float[5];
            var actor = new RenderActor { Model = model };
            Matrix4x4.Invert(model.Transform(Vector3.Zero),out var unscale);
            var stride = (camera.Length + mats.Length*16 + weights.Length)*4;
            if (stream.Length != 240L*stride) throw new InvalidDataException("Mismatched skin or coefficients");
            engine.Prepare(model);
            var pixels = new byte[resolution*resolution*4];
            using var output = preview ? null : File.Create(Path.Combine(folder,tag+".bgra"));
            for (int frame=0;frame<240;frame++)
            {
                if (preview && frame%48 != 0 && frame%48 != 25) continue;
                stream.Position = frame*stride;
                stream.ReadExactly(MemoryMarshal.AsBytes(camera.AsSpan()));
                stream.ReadExactly(MemoryMarshal.AsBytes(mats.AsSpan()));
                stream.ReadExactly(MemoryMarshal.AsBytes(weights.AsSpan()));
                for (var i=0;i<mats.Length;i++) model.Nodes[body.Joints[i]].World = inverses[i]*mats[i];
                var center = new Vector3(camera[0],camera[1],camera[2]);
                var span = 2*MathF.Tan(ViewerCamera.DefaultFieldOfView*.5f)*8.019f/surface.ViewerCamera.Zoom;
                actor.Placement = unscale * Matrix4x4.CreateTranslation(-center) *
                    Matrix4x4.CreateRotationY(-camera[4]) * Matrix4x4.CreateScale(span/camera[3]) *
                    Matrix4x4.CreateTranslation(0,1.3f,-.2f);
                engine.Render(surface, [actor], settings, 0, null, false);
                engine.ReadPixels(surface,pixels);
                if (preview) File.WriteAllBytes(Path.Combine(folder,$"{tag}-{frame:000}.bgra"),pixels);
                else output!.Write(pixels);
            }
            engine.Release(model);
            Console.WriteLine($"{id} {tag} rendered");
        }
    }
}
