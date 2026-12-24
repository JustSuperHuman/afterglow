using System.Numerics;
using System.Runtime.InteropServices;
using Afterglow.Core;
using Afterglow.Core.Models;
using Afterglow.Rendering;

// Reference films: drive the actual Direct3D skin and the equipment from one solved motion.
// Stream layout is documented by scripts/color_studio/movement.py.
internal static class ColorMovement
{
    internal static void Render(string[] args)
    {
        var (root, folder, who, tag) = (args[^4], args[^3], args[^2], args[^1]);
        var preview = args.Contains("--preview");
        var frames = File.ReadAllLines(Path.Combine(folder, "keys.txt")).Select(int.Parse).ToHashSet();
        using var engine = new GraphicsEngine();
        using var surface = new RenderSurface(engine, true) { NeutralLighting = true };
        var resolution = int.Parse(File.ReadAllText(Path.Combine(folder, "size.txt")));
        surface.Resize(resolution, resolution, "high");
        surface.ViewerCamera.Track(new(0, 1.85f, 7.8f), new(0, 1.3f, -.2f));
        surface.ViewerCamera.ZoomAt(MathF.Log(3.1f) / .14f, Vector2.Zero, 1);
        var settings = new StudioSettings { Camera = "locked", Quality = "high", OverlayPreset = "dancer",
            ModelLighting = 1.43, Bloom = 0, Effects = 0, HandTrails = false, Portal = false, Geometry = false,
            Foreground = false, Atmosphere = false, Finish = "off" };
        RenderActor Create(string file)
        {
            var a = new RenderActor { Model = CharacterModel.Load(file) };
            engine.Prepare(a.Model);
            return a;
        }
        Matrix4x4 Invert(Matrix4x4 m) => Matrix4x4.Invert(m, out var result) ? result : throw new InvalidDataException();
        var actor = Create(Path.Combine(root, tag, who + ".glb"));
        var model = actor.Model;
        var body = model.Primitives.First(p => model.Nodes[p.Node].Name == "Body");
        var kit = new[]{"dumbbell0","dumbbell1","row","deadlift","overhead"}
            .Select(name => Create(Path.Combine(root, "sources", who, "kit", name+".glb"))).ToArray();
        var inverses = body.InverseBind.Select(Invert).ToArray();
        var mats = new Matrix4x4[body.Joints.Length];
        var weights = model.Nodes[body.Node].MorphWeights;
        var controls = new float[7]; // target in metres, extent, azimuth, elevation, kit selection
        var props = new Matrix4x4[2];
        var unscale = Invert(model.Transform(Vector3.Zero,0));
        var shift = kit.Select(k=>Invert(k.Model.Transform(Vector3.Zero,0))).ToArray();
        var stride = (controls.Length + (mats.Length + props.Length)*16 + weights.Length)*4;
        using var stream = File.OpenRead(Path.Combine(folder, tag+".bin"));
        if (stream.Length%stride != 0) throw new InvalidDataException("Mismatched pose stride");
        var total = (int)(stream.Length/stride);
        var pixels = new byte[resolution*resolution*4];
        using var output = preview ? null : File.Create(Path.Combine(folder,tag+".bgra"));
        for (int frame=0; frame<total; frame++)
        {
            if (preview && !frames.Contains(frame)) continue;
            stream.Position = frame*(long)stride;
            stream.ReadExactly(MemoryMarshal.AsBytes(controls.AsSpan()));
            stream.ReadExactly(MemoryMarshal.AsBytes(mats.AsSpan()));
            stream.ReadExactly(MemoryMarshal.AsBytes(weights.AsSpan()));
            stream.ReadExactly(MemoryMarshal.AsBytes(props.AsSpan()));
            for (var i=0; i<mats.Length; i++) model.Nodes[body.Joints[i]].World = inverses[i]*mats[i];
            var center = new Vector3(controls[0],controls[1],controls[2]);
            var span = 2*MathF.Tan(ViewerCamera.DefaultFieldOfView*.5f)*8.019f/surface.ViewerCamera.Zoom;
            var place = Matrix4x4.CreateTranslation(-center) * Matrix4x4.CreateRotationY(-controls[4])
                * Matrix4x4.CreateRotationX(controls[5] - .06864f) * Matrix4x4.CreateScale(span/controls[3])
                * Matrix4x4.CreateTranslation(0,1.3f,-.2f);
            actor.Placement = unscale * place;
            List<RenderActor> actors = [actor];
            var gear = (int)controls[6];
            if (gear>0) for(int i=0;i<(gear==1?2:1);i++)
            {
                int item=gear==1?i:gear;
                kit[item].Placement=shift[item]*props[i]*place;
                actors.Add(kit[item]);
            }
            engine.Render(surface,actors,settings,0,null,false);
            engine.ReadPixels(surface,pixels);
            if (preview) File.WriteAllBytes(Path.Combine(folder,$"{tag}-{frame:0000}.bgra"),pixels);
            else output!.Write(pixels);
            if (!preview && (frame+1)%90==0) Console.WriteLine($"{who} {tag} {frame+1}/{total}");
        }
        foreach(var item in kit) engine.Release(item.Model);
        engine.Release(model);
        Console.WriteLine($"{who} {tag} rendered");
    }
}
