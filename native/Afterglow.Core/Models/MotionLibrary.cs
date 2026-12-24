using System.IO.Compression;
using System.Numerics;
using System.Text.Json;

namespace Afterglow.Core.Models;

public sealed class MotionLibrary
{
    public sealed class Bone
    {
        public string Name { get; set; } = "";
        public string Key { get; set; } = "";
        public float[] World { get; set; } = [0, 0, 0, 1];
        public float[] Parent { get; set; } = [0, 0, 0, 1];
        public float[] Position { get; set; } = [0, 0, 0];
        public float[] Rotation { get; set; } = [0, 0, 0, 1];
    }
    public sealed class Track
    {
        public string Name { get; set; } = "";
        public string Type { get; set; } = "";
        public float[] Times { get; set; } = [];
        public float[] Values { get; set; } = [];
    }
    public sealed class Clip
    {
        public string Name { get; set; } = "";
        public double Duration { get; set; }
        public Track[] Tracks { get; set; } = [];
    }
    public sealed class Entry
    {
        public string Id { get; set; } = "";
        public string Label { get; set; } = "";
        public string Kind { get; set; } = "";
        public string? Pair { get; set; }
        public string? Role { get; set; }
        public float[]? Path { get; set; }
        public float Fps { get; set; }
        public float Turn { get; set; }
        public Clip Clip { get; set; } = new();
        public Bone[] Rig { get; set; } = [];
    }
    public Entry[] Entries { get; }
    public bool Custom {get;set;}
    public MotionLibrary(Entry[] entries){Entries=entries;Custom=true;}
    public void Save(string path){using var file=File.Create(path);using var gzip=new GZipStream(file,CompressionLevel.Optimal);JsonSerializer.Serialize(gzip,Entries,Json.Options);}
    public MotionLibrary(string path)
    {
        using var file = File.OpenRead(path); using var gzip = new GZipStream(file, CompressionMode.Decompress);
        Entries = JsonSerializer.Deserialize<Entry[]>(gzip, Json.Options) ?? throw new InvalidDataException("The motion library is empty.");
    }
    public static Quaternion Q(float[] values, int offset = 0) => new(values[offset], values[offset + 1], values[offset + 2], values[offset + 3]);
    public static Vector3 V(float[] values, int offset = 0) => new(values[offset], values[offset + 1], values[offset + 2]);
    public RetargetedClip[] Retarget(CharacterModel target)
    {
        return Entries.Select(entry => Retarget(entry, target)).ToArray();
    }
    public static RetargetedClip Retarget(Entry entry, CharacterModel target)
    {
        var source = entry.Rig.GroupBy(b=>b.Key).ToDictionary(g=>g.Key,g=>g.First());
        var tracks = new List<PoseTrack>();
        foreach(var track in entry.Clip.Tracks)
        {
            var split = track.Name.LastIndexOf('.'); if (split < 0) continue;
            var key = CharacterModel.Canonical(track.Name[..split]); var property = track.Name[(split + 1)..];
            if (!source.TryGetValue(key, out var from) || !target.Rig.TryGetValue(key, out var index)) continue;
            var node = target.Nodes[index]; var parent = node.Parent < 0 ? Quaternion.Identity : Rotation(target.Nodes[node.Parent].World);
            if(property == "quaternion")
            {
                var values = new float[track.Values.Length];
                var pre = Quaternion.Inverse(parent) * Q(from.Parent); var post = Quaternion.Inverse(Q(from.World)) * node.RestWorldRotation;
                for(var i = 0; i < values.Length; i += 4)
                {
                    var q = Quaternion.Normalize(pre * Q(track.Values, i) * post);
                    values[i] = q.X; values[i + 1] = q.Y; values[i + 2] = q.Z; values[i + 3] = q.W;
                }
                tracks.Add(new(index, true, track.Times, values));
            }
            else if(property == "position" && key == "hips")
            {
                var values = new float[track.Values.Length]; var start = V(track.Values);
                var scale = node.RestPosition.Length() / Math.Max(.01f, V(from.Position).Length());
                for(var i = 0; i < values.Length; i += 3)
                {
                    var v = Vector3.Transform(V(track.Values, i) - start, Q(from.Parent)); v.X = 0; v.Z = 0;
                    v = Vector3.Transform(v * scale, Quaternion.Inverse(parent)) + node.RestPosition;
                    values[i] = v.X; values[i+1] = v.Y; values[i+2] = v.Z;
                }
                tracks.Add(new(index, false, track.Times, values));
            }
        }
        if(tracks.Count(t => t.IsRotation) < 12) throw new InvalidDataException("This dance needs a compatible humanoid skeleton with named bones.");
        return new(entry.Id, entry.Clip.Duration, tracks.ToArray());
    }
    public static Quaternion Rotation(Matrix4x4 matrix) { Matrix4x4.Decompose(matrix, out _, out var q, out _); return Quaternion.Normalize(q); }
}
public sealed record PoseTrack(int Node, bool IsRotation, float[] Times, float[] Values)
{
    public (int A, int B, float T) At(double time)
    {
        var a = 0; var b = Times.Length - 1;
        if(time <= Times[0]) return (0, 0, 0);
        if(time >= Times[b]) return (b, b, 0);
        while(b - a > 1) { var m = (a + b) / 2; if(Times[m] <= time) a = m; else b = m; }
        return (a, b, (float)((time - Times[a]) / Math.Max(1e-8, Times[b] - Times[a])));
    }
    public Quaternion Rotation(double time)
    {
        var (a, b, t) = At(time); return Quaternion.Slerp(MotionLibrary.Q(Values, a * 4), MotionLibrary.Q(Values, b * 4), t);
    }
    public Vector3 Position(double time)
    {
        var (a, b, t) = At(time); return Vector3.Lerp(MotionLibrary.V(Values, a * 3), MotionLibrary.V(Values, b * 3), t);
    }
}
public sealed record RetargetedClip(string Id, double Duration, PoseTrack[] Tracks)
{
    public double Seam => Math.Min(.32, Duration * .12);
    public double Cycle => Duration - Seam;
    public void Apply(CharacterModel model, double phase, float weight = 1, bool loop = true)
    {
        if (weight > 0 && Tracks.Length != 0) model.RetargetedPose = true;
        var time = loop ? ((phase % 1 + 1) % 1) * Cycle : Math.Clamp(phase, 0, 1) * Duration;
        foreach(var track in Tracks)
        {
            var node = model.Nodes[track.Node];
            var mix = time < Seam && loop ? (float)Music.MathEx.Smooth(time / Seam) : 1;
            if(track.IsRotation)
            {
                var q = track.Rotation(time);
                if(mix < 1) q = Quaternion.Slerp(track.Rotation(time + Cycle), q, mix);
                node.Rotation = Quaternion.Slerp(node.Rotation, q, weight);
            }
            else
            {
                var p = track.Position(time);
                if(mix < 1) p = Vector3.Lerp(track.Position(time + Cycle), p, mix);
                node.Position = Vector3.Lerp(node.Position, p, weight);
            }
        }
    }
}
