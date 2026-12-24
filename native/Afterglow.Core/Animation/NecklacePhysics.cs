using System.Numerics;
using System.Text.RegularExpressions;
using Afterglow.Core.Models;

namespace Afterglow.Core.Animation;

/// <summary>
/// Rigid necklace links on a constrained Verlet rope. A short, fixed-step pose
/// history reconstructs the simulation for every musical time. Playback, paused
/// redraws, seeking and offline export therefore produce the same necklace.
/// </summary>
public sealed class NecklacePhysics
{
    public const int HistoryFrames = 9;
    public const double HistoryStep = .1;
    private const float Step = 1f / 120;
    private readonly CharacterModel model;
    private readonly int[] links;
    private readonly int pendant, parent;
    private readonly Vector3[] rest, sphereCenters, points, previous, targets;
    private readonly float[] lengths, inverseMass;
    private readonly Vector3 pendantDown;
    private readonly float sphereRadius, clearance, excursion;
    public int LinkCount => links.Length;
    public float MaxStretch { get; private set; }
    public float MinimumClearance { get; private set; }
    public float MaxDisplacement { get; private set; }

    public static NecklacePhysics? Create(CharacterModel model)
    {
        var links = model.Nodes.Select((node, index) => (node, index))
            .Where(x => Regex.IsMatch(x.node.Name, @"^Chain_\d+$"))
            .OrderBy(x => x.node.Name, StringComparer.Ordinal).Select(x => x.index).ToArray();
        var pendant = Array.FindIndex(model.Nodes, node => node.Name == "Chain_Pendant");
        return links.Length >= 8 && pendant >= 0 && model.Nodes[links[0]].Parent >= 0
            ? new(model, links, pendant) : null;
    }

    private NecklacePhysics(CharacterModel model, int[] links, int pendant)
    {
        this.model = model; this.links = links; this.pendant = pendant;
        parent = model.Nodes[links[0]].Parent;
        Matrix4x4.Invert(model.Nodes[parent].World, out var inverse);
        Matrix4x4.Decompose(model.Nodes[parent].World, out var parentScale, out var parentTurn, out _);
        var units = parentScale.Length() / MathF.Sqrt(3);
        pendantDown = Vector3.Transform(-Vector3.UnitY, Quaternion.Inverse(parentTurn));
        var nodes = links.Append(pendant).ToArray();
        rest = nodes.Select(i => Vector3.Transform(model.Nodes[i].World.Translation, inverse)).ToArray();
        var low = links.Min(i => model.Nodes[i].World.Translation.Y);
        var high = links.Max(i => model.Nodes[i].World.Translation.Y);
        inverseMass = nodes.Select((node, i) => i == links.Length ? .22f :
            model.Nodes[node].World.Translation.Y > low + (high - low) * .64f ? 0f : 1f).ToArray();
        lengths = new float[nodes.Length + 1];
        for (var i = 0; i < links.Length; i++) lengths[i] = Vector3.Distance(rest[i], rest[(i + 1) % links.Length]) * units;
        lengths[^2] = Vector3.Distance(rest[^1], rest[0]) * units;
        lengths[^1] = Vector3.Distance(rest[^1], rest[links.Length - 1]) * units;
        sphereRadius = .045f; clearance = .0035f; excursion = .075f;
        sphereCenters = new Vector3[nodes.Length];
        // Fit small collision spheres to the actual sculpt under each link,
        // rather than using a generic chest capsule that misses the sternum.
        var skin = new List<(Vector3 Point, Vector3 Normal)>();
        foreach (var primitive in model.Primitives.Where(p => model.Nodes[p.Node].Name == "Body"))
        {
            var bind = primitive.Joints.Select((joint, i) => primitive.InverseBind[i] * model.Nodes[joint].World).ToArray();
            for (var i = 0; i < primitive.Vertices.Length; i += 3)
            {
                var v = primitive.Vertices[i];
                var p = Vector3.Zero; var n = Vector3.Zero;
                for (var j = 0; j < 4; j++)
                {
                    var weight = v.Weights[j]; if (weight <= 0) continue;
                    var matrix = bind.Length == 0 ? model.Nodes[primitive.Node].World : bind[(int)v.Joints[j]];
                    p += Vector3.Transform(v.Position, matrix) * weight;
                    n += Vector3.TransformNormal(v.Normal, matrix) * weight;
                }
                skin.Add((p, Vector3.Normalize(n)));
            }
        }
        for (var i = 0; i < nodes.Length; i++)
        {
            var point = model.Nodes[nodes[i]].World.Translation;
            var hit = skin.Count == 0 ? (Point: point, Normal: Vector3.UnitZ) : skin.MinBy(v => Vector3.DistanceSquared(v.Point, point));
            var normal = Vector3.Normalize(Vector3.TransformNormal(hit.Normal, inverse));
            sphereCenters[i] = Vector3.Transform(hit.Point, inverse) - normal * (sphereRadius / units);
        }
        points = new Vector3[nodes.Length]; previous = new Vector3[nodes.Length]; targets = new Vector3[nodes.Length];
    }

    public Matrix4x4 Capture(Vector3 position, float facing) => model.Nodes[parent].World * model.Transform(position, facing);

    public void Apply(IReadOnlyList<Matrix4x4> history, Vector3 position, float facing)
    {
        var scale = model.Scale;
        for (var i = 0; i < points.Length; i++) points[i] = previous[i] = Vector3.Transform(rest[i], history[0]);
        var radius = (sphereRadius + clearance) * scale;
        var centers = new Vector3[points.Length];
        for (var frame = 1; frame < history.Count; frame++)
        {
            Matrix4x4.Decompose(history[frame - 1], out var sizeA, out var turnA, out var posA);
            Matrix4x4.Decompose(history[frame], out var sizeB, out var turnB, out var posB);
            for (var step = 1; step <= 12; step++)
            {
                var u = step / 12f;
                var transform = Matrix4x4.CreateScale(Vector3.Lerp(sizeA, sizeB, u))
                    * Matrix4x4.CreateFromQuaternion(Quaternion.Slerp(turnA, turnB, u))
                    * Matrix4x4.CreateTranslation(Vector3.Lerp(posA, posB, u));
                for (var i = 0; i < points.Length; i++)
                {
                    targets[i] = Vector3.Transform(rest[i], transform);
                    centers[i] = Vector3.Transform(sphereCenters[i], transform);
                    if (inverseMass[i] == 0) { points[i] = previous[i] = targets[i]; continue; }
                    var velocity = (points[i] - previous[i]) * .965f;
                    if (velocity.Length() > .025f * scale) velocity = Vector3.Normalize(velocity) * (.025f * scale);
                    previous[i] = points[i];
                    points[i] += velocity + (new Vector3(0, -9.81f * scale, 0) + (targets[i] - points[i]) * 35) * (Step * Step);
                }
                for (var iteration = 0; iteration < 12; iteration++)
                {
                    // Alternating traversal avoids a one-sided bias in the V.
                    for (var j = 0; j < links.Length; j++)
                    {
                        var i = iteration % 2 == 0 ? j : links.Length - 1 - j;
                        Distance(i, (i + 1) % links.Length, lengths[i] * scale);
                    }
                    Distance(links.Length, 0, lengths[^2] * scale);
                    Distance(links.Length, links.Length - 1, lengths[^1] * scale);
                    for (var i = 0; i < points.Length; i++)
                    {
                        if (inverseMass[i] == 0) continue;
                        var offset = points[i] - targets[i];
                        if (offset.Length() > excursion * scale) points[i] = targets[i] + Vector3.Normalize(offset) * excursion * scale;
                        Collide(i, centers[i], radius);
                        if (i < links.Length)
                        {
                            Collide(i, centers[(i + 1) % links.Length], radius);
                            Collide(i, centers[(i + links.Length - 1) % links.Length], radius);
                        }
                    }
                }
            }
        }
        MaxStretch = 0; MinimumClearance = float.PositiveInfinity; MaxDisplacement = 0;
        for (var i = 0; i < points.Length; i++)
        {
            MaxDisplacement = Math.Max(MaxDisplacement, Vector3.Distance(points[i], targets[i]) / scale);
            if (inverseMass[i] > 0) MinimumClearance = Math.Min(MinimumClearance, Vector3.Distance(points[i], centers[i]) / scale - sphereRadius);
            if (i < links.Length) MaxStretch = Math.Max(MaxStretch, Math.Abs(Vector3.Distance(points[i], points[(i + 1) % links.Length]) / scale - lengths[i]));
        }
        var actor = model.Transform(position, facing);
        for (var i = 0; i < links.Length; i++)
        {
            var index = links[i]; var node = model.Nodes[index];
            // Compare against the current rigid pose, preserving each link's
            // authored quarter-turn and cross section instead of stretching it.
            var rigid = Vector3.TransformNormal(rest[(i + 1) % links.Length] - rest[i], history[^1]);
            var direction = points[(i + 1) % links.Length] - points[i];
            var delta = Between(rigid, direction);
            var world = delta * MotionLibrary.Rotation(node.World * actor);
            Matrix4x4.Invert(model.Nodes[node.Parent].World * actor, out var inverse);
            node.Position = Vector3.Transform(points[i], inverse);
            node.Rotation = Quaternion.Normalize(Quaternion.Inverse(MotionLibrary.Rotation(model.Nodes[node.Parent].World * actor)) * world);
        }
        var charm = model.Nodes[pendant];
        Matrix4x4.Invert(model.Nodes[charm.Parent].World * actor, out var charmInverse);
        charm.Position = Vector3.Transform(points[^1], charmInverse);
        // The pendant hangs below the bail; lean toward gravity with a bounded
        // inertial swing while the attachment constraints keep it on the chain.
        var currentDown = Vector3.Transform(pendantDown, MotionLibrary.Rotation(model.Nodes[parent].World * actor));
        var drift = (points[^1] - targets[^1]) / scale;
        var hang = Vector3.Normalize(new Vector3(drift.X * 2, -1, drift.Z * 2));
        var swing = Quaternion.Slerp(Quaternion.Identity, Between(currentDown, hang), .25f);
        var charmWorld = swing * MotionLibrary.Rotation(charm.World * actor);
        charm.Rotation = Quaternion.Normalize(Quaternion.Inverse(MotionLibrary.Rotation(model.Nodes[charm.Parent].World * actor)) * charmWorld);
        model.UpdateWorld();
    }

    private void Distance(int a, int b, float length)
    {
        var weight = inverseMass[a] + inverseMass[b]; if (weight <= 0) return;
        var delta = points[b] - points[a]; var distance = delta.Length(); if (distance < 1e-8f) return;
        var correction = delta * ((distance - length) / (distance * weight));
        points[a] += correction * inverseMass[a]; points[b] -= correction * inverseMass[b];
    }
    private void Collide(int i, Vector3 center, float radius)
    {
        var delta = points[i] - center; var distance = delta.Length();
        if (distance < radius) points[i] = center + (distance > 1e-8f ? delta / distance : Vector3.UnitZ) * radius;
    }
    private static Quaternion Between(Vector3 from, Vector3 to)
    {
        if (from.LengthSquared() < 1e-10f || to.LengthSquared() < 1e-10f) return Quaternion.Identity;
        from = Vector3.Normalize(from); to = Vector3.Normalize(to);
        var dot = Vector3.Dot(from, to);
        return dot < -.99999f ? Quaternion.CreateFromAxisAngle(Vector3.Normalize(Vector3.Cross(from,
            Math.Abs(from.Y) < .9 ? Vector3.UnitY : Vector3.UnitX)), MathF.PI) : Quaternion.Normalize(new(Vector3.Cross(from, to), 1 + dot));
    }
}
