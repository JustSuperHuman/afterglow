using System.Numerics;
using Afterglow.Core.Models;

/// <summary>CPU copy of Scene.hlsl's skinning: morphs, then linear blend mixed with dual quaternions by the vertex's
/// dual-quaternion share.</summary>
internal static class ColorSkinning
{
    public static Vector3 Position(CharacterModel model, ModelPrimitive primitive, int index)
    {
        var vertex = primitive.Vertices[index];
        var position = vertex.Position;
        var morphs = model.Nodes[primitive.Node].MorphWeights;
        for (var i = 0; i < primitive.MorphTargets.Length; i++)
            if (Math.Abs(morphs[i]) > .00001f) position += primitive.MorphTargets[i][index].Position * morphs[i];
        var value = Vector3.Zero;
        for (var i = 0; i < 4; i++)
        {
            if (vertex.Weights[i] <= 0) continue;
            value += Vector3.Transform(position, Bone(model, primitive, (int)vertex.Joints[i])) * vertex.Weights[i];
        }
        if (vertex.DualQuaternion <= 0) return value;
        Quaternion real = default, dual = default, pivot = default;
        for (var i = 0; i < 4; i++)
        {
            var m = Bone(model, primitive, (int)vertex.Joints[i]);
            var r = Quaternion.Normalize(Quaternion.CreateFromRotationMatrix(m));
            var d = Multiply(new Quaternion(m.Translation, 0), r) * .5f;
            if (i == 0) pivot = r;
            var w = Quaternion.Dot(r, pivot) < 0 ? -vertex.Weights[i] : vertex.Weights[i];
            real += r * w; dual += d * w;
        }
        var length = real.Length(); real = Quaternion.Multiply(real, 1 / length); dual = Quaternion.Multiply(dual, 1 / length);
        var rv = new Vector3(real.X, real.Y, real.Z); var dv = new Vector3(dual.X, dual.Y, dual.Z);
        var move = 2 * (real.W * dv - dual.W * rv + Vector3.Cross(rv, dv));
        var dq = position + 2 * Vector3.Cross(rv, Vector3.Cross(rv, position) + real.W * position) + move;
        return Vector3.Lerp(value, dq, vertex.DualQuaternion);
    }

    private static Matrix4x4 Bone(CharacterModel model, ModelPrimitive primitive, int slot) =>
        primitive.InverseBind[slot] * model.Nodes[primitive.Joints[slot]].World;

    /// <summary>Hamilton product a*b with (x, y, z, w) components, as in Scene.hlsl's quatMul.</summary>
    private static Quaternion Multiply(Quaternion a, Quaternion b)
    {
        var av = new Vector3(a.X, a.Y, a.Z); var bv = new Vector3(b.X, b.Y, b.Z);
        var v = a.W * bv + b.W * av + Vector3.Cross(av, bv);
        return new Quaternion(v, a.W * b.W - Vector3.Dot(av, bv));
    }
}
