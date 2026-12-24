using System.Numerics;

namespace Afterglow.Core.Models;

/// <summary>Contact between the index and thumb in a mirrored palm frame.
/// All geometry is immutable. Clones share only bind-space measurements.</summary>
internal sealed class FingertipContact
{
    private readonly record struct Pad(int Bone, Vector3 Offset, Vector3 Radii)
    {
        public float Radius(Vector3 direction, Quaternion inverse)
            => .23f * Radii.X + .77f * (Vector3.Transform(direction, inverse) * Radii).Length();
    }
    private readonly Vector3[] anchors;
    private readonly Pad[] pads;

    public FingertipContact(float[][] rows)
    {
        if (rows.Length != 23 || rows.Where((r, i) => r.Length != (i < 6 ? 3 : 7) ||
            r.Any(v => !float.IsFinite(v)) || (i >= 6 && (r[0] != (int)r[0] || r[0] < (i < 16 ? 0 : 4)
            || r[0] > (i < 16 ? 2 : 5) || r.Skip(4).Any(v => v <= 0)))).Any())
            throw new InvalidDataException("Invalid fingertip contact profile.");
        anchors = rows.Take(6).Select(r => new Vector3(r[0], r[1], r[2])).ToArray();
        for (int j = 5; j > 0; j--) if (j % 3 != 0) anchors[j] -= anchors[j-1];
        pads = rows.Skip(6).Select(p => new Pad((int)p[0], new(p[1], p[2], p[3]), new(p[4], p[5], p[6]))).ToArray();
    }

    public void Apply(Span<Vector3> digits, float clearance = .61f, int start = 0)
    {
        ReadOnlySpan<float> mobility = [.61f, 1.18f, 1.03f];
        Span<Quaternion> local = stackalloc Quaternion[6], world = stackalloc Quaternion[6], inverse = stackalloc Quaternion[6];
        Span<Vector3> pivot = stackalloc Vector3[6], point = stackalloc Vector3[17], gradient = stackalloc Vector3[3];
        Span<Vector3> normals = stackalloc Vector3[70];
        Span<float> distance = stackalloc float[70];
        for (int j = 0; j < 6; j++)
        {
            var v = digits[j < 3 ? j + start : j + 9];
            local[j] = Quaternion.Normalize(new Quaternion(v, MathF.Sqrt(Math.Max(.0001f, 1 - v.LengthSquared()))));
        }
        for (int pass = 0; pass < 4; pass++)
        {
            for (int j = pass == 0 ? 0 : 3; j < 6; j++)
            {
                pivot[j] = anchors[j];
                world[j] = local[j];
                if (j % 3 != 0)
                {
                    pivot[j] = pivot[j-1] + Vector3.Transform(pivot[j], world[j-1]);
                    world[j] = world[j-1] * world[j];
                }
                inverse[j] = Quaternion.Conjugate(world[j]);
            }
            for (int i = pass == 0 ? 0 : 10; i < 17; i++)
            {
                var p = pads[i];
                point[i] = pivot[p.Bone] + Vector3.Transform(p.Offset, world[p.Bone]);
            }
            float nearest = float.MaxValue;
            for (int t = 10, k = 0; t < 17; t++) for (int i = 0; i < 10; i++, k++)
            {
                var v = point[t] - point[i];
                float d = Math.Max(.00001f, v.Length());
                var axis = normals[k] = v / d;
                distance[k] = d - pads[t].Radius(axis, inverse[pads[t].Bone]) - pads[i].Radius(axis, inverse[pads[i].Bone]);
                nearest = Math.Min(nearest, distance[k]);
            }
            // Soft minimum can lie up to .47*log(10*7) below the nearest pair.
            if (nearest > clearance + 2f) { if (pass == 0) return; break; }
            // A soft minimum keeps the thumb moving smoothly between the pads.
            float sum = 0;
            gradient.Clear();
            for (int t = 10, k = 0; t < 17; t++)
            {
                var contact = Vector3.Zero;
                for (int i = 0; i < 10; i++, k++)
                {
                    float w = MathF.Exp((nearest - distance[k]) / .47f);
                    sum += w;
                    contact += normals[k] * w;
                }
                for (int j = 3; j <= pads[t].Bone; j++)
                    gradient[j-3] += Vector3.Cross(point[t] - pivot[j], contact);
            }
            float depth = clearance - nearest + .47f * MathF.Log(sum);
            if (depth <= 0) { if (pass == 0) return; break; }
            float cost = 256;
            for (int j = 0; j < 3; j++)
            {
                gradient[j] /= sum;
                cost += mobility[j] * gradient[j].LengthSquared();
            }
            float gain = depth * depth / ((depth + .36f) * cost);
            for (int j = 0; j < 3; j++)
            {
                var axis = Vector3.Transform(gradient[j], inverse[j+3]);
                float d = axis.Length();
                if (d > .000001f)
                {
                    float angle = .068f * MathF.Tanh(d * gain * mobility[j] / .068f);
                    local[j+3] = Quaternion.Normalize(local[j+3] * Quaternion.CreateFromAxisAngle(axis / d, angle));
                }
            }
        }
        for (int j = 3; j < 6; j++)
        {
            var q = local[j];
            digits[j+9] = new Vector3(q.X, q.Y, q.Z) * (q.W < 0 ? -1 : 1);
        }
    }
}
