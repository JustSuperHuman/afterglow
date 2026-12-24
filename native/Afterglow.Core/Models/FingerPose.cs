using System.Numerics;

namespace Afterglow.Core.Models;

/// <summary>Mirrored anatomical grip cleanup for the Color hand skeleton.
/// Corrections affect skinning only. Authored local keys and palm trajectories are untouched.</summary>
internal sealed class FingerPose
{
    private readonly record struct Hand(int Sign, int[] Joints, FingertipContact? Contact, FingertipContact? Middle);
    private readonly Hand[] hands;
    private readonly float[][] opposition;
    private readonly float[] closed;
    private readonly float[]? little, travel;

    public FingerPose(float[][] matrix, Func<string, int> bind, float[]? flexion,
                      IReadOnlyDictionary<string, float[][]> coefficients)
    {
        if (matrix.Length != 17 || matrix.Any(row => row.Length != 9))
            throw new InvalidDataException("The thumb opposition matrix must be 17 by 9.");
        opposition = matrix;
        closed = flexion ?? [.673f, .751f, .537f];
        little = coefficients.GetValueOrDefault("LittleFinger")?.FirstOrDefault();
        if (little != null && (little.Length != 3 || !little.All(float.IsFinite) || little[1] <= little[0]))
            throw new InvalidDataException("Invalid little finger calibration.");
        travel = coefficients.GetValueOrDefault("GripTravel")?.FirstOrDefault();
        if (travel != null && ((travel.Length != 13 && (travel.Length != 14 || travel[13] != 1)) || travel.Any(x=>!float.IsFinite(x) || x<0)
            || travel[1] == 0 || travel[5] == 0 || travel[10] == 0))
            throw new InvalidDataException("Invalid finger travel calibration.");
        hands = new Hand[2];
        for (int side = 0; side < 2; side++)
        {
            var prefix = (side == 0 ? "Left" : "Right") + "Hand";
            var joints = new List<int>();
            bind(prefix);
            foreach (var name in new[] { "Index", "Middle", "Ring", "Pinky", "Thumb" })
                for (int j = 1; j <= 3; j++) joints.Add(bind(prefix + name + j));
            string key = side == 0 ? "LeftPad" : "RightPad";
            var contact = coefficients.TryGetValue(key, out var values) ? new FingertipContact(values) : null;
            string other = side == 0 ? "LeftMiddlePad" : "RightMiddlePad";
            var middle = coefficients.TryGetValue(other, out var pads) ? new FingertipContact(pads) : null;
            hands[side] = new(side == 0 ? 1 : -1, joints.ToArray(), contact, middle);
        }
    }

    private static float SoftLimit(float value, float cap)
    {
        float w = Math.Min(.066f, cap * .25f), t = Math.Max(value - cap + w, 0);
        return Math.Min(value, cap - w) + w * t / (w + t);
    }

    private void Condition(Span<Vector3> input)
    {
        Span<float> drivers = stackalloc float[17];
        float avg = 0;
        for (int i = 0; i < 12; i++) avg -= input[i].Z / 12;
        for (int i = 0; i < 3; i++) drivers[9 + i] = Math.Max(-input[i].Z, 0);
        float grip = Math.Clamp((.62f * drivers[9] + .38f * drivers[10]) / .66f, 0, 1);
        grip = grip * grip * (3 - 2 * grip);
        for (int i = 0; i < 9; i++)
            drivers[i] = input[12 + i / 3][i % 3] * (1 - grip * .84f);
        drivers[12] = avg;
        drivers[13] = avg * avg;
        drivers[14] = grip;
        drivers[15] = grip * Math.Clamp(avg, 0, .72f);
        drivers[16] = Math.Max(drivers[10] - .5f, 0);
        for (int i = 0; i < 9; i++)
        {
            float v = 0;
            for (int j = 0; j < drivers.Length; j++) v += drivers[j] * opposition[j][i];
            input[12 + i / 3][i % 3] = v;
        }

        ReadOnlySpan<float> extended = [.262f, .086f, .098f];
        ReadOnlySpan<float> turn = [.17f, .095f, .045f];
        ReadOnlySpan<float> width = [-1.6f, -.45f, .48f, 1.9f];
        Span<float> splay = stackalloc float[4];
        for (int i = 0; i < 12; i++)
        {
            ref var q = ref input[i];
            int level = i % 3;
            if (level == 1 && closed.Length >= 5 && q.Z <= 0)
            {
                // Project lateral tracking onto the PIP hinge. Preserve the recorded
                // curl, relaxing the knuckle and fingertip on exceptionally deep fists.
                float side = q.Y * .9984f * Math.Clamp(-q.Z / .14f, 0, 1);
                q.Z = -MathF.Sqrt(q.Z * q.Z + side * side);
            }
            q.Z = q.Z > 0 ? SoftLimit(q.Z, extended[level]) : -SoftLimit(-q.Z, closed[level]);
            q.X *= turn[level];
            if (level == 0)
            {
                float z = q.Z;
                if (closed.Length >= 5 && input[i+1].Z < 0)
                {
                    float s = input[i+1].Y * .9984f * Math.Clamp(-input[i+1].Z / .14f, 0, 1);
                    var extra = Math.Max(SoftLimit(MathF.Sqrt(input[i+1].Z*input[i+1].Z+s*s), closed[1]) - .695f, 0);
                    z += Math.Min(Math.Max(-z * .52f, 0), extra * closed[3]);
                }
                float flex = Math.Clamp(-z * 1.4f, 0, 1);
                splay[i / 3] = .73f * q.Y * (1 - .92f * flex);
                q.Y = .0075f * width[i / 3] * flex;
                q.X -= .006f * width[i / 3] * flex;
            }
            else q.Y *= .055f;
        }
        if (closed.Length >= 5)
        {
            for (int i=0; i<12; i+=3)
            {
                var extra = Math.Max(-input[i+1].Z - .695f, 0);
                for (int k=0; k<=2; k+=2)
                {
                    ref float z = ref input[i+k].Z;
                    z += Math.Min(Math.Max(-z * .52f, 0), extra * closed[3 + k/2]);
                }
            }
        }
        ReadOnlySpan<int> pairs = [1, 0, 2, 1, 0, 2, 1, 0, 2, 1];
        foreach (int i in pairs)
        {
            float shift = Math.Max(splay[i] - splay[i + 1], 0) * .5f;
            splay[i] -= shift;
            splay[i + 1] += shift;
        }
        for (int i = 0; i < 4; i++) input[i * 3].Y += splay[i];
    }

    private static float Ease(float x)
    {
        x = Math.Clamp(x,0,1);
        return x*x*(3-2*x);
    }

    // Mirror the web travel filter after the first thumb contact pass.
    // The initial curl is retained for the coupling and release gates.
    private static void Travel(Span<Vector3> v, float[] s)
    {
        static float Excess(float d, float span) => d<=0 ? 0 : d-span*MathF.Tanh(d/span);
        float tilt=.5f*(v[3].Y+v[6].Y);
        float move=s[10]*MathF.Tanh(Math.Sign(tilt)*Excess(MathF.Abs(tilt)-s[0],s[1])/s[10]);
        Span<float> value=stackalloc float[12];
        ReadOnlySpan<float> maxCurl=[s[2],227f,226f,s[3]];
        for (int i=0;i<12;i++)
            value[i]=(-360f/MathF.PI)*MathF.Asin(Math.Clamp(v[i].Z,-.999f,.999f));
        float spread=.5f*(value[3]+value[9])-value[6];
        float coupled=s[8]*Excess(MathF.Abs(spread)-14,18)*Math.Sign(spread);
        for (int i=0;i<4;i++)
        {
            int j=i*3;
            v[j].Y-=move;
            float h=value[j+1],t=value[j+2];
            float soft=7.4f*MathF.Tanh(Excess(h-s[4],s[5])/7.4f);
            value[j+1]-=i==3 ? soft+s[12]*Excess(h-86,10) : soft*.45f;
            float curl=value[j]+value[j+1]+t+.35f*(h-90)+.13f*(t-45);
            float release=Excess(curl-maxCurl[i],7.8f)*Ease((value[j]-.1f*h-9)/22);
            value[j]-=s[7]*release;
            value[j+2]-=s[6]*release;
        }
        value[6]+=coupled; value[3]-=.28f*coupled; value[9]-=.15f*coupled;
        for (int j=0;j<12;j++) v[j].Z=-MathF.Sin(MathF.PI/360f*value[j]);
    }

    public void Apply(ModelNode[] nodes, Quaternion[] rest, Span<Quaternion> delta, bool imported)
    {
        Span<Vector3> v = stackalloc Vector3[15];
        foreach (var hand in hands)
        {
            var mirror = new Vector3(1, hand.Sign, hand.Sign);
            for (int i = 0; i < v.Length; i++)
            {
                int bone = hand.Joints[i];
                var q = Quaternion.Normalize(Quaternion.Conjugate(delta[nodes[bone].Parent]) * delta[bone]);
                v[i] = new Vector3(q.X, q.Y, q.Z) * mirror * (q.W < 0 ? -1 : 1);
            }
            Condition(v);
            if (imported && little != null)
                v[9].Z += little[2]*Ease((-v[10].Z-little[0])/(little[1]-little[0]))*Ease((-v[9].Z-.23f)/.16f);
            hand.Contact?.Apply(v);
            if (imported && travel != null)
            {
                Travel(v,travel);
                // Check both active fingertips again after opposing the index.
                for (int pass = 0; pass < (travel.Length > 13 ? 2 : 1); pass++)
                {
                    hand.Middle?.Apply(v,travel[11],3);
                    hand.Contact?.Apply(v,travel[9]);
                }
            }
            for (int i = 0; i < v.Length; i++)
            {
                int bone = hand.Joints[i];
                var node = nodes[bone];
                var parent = nodes[node.Parent];
                var local = Quaternion.Normalize(new Quaternion(v[i] * mirror, MathF.Sqrt(Math.Max(.0001f, 1 - v[i].LengthSquared()))));
                delta[bone] = Quaternion.Normalize(delta[node.Parent] * local);
                var rotation = Quaternion.Normalize(Quaternion.Inverse(MotionLibrary.Rotation(parent.World)) * delta[bone] * rest[bone]);
                node.World = Matrix4x4.CreateScale(node.Scale) * Matrix4x4.CreateFromQuaternion(rotation)
                           * Matrix4x4.CreateTranslation(node.Position) * parent.World;
            }
        }
    }
}
