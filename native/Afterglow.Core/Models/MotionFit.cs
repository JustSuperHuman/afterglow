using System.Numerics;

namespace Afterglow.Core.Models;

/// <summary>Optional motion transfer for the Color bodies. The source pose
/// remains accessible. Corrections use bind-relative world rotations only.</summary>
internal sealed partial class MotionFit
{
    private readonly record struct Leg(int Thigh, int Shin, int Foot);
    private readonly record struct Arm(int Forearm, int Wrist, int[] Fingers);
    private readonly record struct Points(Vector3 Hip, Vector3 Knee, Vector3 Ankle);
    private readonly Body? body;
    private readonly int hips;
    private readonly Leg[] legs;
    private readonly Arm[] arms;
    private readonly float[] wrist;
    private readonly float[] offset;
    private readonly float[][][] layers;
    private readonly float bound, length;

    public MotionFit(IReadOnlyDictionary<string, float[][]> rules, Func<string,int> bind, ModelNode[] nodes)
    {
        static bool Valid(float[] row, int n) => row.Length == n && row.All(float.IsFinite);
        hips = bind("Hips");
        if (rules.ContainsKey("FootingShape") || rules.ContainsKey("PostureShape") || rules.ContainsKey("ArmPathShape"))
            body = new Body(rules, bind, nodes);
        legs = new Leg[2];
        arms = new Arm[2];
        for (int j = 0; j < 2; j++)
        {
            string side = j == 0 ? "Left" : "Right";
            legs[j] = new(bind(side+"UpLeg"), bind(side+"Leg"), bind(side+"Foot"));
            var fingers = new List<int>(15);
            foreach (var digit in new[] { "Index","Middle","Ring","Pinky","Thumb" })
                for (int k = 1; k <= 3; k++) fingers.Add(bind(side+"Hand"+digit+k));
            arms[j] = new(bind(side+"ForeArm"), bind(side+"Hand"), fingers.ToArray());
        }
        var settings = rules["MotionFit"];
        if (settings.Length != 3 || !Valid(settings[0], 2) || !Valid(settings[1], 6) || !Valid(settings[2], 27))
            throw new InvalidDataException("Invalid body motion calibration.");
        bound = settings[0][0];
        length = settings[0][1];
        wrist = settings[1];
        offset = settings[2];
        if (bound is <= 0 or > 1 || length is <= 0 or > 1000 || wrist.Take(4).Any(x => x <= 0)
            || wrist[5] is < 0 or >= 1)
            throw new InvalidDataException("Invalid body motion range.");
        layers = [rules["SwivelIn"], rules["SwivelHidden"], rules["SwivelOut"]];
        int width = offset.Length;
        foreach (var layer in layers)
        {
            if (layer.Length is 0 or > 128 || layer.Any(row => !Valid(row, width + 1)))
                throw new InvalidDataException("Invalid knee swivel field.");
            width = layer.Length;
        }
        if (width != 1) throw new InvalidDataException("Expected one knee angle.");
    }

    private static float Smooth(float x)
    {
        x = Math.Clamp(x, 0, 1);
        return x*x*(3-2*x);
    }

    private float Evaluate(ReadOnlySpan<Vector3> features, Quaternion inverse, int side)
    {
        Span<float> u = stackalloc float[128], v = stackalloc float[128];
        float sign = side == 0 ? 1 : -1;
        for (int j = 0; j < 9; j++)
        {
            int idx = j < 6 && side == 1 ? (j+3)%6 : j;
            var p = Vector3.Transform(features[idx], inverse);
            if (j >= 6) p *= sign*.0039f;
            p.X *= sign;
            for (int k = 0; k < 3; k++) u[j*3+k] = p[k]-offset[j*3+k];
        }
        foreach (var layer in layers)
        {
            for (int j = 0; j < layer.Length; j++)
            {
                var row = layer[j];
                float x = row[0];
                for (int k = 1; k < row.Length; k++) x += row[k]*u[k-1];
                v[j] = MathF.Tanh(x);
            }
            var tmp = u; u = v; v = tmp;
        }
        return u[0]*bound*sign;
    }

    private static void Turn(ModelNode[] nodes, Span<Quaternion> delta, int i, Quaternion q, Vector3 pivot)
    {
        var world = nodes[i].World;
        var p = pivot + Vector3.Transform(world.Translation - pivot, q);
        world *= Matrix4x4.CreateFromQuaternion(q);
        world.Translation = p;
        nodes[i].World = world;
        delta[i] = Quaternion.Normalize(q*delta[i]);
    }

    // Rotate both segments about the exact hip-to-ankle axis. A straight
    // leg has no preferred knee pole. Do not normalize a collapsed axis.
    public void Knees(ModelNode[] nodes, Span<Quaternion> delta)
    {
        Span<Points> p = stackalloc Points[2];
        Span<Vector3> x = stackalloc Vector3[9];
        for (int i = 0; i < legs.Length; i++)
        {
            var chain = legs[i];
            var a = nodes[chain.Thigh].World.Translation;
            var b = nodes[chain.Shin].World.Translation;
            var c = nodes[chain.Foot].World.Translation;
            p[i] = new(a,b,c);
            if (Vector3.DistanceSquared(a,b)<1e-12f || Vector3.DistanceSquared(b,c)<1e-12f) return;
            x[3*i] = Vector3.Normalize(b-a);
            x[3*i+1] = Vector3.Normalize(c-b);
            x[3*i+2] = Vector3.Transform(Vector3.UnitZ, delta[chain.Thigh]);
        }
        float mm = length/Vector3.Distance(p[0].Hip,p[0].Knee);
        Vector3 hip = (p[0].Hip-p[1].Hip)*mm, knee = (p[0].Knee-p[1].Knee)*mm, foot = (p[0].Ankle-p[1].Ankle)*mm;
        x[6] = .49f*hip+.51f*knee;
        x[7] = knee;
        x[8] = .65f*knee+.35f*foot;
        float gate = 1 - (1-Smooth((271-x[6].Length())/143))*(1-Smooth((279-x[7].Length())/143))*(1-Smooth((263-x[8].Length())/143));
        if (gate <= 0) return;
        var inverse = Quaternion.Conjugate(delta[hips]);
        for (int i = 0; i < legs.Length; i++)
        {
            var axis = p[i].Ankle-p[i].Hip;
            if (axis.LengthSquared()<1e-12f) continue;
            var angle = gate*Evaluate(x,inverse,i);
            if (Math.Abs(angle)<=1e-7f) continue;
            var q = Quaternion.CreateFromAxisAngle(Vector3.Normalize(axis),angle);
            Turn(nodes,delta,legs[i].Thigh,q,p[i].Hip);
            Turn(nodes,delta,legs[i].Shin,q,p[i].Hip);
        }
    }

    // Work in the palm frame to keep forearm roll independent of flexion.
    public void Wrists(ModelNode[] nodes, Span<Quaternion> delta)
    {
        for (int i = 0; i < arms.Length; i++)
        {
            var hand = arms[i];
            var b = delta[hand.Wrist];
            var x = i == 0 ? Vector3.UnitX : -Vector3.UnitX;
            var v = Vector3.Transform(x, Quaternion.Normalize(Quaternion.Conjugate(b)*delta[hand.Forearm]));
            var axis = Vector3.Cross(x,v);
            float r = axis.Length();
            if (r < 1e-7f) continue;
            float angle = MathF.Atan2(r,Vector3.Dot(x,v));
            float factor = angle*(180/MathF.PI)/r;
            float flex = -v.Y*factor;
            float spread = -v.Z*factor-wrist[4]*flex;
            float a = flex/(flex > 0 ? wrist[0] : wrist[1]), d = spread/(spread > 0 ? wrist[2] : wrist[3]);
            float radius = MathF.Sqrt(a*a+d*d);
            float excess = radius-wrist[5], width = 1-wrist[5];
            if (excess <= 0) continue;
            float correction = angle*(excess-width*MathF.Tanh(excess/width))/radius;
            var q = Quaternion.CreateFromAxisAngle(Vector3.Transform(axis/r,b),correction);
            Turn(nodes,delta,hand.Wrist,q,nodes[hand.Wrist].World.Translation);
            // FingerPose rebuilds the distal matrices from the joint deltas.
            foreach (int k in hand.Fingers) delta[k] = Quaternion.Normalize(q*delta[k]);
        }
    }
}
