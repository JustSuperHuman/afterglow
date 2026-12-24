using System.Numerics;

namespace Afterglow.Core.Models;

/// <summary>Small asset-owned function of the current pose in the local
/// frame of a joint. Both sides use the same mirrored coordinates. No
/// previous frame, clip identifier or animation state is retained.</summary>
internal sealed class ContactField
{
    private readonly float[] mean;
    private readonly float[][][] layers;
    public readonly float[] Limit, Release;
    public readonly float Quiet;

    public static ContactField? Read(IReadOnlyDictionary<string, float[][]> rules,
        string name, int input, int output, float max, int release = 0)
        => rules.ContainsKey(name+"Shape") ? new(rules, name, input, output, max, release) : null;

    private ContactField(IReadOnlyDictionary<string, float[][]> rules, string name,
                         int input, int output, float max, int release)
    {
        static bool Valid(float[] x, int n) => x.Length == n && x.All(float.IsFinite);
        var p = rules[name+"Shape"];
        if (p.Length != 4 || !Valid(p[0],input) || !Valid(p[1],output) || !Valid(p[2],1)
            || !Valid(p[3],release) || p[1].Any(v => v <= 0 || v > max)
            || p[2][0] < 0 || p[2][0] > max || p[3].Any(v => Math.Abs(v)>1))
            throw new InvalidDataException("Invalid motion calibration for " + name);
        mean = p[0];
        Limit = p[1];
        Quiet = p[2][0];
        Release = p[3];
        layers = [rules[name+"In"],rules[name+"Hidden"],rules[name+"Out"]];
        foreach (var layer in layers)
        {
            if (layer.Length is 0 or > 128 || layer.Any(row => !Valid(row,input+1)))
                throw new InvalidDataException("Invalid motion layer for " + name);
            input = layer.Length;
        }
        if (input != output) throw new InvalidDataException("Invalid contact controls for " + name);
    }

    public void Evaluate(ReadOnlySpan<Vector3> axes, Quaternion inverse, float sign, Span<float> result)
    {
        Span<float> u = stackalloc float[128], v = stackalloc float[128];
        for (int j=0; j<axes.Length; j++)
        {
            var p = Vector3.Transform(axes[j],inverse);
            int k = j*3;
            u[k] = p.X*sign - mean[k];
            u[k+1] = p.Y - mean[k+1];
            u[k+2] = p.Z - mean[k+2];
        }
        foreach (var layer in layers)
        {
            for (int j=0; j<layer.Length; j++)
            {
                var row=layer[j];
                float x=row[0];
                for (int k=1; k<row.Length; k++) x+=row[k]*u[k-1];
                v[j]=MathF.Tanh(x);
            }
            var tmp=u; u=v; v=tmp;
        }
        for (int j=0; j<Limit.Length; j++) result[j]=u[j]*Limit[j];
    }
}
