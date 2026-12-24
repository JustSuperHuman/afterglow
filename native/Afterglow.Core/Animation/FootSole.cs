using System.Numerics;
using Afterglow.Core.Models;

namespace Afterglow.Core.Animation;

/// <summary>Small set of actual skinned sole vertices for heel/toe floor contact.</summary>
public sealed class FootSole
{
    private sealed record Sample(int[] Joints,Vector3[] Positions,float[] Weights);
    private readonly Sample[] samples;
    public int SampleCount=>samples.Length;
    private FootSole(Sample[] samples){this.samples=samples;}

    public static FootSole Capture(CharacterModel model,int ankle)
    {
        bool InFoot(int node)
        {
            for(var i=node;i>=0;i=model.Nodes[i].Parent)if(i==ankle)return true;
            return false;
        }
        var candidates=new List<(Vector3 Point,Sample Sample)>();
        foreach(var primitive in model.Primitives.Where(p=>p.Joints.Length>0))
        foreach(var vertex in primitive.Vertices)
        {
            float weight=0;var point=Vector3.Zero;
            var joints=new List<int>();var positions=new List<Vector3>();var weights=new List<float>();
            for(var j=0;j<4;j++)
            {
                var w=vertex.Weights[j];if(w<=0)continue;
                var slot=(int)vertex.Joints[j];var joint=primitive.Joints[slot];
                if(InFoot(joint))weight+=w;
                var local=Vector3.Transform(vertex.Position,primitive.InverseBind[slot]);
                point+=Vector3.Transform(local,model.Nodes[joint].World)*w;
                joints.Add(joint);positions.Add(local);weights.Add(w);
            }
            if(weight>.75f)candidates.Add((point,new(joints.ToArray(),positions.ToArray(),weights.ToArray())));
        }
        if(candidates.Count==0)throw new InvalidDataException("The dancer has no weighted foot surface.");
        var min=new Vector3(candidates.Min(v=>v.Point.X),candidates.Min(v=>v.Point.Y),candidates.Min(v=>v.Point.Z));
        var max=new Vector3(candidates.Max(v=>v.Point.X),candidates.Max(v=>v.Point.Y),candidates.Max(v=>v.Point.Z));
        // Sample the underside throughout the footprint, including both toe tips
        // and the heel. An ankle/toe joint is above the floor and is not a sole.
        var selected=candidates.GroupBy(v=>(Math.Clamp((int)((v.Point.X-min.X)/Math.Max(.0001f,max.X-min.X)*4),0,3),
            Math.Clamp((int)((v.Point.Z-min.Z)/Math.Max(.0001f,max.Z-min.Z)*7),0,6)))
            .Select(g=>g.MinBy(v=>v.Point.Y).Sample).ToArray();
        return new(selected);
    }
    public float Minimum(CharacterModel model,Matrix4x4 transform)
    {
        var minimum=float.PositiveInfinity;
        foreach(var sample in samples)
        {
            var point=Vector3.Zero;
            for(var j=0;j<sample.Joints.Length;j++)point+=Vector3.Transform(sample.Positions[j],model.Nodes[sample.Joints[j]].World)*sample.Weights[j];
            minimum=Math.Min(minimum,Vector3.Transform(point,transform).Y);
        }
        return minimum;
    }
}
