using System.Numerics;
using System.Text.Json;
using Afterglow.Core;
using Afterglow.Core.Models;

internal static class ColorShoulderChecks
{
    private sealed record Point(ModelPrimitive Primitive,int Index,int[] Joints, Vector3[] Positions, float[] Weights)
    {
        public Vector3 Skin(CharacterModel model)
        {
            return ColorSkinning.Position(model,Primitive,Index);
        }
    }
    private sealed record Edge(Point A,Point B,float Length);

    public static void Verify(CharacterModel model,RetargetedClip[] clips,string folder)
    {
        model.ResetPose();model.UpdateWorld();
        Point Capture(ModelPrimitive primitive,int index)
        {
            var vertex=primitive.Vertices[index];var joints=new List<int>();var positions=new List<Vector3>();var weights=new List<float>();
            for(var i=0;i<4;i++)
            {
                if(vertex.Weights[i]<=0)continue;
                var slot=(int)vertex.Joints[i];joints.Add(primitive.Joints[slot]);
                positions.Add(Vector3.Transform(vertex.Position,primitive.InverseBind[slot]));weights.Add(vertex.Weights[i]);
            }
            return new(primitive,index,joints.ToArray(),positions.ToArray(),weights.ToArray());
        }
        var shoulder=model.Nodes[model.Rig["leftarm"]].World.Translation;
        var elbow=model.Nodes[model.Rig["leftforearm"]].World.Translation;
        var candidates=new List<Edge>();
        foreach(var primitive in model.Primitives.Where(p=>p.Joints.Length>0))
        {
            var unique=new HashSet<(int,int)>();
            for(var i=0;i<primitive.Indices.Length;i+=3)
            for(var k=0;k<3;k++)
            {
                var a=(int)primitive.Indices[i+k];var b=(int)primitive.Indices[i+(k+1)%3];
                if(a>b)(a,b)=(b,a);if(!unique.Add((a,b)))continue;
                var first=Capture(primitive,a);var second=Capture(primitive,b);
                var p=first.Skin(model);var q=second.Skin(model);var center=(p+q)*.5f;
                if(Math.Abs(center.X)<.12f||Math.Abs(center.X)>Math.Abs(elbow.X)+.04f||center.Y<shoulder.Y-.28f||center.Y>shoulder.Y+.09f)continue;
                var length=Vector3.Distance(p,q);
                if(length>.0015f&&length<.04f)candidates.Add(new(first,second,length));
            }
        }
        if(candidates.Count<100)throw new Exception($"{model.Name}: missing weighted shoulder surface");
        var stride=Math.Max(1,candidates.Count/2400);var edges=candidates.Where((_,i)=>i%stride==0).ToArray();
        float maximum=0;var rows=new List<object>();object? worstEdge=null;var all=new List<float>();var perEdge=new float[edges.Length];
        object Describe(Point point)=>new{joints=point.Joints.Select(j=>model.Nodes[j].Name).ToArray(),point.Weights,point.Positions};
        foreach(var (clip,motionIndex) in clips.Select((clip,index)=>(clip,index)))
        {
            float worst=0;
            for(var frame=0;frame<=12;frame++)
            {
                model.ResetPose();clip.Apply(model,frame/12d);model.UpdateWorld();
                foreach(var edge in edges)
                {
                    var length=Vector3.Distance(edge.A.Skin(model),edge.B.Skin(model));
                    if(!float.IsFinite(length))throw new Exception($"{model.Name}: non-finite shoulder in {clip.Id}");
                    var ratio=length/edge.Length;worst=Math.Max(worst,ratio);all.Add(ratio);var ei=Array.IndexOf(edges,edge);perEdge[ei]=Math.Max(perEdge[ei],ratio);
                    if(ratio>maximum){maximum=ratio;worstEdge=new{motion=clip.Id,motionIndex,phase=frame/12d,restLength=edge.Length,posedLength=length,a=Describe(edge.A),b=Describe(edge.B),posedA=edge.A.Skin(model),posedB=edge.B.Skin(model)};}
                }
            }
            maximum=Math.Max(maximum,worst);rows.Add(new{motion=clip.Id,motionIndex,maxEdgeStretch=worst});
        }
        var result=new{sampleEdges=edges.Length,motionCount=clips.Length,framesPerMotion=13,maxEdgeStretch=maximum,motions=rows,worstEdge};
        File.WriteAllText(Path.Combine(folder,model.Name+"-shoulders.json"),JsonSerializer.Serialize(result,Json.Options));
        all.Sort();float Q(double q)=>all[(int)Math.Min(all.Count-1,q*all.Count)];var pe=perEdge.OrderBy(x=>x).ToArray();
        Console.WriteLine($"  Shoulders: {edges.Length} surface edges across {clips.Length} motions, maximum stretch {maximum:F2}x; samples p50 {Q(.5):F2} p99 {Q(.99):F2} p99.9 {Q(.999):F2}; edges whose worst exceeds 2x {pe.Count(x=>x>2)}, 3x {pe.Count(x=>x>3)}, 4x {pe.Count(x=>x>4)}");
        if(maximum>6)throw new Exception($"{model.Name}: shoulder surface stretches {maximum:F2}x");
        model.ResetPose();model.UpdateWorld();
    }
}
