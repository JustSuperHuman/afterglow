using System.Numerics;
using SharpGLTF.Schema2;

namespace Afterglow.Core.Models;

public static class ContentImporter
{
    public static async Task<string> ConvertAsync(string path,string folder,CancellationToken cancellation=default)
    {
        if(new FileInfo(path).Length>600L*1024*1024)throw new InvalidDataException("Choose a model under 600 MB.");Directory.CreateDirectory(folder);var name=string.Concat(Path.GetFileNameWithoutExtension(path).Select(c=>Path.GetInvalidFileNameChars().Contains(c)?'_':c));var destination=Path.Combine(folder,name+"-"+Guid.NewGuid().ToString("N")[..8]+".glb");
        try
        {
            await Task.Run(()=>
            {
                cancellation.ThrowIfCancellationRequested();var extension=Path.GetExtension(path).ToLowerInvariant();
                if(extension==".glb")File.Copy(path,destination);
                else if(extension==".gltf")ModelRoot.Load(path,new ReadSettings{Validation=SharpGLTF.Validation.ValidationMode.TryFix}).SaveGLB(destination);
                else if(extension==".fbx")
                {
                    using var converter=new Assimp.AssimpContext();var scene=converter.ImportFile(path,Assimp.PostProcessSteps.Triangulate|Assimp.PostProcessSteps.GenerateSmoothNormals|Assimp.PostProcessSteps.CalculateTangentSpace|Assimp.PostProcessSteps.LimitBoneWeights|Assimp.PostProcessSteps.EmbedTextures);
                    if(!converter.ExportFile(scene,destination,"glb2"))throw new InvalidDataException("The FBX could not be converted to a skinned model.");
                }
                else throw new InvalidDataException("Choose a GLB, glTF or FBX file.");cancellation.ThrowIfCancellationRequested();
            },cancellation);return destination;
        }
        catch{if(File.Exists(destination))File.Delete(destination);throw;}
    }
    public static MotionLibrary.Entry[] ReadMotions(string path)
    {
        var model=ModelRoot.Load(path,new ReadSettings{Validation=SharpGLTF.Validation.ValidationMode.TryFix});var rig=model.LogicalNodes.Select(n=>
        {
            var q=MotionLibrary.Rotation(n.WorldMatrix);var parent=n.VisualParent==null?Quaternion.Identity:MotionLibrary.Rotation(n.VisualParent.WorldMatrix);var p=n.LocalTransform.Translation;var r=n.LocalTransform.Rotation;
            return new MotionLibrary.Bone{Name=n.Name??"node"+n.LogicalIndex,Key=CharacterModel.Canonical(n.Name??"node"+n.LogicalIndex),Position=[p.X,p.Y,p.Z],Rotation=[r.X,r.Y,r.Z,r.W],World=[q.X,q.Y,q.Z,q.W],Parent=[parent.X,parent.Y,parent.Z,parent.W]};
        }).ToArray();
        return model.LogicalAnimations.Where(a=>a.Duration>0&&!System.Text.RegularExpressions.Regex.IsMatch(a.Name??"","t.?pose",System.Text.RegularExpressions.RegexOptions.IgnoreCase)).Select(a=>new MotionLibrary.Entry{Id=a.Name??"Imported dance",Label=a.Name??"Imported dance",Rig=rig,Clip=new(){Name=a.Name??"Imported dance",Duration=a.Duration,Tracks=SampleTracks(a)}}).ToArray();
    }
    internal static MotionLibrary.Track[] SampleTracks(SharpGLTF.Schema2.Animation animation)
    {
        var result=new List<MotionLibrary.Track>();var count=(int)Math.Ceiling(animation.Duration*60)+1;var times=Enumerable.Range(0,count).Select(i=>Math.Min(i/60f,animation.Duration)).Distinct().ToArray();
        foreach(var channel in animation.Channels)
        {
            if(channel.TargetNode==null)continue;var name=channel.TargetNode.Name??"node"+channel.TargetNode.LogicalIndex;
            if(channel.TargetNodePath==PropertyPath.rotation){var sampler=channel.GetRotationSampler().CreateCurveSampler(true);result.Add(new(){Name=name+".quaternion",Type="quaternion",Times=times,Values=times.SelectMany(t=>{var q=sampler.GetPoint(t);return new[]{q.X,q.Y,q.Z,q.W};}).ToArray()});}
            else if(channel.TargetNodePath==PropertyPath.translation){var sampler=channel.GetTranslationSampler().CreateCurveSampler(true);result.Add(new(){Name=name+".position",Type="vector",Times=times,Values=times.SelectMany(t=>{var p=sampler.GetPoint(t);return new[]{p.X,p.Y,p.Z};}).ToArray()});}
        }
        return result.ToArray();
    }
    internal static RetargetedClip[] Embedded(ModelRoot source,CharacterModel model)
    {
        var names=model.Nodes.Select((n,i)=>(n.Name,Index:i)).GroupBy(n=>n.Name).ToDictionary(g=>g.Key,g=>g.First().Index);
        return source.LogicalAnimations.Where(a=>a.Duration>0&&!System.Text.RegularExpressions.Regex.IsMatch(a.Name??"","t.?pose",System.Text.RegularExpressions.RegexOptions.IgnoreCase)).Select(a=>
        {
            var tracks=new List<PoseTrack>();foreach(var t in SampleTracks(a))
            {
                var split=t.Name.LastIndexOf('.');if(!names.TryGetValue(t.Name[..split],out var index))continue;var rotation=t.Type=="quaternion";
                if(!rotation&&CharacterModel.Canonical(model.Nodes[index].Name)=="hips")
                {
                    var parent=model.Nodes[index].Parent;var q=parent<0?Quaternion.Identity:MotionLibrary.Rotation(model.Nodes[parent].World);var up=Vector3.Transform(Vector3.UnitY,Quaternion.Inverse(q));var origin=MotionLibrary.V(t.Values);
                    for(var i=0;i<t.Values.Length;i+=3){var v=origin+up*Vector3.Dot(MotionLibrary.V(t.Values,i)-origin,up);t.Values[i]=v.X;t.Values[i+1]=v.Y;t.Values[i+2]=v.Z;}
                }
                tracks.Add(new(index,rotation,t.Times,t.Values));
            }
            return new RetargetedClip(a.Name??"Original animation",a.Duration,tracks.ToArray());
        }).ToArray();
    }
}
