using System.Numerics;
using System.Text.Json;
using Afterglow.Core;
using Afterglow.Core.Animation;
using Afterglow.Core.Models;

internal static class ColorAnatomyChecks
{
    public static CharacterModel Source(MotionLibrary.Entry entry)
    {
        var model=new CharacterModel();
        var bones=entry.Rig.GroupBy(b=>b.Key).Select(g=>g.First()).ToArray();
        model.Rig=bones.Select((b,i)=>(b.Key,i)).ToDictionary(x=>x.Key,x=>x.i);
        string? Parent(string key)
        {
            if(key=="spine")return "hips";if(key=="spine1")return "spine";if(key=="spine2")return "spine1";
            if(key=="neck")return "spine2";if(key=="head")return "neck";
            foreach(var side in new[]{"left","right"})if(key.StartsWith(side))
            {
                var part=key[side.Length..];
                var body=part switch{"shoulder"=>"spine2","arm"=>side+"shoulder","forearm"=>side+"arm","hand"=>side+"forearm",
                    "upleg"=>"hips","leg"=>side+"upleg","foot"=>side+"leg","toebase"=>side+"foot",_=>null};
                if(body!=null)return body;
                if(part.StartsWith("hand")&&char.IsDigit(part[^1]))return part[^1]=='1'?side+"hand":key[..^1]+(char)(part[^1]-1);
            }
            return null;
        }
        model.Nodes=bones.Select(b=>
        {
            var parent=Parent(b.Key);var index=parent!=null&&model.Rig.TryGetValue(parent,out var p)?p:-1;
            var world=MotionLibrary.Q(b.World);
            var local=index<0?world:Quaternion.Inverse(MotionLibrary.Q(bones[index].World))*world;
            return new ModelNode{Name=b.Name,Parent=index,Position=MotionLibrary.V(b.Position),RestPosition=MotionLibrary.V(b.Position),
                Rotation=local,RestRotation=local,RestWorldRotation=world};
        }).ToArray();
        model.UpdateWorld();return model;
    }
    private static Vector3 Point(CharacterModel model,string key)=>model.Nodes[model.Rig[key]].World.Translation;
    private static float Angle(Vector3 a,Vector3 b)=>MathF.Acos(Math.Clamp(Vector3.Dot(Vector3.Normalize(a),Vector3.Normalize(b)),-1,1))*180/MathF.PI;
    private static float Wrist(CharacterModel model,string side)=>Angle(Point(model,side+"hand")-Point(model,side+"forearm"),Point(model,side+"handmiddle1")-Point(model,side+"hand"));
    private static float Curl(CharacterModel model,string side,string finger)=>Angle(Point(model,side+"hand"+finger+"2")-Point(model,side+"hand"+finger+"1"),Point(model,side+"hand"+finger+"3")-Point(model,side+"hand"+finger+"2"));

    public static object Verify(CharacterModel model,MotionLibrary library,RetargetedClip[] clips,StudioSettings settings,string folder)
    {
        model.ResetPose();model.UpdateWorld();
        foreach(var side in new[]{"left","right"})
        {
            if(Wrist(model,side)>1)throw new Exception($"{model.Name}: neutral {side} wrist bends {Wrist(model,side)} degrees");
            foreach(var finger in new[]{"index","middle","ring","pinky"})
                if(Curl(model,side,finger)>2)throw new Exception($"{model.Name}: neutral {side} {finger} bends {Curl(model,side,finger)} degrees");
        }
        var motionResults=new List<object>();
        float maxWrist=0,maxCurl=0;
        for(var i=0;i<clips.Length;i++)
        {
            var source=Source(library.Entries[i]);var original=MotionLibrary.Retarget(library.Entries[i],source);
            float wrist=0,curl=0;
            for(var frame=0;frame<=24;frame++)
            {
                var time=clips[i].Duration*frame/24;
                model.ResetPose();source.ResetPose();
                foreach(var track in clips[i].Tracks)if(track.IsRotation)model.Nodes[track.Node].Rotation=track.Rotation(time);else model.Nodes[track.Node].Position=track.Position(time);
                foreach(var track in original.Tracks)if(track.IsRotation)source.Nodes[track.Node].Rotation=track.Rotation(time);else source.Nodes[track.Node].Position=track.Position(time);
                model.UpdateWorld();source.UpdateWorld();
                foreach(var side in new[]{"left","right"})
                {
                    wrist=Math.Max(wrist,Math.Abs(Wrist(model,side)-Wrist(source,side)));
                    foreach(var finger in new[]{"index","middle","ring","pinky"})curl=Math.Max(curl,Math.Abs(Curl(model,side,finger)-Curl(source,side,finger)));
                }
            }
            maxWrist=Math.Max(maxWrist,wrist);maxCurl=Math.Max(maxCurl,curl);
            motionResults.Add(new{motion=library.Entries[i].Clip.Name,wrist,curl});
        }
        Console.WriteLine($"  Anatomy: maximum wrist bend difference {maxWrist:F2}°, finger curl difference {maxCurl:F2}° across all motions");
        model.ResetPose();model.UpdateWorld();
        var director=new Choreographer(model,clips,Catalog.Load().Motions);director.Plan(null,settings);
        float penetration=0,maxGap=0;var planted=0;var worst="";var floorSamples=new List<object>();
        for(var frame=0;frame<600;frame++)
        {
            var time=frame/30d;director.Update(time,null,settings);
            var transform=model.Transform(director.Position,director.Facing);
            var sole=director.Soles.Select(s=>s.Minimum(model,transform)).ToArray();
            penetration=Math.Max(penetration,-sole.Min());
            if(director.FootPlantWeights.Max()>.6)
            {
                planted++;if(sole.Min()>maxGap){maxGap=sole.Min();worst=$"{time:F2}s soles {sole[0]*1000:F1}/{sole[1]*1000:F1} mm, plant weights {director.FootPlantWeights[0]:F2}/{director.FootPlantWeights[1]:F2}";}
            }
            if(frame%15==0)floorSamples.Add(new{time,sole,weights=director.FootPlantWeights.ToArray()});
        }
        var result=new{maxWrist,maxCurl,penetration,maxGap,planted,motions=motionResults,floorSamples};
        Directory.CreateDirectory(folder);File.WriteAllText(Path.Combine(folder,model.Name+"-anatomy.json"),JsonSerializer.Serialize(result,Json.Options));
        Console.WriteLine($"  Soles: penetration={penetration:F5}, stance gap={maxGap:F5}, {planted} stance samples; widest at {worst}");
        if(maxWrist>10||maxCurl>8)ColorDancerChecks.Fail($"{model.Name}: hand motion diverges from the reference mocap ({maxWrist:F2}/{maxCurl:F2}°)");
        if(penetration>.0005||maxGap>.012||planted<20)ColorDancerChecks.Fail($"{model.Name}: foot contacts failed ({penetration}/{maxGap}, {planted} stances)");
        return result;
    }
}
