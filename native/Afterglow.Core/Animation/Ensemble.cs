using System.Numerics;
using Afterglow.Core.Models;
using static Afterglow.Core.Music.MathEx;

namespace Afterglow.Core.Animation;

public class ActorPose
{
    public required CharacterModel Model;
    public Vector3 Position;
    public float Turn;
    public bool Visible=true;
    public Matrix4x4 Placement=Matrix4x4.Identity;
    public Matrix4x4 Transform=>Model.Transform(Position,Turn)*Placement;
}
public static class Ensemble
{
    public static (double Together,double Finale,double Progress) Cue(double time,double duration,double drop,double period)
    {
        var start=Math.Max(drop+8*period,duration-Math.Min(6,12*period));var finale=duration-start>=2?Ease((time-start)/((duration-start)*.38)):0;var progress=finale>0?Clamp((time-start)/(duration-start)):0;double together=0;
        for(int beat=8,phrase=0;drop+(beat+16)*period<start;beat+=new[]{40,56,32}[phrase++%3]){var count=(time-drop)/period-beat;together=Math.Max(together,Ease(count/6)*Ease((16-count)/6));}
        return(together*(1-finale),finale,progress);
    }
    private static Vector3 Point(ActorPose actor,int node)=>Vector3.Transform(actor.Model.Nodes[node].World.Translation,actor.Transform);
    private static void Reach(ActorPose actor,string side,Vector3 goal)
    {
        var rig=actor.Model.Rig;if(!rig.TryGetValue(side+"arm",out var upper)||!rig.TryGetValue(side+"forearm",out var lower)||!rig.TryGetValue(side+"hand",out var hand))return;
        Matrix4x4.Invert(actor.Transform,out var inverse);goal=Vector3.Transform(goal,inverse);var model=actor.Model;var a=model.Nodes[upper].World.Translation;var b=model.Nodes[lower].World.Translation;var c=model.Nodes[hand].World.Translation;var l1=Vector3.Distance(a,b);var l2=Vector3.Distance(b,c);var direction=goal-a;
        if(Math.Min(l1,l2)<.001||direction.LengthSquared()<1e-10)return;var d=Math.Clamp(direction.Length(),Math.Abs(l1-l2)+.001f,l1+l2-.001f);direction=Vector3.Normalize(direction);
        var pole=Vector3.TransformNormal(new(0,-1,.4f),inverse);pole-=direction*Vector3.Dot(pole,direction);pole=Vector3.Normalize(pole);var along=(l1*l1-l2*l2+d*d)/(2*d);var elbow=a+direction*along+pole*MathF.Sqrt(Math.Max(0,l1*l1-along*along));
        Choreographer.RotateBone(model,upper,b-a,elbow-a);b=model.Nodes[lower].World.Translation;c=model.Nodes[hand].World.Translation;Choreographer.RotateBone(model,lower,c-b,goal-b);
    }
    public static void Settle(ActorPose actor,double amount)
    {
        var weight=(float)amount;foreach(var index in actor.Model.Rig.Values){var n=actor.Model.Nodes[index];n.Rotation=Quaternion.Slerp(n.Rotation,n.RestRotation,weight);n.Position=Vector3.Lerp(n.Position,n.RestPosition,weight);}actor.Turn*=1-weight;actor.Position.Y*=1-weight;actor.Model.UpdateWorld();
        foreach(var side in new[]{"left","right"})if(actor.Model.Rig.TryGetValue(side+"arm",out var arm)&&actor.Model.Rig.TryGetValue(side+"hand",out var hand)){var target=Point(actor,arm)+new Vector3(side=="left"?.16f:-.16f,-.55f,.06f);Reach(actor,side,Vector3.Lerp(Point(actor,hand),target,weight));}
    }
    private static Quaternion Basis(Vector3 x,Vector3 y,Vector3 z)=>Quaternion.CreateFromRotationMatrix(new(x.X,x.Y,x.Z,0,y.X,y.Y,y.Z,0,z.X,z.Y,z.Z,0,0,0,0,1));
    private static void HighFive(ActorPose actor,string side,Vector3 contact,float normal,double weight)
    {
        var rig=actor.Model.Rig;var model=actor.Model;if(!rig.TryGetValue(side+"hand",out var hand)||!rig.TryGetValue(side+"handmiddle1",out var middle)||!rig.TryGetValue(side+"handindex1",out var index)||!rig.TryGetValue(side+"handpinky1",out var pinky))return;
        var handWorld=model.Nodes[hand].World*actor.Transform;Matrix4x4.Invert(handWorld,out var inverse);var up=Vector3.Transform(Point(actor,middle),inverse);var span=Vector3.Transform(Point(actor,pinky),inverse)-Vector3.Transform(Point(actor,index),inverse);if(up.LengthSquared()<1e-10||span.LengthSquared()<1e-10)return;
        var depth=Vector3.Normalize(Vector3.Cross(span,up));var across=Vector3.Normalize(Vector3.Cross(up,depth));var basis=Basis(across,Vector3.Normalize(up),depth);var targetRotation=Basis(new(0,0,-normal),Vector3.UnitY,new(normal,0,0))*Quaternion.Inverse(basis);Matrix4x4.Decompose(handWorld,out var scale,out _,out _);
        var target=contact+new Vector3(-normal*.012f,0,0)-Vector3.Transform(up*.55f*scale,targetRotation);Reach(actor,side,Vector3.Lerp(Point(actor,hand),target,(float)weight));
        var node=model.Nodes[hand];var parent=(node.Parent>=0?model.Nodes[node.Parent].World:Matrix4x4.Identity)*actor.Transform;node.Rotation=Quaternion.Slerp(node.Rotation,Quaternion.Inverse(MotionLibrary.Rotation(parent))*targetRotation,(float)weight);model.UpdateWorld();
    }
    public static void FinalePair(ActorPose lead,ActorPose backup,int sign,double progress)
    {
        var leadSide=sign<0?"right":"left";var backupSide=sign<0?"left":"right";if(!backup.Model.Rig.ContainsKey(backupSide+"handmiddle1"))backupSide=backupSide=="left"?"right":"left";
        if(!lead.Model.Rig.TryGetValue(leadSide+"arm",out var a)||!backup.Model.Rig.TryGetValue(backupSide+"arm",out var b))return;var shoulderA=Point(lead,a);var shoulderB=Point(backup,b);var contact=Vector3.Lerp(shoulderA,shoulderB,.5f)+new Vector3(0,.27f,.12f);
        float ReachLength(ActorPose actor,string side){if(!actor.Model.Rig.TryGetValue(side+"arm",out var arm)||!actor.Model.Rig.TryGetValue(side+"forearm",out var forearm)||!actor.Model.Rig.TryGetValue(side+"hand",out var hand))return 0;return Vector3.Distance(Point(actor,arm),Point(actor,forearm))+Vector3.Distance(Point(actor,forearm),Point(actor,hand));}
        var reaches=new[]{(shoulderA,ReachLength(lead,leadSide)*.93f),(shoulderB,ReachLength(backup,backupSide)*.93f)};for(var i=0;i<12;i++)foreach(var (shoulder,radius) in reaches){var delta=contact-shoulder;if(delta.Length()>radius)delta=Vector3.Normalize(delta)*radius;contact=shoulder+delta;}
        var lift=Ease((progress-.3)/.32);var clap=Ease((progress-.76)/.2);HighFive(lead,leadSide,contact+new Vector3((float)(-sign*.18*(1-clap)),0,0),sign,lift);HighFive(backup,backupSide,contact+new Vector3((float)(sign*.18*(1-clap)),0,0),-sign,lift);
    }
}
