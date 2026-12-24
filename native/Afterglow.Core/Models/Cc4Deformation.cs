using System.Numerics;

namespace Afterglow.Core.Models;

/// <summary>Preserves CC4's authored joint-volume, wrist-twist and shoulder-twist skinning.</summary>
/// <remarks>CC4 weights the upper arm's skin to its twist joints, not to the upper arm itself: the shoulder-side
/// twist joint follows the arm's swing without its roll, the elbow-side joint takes half the roll. A model can set
/// its own two shares of the roll (rig extras <c>afterglow_upperarm_twist</c>, shoulder end first).</remarks>
public sealed class Cc4Deformation
{
    private sealed record Share(int Node,int First,int Second,float Weight);
    private sealed record Twist(int Node,int Forearm,int Hand,float Weight);
    private sealed record Roll(int Node,int Arm,int Shoulder,int Elbow,float Weight);
    private readonly Share[] shares;
    private readonly Twist[] twists;
    private readonly Roll[] rolls;
    private readonly Dictionary<int,Roll> rollByNode;
    private readonly Quaternion[] rest;
    private readonly Dictionary<int,Share> shareByNode;
    private readonly Dictionary<int,Twist> twistByNode;
    private readonly Dictionary<int,(int Limb, Vector3 Offset)> pivots = new();

    public Cc4Deformation(CharacterModel model, float[]? upperarmTwist = null)
    {
        var rollShare = upperarmTwist is { Length: 2 } ? upperarmTwist.Select(v => Math.Clamp(v, 0, 1)).ToArray() : [0f, .5f];
        rest=model.Nodes.Select(n=>Rotation(n.World)).ToArray();
        var a=new List<Share>();var b=new List<Twist>();var c=new List<Roll>();
        int Node(string name)=>Array.FindIndex(model.Nodes,n=>n.Name==name);
        void RememberPivot(int i, int limb)
        {
            if (i >= 0 && Matrix4x4.Invert(model.Nodes[limb].World, out var inverse))
                pivots[i] = (limb, Vector3.Transform(model.Nodes[i].World.Translation, inverse));
        }
        foreach(var (cc,side) in new[]{("L","left"),("R","right")})
        {
            foreach(var (helper,first,second) in new[]{("Elbow","arm","forearm"),("Knee","upleg","leg"),("ToeBase","foot","toebase")})
            {
                var index=Node($"CC_Base_{cc}_{helper}ShareBone");
                if(index>=0)a.Add(new(index,model.Rig[side+first],model.Rig[side+second],.5f));
            }
            for(var i=1;i<=2;i++)
            {
                var index=Node($"CC_Base_{cc}_ForearmTwist0{i}");
                if (i == 2 && index >= 0) RememberPivot(index, model.Rig[side+"forearm"]);
                if(index>=0)b.Add(new(index,model.Rig[side+"forearm"],model.Rig[side+"hand"],i/3f));
            }
            for(var i=1;i<=2;i++)
            {
                var index=Node($"CC_Base_{cc}_UpperarmTwist0{i}");
                if (i == 2 && index >= 0) RememberPivot(index, model.Rig[side+"arm"]);
                if(index>=0&&model.Rig.ContainsKey(side+"shoulder"))c.Add(new(index,model.Rig[side+"arm"],model.Rig[side+"shoulder"],model.Rig[side+"forearm"],rollShare[i-1]));
            }
        }
        shares=a.ToArray();twists=b.ToArray();rolls=c.ToArray();rollByNode=rolls.ToDictionary(r=>r.Node);
        shareByNode=shares.ToDictionary(s=>s.Node);twistByNode=twists.ToDictionary(t=>t.Node);
    }

    public void Apply(CharacterModel model,int[] order)
    {
        Quaternion Delta(int node)=>Quaternion.Normalize(Rotation(model.Nodes[node].World)*Quaternion.Inverse(rest[node]));
        // Canonical body joints have no corrective parents. Their world poses
        // are already available; resolve helpers in parent-before-child order.
        foreach(var i in order)
        {
            var node=model.Nodes[i];Quaternion? desired=null;
            if(shareByNode.TryGetValue(i,out var share))
                desired=Quaternion.Slerp(Delta(share.First),Delta(share.Second),share.Weight)*rest[i];
            if(twistByNode.TryGetValue(i,out var twist))
            {
                var armDelta=Delta(twist.Forearm);var handDelta=Delta(twist.Hand);
                var axis=Vector3.Normalize(model.Nodes[twist.Hand].World.Translation-model.Nodes[twist.Forearm].World.Translation);
                var relative=Quaternion.Normalize(handDelta*Quaternion.Inverse(armDelta));
                var projected=axis*Vector3.Dot(new(relative.X,relative.Y,relative.Z),axis);
                var rotation=new Quaternion(projected,relative.W);
                rotation=rotation.LengthSquared()>1e-10f?Quaternion.Normalize(rotation):Quaternion.Identity;
                desired=Quaternion.Slerp(Quaternion.Identity,rotation,twist.Weight)*armDelta*rest[i];
            }
            if(rollByNode.TryGetValue(i,out var roll))
            {
                var shoulderDelta=Delta(roll.Shoulder);
                var relative=Quaternion.Normalize(Delta(roll.Arm)*Quaternion.Inverse(shoulderDelta));
                var axis=Vector3.Normalize(model.Nodes[roll.Elbow].World.Translation-model.Nodes[roll.Arm].World.Translation);
                var projected=axis*Vector3.Dot(new(relative.X,relative.Y,relative.Z),axis);
                var rollTwist=new Quaternion(projected,relative.W);
                rollTwist=rollTwist.LengthSquared()>1e-10f?Quaternion.Normalize(rollTwist):Quaternion.Identity;
                var swing=Quaternion.Normalize(Quaternion.Inverse(rollTwist)*relative);
                desired=Quaternion.Slerp(Quaternion.Identity,rollTwist,roll.Weight)*swing*shoulderDelta*rest[i];
            }
            if(desired is{} world)
                node.Rotation=Quaternion.Normalize(Quaternion.Inverse(node.Parent>=0?Rotation(model.Nodes[node.Parent].World):Quaternion.Identity)*world);
            node.World=Matrix4x4.CreateScale(node.Scale)*Matrix4x4.CreateFromQuaternion(node.Rotation)*Matrix4x4.CreateTranslation(node.Position);
            if(node.Parent>=0)node.World*=model.Nodes[node.Parent].World;
            // A nested twist helper changes orientation, but its pivot must
            // follow the limb, without orbiting the first helper's axis.
            if (pivots.TryGetValue(i,out var pivot))
                node.World.Translation = Vector3.Transform(pivot.Offset, model.Nodes[pivot.Limb].World);
        }
    }
    private static Quaternion Rotation(Matrix4x4 matrix)=>MotionLibrary.Rotation(matrix);
}
