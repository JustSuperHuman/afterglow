using System.Numerics;
using System.Runtime.InteropServices;
using System.Text.RegularExpressions;
using SharpGLTF.Schema2;

namespace Afterglow.Core.Models;

[StructLayout(LayoutKind.Sequential)]
public struct ModelVertex
{
    public Vector3 Position;
    public Vector3 Normal;
    public Vector2 UV;
    public Vector4 Joints;
    public Vector4 Weights;
    public Vector4 Tangent;
    /// <summary>Dual-quaternion share of the skinning (0 = linear blend), e.g. over a rebuilt shoulder girdle.</summary>
    public float DualQuaternion;
}
public sealed class ModelNode
{
    public string Name = "";
    public int Parent = -1;
    public Vector3 Position, RestPosition;
    public Vector3 Scale = Vector3.One;
    public Quaternion Rotation = Quaternion.Identity, RestRotation = Quaternion.Identity, RestWorldRotation = Quaternion.Identity;
    public Matrix4x4 World;
    public string[] MorphNames = [];
    public float[] MorphWeights = [], RestMorphWeights = [];
}
[StructLayout(LayoutKind.Sequential)]
public struct MorphVertex
{
    public Vector3 Position, Normal;
}
public sealed class ModelPrimitive
{
    public ModelVertex[] Vertices = [];
    public uint[] Indices = [];
    public int Node;
    public int[] Joints = [];
    public Matrix4x4[] InverseBind = [];
    public MorphVertex[][] MorphTargets = [];
    public byte[]? BaseTexture, NormalTexture, MetalTexture, EmissiveTexture,OcclusionTexture;
    public Vector4 Color = Vector4.One;
    public Vector3 Emissive;
    public float Metallic, Roughness = 1, AlphaCutoff = .5f;
    public float NormalScale = 1, SpecularFactor = 1, RoughnessFloor;
    public bool DoubleSided;
    public bool CelShaded, CelUnlit;
    public bool CastShadow=true,ReceiveShadow=true;
    public string Alpha = "OPAQUE";
}
public sealed class CharacterModel
{
    public const int MaxMorphTargets = 256;
    public string Name = "";
    public ModelNode[] Nodes = [];
    public ModelPrimitive[] Primitives = [];
    public Dictionary<string, int> Rig = [];
    public float Scale = 1;
    public Vector3 Center;
    public Vector3 Min, Max;
    public RetargetedClip[] Animations=[];
    public Cc4Deformation? Deformation;
    public SegmentPose? Segments;
    // True only for sampled motion. Direct joint posing keeps authored joint angles.
    internal bool RetargetedPose { get; set; }
    public bool CounterClockwise;
    public ArmPoseCorrectives? ArmCorrectives;
    private int[]? worldOrder;
    public static string Canonical(string value) => Regex.Replace(Regex.Replace(value, "^mixamorig[0-9]*[:_]?", "", RegexOptions.IgnoreCase), "[^a-zA-Z0-9]", "").ToLowerInvariant();

    public static CharacterModel Load(string path)
    {
        var source = ModelRoot.Load(path, new ReadSettings { Validation = SharpGLTF.Validation.ValidationMode.TryFix });
        var model = new CharacterModel { Name = Path.GetFileNameWithoutExtension(path) };
        model.CounterClockwise = source.LogicalNodes.Any(n => n.Extras is System.Text.Json.Nodes.JsonObject extras
            && extras["afterglow_front_face"]?.ToString() == "ccw");
        model.Nodes = source.LogicalNodes.Select(n => new ModelNode { Name = n.Name ?? "node" + n.LogicalIndex, Parent = n.VisualParent?.LogicalIndex ?? -1, Position = n.LocalTransform.Translation, RestPosition = n.LocalTransform.Translation, Rotation = n.LocalTransform.Rotation, RestRotation = n.LocalTransform.Rotation, Scale = n.LocalTransform.Scale }).ToArray();
        foreach (var node in source.LogicalNodes.Where(n => n.Mesh != null))
        {
            var count = node.Mesh.Primitives.Max(p => p.MorphTargetsCount);
            if (count > MaxMorphTargets) throw new InvalidDataException($"This character exceeds the {MaxMorphTargets}-shape facial rendering limit.");
            var names = node.Mesh.Extras?["targetNames"] as System.Text.Json.Nodes.JsonArray;
            var target = model.Nodes[node.LogicalIndex];
            target.MorphNames = Enumerable.Range(0, count).Select(i => names != null && i < names.Count ? names[i]?.GetValue<string>() ?? "shape" + i : "shape" + i).ToArray();
            target.RestMorphWeights = Enumerable.Range(0, count).Select(i => i < node.MorphWeights.Count ? node.MorphWeights[i] : 0).ToArray();
            target.MorphWeights = (float[])target.RestMorphWeights.Clone();
        }
        model.UpdateWorld();
        foreach (var node in source.LogicalNodes.Where(n => n.IsSkinJoint))
        {
            model.Rig[Canonical(node.Name ?? "")] = node.LogicalIndex;
            Matrix4x4.Decompose(model.Nodes[node.LogicalIndex].World, out _, out model.Nodes[node.LogicalIndex].RestWorldRotation, out _);
        }
        var primitives = new List<ModelPrimitive>();
        var min = new Vector3(float.PositiveInfinity); var max = new Vector3(float.NegativeInfinity);
        foreach (var node in source.LogicalNodes.Where(n => n.Mesh != null))
        foreach (var mesh in node.Mesh.Primitives)
        {
            if(Ancestors(node).Any(n=>n.Name?.Contains("weapons",StringComparison.OrdinalIgnoreCase)==true))continue;
            var positions = mesh.GetVertexAccessor("POSITION").AsVector3Array();
            var normals = mesh.GetVertexAccessor("NORMAL")?.AsVector3Array();
            var colorCoordinates = mesh.Material?.FindChannel("BaseColor")?.TextureCoordinate ?? 0;
            var uv = mesh.GetVertexAccessor($"TEXCOORD_{colorCoordinates}")?.AsVector2Array();
            var joints = mesh.GetVertexAccessor("JOINTS_0")?.AsVector4Array();
            var weights = mesh.GetVertexAccessor("WEIGHTS_0")?.AsVector4Array();
            var tangents = mesh.GetVertexAccessor("TANGENT")?.AsVector4Array();
            var dualQuaternion = mesh.GetVertexAccessor("_DQS")?.AsScalarArray();
            var primitive = new ModelPrimitive { Node = node.LogicalIndex, Vertices = new ModelVertex[positions.Count], Indices = mesh.GetTriangleIndices().SelectMany(t => new[] { (uint)t.A, (uint)t.B, (uint)t.C }).ToArray() };
            for (var i = 0; i < positions.Count; i++)
            {
                primitive.Vertices[i] = new() { Position = positions[i], Normal = normals?[i] ?? Vector3.UnitY, UV = uv?[i] ?? Vector2.Zero, Joints = joints?[i] ?? Vector4.Zero, Weights = weights?[i] ?? new Vector4(1, 0, 0, 0), Tangent = tangents?[i] ?? new Vector4(1, 0, 0, 1), DualQuaternion = dualQuaternion != null ? Math.Clamp(dualQuaternion[i], 0, 1) : 0 };
            }
            // glTF gives every material the same number of targets, including empty
            // channels (e.g. elbow controls on the face). Share their immutable zero
            // buffer and retain the original target indices for CPU skinning.
            // Reading a sparse target is slow per point, so targets are read side by side.
            MorphVertex[]? emptyTarget = null;
            primitive.MorphTargets = Enumerable.Range(0, mesh.MorphTargetsCount).AsParallel().AsOrdered().WithDegreeOfParallelism(Math.Clamp(Environment.ProcessorCount / 2, 1, 16)).Select(index =>
            {
                var attributes = mesh.GetMorphTargetAccessors(index);
                var p = attributes.GetValueOrDefault("POSITION")?.AsVector3Array();
                var n = attributes.GetValueOrDefault("NORMAL")?.AsVector3Array();
                MorphVertex[]? values = null;
                for (int i = 0; i < positions.Count; i++)
                {
                    var position = p?[i] ?? Vector3.Zero;
                    var normal = n?[i] ?? Vector3.Zero;
                    if (position == Vector3.Zero && normal == Vector3.Zero) continue;
                    values ??= new MorphVertex[positions.Count];
                    values[i] = new MorphVertex { Position = position, Normal = normal };
                }
                return values;
            }).ToArray().Select(values => values ?? (emptyTarget ??= new MorphVertex[positions.Count])).ToArray();
            if (node.Skin != null)
            {
                var bindings = Enumerable.Range(0, node.Skin.JointsCount).Select(node.Skin.GetJoint).ToArray();
                primitive.Joints = bindings.Select(b => b.Item1.LogicalIndex).ToArray(); primitive.InverseBind = bindings.Select(b => b.Item2).ToArray();
                if (primitive.Joints.Length > 1024) throw new InvalidDataException("This character exceeds the 1024-joint rendering limit.");
            }
            // A skinned mesh's stored vertices can use a different bind space from
            // its node. Measure the actual bind pose, as the GPU renders it.
            var bind=primitive.Joints.Select((joint,i)=>primitive.InverseBind[i]*model.Nodes[joint].World).ToArray();
            foreach(var v in primitive.Vertices)
            {
                var p=bind.Length==0?Vector3.Transform(v.Position,node.WorldMatrix):
                    Vector3.Transform(v.Position,bind[(int)v.Joints.X])*v.Weights.X+Vector3.Transform(v.Position,bind[(int)v.Joints.Y])*v.Weights.Y+
                    Vector3.Transform(v.Position,bind[(int)v.Joints.Z])*v.Weights.Z+Vector3.Transform(v.Position,bind[(int)v.Joints.W])*v.Weights.W;
                min=Vector3.Min(min,p);max=Vector3.Max(max,p);
            }
            if (mesh.Material is { } material)
            {
                var color = material.FindChannel("BaseColor");
                primitive.Color = color?.Parameter ?? Vector4.One;
                primitive.BaseTexture = color?.Texture?.PrimaryImage?.Content.Content.ToArray();
                var normal = material.FindChannel("Normal");
                primitive.NormalTexture = normal?.Texture?.PrimaryImage?.Content.Content.ToArray();
                primitive.NormalScale = normal?.Parameter.X ?? 1;
                primitive.SpecularFactor = material.FindChannel("SpecularFactor")?.Parameter.X ?? 1;
                var metal = material.FindChannel("MetallicRoughness");
                primitive.MetalTexture = metal?.Texture?.PrimaryImage?.Content.Content.ToArray();
                primitive.Metallic = metal?.Parameter.X ?? 0; primitive.Roughness = metal?.Parameter.Y ?? 1;
                var emissive = material.FindChannel("Emissive"); var e = emissive?.Parameter ?? Vector4.Zero;
                primitive.Emissive = new(e.X, e.Y, e.Z); primitive.EmissiveTexture = emissive?.Texture?.PrimaryImage?.Content.Content.ToArray();
                primitive.OcclusionTexture=material.FindChannel("Occlusion")?.Texture?.PrimaryImage?.Content.Content.ToArray();
                if(material.Extras?["afterglow_pbr"]?.GetValue<bool>()!=true){primitive.Metallic=.15f;primitive.Roughness=.52f;}
                primitive.CelShaded=material.Extras?["afterglow_toon"]?.GetValue<bool>()==true;
                primitive.CelUnlit=material.Extras?["afterglow_cel_unlit"]?.GetValue<bool>()==true;
                if(material.Extras?["afterglow_tint"] is System.Text.Json.Nodes.JsonArray tint&&tint.Count>=3)primitive.Color=new(tint[0]!.GetValue<float>(),tint[1]!.GetValue<float>(),tint[2]!.GetValue<float>(),primitive.Color.W);
                var surface=material.Extras?["afterglow_surface"]?.GetValue<string>();if(surface=="eye-shell")primitive.CastShadow=primitive.ReceiveShadow=false;else if(surface=="hair")primitive.ReceiveShadow=false;
                if(surface=="hair")primitive.RoughnessFloor=.5f;
                if(material.Extras?["afterglow_specular_strength"] is{} specular)primitive.SpecularFactor=Math.Clamp(specular.GetValue<float>(),0,1);
                primitive.DoubleSided = material.DoubleSided; primitive.Alpha = material.Alpha.ToString().ToUpperInvariant(); primitive.AlphaCutoff = material.AlphaCutoff;
            }
            primitives.Add(primitive);
        }
        if (primitives.Count == 0) throw new InvalidDataException("This file contains no renderable meshes.");
        model.Primitives = primitives.ToArray(); model.Min = min; model.Max = max;
        model.Scale = 2.5f / Math.Max(.001f, max.Y - min.Y); model.Center = new Vector3((min.X + max.X) / 2, min.Y, (min.Z + max.Z) / 2);
        model.Animations=ContentImporter.Embedded(source,model);
        if(source.LogicalNodes.FirstOrDefault(n=>n.Extras?["afterglow_anatomy"]?.GetValue<string>()=="cc4-dance-v2") is{} cc4)
        {
            model.Deformation=new(model,cc4.Extras?["afterglow_upperarm_twist"] is System.Text.Json.Nodes.JsonArray{Count:2} shares?shares.Select(v=>v!.GetValue<float>()).ToArray():null);
            if (cc4.Extras?["afterglow_segment_roll"]?.GetValue<string>() is { } settings)
                model.Segments = new(model, settings, source.LogicalNodes
                    .Select(n => n.Extras?["afterglow_pose_response"]?.GetValue<string>()).FirstOrDefault(s => s != null));
        }
        var rebuiltArms=source.LogicalNodes.FirstOrDefault(n=>n.Extras?["afterglow_reconstruction"]?.GetValue<string>()=="color-arms-up-v2");
        if(rebuiltArms!=null)model.ArmCorrectives=new(model,
            rebuiltArms.Extras?["afterglow_arm_raise_degrees_left"]?.GetValue<float>()??45,
            rebuiltArms.Extras?["afterglow_arm_raise_degrees_right"]?.GetValue<float>()??45);
        var keyedArms=source.LogicalNodes.Select(n=>n.Extras?["afterglow_arm_correctives"]?.GetValue<string>()).FirstOrDefault(v=>v!=null);
        var keyedBends=source.LogicalNodes.Select(n=>n.Extras?["afterglow_bend_correctives"]?.GetValue<string>()).FirstOrDefault(v=>v!=null);
        var bends=keyedBends!=null?System.Text.Json.Nodes.JsonNode.Parse(keyedBends) as System.Text.Json.Nodes.JsonArray:null;
        var keyedReach=source.LogicalNodes.Select(n=>n.Extras?["afterglow_reach_correctives"]?.GetValue<string>()).FirstOrDefault(v=>v!=null);
        var reach=keyedReach!=null?System.Text.Json.Nodes.JsonNode.Parse(keyedReach) as System.Text.Json.Nodes.JsonObject:null;
        if(keyedArms!=null&&System.Text.Json.Nodes.JsonNode.Parse(keyedArms) is System.Text.Json.Nodes.JsonObject keyed)model.ArmCorrectives=new(model,keyed,bends,reach);
        else if(bends!=null||reach!=null)model.ArmCorrectives=new(model,new System.Text.Json.Nodes.JsonObject(),bends,reach);
        return model;
    }
    private static IEnumerable<Node> Ancestors(Node node){for(Node? current=node;current!=null;current=current.VisualParent)yield return current;}
    public void ResetPose()
    {
        RetargetedPose = false;
        foreach (var n in Nodes) { n.Position = n.RestPosition; n.Rotation = n.RestRotation; n.RestMorphWeights.CopyTo(n.MorphWeights, 0); }
    }
    public CharacterModel Clone()=>new(){Name=Name,Scale=Scale,Center=Center,Min=Min,Max=Max,Rig=Rig,Primitives=Primitives,Animations=Animations,Deformation=Deformation,Segments=Segments,CounterClockwise=CounterClockwise,ArmCorrectives=ArmCorrectives,Nodes=Nodes.Select(n=>new ModelNode{Name=n.Name,Parent=n.Parent,Position=n.RestPosition,RestPosition=n.RestPosition,Rotation=n.RestRotation,RestRotation=n.RestRotation,RestWorldRotation=n.RestWorldRotation,Scale=n.Scale,World=n.World,MorphNames=n.MorphNames,RestMorphWeights=n.RestMorphWeights,MorphWeights=(float[])n.RestMorphWeights.Clone()}).ToArray()};
    public void UpdateWorld()
    {
        if(worldOrder==null)
        {
            var done=new bool[Nodes.Length];var order=new List<int>();
            void Visit(int i){if(done[i])return;if(Nodes[i].Parent>=0)Visit(Nodes[i].Parent);done[i]=true;order.Add(i);}
            for(var i=0;i<Nodes.Length;i++)Visit(i);worldOrder=order.ToArray();
        }
        foreach(var i in worldOrder)
        {
            var n=Nodes[i];
            n.World = Matrix4x4.CreateScale(n.Scale) * Matrix4x4.CreateFromQuaternion(n.Rotation) * Matrix4x4.CreateTranslation(n.Position);
            if(n.Parent >= 0) n.World *= Nodes[n.Parent].World;
        }
        if (Segments != null) Segments.Apply(this);
        else Deformation?.Apply(this,worldOrder);
        ArmCorrectives?.Apply(this);
    }
    public Matrix4x4 Transform(Vector3 position, float turn = 0) => Matrix4x4.CreateTranslation(-Center) * Matrix4x4.CreateScale(Scale) * Matrix4x4.CreateRotationY(turn) * Matrix4x4.CreateTranslation(position);
}
