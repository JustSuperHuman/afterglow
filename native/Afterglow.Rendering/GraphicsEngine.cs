using System.Numerics;
using System.Reflection;
using System.Runtime.InteropServices;
using Afterglow.Core;
using Afterglow.Core.Models;
using Afterglow.Core.Music;
using Afterglow.Core.Animation;
using StbImageSharp;
using Vortice.Direct3D;
using Vortice.Direct3D11;
using Vortice.DXGI;
using Vortice.D3DCompiler;
using Vortice.Mathematics;
using static Vortice.Direct3D11.D3D11;
using static Vortice.DXGI.DXGI;

namespace Afterglow.Rendering;

[StructLayout(LayoutKind.Sequential)]
internal struct FrameConstants
{
    public Matrix4x4 ViewProjection, World;
    public Vector4 EyeTime, BaseColor, Surface, Light, PaletteA, PaletteB, Screen, Emissive;
    public Vector4 Art,FinishA,FinishB,Tuning,Layers,PaletteC,Band0,Band1,Band2,Band3,Band4,Band5;
    public Matrix4x4 ShadowMatrix,InverseViewProjection;
    public Vector4 StageLight;
    public Vector4 MaterialDetails;
}
[StructLayout(LayoutKind.Sequential)]
internal unsafe struct MorphConstants
{
    public fixed float Weights[CharacterModel.MaxMorphTargets];
    public uint VertexCount, TargetCount;
    private Vector2 padding;
}
public sealed class RenderActor:ActorPose {}
public sealed class GraphicsEngine : IDisposable
{
    private static readonly uint VertexStride=(uint)Marshal.SizeOf<ModelVertex>();
    public ID3D11Device Device { get; }
    public ID3D11DeviceContext Context { get; }
    public IDXGIFactory2 Factory { get; }
    public object Gate { get; } = new();
    public string AdapterName { get; }
    private readonly ID3D11VertexShader modelVS, fullVS;
    private readonly ID3D11PixelShader modelPS, backgroundPS, outputPS,brightPS,blurPS,shadowPS,floorPS;
    private readonly ID3D11VertexShader shadowVS;
    private readonly ID3D11InputLayout inputLayout;
    private readonly ID3D11Buffer constants, bones,postConstants,morphConstants;
    private readonly ID3D11SamplerState sampler,postSampler;
    private readonly ID3D11RasterizerState rasterizer;
    private readonly ID3D11RasterizerState cc4Rasterizer;
    private readonly ID3D11DepthStencilState depthOn, depthOff,depthRead;
    private readonly ID3D11BlendState opaque, alpha;
    private readonly Dictionary<ModelPrimitive, MeshResources> meshes = [];
    private readonly Dictionary<ModelPrimitive,int> meshReferences=[];
    private readonly Matrix4x4[] boneMatrices = new Matrix4x4[1024];
    private readonly List<IDisposable> owned = [];
    private ShowScore show=new(null);
    private AnalysisData? lastAnalysis;
    private int showVersion=-1,showSession=-1;
    private readonly SceneEffects effects;
    private readonly ID3D11SamplerState shadowSampler;
    private ID3D11Texture2D? shadowTexture;
    private ID3D11DepthStencilView? shadowTarget;
    private ID3D11ShaderResourceView? shadowView;
    private int shadowSize;
    public GraphicsEngine()
    {
        Factory = CreateDXGIFactory2<IDXGIFactory2>(false);
        D3D11CreateDevice(null, DriverType.Hardware, DeviceCreationFlags.BgraSupport, [FeatureLevel.Level_11_1, FeatureLevel.Level_11_0], out ID3D11Device device, out ID3D11DeviceContext context).CheckError();
        Device=device; Context=context;
        using(var dxgi=Device.QueryInterface<IDXGIDevice>()) using(var adapter=dxgi.GetAdapter()) AdapterName=adapter.Description.Description;
        using var stream=Assembly.GetExecutingAssembly().GetManifestResourceStream("Afterglow.Rendering.Shaders.Scene.hlsl")!;
        using var worlds=Assembly.GetExecutingAssembly().GetManifestResourceStream("Afterglow.Rendering.Shaders.Worlds.hlsl")!;
        var code=new StreamReader(stream).ReadToEnd().Replace("// WORLD_SHADER",new StreamReader(worlds).ReadToEnd());
        effects=new(this,code);owned.Add(effects);
        var vs=Compiler.Compile(code,"VS","Scene.hlsl","vs_5_0");
        modelVS=Device.CreateVertexShader(vs.Span); fullVS=Device.CreateVertexShader(Compiler.Compile(code,"FullVS","Scene.hlsl","vs_5_0").Span);
        modelPS=Device.CreatePixelShader(Compiler.Compile(code,"PS","Scene.hlsl","ps_5_0").Span);
        backgroundPS=Device.CreatePixelShader(Compiler.Compile(code,"BackgroundPS","Scene.hlsl","ps_5_0").Span);
        outputPS=Device.CreatePixelShader(Compiler.Compile(code,"OutputPS","Scene.hlsl","ps_5_0").Span);
        brightPS=Device.CreatePixelShader(Compiler.Compile(code,"BrightPS","Scene.hlsl","ps_5_0").Span);blurPS=Device.CreatePixelShader(Compiler.Compile(code,"BlurPS","Scene.hlsl","ps_5_0").Span);postConstants=Device.CreateBuffer(16,BindFlags.ConstantBuffer,ResourceUsage.Dynamic,CpuAccessFlags.Write);owned.AddRange([brightPS,blurPS,postConstants]);
        shadowVS=Device.CreateVertexShader(Compiler.Compile(code,"ShadowVS","Scene.hlsl","vs_5_0").Span);shadowPS=Device.CreatePixelShader(Compiler.Compile(code,"ShadowPS","Scene.hlsl","ps_5_0").Span);floorPS=Device.CreatePixelShader(Compiler.Compile(code,"FloorPS","Scene.hlsl","ps_5_0").Span);shadowSampler=Device.CreateSamplerState(new SamplerDescription{Filter=Filter.ComparisonMinMagLinearMipPoint,AddressU=TextureAddressMode.Border,AddressV=TextureAddressMode.Border,AddressW=TextureAddressMode.Border,BorderColor=new Color4(1),ComparisonFunc=ComparisonFunction.LessEqual,MaxLOD=float.MaxValue});owned.AddRange([shadowVS,shadowPS,floorPS,shadowSampler]);
        inputLayout=Device.CreateInputLayout([
            new("POSITION",0,Format.R32G32B32_Float,0,0), new("NORMAL",0,Format.R32G32B32_Float,12,0),
            new("TEXCOORD",0,Format.R32G32_Float,24,0), new("BLENDINDICES",0,Format.R32G32B32A32_Float,32,0),
            new("BLENDWEIGHT",0,Format.R32G32B32A32_Float,48,0),new("TANGENT",0,Format.R32G32B32A32_Float,64,0),new("TEXCOORD",1,Format.R32_Float,80,0)],vs.Span);
        constants=Device.CreateBuffer((uint)Marshal.SizeOf<FrameConstants>(),BindFlags.ConstantBuffer,ResourceUsage.Dynamic,CpuAccessFlags.Write);
        bones=Device.CreateBuffer(1024*64,BindFlags.ConstantBuffer,ResourceUsage.Dynamic,CpuAccessFlags.Write);
        morphConstants=Device.CreateBuffer((uint)Marshal.SizeOf<MorphConstants>(),BindFlags.ConstantBuffer,ResourceUsage.Dynamic,CpuAccessFlags.Write);
        owned.Add(morphConstants);
        sampler=Device.CreateSamplerState(new SamplerDescription { Filter=Filter.Anisotropic, AddressU=TextureAddressMode.Wrap, AddressV=TextureAddressMode.Wrap, AddressW=TextureAddressMode.Wrap, MaxAnisotropy=16, MinLOD=0, MaxLOD=float.MaxValue, ComparisonFunc=ComparisonFunction.Never });
        postSampler=Device.CreateSamplerState(new SamplerDescription{Filter=Filter.MinMagMipLinear,AddressU=TextureAddressMode.Clamp,AddressV=TextureAddressMode.Clamp,AddressW=TextureAddressMode.Clamp,MaxLOD=float.MaxValue});owned.Add(postSampler);
        rasterizer=Device.CreateRasterizerState(new RasterizerDescription(CullMode.None,FillMode.Solid) { DepthClipEnable=true, MultisampleEnable=true });
        // CC4 dance GLBs use counterclockwise glTF winding. Scene.hlsl signs
        // the normal with SV_IsFrontFace even when culling is disabled.
        cc4Rasterizer = Device.CreateRasterizerState(new RasterizerDescription(CullMode.None, FillMode.Solid)
            { DepthClipEnable=true, MultisampleEnable=true, FrontCounterClockwise=true });
        owned.Add(cc4Rasterizer);
        depthOn=Device.CreateDepthStencilState(DepthStencilDescription.Default); depthOff=Device.CreateDepthStencilState(DepthStencilDescription.None);
        var readDepth=DepthStencilDescription.Default;readDepth.DepthWriteMask=DepthWriteMask.Zero;depthRead=Device.CreateDepthStencilState(readDepth);owned.Add(depthRead);
        opaque=Device.CreateBlendState(BlendDescription.Opaque); alpha=Device.CreateBlendState(BlendDescription.AlphaBlend);
        owned.AddRange([modelVS,fullVS,modelPS,backgroundPS,outputPS,inputLayout,constants,bones,sampler,rasterizer,depthOn,depthOff,opaque,alpha]);
    }
    private unsafe void Upload<T>(ID3D11Buffer buffer, T value) where T:unmanaged
    {
        var mapped=Context.Map(buffer,MapMode.WriteDiscard); *(T*)mapped.DataPointer=value; Context.Unmap(buffer,0);
    }
    public void Prepare(CharacterModel model)
    {
        lock(Gate) foreach(var p in model.Primitives){if(!meshes.ContainsKey(p))meshes.Add(p,new MeshResources(Device,Context,p));meshReferences[p]=meshReferences.GetValueOrDefault(p)+1;}
    }
    public void Release(CharacterModel model)
    {
        lock(Gate){effects.Release(model);foreach(var p in model.Primitives){var remaining=meshReferences.GetValueOrDefault(p)-1;if(remaining>0)meshReferences[p]=remaining;else{meshReferences.Remove(p);if(meshes.Remove(p,out var r))r.Dispose();}}}
    }
    private unsafe void BindMorphs(CharacterModel model,ModelPrimitive primitive,MeshResources mesh)
    {
        MorphConstants values=default;
        values.VertexCount=(uint)primitive.Vertices.Length;
        values.TargetCount=(uint)mesh.ActiveMorphs.Length;
        var weights=model.Nodes[primitive.Node].MorphWeights;
        for(var i=0;i<mesh.ActiveMorphs.Length;i++)values.Weights[i]=weights[mesh.ActiveMorphs[i]];
        Upload(morphConstants,values);
        Context.VSSetConstantBuffer(3,morphConstants);
        Context.VSSetShaderResource(0,mesh.Morphs!);
    }
    public unsafe void Render(RenderSurface surface,IReadOnlyList<RenderActor> actors,StudioSettings settings,double time,MusicFrame? frame=null,bool present=true,AnalysisData? data=null)
    {
        lock(Gate)
        {
            if(!surface.Enabled||surface.Width<1||surface.Height<1)return;
            Context.ClearRenderTargetView(surface.SceneTarget,new Color4(0,0,0,surface.Transparent?0:1));
            Context.ClearDepthStencilView(surface.DepthTarget,DepthStencilClearFlags.Depth,1,0);
            Context.OMSetRenderTargets(surface.SceneTarget,surface.DepthTarget);
            Context.RSSetViewport(0,0,surface.RenderWidth,surface.RenderHeight);
            Context.RSSetState(rasterizer); Context.PSSetSampler(0,sampler); Context.VSSetConstantBuffer(0,constants); Context.PSSetConstantBuffer(0,constants);
            Context.IASetPrimitiveTopology(PrimitiveTopology.TriangleList);
            var aspect=surface.Frame is{} box?box.Width/box.Height:(float)surface.Width/surface.Height;
            if(data?.Live==true?showVersion!=data.Version||showSession!=data.Session:!ReferenceEquals(data,lastAnalysis)||showVersion!=(data?.Version??-1)){show=new(data);lastAnalysis=data;showVersion=data?.Version??-1;showSession=data?.Session??-1;}
            var lighting=ShowLighting.Sample(data,frame,settings,time,surface.Transparent);
            var effectTime=Math.Max(0,time-(surface.Transparent&&settings.StaggerEffects?surface.EffectDelayBeats*60/(data?.Bpm??120):0));
            var scene=show.Sample(effectTime,settings.Environment);var reduced=settings.Motion<.5;var beat=frame?.BeatPosition??time*110/60;var palette=ColorJourney.Sample(settings.Palette,beat,settings.ColorMode,reduced,settings.ColorPace);
            var retro=ShowScore.RetroClock(beat,data?.PhraseShift??0,settings.RetroTempo,reduced);var finish=ShowScore.Finish(settings,scene,frame?.KickHit??0,frame?.Impact??0,retro,reduced,surface.Transparent);
            double WorldWeight(int id)=>(scene.Previous==id?1-scene.Mix:0)+(scene.World==id?scene.Mix:0);
            var cameraMotion=surface.Transparent||settings.Camera=="locked"?0:settings.Motion;var phase=time*settings.Motion;
            var orbit=Math.Sin(phase*.085)*(settings.Camera=="orbit"?.31:.15+WorldWeight(5)*.1+lighting.Release*.15)*cameraMotion;
            var distance=(aspect<1.3?7.8:6.4)-lighting.Tension*.55*cameraMotion+lighting.Release*.6*cameraMotion+WorldWeight(3)*.25*cameraMotion;
            var eye=new Vector3((float)(Math.Sin(orbit)*distance),(float)(1.85+(Math.Sin(phase*.12)*.13+WorldWeight(4)*.12)*cameraMotion),(float)(Math.Cos(orbit)*distance));
            if(!surface.Transparent){var shake=(frame?.Impact??0)*settings.Intensity*.045*cameraMotion;eye.X+=(float)(Math.Sin(time*71)*shake);eye.Y+=(float)(Math.Sin(time*53+1.3)*shake*.7);}
            surface.ViewerCamera.Track(eye,new(0,1.3f,-.2f));
            var inspection=surface.ViewerCamera.Pose();eye=inspection.Eye;
            var view=Matrix4x4.CreateLookAt(eye,inspection.Target,Vector3.UnitY);
            var projection=Matrix4x4.CreatePerspectiveFieldOfView(inspection.FieldOfView,aspect,.05f,150);
            if(surface.Frame is{} inspectionBounds)projection*=Matrix4x4.CreateScale(inspectionBounds.Width/surface.Width,inspectionBounds.Height/surface.Height,1)*Matrix4x4.CreateTranslation((inspectionBounds.X+inspectionBounds.Width/2)/surface.Width*2-1,1-(inspectionBounds.Y+inspectionBounds.Height/2)/surface.Height*2,0);
            var fc=new FrameConstants { ViewProjection=view*projection,World=Matrix4x4.Identity,EyeTime=new(eye,(float)(time*settings.Motion)),Light=new((float)settings.ModelLighting,(float)(frame?.Energy??.3),(float)settings.Effects,surface.Transparent?1:0),PaletteA=new(palette[0],1),PaletteB=new(palette[1],1),PaletteC=new(palette[2],1),Screen=new(surface.RenderWidth,surface.RenderHeight,scene.World,(float)retro),Art=new(scene.Previous,(float)scene.Mix,(float)((frame?.KickHit??0)*settings.RetroPulse),(float)(frame?.Build??0)),FinishA=new((float)finish.Scan,(float)finish.Grain,(float)finish.Vignette,(float)finish.Aberration),FinishB=new((float)finish.Track,(float)finish.TrackY,(float)finish.Roll,(float)finish.RollStrength),Tuning=new((float)settings.Bloom,(float)settings.Intensity,(float)time,Math.Clamp(surface.Height/3,180,400)),Layers=new(settings.Portal?1:0,settings.Geometry?1:0,settings.Atmosphere?1:0,settings.Foreground?1:0) };
            fc.Tuning.X=(float)lighting.Bloom;fc.Art.W=(float)lighting.Tension;fc.StageLight=new((float)lighting.Key,(float)lighting.Rim,(float)lighting.Exposure,surface.Transparent&&settings.OverlayPreset=="dancer"?1:0);
            // For material and deformation reviews keep the same studio lights at every pose.
            if (surface.NeutralLighting)
            {
                fc.PaletteA = new(.56f, .64f, .76f, 1);
                fc.PaletteB = new(.88f, .94f, 1, 1);
                fc.StageLight = new(2.4f, 2.6f, .98f, 1);
            }
            if(frame!=null){var bands=frame.Bands.Span;var values=new[]{Vector4.Zero,Vector4.Zero,Vector4.Zero,Vector4.Zero,Vector4.Zero,Vector4.Zero};for(var i=0;i<Math.Min(24,bands.Length);i++)values[i/4][i%4]=bands[i];fc.Band0=values[0];fc.Band1=values[1];fc.Band2=values[2];fc.Band3=values[3];fc.Band4=values[4];fc.Band5=values[5];}
            fc.ShadowMatrix=Matrix4x4.CreateLookAt(new(2,5,4),new(0,1.3f,0),Vector3.UnitY)*Matrix4x4.CreateOrthographic(8,7,.1f,16);Matrix4x4.Invert(fc.ViewProjection,out fc.InverseViewProjection);
            var shadows=settings.Quality!="balanced";fc.Emissive.W=shadows?1:0;
            if(shadows)
            {
                EnsureShadow(settings.Quality is "high" or "auto"?2048:4096);Context.PSSetShaderResource(10,null!);Context.ClearDepthStencilView(shadowTarget!,DepthStencilClearFlags.Depth,1,0);Context.OMSetRenderTargets(Array.Empty<ID3D11RenderTargetView>(),shadowTarget!);Context.RSSetViewport(0,0,shadowSize,shadowSize);Context.OMSetDepthStencilState(depthOn);Context.OMSetBlendState(opaque);Context.IASetInputLayout(inputLayout);Context.VSSetShader(shadowVS);Context.PSSetShader(shadowPS);Context.VSSetConstantBuffer(1,bones);
                if(settings.Dancer)foreach(var actor in actors.Where(a=>a.Visible))foreach(var p in actor.Model.Primitives)
                {
                    if(!p.CastShadow||p.Alpha=="BLEND"||!meshes.TryGetValue(p,out var mesh))continue;
                    BindMorphs(actor.Model,p,mesh);
                    for(var i=0;i<p.Joints.Length;i++)boneMatrices[i]=p.InverseBind[i]*actor.Model.Nodes[p.Joints[i]].World;
                    if(p.Joints.Length>0){var mapped=Context.Map(bones,MapMode.WriteDiscard);fixed(Matrix4x4* source=boneMatrices)System.Buffer.MemoryCopy(source,(void*)mapped.DataPointer,1024*64,p.Joints.Length*64);Context.Unmap(bones,0);}
                    var transform=actor.Transform;fc.World=p.Joints.Length>0?transform:actor.Model.Nodes[p.Node].World*transform;fc.Surface=new(0,0,p.Alpha=="MASK"?p.AlphaCutoff:.001f,p.Joints.Length);fc.BaseColor=p.Color;Upload(constants,fc);Context.IASetVertexBuffer(0,mesh.Vertices,VertexStride);Context.IASetIndexBuffer(mesh.Indices,Format.R32_UInt,0);Context.PSSetShaderResource(0,mesh.Textures[0]);Context.DrawIndexed((uint)p.Indices.Length,0,0);
                }
                Context.OMSetRenderTargets(surface.SceneTarget,surface.DepthTarget);Context.RSSetViewport(0,0,surface.RenderWidth,surface.RenderHeight);Context.PSSetShaderResource(10,shadowView!);Context.PSSetSampler(1,shadowSampler);
            }
            Upload(constants,fc);
            if(!surface.Transparent&&settings.Atmosphere)
            {
                Context.OMSetDepthStencilState(depthOff);Context.OMSetBlendState(opaque);Context.IASetInputLayout(null);Context.VSSetShader(fullVS);Context.PSSetShader(backgroundPS);Context.Draw(3,0);
            }
            if(settings.Geometry&&!surface.Transparent){Context.OMSetDepthStencilState(depthOff);Context.OMSetBlendState(alpha);Context.IASetInputLayout(null);Context.VSSetShader(fullVS);Context.PSSetShader(floorPS);Context.Draw(3,0);}
            Context.OMSetDepthStencilState(depthOn); Context.IASetInputLayout(inputLayout);Context.VSSetShader(modelVS);Context.PSSetShader(modelPS);Context.VSSetConstantBuffer(1,bones);
            if(settings.Dancer)foreach(var actor in actors.Where(a=>a.Visible))
            {
                var model=actor.Model;var transform=actor.Transform;
                Context.RSSetState(model.CounterClockwise && transform.GetDeterminant() > 0 ? cc4Rasterizer : rasterizer);
                foreach(var p in model.Primitives.OrderBy(p=>p.Alpha=="BLEND"?1:0))
                {
                    if(!meshes.TryGetValue(p,out var mesh))continue;
                    BindMorphs(model,p,mesh);
                    for(var i=0;i<p.Joints.Length;i++)boneMatrices[i]=p.InverseBind[i]*model.Nodes[p.Joints[i]].World;
                    if(p.Joints.Length>0) { var mapped=Context.Map(bones,MapMode.WriteDiscard);fixed(Matrix4x4* source=boneMatrices)System.Buffer.MemoryCopy(source,(void*)mapped.DataPointer,1024*64,p.Joints.Length*64);Context.Unmap(bones,0); }
                    fc.World=p.Joints.Length>0?transform:model.Nodes[p.Node].World*transform;fc.BaseColor=p.Color;fc.Surface=new(p.CelShaded?(p.CelUnlit?-2:-1):p.Metallic,p.Roughness,p.Alpha=="MASK"?p.AlphaCutoff:.001f,p.Joints.Length);fc.Emissive=new(p.Emissive,shadows&&p.ReceiveShadow?1:0);fc.MaterialDetails=new(p.NormalScale,p.RoughnessFloor,p.SpecularFactor,p.RoughnessFloor>0?1:0);Upload(constants,fc);
                    Context.OMSetDepthStencilState(p.Alpha=="BLEND"?depthRead:depthOn);
                    Context.OMSetBlendState(p.Alpha=="BLEND"?alpha:opaque);
                    Context.IASetVertexBuffer(0,mesh.Vertices,VertexStride);Context.IASetIndexBuffer(mesh.Indices,Format.R32_UInt,0);
                    Context.PSSetShaderResources(0,mesh.Textures);Context.DrawIndexed((uint)p.Indices.Length,0,0);
                }
            }
            Context.RSSetState(rasterizer);
            effects.Render(scene,actors,settings,effectTime,frame,data,palette,view,surface,lighting);
            Context.OMSetRenderTargets((ID3D11RenderTargetView?)null);
            if(surface.Samples>1)Context.ResolveSubresource(surface.SceneTexture,0,surface.MultisampleTexture!,0,Format.R16G16B16A16_Float);
            Context.OMSetBlendState(opaque);Context.OMSetDepthStencilState(depthOff);Context.IASetInputLayout(null);Context.VSSetShader(fullVS);Context.PSSetConstantBuffer(2,postConstants);
            Context.PSSetSampler(0,postSampler);
            if(lighting.Bloom>.001)
            {
                for(var i=0;i<surface.Glow.Length;i++)
                {
                    var target=surface.Glow[i];Context.OMSetRenderTargets(target.TargetA);Context.RSSetViewport(0,0,target.Width,target.Height);Context.PSSetShader(brightPS);Upload(postConstants,new Vector4(0,0,i==0?.8f:0,i==0?1:0));Context.PSSetShaderResource(5,i==0?surface.SceneView:surface.Glow[i-1].ViewA);Context.Draw(3,0);Context.PSSetShaderResource(5,null!);
                    Context.OMSetRenderTargets(target.TargetB);Context.PSSetShader(blurPS);Upload(postConstants,new Vector4(1f/target.Width,0,3+i*2,0));Context.PSSetShaderResource(5,target.ViewA);Context.Draw(3,0);Context.PSSetShaderResource(5,null!);
                    Context.OMSetRenderTargets(target.TargetA);Upload(postConstants,new Vector4(0,1f/target.Height,3+i*2,0));Context.PSSetShaderResource(5,target.ViewB);Context.Draw(3,0);Context.PSSetShaderResource(5,null!);
                }
            }
            Context.OMSetRenderTargets(surface.OutputTarget);Context.RSSetViewport(0,0,surface.Width,surface.Height);
            Context.PSSetShader(outputPS);Context.PSSetShaderResource(4,surface.SceneView);for(var i=0;i<surface.Glow.Length;i++)Context.PSSetShaderResource((uint)(5+i),surface.Glow[i].ViewA);Context.Draw(3,0);for(uint i=4;i<=9;i++)Context.PSSetShaderResource(i,null!);
            if(present)surface.SwapChain.Present(0,PresentFlags.None).CheckError();
        }
    }
    public unsafe byte[] ReadPixels(RenderSurface surface,byte[]? buffer=null)
    {
        lock(Gate)
        {
            using var source=surface.SwapChain.GetBuffer<ID3D11Texture2D>(0);var description=source.Description;description.Usage=ResourceUsage.Staging;description.BindFlags=BindFlags.None;description.CPUAccessFlags=CpuAccessFlags.Read;description.MiscFlags=ResourceOptionFlags.None;
            var staging=surface.CaptureTexture??=Device.CreateTexture2D(description);Context.CopyResource(staging,source);var mapped=Context.Map(staging,0,MapMode.Read);var pixels=buffer??new byte[surface.Width*surface.Height*4];if(pixels.Length<surface.Width*surface.Height*4)throw new ArgumentException("Pixel buffer is too small.",nameof(buffer));
            try{for(var y=0;y<surface.Height;y++)Marshal.Copy(mapped.DataPointer+y*(int)mapped.RowPitch,pixels,y*surface.Width*4,surface.Width*4);}finally{Context.Unmap(staging,0);}return pixels;
        }
    }
    private static Vector3 Color(string hex) { var n=Convert.ToInt32(hex.TrimStart('#'),16); var v=new Vector3((n>>16)&255,(n>>8)&255,n&255)/255;return new(MathF.Pow(v.X,2.2f),MathF.Pow(v.Y,2.2f),MathF.Pow(v.Z,2.2f)); }
    private void EnsureShadow(int size)
    {
        if(size==shadowSize)return;shadowTarget?.Dispose();shadowView?.Dispose();shadowTexture?.Dispose();shadowSize=size;
        shadowTexture=Device.CreateTexture2D(new Texture2DDescription{Width=(uint)size,Height=(uint)size,MipLevels=1,ArraySize=1,Format=Format.R32_Typeless,SampleDescription=new(1,0),BindFlags=BindFlags.DepthStencil|BindFlags.ShaderResource});
        shadowTarget=Device.CreateDepthStencilView(shadowTexture,new DepthStencilViewDescription{Format=Format.D32_Float,ViewDimension=DepthStencilViewDimension.Texture2D});shadowView=Device.CreateShaderResourceView(shadowTexture,new ShaderResourceViewDescription{Format=Format.R32_Float,ViewDimension=ShaderResourceViewDimension.Texture2D,Texture2D=new(){MipLevels=1}});
    }
    public void Dispose(){lock(Gate){foreach(var m in meshes.Values)m.Dispose();foreach(var o in owned)o.Dispose();shadowTarget?.Dispose();shadowView?.Dispose();shadowTexture?.Dispose();Context.ClearState();Context.Dispose();Device.Dispose();Factory.Dispose();}}
}
internal sealed class MeshResources:IDisposable
{
    public ID3D11Buffer Vertices,Indices;
    public ID3D11ShaderResourceView[] Textures;
    public ID3D11ShaderResourceView? Morphs;
    internal readonly int[] ActiveMorphs;
    private readonly ID3D11Buffer? morphBuffer;
    private readonly List<ID3D11Texture2D> textures=[];
    public MeshResources(ID3D11Device device,ID3D11DeviceContext context,ModelPrimitive p)
    {
        Vertices=device.CreateBuffer(p.Vertices,BindFlags.VertexBuffer);Indices=device.CreateBuffer(p.Indices,BindFlags.IndexBuffer);
        // Compact the read-only GPU stream per primitive. Preserve relative order
        // and gather matching weights when the actor's pose changes.
        ActiveMorphs = Enumerable.Range(0, p.MorphTargets.Length).Where(i =>
            Array.Exists(p.MorphTargets[i], v => v.Position != Vector3.Zero || v.Normal != Vector3.Zero)).ToArray();
        if(ActiveMorphs.Length>0)
        {
            var data = new MorphVertex[p.Vertices.Length * ActiveMorphs.Length];
            for (int i = 0; i < ActiveMorphs.Length; i++)
                p.MorphTargets[ActiveMorphs[i]].CopyTo(data, i * p.Vertices.Length);
            morphBuffer=device.CreateBuffer(data,BindFlags.ShaderResource,ResourceUsage.Immutable,CpuAccessFlags.None,ResourceOptionFlags.BufferStructured,structureByteStride:24);
            Morphs=device.CreateShaderResourceView(morphBuffer);
        }
        Textures=[Texture(p.BaseTexture,[255,255,255,255],true),Texture(p.NormalTexture,[128,128,255,255]),Texture(p.MetalTexture,[255,255,255,255]),Texture(p.EmissiveTexture,[255,255,255,255],true),Texture(p.OcclusionTexture,[255,255,255,255])];
        unsafe ID3D11ShaderResourceView Texture(byte[]? bytes,byte[] fallback,bool srgb=false)
        {
            var im=bytes==null?new ImageResult { Width=1,Height=1,Data=fallback,Comp=ColorComponents.RedGreenBlueAlpha }:ImageResult.FromMemory(bytes,ColorComponents.RedGreenBlueAlpha);
            var description=new Texture2DDescription { Width=(uint)im.Width,Height=(uint)im.Height,MipLevels=0,ArraySize=1,Format=srgb?Format.R8G8B8A8_UNorm_SRgb:Format.R8G8B8A8_UNorm,SampleDescription=new(1,0),Usage=ResourceUsage.Default,BindFlags=BindFlags.ShaderResource|BindFlags.RenderTarget,MiscFlags=ResourceOptionFlags.GenerateMips };
            var texture=device.CreateTexture2D(description); textures.Add(texture);
            fixed(byte* data=im.Data)context.UpdateSubresource(texture,0,null,(nint)data,(uint)im.Width*4,0);
            var view=device.CreateShaderResourceView(texture);context.GenerateMips(view);return view;
        }
    }
    public void Dispose(){Morphs?.Dispose();morphBuffer?.Dispose();Vertices.Dispose();Indices.Dispose();foreach(var v in Textures)v.Dispose();foreach(var t in textures)t.Dispose();}
}
