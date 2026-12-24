using Vortice.Direct3D11;
using Vortice.DXGI;

namespace Afterglow.Rendering;

public sealed class RenderSurface:IDisposable
{
    public Afterglow.Core.ViewerCamera ViewerCamera { get; } = new();
    public bool NeutralLighting { get; set; }
    public IDXGISwapChain1 SwapChain { get; }
    public int Width { get; private set; }
    public int Height { get; private set; }
    public int RenderWidth { get; private set; }
    public int RenderHeight { get; private set; }
    public uint Samples { get; private set; }
    public bool Transparent { get; }
    public bool Enabled {get;set;}=true;
    public StageFrame? Frame {get;set;}
    public double EffectDelayBeats {get;set;}
    public ID3D11RenderTargetView OutputTarget=null!,SceneTarget=null!;
    public ID3D11DepthStencilView DepthTarget=null!;
    public ID3D11ShaderResourceView SceneView=null!;
    public ID3D11Texture2D SceneTexture=null!;
    public ID3D11Texture2D? MultisampleTexture;
    internal ID3D11Texture2D? CaptureTexture;
    public GlowTarget[] Glow {get;private set;}=[];
    private readonly GraphicsEngine engine;
    private ID3D11Texture2D? depth;
    private string quality="";
    public RenderSurface(GraphicsEngine engine,bool transparent=false)
    {
        this.engine=engine;Transparent=transparent;
        SwapChain=engine.Factory.CreateSwapChainForComposition(engine.Device,new SwapChainDescription1 {Width=1,Height=1,Format=Format.B8G8R8A8_UNorm,BufferCount=2,BufferUsage=Usage.RenderTargetOutput,SampleDescription=new(1,0),Scaling=Scaling.Stretch,SwapEffect=SwapEffect.FlipSequential,AlphaMode=transparent?AlphaMode.Premultiplied:AlphaMode.Ignore});
    }
    public void Resize(int width,int height,string quality)
    {
        width=Math.Max(1,width);height=Math.Max(1,height);
        lock(engine.Gate)
        {
            if(Width==width&&Height==height&&this.quality==quality)return;
            engine.Context.OMSetRenderTargets((ID3D11RenderTargetView?)null);DisposeTargets();
            Width=width;Height=height;this.quality=quality;
            var ratio=quality=="balanced"?1:quality is "high" or "auto"?1.5:2;
            ratio=Math.Min(ratio,Math.Sqrt((quality=="auto"?4_000_000.0:16_000_000.0)/(width*height)));
            RenderWidth=Math.Max(1,(int)(width*ratio));RenderHeight=Math.Max(1,(int)(height*ratio));
            Samples=quality=="balanced"?1u:quality=="auto"?2u:4u;
            if(engine.Device.CheckMultisampleQualityLevels(Format.R16G16B16A16_Float,Samples)==0)Samples=1;
            SwapChain.ResizeBuffers(2,(uint)width,(uint)height,Format.B8G8R8A8_UNorm,SwapChainFlags.None).CheckError();
            using var back=SwapChain.GetBuffer<ID3D11Texture2D>(0);OutputTarget=engine.Device.CreateRenderTargetView(back);
            var desc=new Texture2DDescription {Width=(uint)RenderWidth,Height=(uint)RenderHeight,MipLevels=1,ArraySize=1,Format=Format.R16G16B16A16_Float,SampleDescription=new(1,0),BindFlags=BindFlags.RenderTarget|BindFlags.ShaderResource};
            SceneTexture=engine.Device.CreateTexture2D(desc);SceneView=engine.Device.CreateShaderResourceView(SceneTexture);
            if(Samples>1){desc.SampleDescription=new(Samples,0);desc.BindFlags=BindFlags.RenderTarget;MultisampleTexture=engine.Device.CreateTexture2D(desc);}
            SceneTarget=engine.Device.CreateRenderTargetView(MultisampleTexture??SceneTexture);
            desc.Format=Format.D32_Float;desc.SampleDescription=new(Samples,0);desc.BindFlags=BindFlags.DepthStencil;depth=engine.Device.CreateTexture2D(desc);DepthTarget=engine.Device.CreateDepthStencilView(depth);
            Glow=Enumerable.Range(0,5).Select(i=>new GlowTarget(engine.Device,Math.Max(1,RenderWidth>>(i+1)),Math.Max(1,RenderHeight>>(i+1)))).ToArray();
        }
    }
    private void DisposeTargets(){CaptureTexture?.Dispose();CaptureTexture=null;foreach(var g in Glow)g.Dispose();Glow=[];OutputTarget?.Dispose();SceneTarget?.Dispose();DepthTarget?.Dispose();SceneView?.Dispose();SceneTexture?.Dispose();MultisampleTexture?.Dispose();MultisampleTexture=null;depth?.Dispose();}
    public void Dispose(){lock(engine.Gate){DisposeTargets();SwapChain.Dispose();}}
}
public sealed record StageFrame(float X,float Y,float Width,float Height);
public sealed class GlowTarget:IDisposable
{
    public int Width,Height;public ID3D11Texture2D A,B;public ID3D11RenderTargetView TargetA,TargetB;public ID3D11ShaderResourceView ViewA,ViewB;
    public GlowTarget(ID3D11Device device,int width,int height)
    {
        Width=width;Height=height;var desc=new Texture2DDescription{Width=(uint)width,Height=(uint)height,MipLevels=1,ArraySize=1,Format=Format.R16G16B16A16_Float,SampleDescription=new(1,0),BindFlags=BindFlags.RenderTarget|BindFlags.ShaderResource};A=device.CreateTexture2D(desc);B=device.CreateTexture2D(desc);TargetA=device.CreateRenderTargetView(A);TargetB=device.CreateRenderTargetView(B);ViewA=device.CreateShaderResourceView(A);ViewB=device.CreateShaderResourceView(B);
    }
    public void Dispose(){TargetA.Dispose();TargetB.Dispose();ViewA.Dispose();ViewB.Dispose();A.Dispose();B.Dispose();}
}
