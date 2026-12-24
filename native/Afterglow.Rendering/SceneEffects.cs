using System.Numerics;
using System.Runtime.InteropServices;
using Afterglow.Core;
using Afterglow.Core.Animation;
using Afterglow.Core.Music;
using Vortice.Direct3D11;
using Vortice.DXGI;
using static Afterglow.Core.Music.MathEx;

namespace Afterglow.Rendering;

[StructLayout(LayoutKind.Sequential)]
internal struct EffectVertex {public Vector3 Position;public Vector4 Color;public Vector3 UV;}

/// <summary>One reusable vertex buffer batches the stage's additive geometry.</summary>
internal sealed class SceneEffects:IDisposable
{
    private readonly GraphicsEngine engine;
    private readonly ID3D11Buffer buffer;
    private readonly ID3D11VertexShader vertex;
    private readonly ID3D11PixelShader pixel;
    private readonly ID3D11InputLayout layout;
    private readonly ID3D11BlendState blend;
    private readonly ID3D11DepthStencilState depth;
    private readonly EffectVertex[] vertices=new EffectVertex[180000];private int count;
    private readonly Dictionary<(object,int),List<(double Time,Vector3 Point)>> trails=[];
    private Vector3 right=Vector3.UnitX,up=Vector3.UnitY;
    private Matrix4x4 cameraView;
    private float pixelRatio,viewportHeight;
    public SceneEffects(GraphicsEngine engine,string shader)
    {
        this.engine=engine;var code=Vortice.D3DCompiler.Compiler.Compile(shader,"EffectVS","Scene.hlsl","vs_5_0");vertex=engine.Device.CreateVertexShader(code.Span);pixel=engine.Device.CreatePixelShader(Vortice.D3DCompiler.Compiler.Compile(shader,"EffectPS","Scene.hlsl","ps_5_0").Span);
        layout=engine.Device.CreateInputLayout([new("POSITION",0,Format.R32G32B32_Float,0,0),new("COLOR",0,Format.R32G32B32A32_Float,12,0),new("TEXCOORD",0,Format.R32G32B32_Float,28,0)],code.Span);
        buffer=engine.Device.CreateBuffer((uint)(vertices.Length*40),BindFlags.VertexBuffer,ResourceUsage.Dynamic,CpuAccessFlags.Write);
        var description=BlendDescription.Additive;description.RenderTarget[0].SourceBlend=Blend.One;description.RenderTarget[0].DestinationBlend=Blend.One;description.RenderTarget[0].SourceBlendAlpha=Blend.One;description.RenderTarget[0].DestinationBlendAlpha=Blend.One;description.RenderTarget[0].BlendOperationAlpha=BlendOperation.Max;blend=engine.Device.CreateBlendState(description);
        var ds=DepthStencilDescription.Default;ds.DepthWriteMask=DepthWriteMask.Zero;depth=engine.Device.CreateDepthStencilState(ds);
    }
    private void Triangle(Vector3 a,Vector3 b,Vector3 c,Vector4 color,Vector3 ua=default,Vector3 ub=default,Vector3 uc=default){if(color.W<.001f||count+3>vertices.Length)return;vertices[count++]=new(){Position=a,Color=color,UV=ua};vertices[count++]=new(){Position=b,Color=color,UV=ub};vertices[count++]=new(){Position=c,Color=color,UV=uc};}
    private void Quad(Vector3 a,Vector3 b,Vector3 c,Vector3 d,Vector4 color){Triangle(a,b,c,color);Triangle(a,c,d,color);}
    private void Line(Vector3 a,Vector3 b,float width,Vector4 color){var delta=b-a;var normal=Vector3.Cross(delta,Vector3.UnitZ);if(normal.LengthSquared()<1e-8)normal=Vector3.UnitX;normal=Vector3.Normalize(normal)*width/2;Quad(a-normal,a+normal,b+normal,b-normal,color);}
    private void Ring(float radius,float width,int segments,Matrix4x4 transform,Vector4 color)
    {
        for(var j=0;j<segments;j++){var a=j*MathF.Tau/segments;var b=(j+1)*MathF.Tau/segments;Vector3 P(float angle,float r)=>Vector3.Transform(new(MathF.Cos(angle)*r,MathF.Sin(angle)*r,0),transform);Quad(P(a,radius-width/2),P(a,radius+width/2),P(b,radius+width/2),P(b,radius-width/2),color);}
    }
    private void Particle(Vector3 p,float radius,Vector4 color)
    {
        var r=right*radius;var u=up*radius;Triangle(p-r-u,p+r-u,p+r+u,color,new(-1,-1,1),new(1,-1,1),new(1,1,1));Triangle(p-r-u,p+r+u,p-r+u,color,new(-1,-1,1),new(1,1,1),new(-1,1,1));
    }
    private void Sprite(Vector3 p,double size,float maximum,Vector4 color,double softness=1)
    {
        var depth=-Vector3.Transform(p,cameraView).Z;if(depth<.05)return;
        var pixels=(float)Math.Clamp(size*pixelRatio*softness/Math.Max(1,depth),1,maximum);
        Particle(p,pixels*depth*MathF.Tan(39*MathF.PI/360)/viewportHeight,color);
    }
    private static Matrix4x4 At(float x,float y,float z)=>Matrix4x4.CreateTranslation(x,y,z);
    public unsafe void Render(ShowState show,IReadOnlyList<RenderActor> actors,StudioSettings settings,double time,MusicFrame? frame,AnalysisData? data,Vector3[] colors,Matrix4x4 view,RenderSurface surface,ShowLighting lighting)
    {
        count=0;cameraView=view;pixelRatio=surface.RenderHeight/(float)surface.Height;viewportHeight=(surface.Frame?.Height??surface.Height)*pixelRatio;var overlay=surface.Transparent;
        right=new(view.M11,view.M21,view.M31);up=new(view.M12,view.M22,view.M32);var t=time*settings.Motion;var energy=(frame?.Energy??.25)*settings.Intensity;var beat=(frame?.Beat??0)*settings.Intensity;var impact=(frame?.Impact??0)*settings.Intensity;var tension=lighting.Tension;var release=lighting.Release;
        double Weight(int id)=>(show.Previous==id?1-show.Mix:0)+(show.World==id?show.Mix:0);var retro=Enumerable.Range(6,4).Sum(Weight);var presence=Math.Max(0,1-Weight(1)*.92-Weight(3)*.88-Weight(5)*.7-Weight(6)*.85-Weight(7)*.8-Weight(8)*.6-Weight(9)*.75);
        Vector4 Color(int i,double opacity,double brightness=1)=>new(colors[(int)Mod(i,3)]*(float)brightness,(float)opacity);
        var only=overlay&&settings.OverlayPreset=="dancer";var soft=overlay&&settings.OverlayPreset=="soft";
        if(settings.Portal&&!only&&!soft)
        {
            for(var i=0;i<9;i++)
            {
                var scale=(float)(1+beat*.022-tension*.1+release*.18+impact*.08);var transform=Matrix4x4.CreateScale(scale)*Matrix4x4.CreateRotationX((float)(Math.Sin(t*.12+i*.6)*(.10+Weight(5)*.55)))*Matrix4x4.CreateRotationY((float)(Math.Cos(t*.13+i)*(.08+Weight(4)*.25)))*At(0,1.35f,-2.5f-i*.24f);
                Ring(1.5f+i*.43f,i%3==0?.052f:.018f,120,transform,Color(i%3==0?2:i%2,presence,(.65+energy*.6+impact+release*.4)*(1-tension*.25)));
            }
            for(var i=0;i<5;i++)Ring(2.2f+i*.7f,.012f,6,Matrix4x4.CreateRotationZ((float)(t*(.025+i*.008)*(i%2!=0?-1:1)))*At(0,1.35f,-2.5f-i*.36f),Color(i%2!=0?2:1,.65*presence));
            var structure=Weight(3)+Weight(1);for(var i=0;i<192;i++)
            {
                var angle=i/192d*Math.PI*2+t*.015;var bands=frame?.Bands??ReadOnlyMemory<float>.Empty;var band=bands.Length>0?bands.Span[(i%96)*bands.Length/96]*settings.Intensity:.2;var length=.035+band*(.12+Noise(i)*.55)+beat*.12;
                var pos=new Vector3((float)(Math.Cos(angle)*(2.12+length/2)),(float)(Math.Sin(angle)*(2.12+length/2)),.06f);pos=Vector3.Lerp(pos,new((float)((i/191d-.5)*16),(float)(Weight(3)*(length*2-1.3)+Weight(1)*(2+Math.Sin(i*.08+t*.1))),-4),(float)structure)+new Vector3(0,1.35f,-2.5f);
                var direction=Vector3.Transform(Vector3.UnitY,Matrix4x4.CreateRotationZ((float)((angle-Math.PI/2)*(1-structure))))*(float)(length*(1+structure*7)/2);Line(pos-direction,pos+direction,.025f,Color(0,1,1.3*(1-retro*.6)));
            }
            var architecture=Weight(2)+Weight(3)+Weight(5)*.6+Weight(9)*.7;for(var i=0;i<12;i++)Ring((float)(2.6+i*.28+Math.Sin(t*.22-i*.22)*.16),.018f,6,Matrix4x4.CreateRotationZ((float)(Math.Sin(t*.08)*.18+i*(.08*Weight(5)+.015)))*At(0,1.35f,-2.5f-i*1.25f),Color(i,architecture*(.12+energy*.15)*settings.Intensity));
        }
        if(settings.Geometry&&!only&&!soft)
        {
            for(var i=0;i<5;i++)Ring((.8f+i*.47f)*(float)(1+release*.15+beat*.025),.018f,100,Matrix4x4.CreateRotationX(-MathF.PI/2)*At(0,-.015f,0),Color(i%2!=0?0:2,(.3+release*.4+Math.Sin(t*1.5-i)*.08)*(.4+presence*.6)));
            if(!overlay)for(var i=0;i<=32;i++){var x=-13+i*26f/32;var color=new Vector4(.035f,.028f,.07f,.35f);Line(new(x,-.04f,-13),new(x,-.04f,13),.008f,color);Quad(new(-13,-.04f,x-.004f),new(-13,-.04f,x+.004f),new(13,-.04f,x+.004f),new(13,-.04f,x-.004f),color);}
            for(var i=0;i<4;i++)for(var j=0;j<180;j++)
            {
                Vector3 P(double u,double v){var a=u*Math.PI*2+t*.12+i*1.5708;var r=2.4+Math.Sin(a*3+t*.2)*.22+energy*.2;return new((float)(Math.Cos(a)*r),(float)(Math.Sin(a)*r*.65+1.3+(v-.5)*(.012+energy*.025)),(float)(-1.3+Math.Sin(a*2+i)*1.4));}
                var u=j/180d;var v=(j+1)/180d;Quad(P(u,0),P(u,1),P(v,1),P(v,0),Color(i%2!=0?1:2,Math.Pow(Math.Max(0,Math.Sin(u*Math.PI)),.3)*.7,1.6));
            }
            for(var i=0;i<72;i++)
            {
                var angle=Noise(i+30)*Math.PI*2+t*.035*(i%2!=0?1:-1);var r=3.3+Noise(i+100)*6;var pos=new Vector3((float)(Math.Cos(angle)*r),(float)(Math.Sin(angle)*r*.7+1.5),(float)(-2-Noise(i+200)*9));pos=Vector3.Lerp(pos,new((i%9-4)*1.5f,(float)(i/9*1.1-2.5+Math.Sin(t*.3+i)*.35),pos.Z),(float)Weight(5));pos.X=(float)(pos.X*(1-Weight(3))+(i%2!=0?1:-1)*(3+Noise(i)*2)*Weight(3));
                var size=(float)(.13*(.4+Noise(i)*2)*(1+beat*.3)*(1-retro*.45));var transform=Matrix4x4.CreateFromYawPitchRoll((float)t*.1f,(float)t*.12f+i,(float)angle)*Matrix4x4.CreateTranslation(pos);Vector3 P(Vector3 p)=>Vector3.Transform(p*size,transform);
                for(var side=0;side<4;side++){var a=side*MathF.PI/2;var b=(side+1)*MathF.PI/2;var ca=new Vector3(MathF.Cos(a),0,MathF.Sin(a));var cb=new Vector3(MathF.Cos(b),0,MathF.Sin(b));Triangle(P(Vector3.UnitY),P(ca),P(cb),Color(0,1,.3+side*.18));Triangle(P(-Vector3.UnitY),P(cb),P(ca),Color(1,1,.3+energy*.25));}
            }
        }
        ActiveEffect? Strongest(string type)=>show.Active.Where(e=>e.Event.Type==type).MaxBy(e=>e.Envelope);var fan=Strongest("fan");var burst=Strongest("burst");var floor=Strongest("floor");var comet=Strongest("comet");var riser=Strongest("riser");var power=settings.Effects*settings.Intensity*(settings.Motion<.5?.3:1);
        if(settings.Atmosphere&&!only&&!soft)
        {
            for(var i=0;i<16;i++){var sweep=fan==null?0:Math.Sin(fan.Progress*Math.PI);var rotation=(i%2!=0?1:-1)*(.12+i/2*.12+sweep*.35*settings.Motion);var transform=Matrix4x4.CreateScale(1,(float)(6+(riser?.Progress??0)*3),1)*Matrix4x4.CreateRotationZ((float)rotation)*At(i%2!=0?3:-3,.05f,-2.2f);Vector3 P(float x,float y)=>Vector3.Transform(new(x*(.015f+y*.24f),y,0),transform);Quad(P(-.5f,0),P(.5f,0),P(.5f,1),P(-.5f,1),Color(i+(fan?.Event.Variant??0),((fan?.Envelope??0)*.18+(riser?.Envelope??0)*.08)*power));}
        }
        if(settings.Geometry&&!only&&!soft&&floor!=null)for(var i=0;i<4;i++){var progress=Math.Max(0,floor.Progress-i*.08);var size=(float)(.5+progress*(5+i)*settings.Motion);Ring(.97f*size,.06f*size,i%2!=0?6:96,Matrix4x4.CreateRotationZ((float)(i*.3+t*.08))*Matrix4x4.CreateRotationX(-MathF.PI/2)*At(0,.012f+i*.004f,0),Color(i,floor.Envelope*(1-progress)*.6*power));}
        if(settings.Foreground&&!only)
        {
            if(!soft)for(var i=0;i<(settings.Quality=="balanced"?2600:5200);i++){var seed=Noise(i+18000);var pos=new Vector3((float)((Noise(i+1)-.5)*32+Math.Sin(t*.1+seed*40)*.5),(float)(Mod((Noise(i+6000)-.5)*22+t*(.08+seed*.15)+11,22)-11),(float)(-22+Noise(i+12000)*29));var kick=Math.Max(impact,release*.55);pos.X*=(float)(1+kick*.13);pos.Y*=(float)(1+kick*.13);Sprite(pos,7+seed*14,9,Color(2,(.15+seed*.5)*(1+energy*(1+release*.55)*.3)));}
            if(burst!=null)for(var i=0;i<(settings.Quality=="balanced"?1200:2400);i++){var seed=Noise(i);var a=Noise(i+2400)*Math.PI*2+burst.Event.Variant;var h=Noise(i+4800)*2-1;var spread=Math.Sqrt(1-h*h);var speed=2+Noise(i+7200)*5;var age=burst.Progress;var motion=settings.Motion*(soft?.35:1);var pos=new Vector3((float)(Math.Cos(a)*spread),(float)h,(float)(Math.Sin(a)*spread))*(float)(.2+age*speed*motion)+new Vector3(0,1.5f-(float)(age*age*1.5*motion),-2);Sprite(pos,18+seed*20,8,new(Vector3.Lerp(colors[0],colors[2],(float)seed)*1.7f,(float)(burst.Envelope*power*(1-age)*(.3+seed*.7)*(soft?.28:1))),soft?.8:1);}
            if(comet!=null&&!soft)for(var i=0;i<32;i++){var age=Math.Max(0,comet.Progress-i%8*.025);var side=i<16?-1:1;var pos=new Vector3((float)(side*(2+age*5*settings.Motion)),(float)(1+Math.Sin(age*Math.PI)*3+i/8*.35),(float)(-3-Noise(i)*3));var direction=Vector3.Transform(Vector3.UnitY*(float)(.12+age*.25),Matrix4x4.CreateRotationZ((float)(side*(Math.PI*.3-age))));Line(pos-direction,pos+direction,(float)(.04+(1-i%8/8d)*.05),Color(2,comet.Envelope*.7*power));}
            if(!soft)for(var i=0;i<6;i++){var last=data?.Cues.LastOrDefault(c=>c.Type=="impact"&&c.Time<=time);var age=last==null?-1:time-last.Time-(i-1)*.12;var opacity=(i==0?tension*.45:age>=0&&age<2.2?Math.Pow(1-age/2.2,2)*.7*settings.Intensity:0)*settings.Effects*settings.Motion;Ring((float)(i==0?3.5-tension*2*settings.Motion:.4+Math.Max(0,age)*(3+i*.35)*settings.Motion),.03f,120,Matrix4x4.CreateRotationZ((float)(i*.18+time*.04))*At(0,1.4f,i==0?-.7f:(float)(-.7-i*.25+Math.Max(0,age)*.8)),Color(i%2!=0?1:2,opacity));}
        }
        foreach(var actor in actors.Where(a=>a.Visible))
        {
            var model=actor.Model;var transform=actor.Transform;
            if(settings.Dancer&&!only&&!soft&&model.Rig.TryGetValue("head",out var head)){var point=Vector3.Transform(model.Nodes[head].World.Translation,transform)+new Vector3(0,.32f,0);for(var i=0;i<2;i++)Ring(.24f+i*.055f,.012f,60,Matrix4x4.CreateRotationX(MathF.PI/2-.28f)*Matrix4x4.CreateRotationZ((float)Math.Sin(t*.5)*.1f)*Matrix4x4.CreateTranslation(point),Color(i==0?2:0,1));}
            for(var hand=0;hand<2;hand++)if(model.Rig.TryGetValue(hand==0?"lefthand":"righthand",out var node))
            {
                var key=((object)model,hand);if(!trails.TryGetValue(key,out var points))trails[key]=points=[];if(points.Count>0&&(time<points[^1].Time||time-points[^1].Time>.2))points.Clear();if(points.Count==0||time!=points[^1].Time)points.Add((time,Vector3.Transform(model.Nodes[node].World.Translation,transform)));points.RemoveAll(p=>p.Time<time-.38);
                if(settings.HandTrails&&settings.Dancer)for(var j=1;j<points.Count;j++)Line(points[j-1].Point,points[j].Point,.009f,Color(hand==0?2:1,j/(double)points.Count*(.2+energy*.4+release*.3)));
            }
        }
        if(count==0)return;var context=engine.Context;var mapped=context.Map(buffer,MapMode.WriteDiscard);fixed(EffectVertex* source=vertices)Buffer.MemoryCopy(source,(void*)mapped.DataPointer,vertices.Length*40,count*40);context.Unmap(buffer,0);
        context.OMSetBlendState(blend);context.OMSetDepthStencilState(depth);context.IASetInputLayout(layout);context.IASetVertexBuffer(0,buffer,40);context.VSSetShader(vertex);context.PSSetShader(pixel);context.Draw((uint)count,0);
    }
    public void Dispose(){buffer.Dispose();vertex.Dispose();pixel.Dispose();layout.Dispose();blend.Dispose();depth.Dispose();}
    public void Release(object model){foreach(var key in trails.Keys.Where(k=>ReferenceEquals(k.Item1,model)).ToArray())trails.Remove(key);}
}

