using System.Numerics;
using Afterglow.Core.Music;
using static Afterglow.Core.Music.MathEx;

namespace Afterglow.Core.Animation;

public sealed record ShowScene(double Start,int World,string Kind,double Transition);
public sealed record ShowEvent(string Type,double Time,double Duration,double Strength,int Variant);
public sealed record ActiveEffect(ShowEvent Event,double Progress,double Envelope);
public sealed record ShowState(int World,int Previous,double Mix,ActiveEffect[] Active);
public sealed record FinishState(double Scan,double Grain,double Vignette,double Aberration,double Track,double TrackY,double Roll,double RollStrength);
public sealed class ShowScore
{
    public List<ShowScene> Scenes {get;}=[];public List<ShowEvent> Events {get;}=[];
    public static readonly string[] Worlds=["Nebula sanctuary","Aurora curtains","Hyperspace","Neon cathedral","Solar eclipse","Prism garden","Outrun horizon","Copper bars","Plasma arcade","Checker tunnel"];
    private static readonly Dictionary<string,int[]> Choices=new(){["intro"]=[0,1,5],["ambient"]=[0,1,8],["break"]=[1,5,8,0],["build"]=[3,7,4,2],["drop"]=[2,6,4,9,3,5],["groove"]=[5,3,8,1,2,6],["outro"]=[1,6,0,5]};
    public ShowScore(AnalysisData? data)
    {
        if(data==null)return;var period=60/data.Bpm;var impacts=data.Cues.Where(c=>c.Type=="impact").ToArray();var lastWorld=-1;var visits=new Dictionary<string,int>();
        void Add(string type,double time,double duration,double strength,int variant=0){if(time<0||time>=data.Duration||data.Silent)return;Events.Add(new(type,time,Math.Min(duration,data.Duration-time),Clamp(strength),variant));}
        for(var i=0;i<data.Phrases.Count;i++)
        {
            var phrase=data.Phrases[i];var pool=Choices.GetValueOrDefault(phrase.Kind,Choices["groove"]);var n=visits[phrase.Kind]=visits.GetValueOrDefault(phrase.Kind,-1)+1;var world=pool[n%pool.Length];if(world==lastWorld)world=pool[(n+1)%pool.Length];
            var impact=impacts.FirstOrDefault(c=>Math.Abs(c.Time-phrase.Start)<=period*4);var start=phrase.Kind=="drop"&&impact!=null?impact.Time:phrase.Start;Scenes.Add(new(start,world,phrase.Kind,Math.Min(period*(phrase.Kind=="drop"?1:4),(phrase.End-phrase.Start)*.45)));lastWorld=world;
            if(phrase.Energy<.08)continue;var busy=phrase.Kind=="drop";var spacing=busy?4:8;
            for(var beat=(int)Math.Ceiling((phrase.Start-data.Offset)/period/spacing)*spacing;;beat+=spacing)
            {
                var nominal=data.Offset+beat*period;if(nominal>=phrase.End)break;var time=data.Beats.FirstOrDefault(b=>b.Index==beat)?.Time??nominal;
                if(time<phrase.Start||time>=phrase.End||impacts.Any(c=>Math.Abs(c.Time-time)<period*2))continue;var slot=Round(beat/(double)spacing);var types=busy?new[]{"fan","comet","floor","burst"}:new[]{"fan","comet","floor"};Add(types[(int)Mod(slot,types.Length)],time,period*(busy?3:4),phrase.Energy*(busy?.85:.5),slot);
            }
            if(phrase.Kind=="build"&&!impacts.Any(c=>c.Time>=phrase.Start&&c.Time<=phrase.End+period*4))Add("riser",phrase.Start,phrase.End-phrase.Start,phrase.Energy,i);
        }
        for(var i=0;i<impacts.Length;i++)
        {
            var cue=impacts[i];var build=data.Builds.FirstOrDefault(b=>Math.Abs(b.End-cue.Time)<period*1.5);var start=Math.Max(0,build!=null?Math.Min(build.Start,cue.Time-period*4):cue.Time-period*8);
            Add("riser",start,cue.Time-start,cue.Strength,i);Add("burst",cue.Time,period*6,cue.Strength,i);Add("fan",cue.Time,period*4,cue.Strength,i+1);Add("floor",cue.Time,period*4,cue.Strength,i);Add("comet",cue.Time+period*2,period*4,cue.Strength*.8,i);
        }
        Scenes.Sort((a,b)=>a.Start.CompareTo(b.Start));Events.Sort((a,b)=>a.Time.CompareTo(b.Time));
    }
    public ShowState Sample(double time,string mode)
    {
        var index=Math.Max(0,Scenes.FindLastIndex(s=>s.Start<=time));var scene=Scenes.ElementAtOrDefault(index);var journey=mode.StartsWith("auto",StringComparison.Ordinal);int Map(int w)=>mode switch{"auto-classic"=>new[]{0,1,2,3,4,5,4,3,0,2}[w],"auto-retro"=>new[]{8,7,9,7,6,8,6,7,8,9}[w],_=>w};
        var world=!journey&&int.TryParse(mode,out var fixedWorld)&&fixedWorld>=0&&fixedWorld<10?fixedWorld:Map(scene?.World??0);var previous=journey?Map(Scenes.ElementAtOrDefault(Math.Max(0,index-1))?.World??scene?.World??0):world;var mix=scene==null?1:Ease((time-scene.Start)/Math.Max(.01,scene.Transition));
        return new(world,previous,mix,Events.Where(e=>time>=e.Time&&time<e.Time+e.Duration).Select(e=>{var p=(time-e.Time)/Math.Max(.001,e.Duration);return new ActiveEffect(e,p,(e.Type=="riser"?Ease(p):Ease(p/.08)*(1-Ease((p-.15)/.85)))*e.Strength);}).ToArray());
    }
    public static double RetroClock(double beat,int anchor,string tempo,bool reduced)=>(beat-anchor)*(tempo=="half"?.5:tempo=="double"?2:1)*(reduced?.25:1);
    public static FinishState Finish(StudioSettings settings,ShowState show,double kick,double impact,double clock,bool reduced,bool overlay)
    {
        var look=overlay?"off":settings.Finish;var (always,world,scan,grain,vignette,hit,track,tape)=look switch{"off"=>(0d,0d,0d,0d,0d,0d,0d,0d),"crt"=>(1d,0d,.3,.2,.4,.5,.6,0d),"vhs"=>(1d,0d,.22,.6,.5,.8,1d,1d),_=>(0d,1d,.32,.35,.35,.5,.8,0d)};
        var retro=(show.Previous>=6?1:0)*(1-show.Mix)+(show.World>=6?1:0)*show.Mix;var strength=Clamp(settings.FinishStrength,0,1.5);var motion=reduced?.3:1;var presence=Clamp(always+world*Clamp(retro))*strength;
        var crossing=show.Mix>0&&show.Mix<1&&show.World!=show.Previous&&((show.World>=6)!=(show.Previous>=6)||always>.5);var tracking=crossing?Math.Sin(show.Mix*Math.PI)*.9:0;var y=1-show.Mix;
        var burst=show.Active.FirstOrDefault(e=>e.Event.Type=="burst"&&e.Progress<.12);if(burst!=null&&tape>0&&burst.Envelope*tape>tracking){tracking=burst.Envelope*tape;y=1-burst.Progress/.12;}
        return new(presence*scan*(settings.FinishScan?1:0),presence*grain*(settings.FinishGrain?1:0),presence*vignette*(settings.FinishGrain?1:0),(presence*.15+kick*presence*.35+impact*hit*presence)*settings.Intensity*motion*(settings.FinishFringe?1:0),tracking*track*strength*settings.Effects*motion*(settings.FinishTrack?1:0),y,Mod(clock/4),tape*presence*.5*(settings.FinishScan?1:0));
    }
}

public static class ColorJourney
{
    private static readonly Dictionary<string,Vector3[]> Palettes=Catalog.Load().Palettes.ToDictionary(p=>p.Key,p=>p.Value.Select(Hex).ToArray());
    private static Vector3 Hex(string text){var n=Convert.ToInt32(text.TrimStart('#'),16);double Linear(int x){var c=x/255d;return c<=.04045?c/12.92:Math.Pow((c+.055)/1.055,2.4);}return new((float)Linear((n>>16)&255),(float)Linear((n>>8)&255),(float)Linear(n&255));}
    private static Vector3 Lab(Vector3 c)
    {
        var l=Math.Cbrt(.4122214708*c.X+.5363325363*c.Y+.0514459929*c.Z);var m=Math.Cbrt(.2119034982*c.X+.6806995451*c.Y+.1073969566*c.Z);var s=Math.Cbrt(.0883024619*c.X+.2817188376*c.Y+.6299787005*c.Z);
        return new((float)(.2104542553*l+.7936177850*m-.0040720468*s),(float)(1.9779984951*l-2.4285922050*m+.4505937099*s),(float)(.0259040371*l+.7827717662*m-.8086757660*s));
    }
    private static Vector3 Rgb(double L,double a,double b)
    {
        var l=Math.Pow(L+.3963377774*a+.2158037573*b,3);var m=Math.Pow(L-.1055613458*a-.0638541728*b,3);var s=Math.Pow(L-.0894841775*a-1.291485548*b,3);
        return new((float)(4.0767416621*l-3.3077115913*m+.2309699292*s),(float)(-1.2684380046*l+2.6097574011*m-.3413193965*s),(float)(-.0041960863*l-.7034186147*m+1.707614701*s));
    }
    private static Vector3 Gamut(double L,double C,double hue)
    {
        Vector3 Color(double chroma)=>Rgb(L,Math.Cos(hue)*chroma,Math.Sin(hue)*chroma);bool Valid(Vector3 v)=>v.X>=0&&v.X<=1&&v.Y>=0&&v.Y<=1&&v.Z>=0&&v.Z<=1;var value=Color(C);if(Valid(value))return value;double lo=0,hi=C;for(var i=0;i<15;i++){var mid=(lo+hi)/2;if(Valid(Color(mid)))lo=mid;else hi=mid;}return Vector3.Clamp(Color(lo),Vector3.Zero,Vector3.One);
    }
    public static Vector3[] Sample(string palette,double beat,string mode,bool reduced,double pace)
    {
        var bases=Palettes.GetValueOrDefault(palette,Palettes["ultraviolet"]);if(mode=="locked")return bases;var p=Math.Max(0,beat)*pace/(reduced?64:16);var turn=(mode=="spectrum"?p/5:(p-.045*Math.Sin(p*Math.PI*2))/6)*Math.PI*2;var mix=Smooth(p);
        return bases.Select((basis,i)=>{var lab=Lab(basis);var phase=i*2.094;var harmony=Math.Sin(p*.73+phase)*(.28+i*.19)+Math.Sin(p*.31-phase)*.24;var hue=Math.Atan2(lab.Z,lab.Y)+turn+harmony;var lightness=Clamp(lab.X,.72,.87)+.018*Math.Sin(p*.46+phase);var chroma=Clamp(Math.Sqrt(lab.Y*lab.Y+lab.Z*lab.Z),.105,.18)*(.94+.14*Math.Sin(p*.57-phase));var color=Gamut(lightness,chroma,hue);if(mix>=1)return color;var blended=Vector3.Lerp(lab,Lab(color),(float)mix);return Gamut(blended.X,Math.Sqrt(blended.Y*blended.Y+blended.Z*blended.Z),Math.Atan2(blended.Z,blended.Y));}).ToArray();
    }
}
