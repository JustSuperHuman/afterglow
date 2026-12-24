using Afterglow.Core.Models;
using Afterglow.Core.Music;
using static Afterglow.Core.Music.MathEx;

namespace Afterglow.Core.Animation;

public sealed record CrewMember(string Id,string Style,double Height,double Lag);
public sealed record CrewSpot(double X,double Z,double Turn=0);
public sealed class CrewStint {public double Start,End=double.PositiveInfinity;public int Spot;public string Enter="",Exit="";}
public sealed record RoutineCue(string Id,double Time,bool Loop,double Weight);
public sealed class CrewPair {public required MotionLibrary.Entry A,B;public double Fps,Turn,Duration;public bool Loop;}
public sealed class CrewGag
{
    public string Kind="",Move="",Then="",Label="";public double Beats,Start,End,Duration;public List<int> Cast=[];public Dictionary<int,int> Spots=[];public List<CrewSpot> Centres=[];public int Star;public CrewPair? Pair;public MotionLibrary.Entry[] Sets=[];
}
public sealed class CrewSchedule
{
    public double Period,Entrance,Finale;public List<CrewGag> Windows=[];public List<CrewStint>[] Stints=Marshmallows.Crew.Select(_=>new List<CrewStint>()).ToArray();
}
public static partial class Marshmallows
{
    public static readonly CrewMember[] Crew=[new("marshmallow-mal","street",1.05,0),new("marshmallow-pinky","flow",1,1),new("marshmallow-toast","club",1.15,.5),new("marshmallow-minty","cinematic",1.05,1.5),new("marshmallow-lilac","flow",1,2),new("marshmallow-sky","street",.95,2.5),new("marshmallow-bitty","club",.6,3)];
    public static readonly CrewSpot[] Spots=[new(-2.05,-.05,.35),new(2.05,-.05,-.35),new(-2.85,-1.6,.3),new(2.85,-1.6,-.3),new(-1.2,-2.2,.15),new(1.2,-2.2,-.15),new(1.15,1.2,-.25),new(-1.15,1.2,.25),new(0,-2.7)];
    private static readonly CrewSpot[] CoupleSpots=[new(-2.6,-2.3),new(2.6,-2.3),new(0,-3.1)];
    private static readonly (string Kind,int Beats)[] Gags=[("domino",12),("team",20),("flip",10),("partners",16),("inflate",8),("workout",20),("conga",20),("team",20),("tower",16),("partners",16),("swap",8),("workout",20)];
    private static readonly string[] Entrances=["spring","drop","slide","cannon","walk"],Exits=["walk","sink","launch","roll","yank"];
    private const double Move=2,In=3;
    private static double Cycle(double duration)=>Math.Max(.05,duration)-Math.Min(.32,Math.Max(.05,duration)*.12);
    private sealed class RandomStream(uint seed)
    {
        public double Next(){unchecked{seed+=0x6D2B79F5;var t=(seed^(seed>>15))*(1|seed);t=(t+(t^(t>>7))*(61|t))^t;return (t^(t>>14))/4294967296d;}}
        public T Pick<T>(IReadOnlyList<T> list)=>list[(int)Math.Floor(Next()*list.Count)%list.Count];
        public List<T> Shuffle<T>(IEnumerable<T> list)=>list.Select(v=>(Sort:Next(),Value:v)).OrderBy(p=>p.Sort).Select(p=>p.Value).ToList();
    }
    public static CrewSchedule Schedule(AnalysisData data,int[] available,MotionLibrary.Entry[] moves)
    {
        var period=60/data.Bpm;var impacts=data.Cues.Where(c=>c.Type=="impact").Select(c=>c.Time).ToArray();var end=data.Live?double.PositiveInfinity:data.Duration;var entrance=impacts.Length>0?impacts[0]:data.Live?double.PositiveInfinity:end*.2;var finale=double.IsFinite(end)?end-8*period:double.PositiveInfinity;
        var schedule=new CrewSchedule{Period=period,Entrance=entrance,Finale=finale};var random=new RandomStream(unchecked((uint)Round(data.Bpm*1000+data.Duration*10+available.Length)));var phrases=data.Phrases.Where(p=>p.Start>entrance+4*period&&p.Start<finale-4*period).ToArray();var peak=Math.Max(1e-6,phrases.Select(p=>p.Energy).DefaultIfEmpty(0).Max());
        var triggers=impacts.Skip(1).Concat(data.Phrases.Select(p=>p.Start)).Where(t=>t>entrance+16*period).Order().ToArray();var pools=new[]{"team","workout","pair"}.ToDictionary(k=>k,k=>random.Shuffle(moves.Where(m=>m.Kind==k&&(k!="pair"||m.Role=="a"))));var used=new Dictionary<string,int>();
        MotionLibrary.Entry Next(string kind){var number=used.GetValueOrDefault(kind);used[kind]=number+1;return pools[kind][number%pools[kind].Count];}
        string? Needs(string kind)=>kind is "team" or "workout"?kind:kind=="partners"?"pair":null;var menu=Gags.Where(g=>Needs(g.Kind) is not{} kind||pools[kind].Count>0).ToArray();var freeAt=entrance+16*period;
        foreach(var start in triggers)
        {
            if(start<freeAt||available.Length==0)continue;var option=menu[schedule.Windows.Count%menu.Length];var gag=new CrewGag{Kind=option.Kind,Beats=option.Beats,Start=start};
            if(gag.Kind=="team"){var m=Next("team");gag.Move=m.Id;gag.Label=m.Label;gag.Duration=m.Clip.Duration;}
            else if(gag.Kind=="workout"){var a=Next("workout");var b=Next("workout");gag.Move=a.Id;gag.Then=b.Id;gag.Label=a.Label+", then "+b.Label.ToLowerInvariant();gag.Sets=[a,b];}
            else if(gag.Kind=="partners")
            {
                var a=Next("pair");var b=moves.FirstOrDefault(x=>x.Pair==a.Pair&&x.Role=="b");if(b==null||a.Path==null||b.Path==null||Math.Min(a.Path.Length,b.Path.Length)<4)continue;var n=Math.Min(a.Path.Length,b.Path.Length)/2;var gaps=Enumerable.Range(0,n).Select(i=>Math.Sqrt(Math.Pow(a.Path[i*2]-b.Path[i*2],2)+Math.Pow(a.Path[i*2+1]-b.Path[i*2+1],2))).ToArray();var loop=gaps.Max()-gaps.Min()<.15;var duration=Math.Min(a.Clip.Duration,b.Clip.Duration);
                gag.Beats=loop?18:Round(Clamp(Math.Ceiling(duration/period)+2*In,12,34));gag.Move=a.Pair??"";gag.Label=a.Label;gag.Pair=new(){A=a,B=b,Fps=a.Fps,Turn=a.Turn,Loop=loop,Duration=duration};
            }
            gag.End=start+gag.Beats*period;if(gag.End>finale-4*period)break;schedule.Windows.Add(gag);freeAt=gag.End+8*period;
        }
        var lead=3.5*period;bool Locked(double t)=>schedule.Windows.Any(w=>t>=w.Start-lead-period&&t<w.End+period);var stints=schedule.Stints;
        CrewStint? Current(int i)=>stints[i].LastOrDefault() is{} s&&double.IsPositiveInfinity(s.End)?s:null;List<int> Present()=>available.Where(i=>Current(i)!=null).ToList();
        void BringOn(int i,double time,string? style=null)
        {
            if(Current(i)!=null)return;var last=stints[i].LastOrDefault();var at=last==null?time:Math.Max(time,last.End+(Move+.5)*period);var taken=Present().Select(k=>Current(k)!.Spot).ToHashSet();var open=Enumerable.Range(0,Spots.Length).Where(k=>!taken.Contains(k)).ToArray();stints[i].Add(new(){Start=at,Spot=random.Pick(open.Length>0?open:Enumerable.Range(0,Spots.Length).ToArray()),Enter=style??random.Pick(Entrances)});
        }
        void SendOff(int i,double time){var s=Current(i)!;s.End=time;s.Exit=random.Pick(Exits);}bool Rested(int i,double t)=>t>=Current(i)!.Start+(Move+8)*period;
        var events=new List<(double Time,string Kind,Phrase? Phrase,CrewGag? Gag)>{(entrance,"open",null,null)};events.AddRange(phrases.Select(p=>(p.Start,"phrase",(Phrase?)p,(CrewGag?)null)));events.AddRange(schedule.Windows.Select(w=>(w.Start-lead,"gag",(Phrase?)null,(CrewGag?)w)));events.Add((finale,"finale",null,null));
        foreach(var e in events.Where(e=>double.IsFinite(e.Time)).OrderBy(e=>e.Time))
        {
            if(e.Kind=="open"){var order=random.Shuffle(available).Take(Math.Min(3,available.Length)).ToArray();for(var k=0;k<order.Length;k++)BringOn(order[k],e.Time+k*.5*period);}
            else if(e.Kind=="phrase")
            {
                if(Locked(e.Time))continue;var on=Present();var target=Round(Clamp(2+e.Phrase!.Energy/peak*3.4,Math.Min(2,available.Length),Math.Min(5,available.Length)));var leaving=Math.Max(0,on.Count-target)+(on.Count>=target&&random.Next()<.6?1:0);var tired=random.Shuffle(on.Where(i=>Rested(i,e.Time))).Take(leaving).ToArray();for(var k=0;k<tired.Length;k++)SendOff(tired[k],e.Time+k*.5*period);
                var benched=random.Shuffle(available.Where(i=>Current(i)==null&&!tired.Contains(i))).Take(Math.Max(0,target-(on.Count-tired.Length))).ToArray();for(var k=0;k<benched.Length;k++)BringOn(benched[k],e.Time+(k+1)*period);
            }
            else if(e.Kind=="gag")
            {
                var w=e.Gag!;var on=Present();List<int> cast;
                if(w.Kind is "domino" or "conga" or "team" or "workout")cast=available.ToList();else if(w.Kind=="partners"){cast=on.Count>=2?on.Take(6).ToList():on.Concat(available.Where(i=>!on.Contains(i)).Take(2-on.Count)).ToList();cast=cast.Take(cast.Count-cast.Count%2).ToList();}else if(w.Kind=="tower")cast=available.OrderByDescending(i=>Crew[i].Height).Take(4).ToList();else cast=on.Count>=3?on:on.Concat(available.Where(i=>!on.Contains(i)).Take(3-on.Count)).ToList();
                var late=cast.Where(i=>Current(i)==null).ToArray();for(var k=0;k<late.Length;k++)BringOn(late[k],e.Time+k*.2*period,k%2!=0?"slide":"drop");cast=cast.Where(i=>Current(i)!.Start+Move*period<=w.Start+period).ToList();if(w.Kind=="partners")cast=cast.Take(cast.Count-cast.Count%2).ToList();if(w.Kind=="inflate"&&cast.Count>0)w.Star=random.Pick(cast);
                w.Cast=w.Kind is "tower" or "partners"?cast:cast.OrderBy(i=>Spots[Current(i)!.Spot].X).ToList();foreach(var i in w.Cast)w.Spots[i]=Current(i)!.Spot;
                if(w.Kind=="partners")
                {
                    w.Cast=w.Cast.OrderBy(i=>Spots[w.Spots[i]].X).ToList();var free=Enumerable.Range(0,CoupleSpots.Length).ToList();for(var c=0;c<w.Cast.Count/2;c++){var a=Spots[w.Spots[w.Cast[c*2]]];var b=Spots[w.Spots[w.Cast[c*2+1]]];var mx=(a.X+b.X)/2;var mz=(a.Z+b.Z)/2;var k=free.OrderBy(i=>Math.Sqrt(Math.Pow(CoupleSpots[i].X-mx,2)+Math.Pow(CoupleSpots[i].Z-mz,2))).FirstOrDefault();free.Remove(k);w.Centres.Add(CoupleSpots[k]);}
                }
            }
            else{var off=available.Where(i=>Current(i)==null).ToArray();for(var k=0;k<off.Length;k++)BringOn(off[k],e.Time+k*.5*period,k%2!=0?"cannon":"spring");}
        }
        return schedule;
    }
    private static double RoutineWeight(double b,double beats,double lead=1.5)=>Ease((b-lead)/1)*(1-Ease((b-(beats-lead-1))/1));
    private static RoutineCue GroupCue(CrewGag g,double b,double period)
    {
        var weight=RoutineWeight(b,g.Beats,In);if(g.Kind=="team")return new(g.Move,Math.Max(0,(b-In)*period),true,weight);var half=g.Beats/2;var second=b>=half;var set=g.Sets[second?1:0];var cycle=Cycle(set.Clip.Duration);var reps=Math.Max(1,Round(cycle/period));var since=second?b-half:b-In;var gap=second?Ease((b-half)/.6):1-Ease((b-(half-.6))/.6);return new(set.Id,Math.Max(0,since/reps)*cycle,true,weight*gap);
    }
    public static RoutineCue? EnsembleCue(double time,CrewSchedule schedule){var g=schedule.Windows.FirstOrDefault(w=>time>=w.Start&&time<w.End&&w.Kind is "team" or "workout");return g!=null&&g.Cast.Count>0?GroupCue(g,(time-g.Start)/schedule.Period,schedule.Period):null;}
}
