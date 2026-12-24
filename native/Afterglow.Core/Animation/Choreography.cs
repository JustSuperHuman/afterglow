using System.Numerics;
using Afterglow.Core.Music;
using static Afterglow.Core.Music.MathEx;
namespace Afterglow.Core.Animation;

public sealed class Motif
{
    public string Name {get;set;}="";
    public int[] Counts {get;set;}=[];
    public string[] Families {get;set;}=[];
    public double Groove {get;set;}
}
public sealed record PoseSignature(Quaternion[] Rotations,double[] Velocities,double[] Contacts);
public sealed class MotionProfile
{
    public required MotionInfo Info;
    public required PoseSampler Sampler;
    public double Beats;
    public double Ground;
    public Contact[] Contacts=[];
    public Func<double,PoseSignature> Signature=null!;
}
public sealed class Segment
{
    public int Motion,Upper,Index,Act,Drop,Phrase,Slot;
    public double Phase,UpperPhase,UpperWeight,UpperBeats,NativeBeats,StartBeat,EndBeat,Start,End,Groove,Facing,Energy,Pace,Rate,Hold,Vocal,MatchCost;
    public string Role="groove",Label="",Combo="",Motif="",ActName="";
    public bool Routine,FullBody;
    public Segment Copy()=>(Segment)MemberwiseClone();
}
public static class Choreography
{
    private static readonly Catalog Catalog=Catalog.Load();
    private sealed record Impact(double Beat,bool Expected);
    private sealed record Routine(double Start,double End,int Motion,double Rate,string Role,double Phase=0);
    // Half, single or double time for a counted take: the pace the section asks for, halved while
    // it would rush the steps more than 30% past the tempo they were danced at.
    public static double CountedRate(double bpm,double tempo=124,double pace=1){var rate=pace>=2?2:pace<=.5?.5:1;while(rate>.5&&bpm*rate>tempo*1.3)rate/=2;return rate;}
    private sealed class Region {public double Start,End,Energy,Pace;public string Kind="";}
    public static int ActAt(double[] impacts,double beat,double start,double end,bool live)
    {
        var reached=impacts.Count(c=>c<=beat+1e-6);if(live)return Math.Min(3,reached);if(impacts.Length==0)return (int)Clamp(1+Math.Floor(3*(beat-start)/Math.Max(1e-6,end-start)),1,3);return impacts.Length>=3?reached:(int)Math.Ceiling(reached*3.0/impacts.Length);
    }
    private static bool Unlocked(string id,int act)=>Catalog.DebutAct.GetValueOrDefault(id,1)<=Math.Max(1,act);
    private static (Motif Value,int Index,int Phrase,int Slot,string Family) MotifAt(double beat,string style)
    {
        var phrase=Math.Max(0,(int)Math.Floor(beat/16));var index=style=="flow"?new[]{0,3,5}[phrase%3]:style=="street"?new[]{1,2,4,0}[phrase%4]:phrase%Catalog.Motifs.Length;var motif=Catalog.Motifs[index];var local=Mod(beat,16);var edge=0;var slot=0;
        while(slot<motif.Counts.Length-1&&local>=edge+motif.Counts[slot])edge+=motif.Counts[slot++];return(motif,index,phrase,slot,motif.Families[slot]);
    }
    public static double Travel(Segment s,double beat)
    {
        var x=beat-s.StartBeat;var length=s.EndBeat-s.StartBeat;if(s.Hold>0&&x>length-s.Hold){var u=Clamp((x-length+s.Hold)/s.Hold);x=length-s.Hold+s.Hold*(u-2.5*Math.Pow(u,4)+3*Math.Pow(u,5)-Math.Pow(u,6));}
        var groove=s.Hold>0?0:s.Groove*Math.Pow(Math.Sin(Math.PI*x),3);return(x+groove)*s.Rate;
    }
    public static double PhaseAt(Segment s,double beat,bool upper=false)=>(upper?s.UpperPhase:s.Phase)+Travel(s,beat)/(upper?s.UpperBeats:s.NativeBeats);
    private static List<Routine> Routines(AnalysisData d,MotionProfile[] profiles,StudioSettings settings,List<Impact> impacts)
    {
        var result=new List<Routine>();if(d.Silent)return result;var period=60/d.Bpm;double ToBeat(double t)=>(t-d.Offset)/period;
        var spanStart=ToBeat(d.From);var spanEnd=ToBeat(d.Duration);var candidates=Enumerable.Range(0,profiles.Length).Where(i=>profiles[i].Info.Routine&&profiles[i].Beats>=16&&(profiles[i].Info.Styles==null||profiles[i].Info.Styles!.Contains(settings.DanceStyle))&&!(settings.DanceStyle=="flow"&&profiles[i].Info.Family is not ("flow" or "latin"))).ToArray();
        if(candidates.Length==0)return result;var sections=new List<Region>();
        foreach(var p in d.Phrases)
        {
            if(p.Energy<.16||p.Kind is not ("drop" or "groove"))continue;var start=Math.Max(spanStart,ToBeat(p.Start));var end=Math.Min(spanEnd,ToBeat(p.End));var previous=sections.LastOrDefault();
            if(previous!=null&&previous.Kind==p.Kind&&Math.Abs(previous.End-start)<.001&&previous.Pace==p.Pace)previous.End=end;else sections.Add(new(){Start=start,End=end,Energy=p.Energy,Kind=p.Kind,Pace=p.Pace});
        }
        var uses=new Dictionary<string,int>();var resume=new Dictionary<string,double>();
        foreach(var section in sections)
        {
            var spans=new List<(double A,double B)>{(section.Start,section.End)};
            foreach(var impact in impacts)
            {
                var left=impact.Beat-16;var right=impact.Beat+4;var next=new List<(double,double)>();
                foreach(var(a,b)in spans){if(right<=a||left>=b)next.Add((a,b));else{if(Math.Min(b,left)-a>=16)next.Add((a,Math.Min(b,left)));if(b-Math.Max(a,right)>=16)next.Add((Math.Max(a,right),b));}}spans=next;
            }
            foreach(var(a,b)in spans)
            {
                var start=Math.Ceiling(a/4)*4;
                while(b-start>=16)
                {
                    var room=Math.Floor((b-start)/4)*4;var subdivision=d.Bpm<95&&section.Kind=="drop"?2:1;
                    var pace=settings.DancePace=="half"?.5:settings.DancePace=="full"?subdivision:(section.Pace<=.5?.5:1)*subdivision;var baseRate=Math.Min(132/d.Bpm,pace);
                    var act=ActAt(impacts.Where(x=>!x.Expected).Select(x=>x.Beat).ToArray(),start,spanStart,spanEnd,d.Live);var best=-1;double bestCost=double.PositiveInfinity,bestCounts=0,bestRate=0,bestFrom=0;
                    foreach(var i in candidates)
                    {
                        var p=profiles[i];if(!Unlocked(p.Info.Id,act)||p.Info.Family=="martial"&&(section.Kind!="drop"||section.Energy<.55))continue;
                        // A counted take was measured against its own soundtrack: one clip count is one beat. It keeps an exact
                        // half, single or double rate so every step lands on the beat, may fill twice the span, and a later use
                        // carries on from the phrase where the last one stopped. Any 32 counts of it already read as a routine.
                        var counted=p.Info.Counted;var rate=counted?CountedRate(d.Bpm,p.Info.Tempo>0?p.Info.Tempo:124,pace):baseRate;var from=counted?resume.GetValueOrDefault(p.Info.Id):0;
                        var counts=Math.Min(Math.Min(room,counted?128:64),Math.Max(16,Math.Ceiling((p.Beats-from)/rate/4)*4));var completion=counted?Math.Min(1,counts/32):Math.Min(1,counts*rate/p.Beats);if(completion<.45)continue;
                        var cost=uses.GetValueOrDefault(p.Info.Id)*1.2+(result.LastOrDefault()?.Motion==i?2:0)+(1-completion)*.6+Math.Abs(p.Info.Energy-section.Energy)*.5+Noise(start*7+i*31)*.4+(Catalog.DebutAct.GetValueOrDefault(p.Info.Id)==act&&!uses.ContainsKey(p.Info.Id)?-.9:0)+(counted?-.1:0);
                        if(cost<bestCost){best=i;bestCost=cost;bestCounts=counts;bestFrom=from;bestRate=counted?rate:Math.Min(rate,p.Beats/counts);}
                    }
                    if(best<0)break;var chosen=profiles[best];result.Add(new(start,start+bestCounts,best,bestRate,section.Kind=="drop"?"drive":"groove",bestFrom/chosen.Beats));
                    // Resume on the next eight-count phrase; start over once too little is left.
                    if(chosen.Info.Counted){var next=Math.Ceiling((bestFrom+bestCounts*bestRate)/8-1e-9)*8;resume[chosen.Info.Id]=chosen.Beats-next>=16?next:0;}
                    var id=chosen.Info.Id;uses[id]=uses.GetValueOrDefault(id)+1;start+=bestCounts+8;
                }
            }
        }
        return result;
    }
    public static List<Segment> Arrange(AnalysisData d,MotionProfile[] profiles,StudioSettings settings)
    {
        if(profiles.Length==0)return [];var style=settings.DanceStyle;var period=60/d.Bpm;double ToBeat(double t)=>(t-d.Offset)/period;var startBeat=ToBeat(d.From);var endBeat=ToBeat(d.Duration);
        var impacts=d.Cues.Where(c=>c.Type=="impact").Select(c=>new Impact(ToBeat(c.Time),false)).ToList();var approaching=impacts.Concat(d.Expected.Select(c=>new Impact(ToBeat(c.Time),true))).OrderBy(c=>c.Beat).ToList();
        var routines=Routines(d,profiles,settings,approaching);var points=new HashSet<double>{startBeat,endBeat};
        for(double b=0;b<endBeat;b+=16){var motif=MotifAt(b,style);var edge=b;foreach(var count in motif.Value.Counts){if(edge>startBeat&&edge<endBeat)points.Add(edge);edge+=count;}}
        foreach(var c in approaching)foreach(var distance in new[]{-16,-8,-4,-1,0,4,8,16,32}){var b=c.Beat+distance;if(b>startBeat&&b<endBeat)points.Add(b);}
        foreach(var build in d.Builds)
        {
            var impact=approaching.Find(c=>Math.Abs(c.Beat-build.EndBeat)<1);if(impact==null)continue;var gap=build.Gap.HasValue?ToBeat(build.Gap.Value):build.EndBeat-1;
            foreach(var b in new[]{(double)build.StartBeat,impact.Beat-4,Math.Min(impact.Beat-.5,gap)})if(b>startBeat&&b<endBeat)points.Add(b);
            foreach(var b in new[]{impact.Beat-16,impact.Beat-1})if(b<build.StartBeat||b>gap)points.Remove(b);
        }
        foreach(var p in d.Phrases)foreach(var time in new[]{p.Start,p.End}){var b=ToBeat(time);if(b>startBeat&&b<endBeat)points.Add(b);}
        foreach(var r in routines){points.RemoveWhere(p=>p>=r.Start-1e-8&&p<=r.End+1e-8);points.Add(r.Start);points.Add(r.End);}
        var sorted=points.Order().ToArray();var boundaries=new List<double>{sorted[0]};
        foreach(var b in sorted.Skip(1)){if(b-boundaries[^1]<.3){var reserved=routines.Any(r=>r.Start==b||r.End==b);if((reserved||b==endBeat)&&boundaries.Count>1)boundaries.RemoveAt(boundaries.Count-1);else if(b!=endBeat)continue;}boundaries.Add(b);}
        var sequence=new List<Segment>();var used=new Dictionary<int,int>();
        for(var i=0;i<boundaries.Count-1;i++)
        {
            var start=boundaries[i];var end=boundaries[i+1];var middle=(start+end)/2;var routine=routines.Find(r=>Math.Abs(r.Start-start)<1e-8);var motif=MotifAt(middle,style);var family=style=="club"&&motif.Slot%2==1?"footwork":motif.Family;
            var time=d.Offset+middle*period;var phrase=d.Phrases.Find(p=>time>=p.Start&&time<p.End)??d.Phrases.LastOrDefault();var next=approaching.Find(c=>c.Beat>middle);var last=impacts.FindLast(c=>c.Beat<=middle);
            var until=next==null?double.PositiveInfinity:next.Beat-middle;var since=last==null?double.PositiveInfinity:middle-last.Beat;var role=phrase?.Pace<=.5?"calm":"groove";
            if(phrase?.Kind is "outro" or "break")role="release";if(since<4)role="impact";else if(since<32&&phrase?.Kind=="drop")role=(int)Math.Floor(since/4)%2!=0?"answer":"drive";else if(phrase?.Kind=="drop")role=i%3==1?"answer":"drive";
            var build=d.Builds.Find(b=>next!=null&&Math.Abs(next.Beat-b.EndBeat)<1&&middle>=b.StartBeat);var gapBeat=build?.Gap is{} gap?ToBeat(gap):(build?.EndBeat??0)-1;
            if(build!=null)role=middle>=gapBeat||until<=.5?"suspense":until<=4?"surge":until<=8?"lift":"rise";else if(until<=16)role=until<=1?"suspense":until<=8?"lift":"rise";
            if(d.Silent||(phrase?.Energy??0)<.025)role="calm";if(routine!=null)role=routine.Role;
            var energy=Clamp(phrase?.Energy??.4);var pace=role is "calm" or "release"?.5:role=="rise"?.7:1;var subdivision=(d.Bpm<95&&new[]{"impact","drive","answer","lift"}.Contains(role)?2:1)*(role=="surge"&&d.Bpm<150?2:1);
            var rate=routine?.Rate??(settings.DancePace=="half"?(role=="surge"?1:.5):settings.DancePace=="full"?subdivision:pace*subdivision);
            double vocal=0;var n=0;for(var j=Math.Max(0,(int)Math.Floor(Math.Max(0,d.Offset+start*period)/d.Dt));j<Math.Min(d.Vocal.Length,Math.Ceiling((d.Offset+end*period)/d.Dt));j+=4){vocal+=d.Vocal[j];n++;}if(n>0)vocal/=n;
            var singing=vocal>.55&&new[]{"groove","answer","calm","release","rise"}.Contains(role);var previous=sequence.LastOrDefault();var signature=previous==null?null:profiles[previous.Motion].Signature(PhaseAt(previous,start));
            var act=ActAt(impacts.Select(c=>c.Beat).ToArray(),middle,startBeat,endBeat,d.Live);var drop=impacts.Count(c=>c.Beat<=middle);var opened=Catalog.Pools[role].Where(id=>Unlocked(id,act)).ToArray();var permitted=opened.Length>0?opened:Catalog.Pools[role];
            var lastMartial=sequence.FindLast(s=>profiles[s.Motion].Info.Family=="martial");var martial=routine==null&&energy>=.5&&style is "cinematic" or "street"&&(lastMartial==null||start-lastMartial.EndBeat>=8)&&(role=="impact"||previous?.Routine==true||motif.Phrase%3==1)&&profiles.Any(p=>p.Info.Family=="martial"&&!p.Info.Routine&&permitted.Contains(p.Info.Id)&&p.Beats<=(end-start)*rate+1e-8);
            var best=-1;double bestPhase=0,bestCost=double.PositiveInfinity;var available=profiles.Any(p=>permitted.Contains(p.Info.Id));
            for(var m=0;m<profiles.Length&&routine==null;m++)
            {
                var p=profiles[m];var meta=p.Info;if(available&&!permitted.Contains(meta.Id)||!Unlocked(meta.Id,act)&&opened.Length>0||martial&&meta.Family!="martial"||meta.Styles!=null&&!meta.Styles.Contains(style)||meta.Family=="turn"&&previous?.FullBody==true||meta.FullBody&&p.Beats>(end-start)*rate+1e-8||meta.Family=="martial"&&(energy<.5||previous!=null&&profiles[previous.Motion].Info.Family=="martial")||style=="flow"&&meta.Family is "hits" or "turn"&&role!="impact"||style=="street"&&meta.Family=="latin"&&profiles.Length>4)continue;
                for(var k=0;k<(meta.FullBody?1:8);k++)
                {
                    var phase=k/8.0;var candidate=p.Signature(phase);var match=signature==null?0:SignatureCost(signature,candidate);double repeat=previous?.Motion==m?1.1:0;
                    if(previous?.Motion!=m){var recent=sequence.TakeLast(10).ToArray();for(var j=0;j<recent.Length;j++)if(recent[j].Motion==m)repeat+=.12+(double)j/recent.Length*.2;}
                    var desired=role is "impact" or "drive"?.9:role is "calm" or "release"?.25:energy;var familyCost=(meta.Family==family?-.22:0)+(singing&&meta.Family is "flow" or "arms"?-.3:0);var club=style=="club"&&meta.Family is "footwork" or "latin"?-.35:0;var call=motif.Index==1&&motif.Slot==2?sequence.Find(s=>s.Phrase==motif.Phrase&&s.Slot==0):null;
                    var cost=match*2.4+Math.Abs(meta.Energy-desired)*.5+repeat+familyCost+(call?.Motion==m?-.35:0)+club+(meta.FullBody&&meta.Family!="martial"?-.18:0)+used.GetValueOrDefault(m)*.07+(Catalog.DebutAct.GetValueOrDefault(meta.Id)==act&&!used.ContainsKey(m)?role=="impact"?-.8:-.4:0)+Noise(i*103+m*13+k)*.22;
                    if(cost<bestCost){bestCost=cost;best=m;bestPhase=phase;}
                }
            }
            if(routine!=null){best=routine.Motion;bestPhase=routine.Phase;bestCost=0;}if(best<0)best=i%profiles.Length;var chosen=profiles[best];var upper=best;var upperPhase=bestPhase;double upperWeight=0;
            if(routine==null&&!chosen.Info.FullBody&&settings.Complexity>.1&&chosen.Info.Family=="footwork"&&role!="suspense")
            {
                var pool=Enumerable.Range(0,profiles.Length).Where(m=>profiles[m].Info.Upper&&m!=best&&Unlocked(profiles[m].Info.Id,act)&&Math.Abs(profiles[m].Info.Energy-energy)<.5&&!(style=="flow"&&profiles[m].Info.Family=="hits")).ToArray();
                if(pool.Length>0){upper=pool[(int)Math.Floor(Noise(i*79+11)*pool.Length)];upperWeight=settings.Complexity*(role=="impact"?.32:singing?.7:.52);var score=double.PositiveInfinity;for(var k=0;k<8;k++){var cost=SignatureCost(chosen.Signature(bestPhase),profiles[upper].Signature(k/8.0),true);if(cost<score){score=cost;upperPhase=k/8.0;}}}
            }
            used[best]=used.GetValueOrDefault(best)+1;var reach=act>=3?1.5:act==2?1.2:1;
            var segment=new Segment{Motion=best,Phase=bestPhase,Index=i,Act=act,Drop=drop,ActName=Catalog.ActNames[Math.Min(act,Catalog.ActNames.Length-1)],Phrase=motif.Phrase,Slot=motif.Slot,Motif=motif.Value.Name,Groove=role is "calm" or "release" or "suspense"?0:motif.Value.Groove,Facing=chosen.Info.Family=="turn"?0:(motif.Slot%2!=0?-1:1)*(style=="street"?.22:.14)*reach,StartBeat=start,EndBeat=end,Start=Math.Max(0,d.Offset+start*period),End=Math.Min(d.Duration,d.Offset+end*period),Role=role,Combo=role=="impact"&&drop>0?$"Drop {drop} · {Catalog.CombinationNames[role]}":role is "groove" or "drive" or "answer"?motif.Value.Name:Catalog.CombinationNames[role],Energy=energy,Pace=pace,Rate=rate,NativeBeats=chosen.Beats,Upper=upper,UpperPhase=upperPhase,UpperBeats=profiles[upper].Beats,UpperWeight=upperWeight,Hold=role=="suspense"?Math.Min(build!=null?2:.8,end-start):0,Vocal=vocal,MatchCost=bestCost,Label=chosen.Info.Label+(upperWeight>0?" + "+profiles[upper].Info.Label:"")};
            if(routine!=null){segment.Routine=true;segment.Groove=0;segment.Facing=0;segment.Motif="Section routine";segment.Combo=$"{chosen.Info.Label} / {Round(end-start)} counts";}
            else if(chosen.Info.FullBody){segment.FullBody=true;segment.Groove=0;segment.Facing=0;var cycles=Math.Max(1,Math.Floor((end-start)*rate/chosen.Beats+1e-8));segment.Rate=cycles*chosen.Beats/(end-start);segment.Combo=role=="impact"&&drop>0?$"Drop {drop} · {chosen.Info.Label}":$"{(chosen.Info.Family=="martial"?"Martial accents":"Party moves")} / {chosen.Info.Label}";}
            sequence.Add(segment);
        }
        return sequence;
    }
    public static double SignatureCost(PoseSignature a,PoseSignature b,bool upperOnly=false)
    {
        double cost=0,weight=0;for(var i=0;i<Math.Min(a.Rotations.Length,b.Rotations.Length);i++){var w=upperOnly?i>=3&&i<9?1:.1:i>=9?1.5:1;var dot=Math.Abs(Quaternion.Dot(a.Rotations[i],b.Rotations[i]));cost+=Math.Acos(Clamp(dot,-1,1))/Math.PI*w;cost+=Math.Min(2,Math.Abs(a.Velocities[i]-b.Velocities[i]))*.025*w;weight+=w;}
        var contacts=upperOnly?0:a.Contacts.Select((v,i)=>Math.Abs(v-(i<b.Contacts.Length?b.Contacts[i]:0))*.06).Sum();return cost/Math.Max(1,weight)+contacts;
    }
    public static (Segment Segment,double Weight)[] Active(List<Segment> sequence,double beat,double bpm,double fluidity)
    {
        if(sequence.Count==0)return [];var lo=0;var hi=sequence.Count-1;while(lo<hi){var mid=(lo+hi+1)/2;if(sequence[mid].StartBeat<=beat)lo=mid;else hi=mid-1;}var left=lo;var right=lo+1;
        double Width(int index)=>Math.Min((.32+fluidity*.55)*bpm/60,Math.Min((sequence[index].EndBeat-sequence[index].StartBeat)*.7,(index>0?sequence[index-1].EndBeat-sequence[index-1].StartBeat:4)*.7))*(sequence[index].Role=="impact"?.6:1);
        if(lo>0&&beat-sequence[lo].StartBeat<Width(lo)/2){left=lo-1;right=lo;}if(right>=sequence.Count)return[(sequence[lo],1)];var mix=Smooth((beat-sequence[right].StartBeat)/Math.Max(.01,Width(right))+.5);
        return mix<=0?[(sequence[left],1)]:mix>=1?[(sequence[right],1)]:[(sequence[left],1-mix),(sequence[right],mix)];
    }
    public static List<Segment> SpliceLive(List<Segment> previous,List<Segment> next,double from,bool urgent,double offset,double period)
    {
        var kept=previous.Where(s=>s.StartBeat<from&&s.EndBeat>from-64).Select(s=>s.Copy()).ToList();var spanning=kept.LastOrDefault();var split=from;if(spanning!=null){if(spanning.EndBeat>from){if(urgent)spanning.EndBeat=from;else split=spanning.EndBeat;}else split=spanning.EndBeat;}
        var incoming=next.Where(s=>s.EndBeat>split+1).Select(s=>s.Copy()).ToList();if(incoming.Count>0)incoming[0].StartBeat=split;else if(spanning!=null)spanning.EndBeat=Math.Max(spanning.EndBeat,next.LastOrDefault()?.EndBeat??spanning.EndBeat);
        var all=kept.Concat(incoming).ToList();for(var i=0;i<all.Count;i++){all[i].Index=i;all[i].Start=Math.Max(0,offset+all[i].StartBeat*period);all[i].End=offset+all[i].EndBeat*period;}return all;
    }
}
