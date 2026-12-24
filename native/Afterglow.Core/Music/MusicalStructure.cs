using static Afterglow.Core.Music.MathEx;
namespace Afterglow.Core.Music;

public static class MusicalStructure
{
    public const double FrameLatency=512.0/11025;
    public static Hits PickOnsets(float[] series,double dt,double latency=FrameLatency,double minimumGap=.07)
    {
        var times=new List<float>();var strengths=new List<float>();var local=Boxcar(series,Math.Max(2,Round(.23/dt)));var floor=Quantile(series,.5)*.5+.04;var last=double.NegativeInfinity;
        for(var i=2;i<series.Length-2;i++)
        {
            var value=series[i];if(value<local[i]*1.45+floor||value<series[i-1]||value<series[i+1]||value<series[i-2]||value<series[i+2])continue;var time=i*dt+latency;
            if(time-last<minimumGap){if(value>strengths[^1]){strengths[^1]=value;times[^1]=(float)time;last=time;}continue;}
            times.Add((float)time);strengths.Add(value);last=time;
        }
        var peak=Quantile(strengths,.95);if(peak==0)peak=1;return new(){Times=times.ToArray(),Strengths=strengths.Select(s=>(float)Clamp(s/peak)).ToArray()};
    }
    public static (float[] Curve,float[] Onset) VocalPresence(float[] coarse,int frames,int bins,double frameDt,double binHz)
    {
        var harmonic=new float[frames*bins];var percussive=new float[frames*bins];var tr=Math.Max(2,Round(.14/frameDt));const int fr=4;var scratch=new float[Math.Max(tr*2+1,fr*2+1)];
        for(var b=0;b<bins;b++)for(var f=0;f<frames;f++){var n=0;for(var k=Math.Max(0,f-tr);k<=Math.Min(frames-1,f+tr);k++)scratch[n++]=coarse[k*bins+b];Array.Sort(scratch,0,n);harmonic[f*bins+b]=scratch[n>>1];}
        for(var f=0;f<frames;f++)for(var b=0;b<bins;b++){var n=0;for(var k=Math.Max(0,b-fr);k<=Math.Min(bins-1,b+fr);k++)scratch[n++]=coarse[f*bins+k];Array.Sort(scratch,0,n);percussive[f*bins+b]=scratch[n>>1];}
        var lo=Math.Max(1,Round(250/binHz));var hi=Math.Min(bins-1,Round(3500/binHz));var level=new float[frames];var motion=new float[frames];var ratio=new float[frames];var onset=new float[frames];var previous=new float[bins];
        for(var f=0;f<frames;f++)
        {
            double harm=0,total=0,shift=0,rise=0;
            for(var b=lo;b<=hi;b++){var i=f*bins+b;double h=harmonic[i],p=percussive[i];var mask=h*h/(h*h+p*p+1e-9);var value=coarse[i]*mask;var weight=b*binHz<300?.6:b*binHz>3000?.7:1;harm+=value*weight;total+=coarse[i]*weight;shift+=Math.Abs(value-previous[b]);rise+=Math.Max(0,value-previous[b]);previous[b]=(float)value;}
            level[f]=(float)harm;ratio[f]=(float)(harm/(total+1e-9));motion[f]=(float)(shift/(harm+1e-9));onset[f]=(float)rise;
        }
        var levelPeak=Quantile(level,.97);if(levelPeak==0)levelPeak=1;var slow=Boxcar(level,Round(.5/frameDt));var fast=Boxcar(level,1);
        var swell=Boxcar(fast.Select((v,i)=>(float)(Math.Abs(v-slow[i])/(slow[i]+1e-6))).ToArray(),Round(.4/frameDt));var pitch=Boxcar(motion,Round(.3/frameDt));
        var swellPeak=Quantile(swell,.9);if(swellPeak==0)swellPeak=1;var pitchPeak=Quantile(pitch,.9);if(pitchPeak==0)pitchPeak=1;
        var raw=level.Select((v,f)=>(float)(Clamp(v/levelPeak)*Clamp((ratio[f]-.22)/.45)*Clamp(.25+.45*Clamp(swell[f]/swellPeak)+.45*Clamp(pitch[f]/pitchPeak)))).ToArray();
        var curve=Boxcar(raw,Round(.3/frameDt));var floor=Quantile(curve,.3);var top=Quantile(curve,.95);
        for(var f=0;f<frames;f++)curve[f]=(float)(Clamp((curve[f]-floor)/(top-floor+1e-6))*Clamp(raw[f]*4+.25));return(curve,onset);
    }
    public static List<VocalSegment> VocalSegments(float[] curve,double dt,double threshold=.5)
    {
        var segments=new List<VocalSegment>();var start=-1;
        for(var i=0;i<=curve.Length;i++){var on=i<curve.Length&&curve[i]>=threshold;if(on&&start<0)start=i;if(!on&&start>=0){var s=new VocalSegment{Start=start*dt,End=i*dt};var previous=segments.LastOrDefault();if(previous!=null&&s.Start-previous.End<.45)previous.End=s.End;else segments.Add(s);start=-1;}}
        return segments.Where(s=>s.End-s.Start>=.8).Select(s=>{s.Strength=Mean(curve,(int)Math.Floor(s.Start/dt),(int)Math.Ceiling(s.End/dt));return s;}).ToList();
    }
    public sealed record Structure(List<Drop> Drops,List<Build> Builds,float[] Curve,int Downbeat,float[] Intensity);
    private sealed record Candidate(int Beat,double Score,double Post);
    public static Structure Detect(AnalysisData d)
    {
        var period=60/d.Bpm;var count=Math.Max(0,(int)Math.Floor((d.Duration-d.Offset)/period));
        int Frame(double time)=>Math.Clamp(Round(time/d.Dt),0,d.Energy.Length);
        var e=new float[count];var b=new float[count];var t=new float[count];var s=new float[count];
        for(var k=0;k<count;k++){var a=Frame(d.Offset+k*period);var end=Math.Max(a+1,Frame(d.Offset+(k+1)*period));e[k]=(float)Mean(d.Energy,a,end);b[k]=(float)Mean(d.Bass,a,end);t[k]=(float)Mean(d.Treble,a,end);}
        if(d.Hits.TryGetValue("snare",out var snare))foreach(var time in snare.Times){var k=(int)Math.Floor((time-d.Offset)/period+.08);if(k>=0&&k<count)s[k]++;}
        float[] Normalize(float[] values){var lo=Quantile(values,.05);var hi=Quantile(values,.95);return values.Select(v=>(float)Clamp((v-lo)/(hi-lo+1e-6),0,1.25)).ToArray();}
        var intensity=Normalize(e.Select((v,k)=>(float)(.45*v+.55*b[k])).ToArray());var bn=Normalize(b);var en=Normalize(e);
        var level=Math.Max(Quantile(intensity,.5),.65*Quantile(intensity,.95));var candidates=new List<Candidate>();
        if(!d.Silent&&count>=32)for(var k=8;k<count-8;k++)
        {
            var post8=Mean(intensity,k,k+8);var post16=Mean(intensity,k,k+16);if(post16<level||post16<post8*.8)continue;if(Mean(intensity,k,k+4)-Mean(intensity,k-4,k)<.1)continue;
            var gap=0;while(gap<6&&k-1-gap>=0&&intensity[k-1-gap]<post8*.55)gap++;var start=k-gap;
            var gainE=Mean(en,k,k+8)-Mean(en,start-16,start);var gainI=post8-Mean(intensity,start-16,start);double area=0;
            for(var j=k-32;j<k;j++)area+=Clamp(post8-(j>=0?intensity[j]:post8));var rise=Math.Max(0,Mean(en,start-4,start)-Mean(en,start-16,start-8));var score=gainE+.5*gainI+.6*area/32+.4*rise;if(score>=.22)candidates.Add(new(k,score,post16));
        }
        candidates=candidates.OrderByDescending(x=>x.Score).ToList();var best=candidates.FirstOrDefault()?.Score??0;var accepted=new List<Candidate>();
        foreach(var c in candidates){if(c.Score<Math.Max(.35,best*.35))break;if(!accepted.Any(a=>Math.Abs(a.Beat-c.Beat)<24))accepted.Add(c);}accepted=accepted.OrderBy(x=>x.Beat).ToList();
        var votes=new double[4];for(var k=2;k<count;k++)votes[k%4]+=Math.Pow(Math.Max(0,intensity[k]-(intensity[k-1]+intensity[k-2])/2),2);foreach(var a in accepted)votes[a.Beat%4]+=a.Score;var downbeat=Array.IndexOf(votes,votes.Max());
        var series=d.Energy.Select((v,i)=>(float)(.45*v+.55*d.Bass[i])).ToArray();var drops=new List<Drop>();
        foreach(var candidate in accepted)
        {
            var target=Mean(series,Frame(d.Offset+(candidate.Beat+1)*period),Frame(d.Offset+(candidate.Beat+8)*period));if(target==0)target=1e-6;
            double Arrival(int k){var f=Frame(d.Offset+k*period);var width=Math.Max(1,Round(period/d.Dt));return Math.Min(1,Mean(series,f,f+width*2)/target)-Mean(series,f-width,f)/target;}
            var chosen=candidate.Beat;var strength=double.NegativeInfinity;
            for(var k=candidate.Beat-4;k<=candidate.Beat+4;k++){if(k<4||k>=count-4)continue;var value=Arrival(k)-(k%4==downbeat?0:.06);if(value>strength){strength=value;chosen=k;}}
            if(drops.Count>0&&chosen-drops[^1].Beat<16)continue;drops.Add(new(){Beat=chosen,Score=candidate.Score,Strength=Clamp(.55+candidate.Post*.45)});
        }
        if(d.DropEdits is{} edits)
        {
            foreach(var time in edits.Remove){var index=drops.FindIndex(x=>Math.Abs(d.Offset+x.Beat*period-time)<period*2);if(index>=0)drops.RemoveAt(index);}
            foreach(var time in edits.Add){var beat=Round((time-d.Offset)/period);if(beat<4||beat>=count-1||drops.Any(x=>Math.Abs(x.Beat-beat)<8))continue;drops.Add(new(){Beat=beat,Score=1,Strength=Clamp(.55+Mean(intensity,beat,beat+16)*.45),Manual=true});}
            drops.Sort((a,z)=>a.Beat.CompareTo(z.Beat));
        }
        var builds=new List<Build>();
        for(var index=0;index<drops.Count;index++)
        {
            var drop=drops[index];var floor=index>0?drops[index-1].Beat+8:0;var postB=Mean(bn,drop.Beat,drop.Beat+8);var postI=Mean(intensity,drop.Beat,drop.Beat+8);
            bool Withheld(int a,int z)=>Mean(bn,a,z)<postB*.82||Mean(intensity,a,z)<postI*.8||Mean(t,(a+z)>>1,z)>Mean(t,a,(a+z)>>1)*1.04;
            var length=8;if(Withheld(drop.Beat-16,drop.Beat-8))length=16;if(length==16&&Withheld(drop.Beat-32,drop.Beat-16)&&Withheld(drop.Beat-24,drop.Beat-16))length=32;
            var start=Math.Max(floor,drop.Beat-length);if(drop.Beat-start<4)continue;
            var rolls=Enumerable.Range(start,drop.Beat-start).Select(k=>s[k]>=4?4:s[k]>=2?2:1).ToArray();var end=d.Offset+drop.Beat*period;var reference=Mean(d.Energy,Frame(end-period*6),Frame(end-period*2));double? gap=null;
            for(var f=Frame(end-.12);f>=Frame(end-period*2);f--){if(Mean(d.Energy,f-1,f+2)<reference*.45)gap=f*d.Dt;else break;}
            builds.Add(new(){Start=d.Offset+start*period,End=end,StartBeat=start,EndBeat=drop.Beat,Rolls=rolls,Gap=gap!=null&&end-gap>=period*.3?gap:null,Drop=index});
        }
        var curve=new float[d.Energy.Length];var riser=Boxcar(d.Treble.Select((v,i)=>(float)(v+(i<d.HighFlux.Length?d.HighFlux[i]:0)*.5)).ToArray(),Math.Max(1,Round(period/d.Dt)));
        foreach(var build in builds)
        {
            var a=Frame(build.Start);var z=Frame(build.End);var baseline=a<riser.Length?riser[a]:0;double top=baseline;for(var f=a;f<z;f++)top=Math.Max(top,riser[f]);double held=0;
            for(var f=a;f<z;f++){var progress=(double)(f-a)/Math.Max(1,z-a);var measured=Clamp((riser[f]-baseline)/(top-baseline+1e-6));held=Math.Max(held,Clamp(.6*Math.Pow(progress,1.5)+.4*measured));curve[f]=(float)(build.Gap!=null&&f*d.Dt>=build.Gap?1:held);}
        }
        foreach(var drop in drops)drop.Time=d.Offset+drop.Beat*period;return new(drops,builds,curve,downbeat,intensity);
    }
}
