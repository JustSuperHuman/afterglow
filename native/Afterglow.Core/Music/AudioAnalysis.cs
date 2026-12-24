using static Afterglow.Core.Music.MathEx;

namespace Afterglow.Core.Music;

/// <summary>Native translation of the deterministic full-track analyzer. FFT buffers intentionally use float32, matching the original.</summary>
public static class AudioAnalysis
{
    public static void Fft(float[] real,float[] imag)
    {
        var n=real.Length;
        for(int i=1,j=0;i<n;i++) {var bit=n>>1;for(;(j&bit)!=0;bit>>=1)j^=bit;j^=bit;if(i<j){(real[i],real[j])=(real[j],real[i]);(imag[i],imag[j])=(imag[j],imag[i]);}}
        for(var len=2;len<=n;len<<=1)
        {
            var angle=-2*Math.PI/len;var wr=Math.Cos(angle);var wi=Math.Sin(angle);
            for(var i=0;i<n;i+=len)
            {
                double r=1,im=0;
                for(var j=0;j<len/2;j++) {var a=i+j;var b=a+len/2;var br=real[b]*r-imag[b]*im;var bi=real[b]*im+imag[b]*r;real[b]=(float)(real[a]-br);imag[b]=(float)(imag[a]-bi);real[a]+=(float)br;imag[a]+=(float)bi;var next=r*wr-im*wi;im=r*wi+im*wr;r=next;}
            }
        }
    }
    public static AnalysisData Analyze(float[] samples,int sampleRate=11025,IProgress<double>? progress=null,CancellationToken cancellation=default)
    {
        if(samples.Length==0||sampleRate<=0)throw new ArgumentException("Audio is empty or invalid.");
        const int size=1024,hop=256,bands=24,coarseBins=100;
        var count=Math.Max(1,(samples.Length+hop-1)/hop);var coarseFrames=(count+1)/2;
        var d=new AnalysisData { Duration=(double)samples.Length/sampleRate,Dt=(double)hop/sampleRate,Energy=new float[count],Bass=new float[count],Treble=new float[count],Flux=new float[count],LowFlux=new float[count],HighFlux=new float[count],Spectrum=new float[count*bands],Waveform=new float[1000],Vocal=new float[count] };
        var coarse=new float[coarseFrames*coarseBins];var real=new float[size];var imag=new float[size];var previous=new float[size/2];var window=Enumerable.Range(0,size).Select(i=>(float)(.5-.5*Math.Cos(2*Math.PI*i/(size-1)))).ToArray();
        for(var f=0;f<count;f++)
        {
            double rms=0;
            for(var j=0;j<size;j++){var index=f*hop+j;var s=index<samples.Length?samples[index]:0;real[j]=s*window[j];imag[j]=0;rms+=s*s;}
            d.Energy[f]=(float)Math.Sqrt(rms/size);Fft(real,imag);
            double lo=0,hi=0,onset=0,low=0,high=0;
            for(var j=1;j<size/2;j++)
            {
                var freq=(double)j*sampleRate/size;var mag=Math.Log(1+Math.Sqrt((double)real[j]*real[j]+(double)imag[j]*imag[j]));
                var band=Math.Clamp((int)Math.Floor(Math.Log2(freq/35)/Math.Log2(5500.0/35)*bands),0,bands-1);
                d.Spectrum[f*bands+band]+=(float)mag;if(freq<220)lo+=mag;if(freq>2500)hi+=mag;
                var rise=Math.Max(0,mag-previous[j]);if(freq<5000)onset+=rise;if(freq<150)low+=rise;else if(freq>1500&&freq<5000)high+=rise;
                if(j<=coarseBins*4&&(f&1)==0)coarse[(f>>1)*coarseBins+((j-1)>>2)]+=(float)mag;previous[j]=(float)mag;
            }
            d.Bass[f]=(float)lo;d.Treble[f]=(float)hi;d.Flux[f]=(float)onset;d.LowFlux[f]=(float)low;d.HighFlux[f]=(float)high;
            if(f%250==0){cancellation.ThrowIfCancellationRequested();progress?.Report((double)f/count*.8);}
        }
        for(var i=0;i<d.Waveform.Length;i++){var start=(int)((long)i*samples.Length/d.Waveform.Length);var end=(int)((long)(i+1)*samples.Length/d.Waveform.Length);float peak=0;for(var j=start;j<end;j++)peak=Math.Max(peak,Math.Abs(samples[j]));d.Waveform[i]=peak;}
        d.Silent=Quantile(d.Energy,.95)<.0001;
        foreach(var series in new[]{d.Energy,d.Bass,d.Treble,d.Flux,d.LowFlux,d.HighFlux}){var peak=Quantile(series,.98);if(peak==0)peak=1;for(var i=0;i<count;i++)series[i]=(float)Clamp(series[i]/peak,0,1.5);}
        for(var band=0;band<bands;band++){var b=band;var peak=Quantile(Enumerable.Range(0,count).Select(i=>d.Spectrum[i*bands+b]),.98);if(peak==0)peak=1;for(var i=0;i<count;i++)d.Spectrum[i*bands+band]=(float)Clamp(d.Spectrum[i*bands+band]/peak);}
        var novelty=new float[count];
        for(var i=0;i<count;i++)novelty[i]=(float)Math.Max(0,d.Flux[i]-Mean(d.Flux,i-12,i+13)*.8);
        double bestBpm=120,bestScore=double.NegativeInfinity;var scores=new List<double>();
        for(double bpm=70;bpm<=180;bpm+=.5)
        {
            var lag=60/bpm/d.Dt;double score=0;
            for(var i=(int)Math.Ceiling(lag*2);i<count;i++){var p=i-lag;var k=(int)Math.Floor(p);var mix=p-k;score+=novelty[i]*(novelty[k]*(1-mix)+novelty[k+1]*mix);score+=novelty[i]*novelty[Round(i-lag*2)]*.4;}
            score*=1+.08*Math.Exp(-Math.Pow((bpm-125)/30,2));scores.Add(score);if(score>bestScore){bestScore=score;bestBpm=bpm;}
        }
        var smooth=novelty.Select((v,i)=>(float)(v+(i>0?novelty[i-1]:0)*.5+(i+1<count?novelty[i+1]:0)*.5)).ToArray();
        double offset=0,phaseScore=-1;
        foreach(var center in new[]{bestBpm,bestBpm*2,bestBpm/2}.Where(b=>b>=70&&b<=180))
        for(var bpm=Math.Max(70,center-1.5);bpm<=Math.Min(180,center+1.5);bpm+=.05)
        {
            cancellation.ThrowIfCancellationRequested();var period=60/bpm;
            for(double phase=0;phase<period;phase+=d.Dt){double sum=0;var n=0;for(var t=phase;t<d.Duration;t+=period){var p=t/d.Dt;var i=(int)Math.Floor(p);var fraction=p-i;sum+=(i<count?smooth[i]:0)*(1-fraction)+(i+1<count?smooth[i+1]:0)*fraction;n++;}var score=sum/Math.Sqrt(Math.Max(1,n));if(score>phaseScore){phaseScore=score;bestBpm=bpm;offset=phase;}}
        }
        d.Bpm=d.Silent?120:Round(bestBpm*20)/20.0;d.Offset=d.Silent?0:(offset+size/(double)sampleRate*.5)%(60/d.Bpm);
        d.Confidence=d.Silent?0:Clamp((bestScore/(scores.Average()+.000001)-1)/1.5);
        d.MotionEnergy=Boxcar(d.Energy,(int)Math.Ceiling(.22/d.Dt));progress?.Report(.86);
        d.Hits["kick"]=d.Silent?new():MusicalStructure.PickOnsets(d.LowFlux,d.Dt);d.Hits["snare"]=d.Silent?new():MusicalStructure.PickOnsets(d.HighFlux,d.Dt);d.Hits["vocal"]=new();
        if(!d.Silent)
        {
            var voice=MusicalStructure.VocalPresence(coarse,coarseFrames,coarseBins,d.Dt*2,sampleRate/(double)size*4);
            for(var i=0;i<count;i++){var p=i/2.0;var k=(int)Math.Floor(p);d.Vocal[i]=(float)(voice.Curve[k]*(1-(p-k))+voice.Curve[Math.Min(coarseFrames-1,k+1)]*(p-k));}
            var syllables=MusicalStructure.PickOnsets(voice.Onset,d.Dt*2,MusicalStructure.FrameLatency,.12);
            var keep=Enumerable.Range(0,syllables.Times.Length).Where(i=>d.Vocal[Math.Min(count-1,Round(syllables.Times[i]/d.Dt))]>.35).ToArray();
            d.Hits["vocal"]=new(){Times=keep.Select(i=>syllables.Times[i]).ToArray(),Strengths=keep.Select(i=>syllables.Strengths[i]).ToArray()};
        }
        d.Vocals=MusicalStructure.VocalSegments(d.Vocal,d.Dt);Plan(d);progress?.Report(1);return d;
    }
    public static void Plan(AnalysisData d,double? bpm=null,double? offset=null)
    {
        d.Bpm=Clamp(bpm??d.Bpm,40,240);d.Offset=Clamp(offset??d.Offset,0,60/d.Bpm);var beat=60/d.Bpm;
        double Average(double a,double b,float[] series)=>Mean(series,(int)Math.Floor(a/d.Dt),(int)Math.Ceiling(b/d.Dt));
        d.Sections=[];d.Phrases=[];d.Cues=[];d.Beats=[];
        for(var k=-1;d.Offset+k*beat<=d.Duration+beat;k++)
        {
            var predicted=d.Offset+k*beat;var bestTime=predicted;double strength=0;var radius=Math.Min(.11,beat*.18);
            for(var j=Math.Max(0,(int)Math.Floor((predicted-radius-.046)/d.Dt));j<Math.Min(d.Flux.Length,Math.Ceiling((predicted+radius-.046)/d.Dt));j++){var eventTime=j*d.Dt+.046;var value=d.Flux[j]*Math.Exp(-Math.Pow((eventTime-predicted)/(radius*.8),2));if(value>strength){strength=value;bestTime=eventTime;}}
            d.Beats.Add(new(){Time=strength>.08?predicted*.35+bestTime*.65:predicted,Index=k,Strength=Clamp(strength)});
        }
        for(var i=0;i<d.Beats.Count;i++){var a=d.Beats[i];var left=i>0?a.Time-d.Beats[i-1].Time:d.Beats[1].Time-a.Time;var right=i<d.Beats.Count-1?d.Beats[i+1].Time-a.Time:left;a.Slope=2/(left+right);}
        var structure=MusicalStructure.Detect(d);d.Drops=structure.Drops;d.Builds=structure.Builds;d.BuildCurve=structure.Curve;d.Downbeat=structure.Downbeat;
        var count=Math.Max(0,(int)Math.Floor((d.Duration-d.Offset)/beat));var votes=new double[16];foreach(var drop in d.Drops)votes[drop.Beat%16]+=drop.Score;
        d.PhraseShift=d.Drops.Count>0?Array.IndexOf(votes,votes.Max()):d.Downbeat;
        var marks=d.Drops.Select(x=>x.Beat).ToHashSet();for(var k=d.PhraseShift;k<count;k+=16)if(k>0&&!marks.Any(m=>Math.Abs(m-k)<4&&m!=k))marks.Add(k);
        var starts=new[]{0.0}.Concat(marks.Where(k=>k>0&&d.Offset+k*beat<d.Duration-beat).Order().Select(k=>d.Offset+k*beat)).ToArray();
        var phrases=starts.Select((start,i)=>new Phrase{Start=start,End=i+1<starts.Length?starts[i+1]:d.Duration,Index=i}).ToArray();
        foreach(var p in phrases){p.Energy=Average(p.Start,p.End,d.Energy);p.Bass=Average(p.Start,p.End,d.Bass);p.Level=Mean(structure.Intensity,Round((p.Start-d.Offset)/beat),Round((p.End-d.Offset)/beat));p.Vocal=Average(p.Start,p.End,d.Vocal);}
        var high=Quantile(structure.Intensity,.6);var low=Quantile(structure.Intensity,.3);
        Drop? DropAt(Phrase p)=>d.Drops.Find(x=>Math.Abs(d.Offset+x.Beat*beat-p.Start)<1e-6);
        for(var i=0;i<phrases.Length;i++)
        {
            var p=phrases[i];var next=i+1<phrases.Length?phrases[i+1]:null;var previous=i>0?phrases[i-1]:null;var kind="groove";
            if(d.Silent)kind="ambient";else if(DropAt(p)!=null)kind="drop";else if(d.Builds.Any(b=>Math.Min(b.End,p.End)-Math.Max(b.Start,p.Start)>=(p.End-p.Start)*.5))kind="build";
            else if(previous?.Kind=="drop"&&p.Level>=Math.Min(high,previous.Level*.85))kind="drop";else if(i==0)kind=p.Level>=high?"groove":"intro";else if(i==phrases.Length-1&&p.Level<high)kind="outro";
            else if(p.Level<=low)kind=next!=null&&next.Level>p.Level*1.25?"build":"break";else if(next!=null&&next.Level>p.Level*1.15&&DropAt(next)==null)kind="build";
            p.Kind=kind;var last=d.Sections.LastOrDefault();if(last?.Kind==kind&&DropAt(p)==null)last.End=p.End;else d.Sections.Add(new(){Start=p.Start,End=p.End,Kind=kind,Energy=p.Energy});
            var moves=kind=="drop"?new[]{2,3,1,2}:kind is "break" or "intro" or "ambient"?new[]{0,1,0,1}:new[]{1,2,0,3};
            p.Pace=d.Silent||p.Energy<.08?.25:kind is "intro" or "break" or "outro"||p.Energy<.45?.5:1;p.StartBeat=(p.Start-d.Offset)/beat;p.Move=moves[i%4];p.Camera=kind=="drop"?i%2+1:i%3;d.Phrases.Add(p);
            var drop=DropAt(p);if(drop!=null){var time=d.Beats.Find(b=>b.Index==drop.Beat)?.Time??p.Start;d.Cues.Add(new(){Time=time,Prepare=Math.Max(0,time-16*beat),Type="impact",Label="Buildup → release",Strength=drop.Strength});}
            else if(i>0)d.Cues.Add(new(){Time=p.Start,Prepare=Math.Max(0,p.Start-4*beat),Label=kind=="build"?"Energy rise":"Scene transition",Strength=.5});
        }
        d.Cues.Sort((a,b)=>a.Time.CompareTo(b.Time));
    }
    public static MusicFrame Sample(AnalysisData d,double time,double lookahead=8)
    {
        var t=Clamp(time,0,d.Duration);var position=t/d.Dt-d.FrameStart;var i=Math.Max(0,Math.Min(d.Energy.Length-1,(int)Math.Floor(position)));var fraction=Clamp(position-i);
        double Read(float[] a)=>a.Length==0?0:a[Math.Min(i,a.Length-1)]*(1-fraction)+a[Math.Min(i+1,a.Length-1)]*fraction;
        var phrase=d.Phrases.Find(p=>t>=p.Start&&t<p.End)??d.Phrases.LastOrDefault();var section=d.Sections.Find(s=>t>=s.Start&&t<s.End)??d.Sections.LastOrDefault();var next=d.Cues.Find(c=>c.Time>t);var last=d.Cues.FindLast(c=>c.Time<=t);
        var positionBeat=(t-d.Offset)*d.Bpm/60;
        if(d.Clock!=null)positionBeat=d.Clock.K0+(t-d.Clock.T0)/d.Clock.Period;
        else if(d.Beats.Count>1)
        {
            var lo=0;var hi=d.Beats.Count-1;while(hi-lo>1){var m=(lo+hi)/2;if(d.Beats[m].Time<=t)lo=m;else hi=m;}
            var a=d.Beats[lo];var b=d.Beats[hi];var width=b.Time-a.Time;var u=(t-a.Time)/width;
            positionBeat=u<0||u>1?a.Index+u:a.Index+(u*u*u-2*u*u+u)*a.Slope*width+(-2*u*u*u+3*u*u)+(u*u*u-u*u)*b.Slope*width;
        }
        var phase=Mod(positionBeat);var energy=Read(d.Energy);var bass=Read(d.Bass);var treble=Read(d.Treble);var motion=Read(d.MotionEnergy.Length>0?d.MotionEnergy:d.Energy);var audible=!d.Silent&&motion>.025;
        var pulse=audible?Math.Exp(-Math.Pow(Math.Min(phase,1-phase)/.15,2)):0;var vocal=audible?Read(d.Vocal):0;
        var build=d.Builds.Find(b=>t>=b.Start&&t<b.End);
        return new(){Time=t,Energy=energy,MotionEnergy=motion,Bass=bass,Treble=treble,Bands=d.Spectrum.Length>=(i+1)*d.BandCount?d.Spectrum.AsMemory(i*d.BandCount,d.BandCount):ReadOnlyMemory<float>.Empty,Beat=pulse,Kick=pulse*Clamp(bass*1.3),Snare=pulse*Clamp(treble*1.6)*(Round(positionBeat)%2!=0?1:.3),KickHit=audible?Envelope(d.Hits.GetValueOrDefault("kick"),t,.11):0,SnareHit=audible?Envelope(d.Hits.GetValueOrDefault("snare"),t,.08):0,Vocal=vocal,VocalHit=audible?Envelope(d.Hits.GetValueOrDefault("vocal"),t,.22)*Clamp(vocal*1.5):0,Build=build==null?0:Read(d.BuildCurve),Roll=build?.Rolls.Length>0?build.Rolls[Math.Clamp((int)Math.Floor(positionBeat)-build.StartBeat,0,build.Rolls.Length-1)]:1,Gap=build?.Gap is {} gap&&t>=gap?1:0,BeatPosition=positionBeat,BeatPhase=phase,Anticipation=next==null?0:Clamp(1-(next.Time-t)/Math.Max(.1,lookahead)),Impact=last?.Type=="impact"?Math.Exp(-(t-last.Time)*2.8)*last.Strength:0,Phrase=phrase,Section=section,NextCue=next,PreviousPhrase=d.Phrases.Count>0?d.Phrases[Math.Max(0,(phrase?.Index??0)-1)]:null};
    }
    private static double Envelope(Hits? hits,double time,double decay)
    {
        if(hits==null||hits.Times.Length==0||hits.Times[0]>time)return 0;var lo=0;var hi=hits.Times.Length-1;while(lo<hi){var m=(lo+hi+1)/2;if(hits.Times[m]<=time)lo=m;else hi=m-1;}return hits.Strengths[lo]*Math.Exp(-(time-hits.Times[lo])/decay);
    }
}
