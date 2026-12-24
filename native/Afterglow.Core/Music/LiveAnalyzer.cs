using static Afterglow.Core.Music.MathEx;

namespace Afterglow.Core.Music;

/// <summary>Causal analysis of 11,025 Hz mono audio. Own this on one analysis thread.</summary>
public sealed class LiveAnalyzer
{
    public const int Rate=11025, Horizon=32;
    private const int Size=1024,Hop=256,Bands=24;
    private const double Dt=(double)Hop/Rate,Latency=512.0/Rate;
    private static readonly float[] Hann=Enumerable.Range(0,Size).Select(i=>(float)(.5-.5*Math.Cos(2*Math.PI*i/(Size-1)))).ToArray();
    private static readonly int[] BandOf=Enumerable.Range(0,Size/2).Select(i=>i==0?0:Math.Clamp((int)Math.Floor(Math.Log2(i*(double)Rate/Size/35)/Math.Log2(5500.0/35)*Bands),0,Bands-1)).ToArray();
    private sealed class Series(int width=1)
    {
        public float[] Data=new float[2048*width];public int Count;
        public void Reserve(int n){if(n*width>Data.Length)Array.Resize(ref Data,Math.Max(n*width,Data.Length*2));}
        public void Add(double n){Reserve(Count+1);Data[Count++]=(float)n;}
        public double this[int i]=>i>=0&&i<Count?Data[i]:double.NaN;
        public float[] Copy(int from=0)=>Data.AsSpan(from*width,(Count-from)*width).ToArray();
        public IEnumerable<float> Values()=>Data.Take(Count);
        public double Mean(int a,int b){a=Math.Max(0,a);b=Math.Min(Count,b);double sum=0;for(var i=a;i<b;i++)sum+=Data[i];return b>a?sum/(b-a):0;}
    }
    private sealed class Onsets
    {
        public Series Times=new(),Strengths=new();private double floor=.04,peak=1;
        public void Update(Series values,int i)
        {
            if(i<22)return;var v=values[i];if(v<values[i-1]||v<values[i-2]||v<values[i+1]||v<values[i+2]||v<values.Mean(i-20,i+3)*1.45+floor)return;
            var time=i*Dt+Latency;var strength=Clamp(v/peak);var last=Times.Count-1;
            if(last>=0&&time-Times[last]<.07){if(strength>Strengths[last]){Times.Data[last]=(float)time;Strengths.Data[last]=(float)strength;}return;}
            Times.Add(time);Strengths.Add(strength);
        }
        public void Calibrate(Series values){floor=Quantile(values.Values(),.5)*.5+.04;if(Strengths.Count>8)peak=Math.Max(.2,Quantile(Strengths.Values(),.95)*peak);}
        public Hits Copy(double since){var a=Times.Count;while(a>0&&Times[a-1]>=since)a--;return new(){Times=Times.Copy(a),Strengths=Strengths.Copy(a)};}
    }
    private sealed class LiveClock:BeatClock {public double Base;}
    private sealed class LiveDrop:Drop {public double Head,Pre,Peak,Post=double.NaN;public int Start;}
    private sealed class LiveBuild {public int Start,End,Extended,Drop;public double Tension;public double? Gap;public List<int> Rolls=[];}
    private sealed class LivePhrase {public int Start,End;public string Kind="intro";}
    private sealed class Accumulator {public double E,B,T,He,Hb;public int N,Hn;}
    private readonly float[] ring=new float[4096],real=new float[Size],imag=new float[Size],previous=new float[Size/2];
    private long total;private long? songFrame;private double silentFrames=double.PositiveInfinity;
    private LiveClock? clock;private double confidence;private (double Period,int Count)? candidate;
    private Dictionary<string,Series> raw=[],norm=[],beat=[];private Dictionary<string,double> refs=[];private Series rawBands=new(Bands),novelty=new();private float[] bandRefs=new float[Bands];
    private Onsets kick=new(),snare=new();private Accumulator acc=new();private double[] votes=new double[16];
    private List<LiveDrop> drops=[];private List<LiveBuild> builds=[];private List<LivePhrase> phrases=[];private LiveBuild? build;
    private int next,lockedAt,anchor,evaluated,flip;private double beatStart,dropBass,bestScore,quietUntil,motion,held,lastError;private bool urgent;
    public int Session {get;private set;}public int Version {get;private set;}public string Reason {get;private set;}="reset";
    public bool Listening {get;private set;}public double MinimumScore {get;set;}=.5;public double SongGap {get;set;}=1.2;
    public double Time=>songFrame==null?0:(total-songFrame.Value*Hop)/(double)Rate;
    public int Frames=>norm["energy"].Count;public int DropCount=>drops.Count;
    public LiveAnalyzer()=>Reset();
    public void Reset()
    {
        songFrame=null;clock=null;confidence=0;candidate=null;lockedAt=0;
        raw=new[]{"energy","bass","treble","flux","low","high","peak","pulse"}.ToDictionary(s=>s,_=>new Series());
        norm=new[]{"energy","motionEnergy","bass","treble","flux","lowFlux","highFlux","buildCurve","spectrum"}.ToDictionary(s=>s,s=>new Series(s=="spectrum"?Bands:1));
        rawBands=new(Bands);novelty=new();refs=new[]{"energy","bass","treble","flux","low","high"}.ToDictionary(s=>s,_=>1d);Array.Fill(bandRefs,1);
        kick=new();snare=new();ResetBeats();next=0;acc=new();beatStart=0;votes=new double[16];drops=[];builds=[];build=null;phrases=[];anchor=0;evaluated=-1;
        dropBass=bestScore=motion=held=0;quietUntil=double.NegativeInfinity;urgent=false;Session++;Changed("reset");
    }
    private void ResetBeats()=>beat=new[]{"time","E","B","T","headE","headB","S","tension"}.ToDictionary(s=>s,_=>new Series());
    private void Changed(string reason,bool immediate=false){Version++;Reason=reason;urgent|=immediate;}
    public double BeatAt(double t)=>clock==null?0:clock.K0+(t-clock.T0)/clock.Period;
    private double TimeOf(int k)=>clock==null?0:clock.T0+(k-clock.K0)*clock.Period;
    private double BeatTime(int k){if(clock==null)return 0;var i=k-lockedAt;return i>=0&&i<beat["time"].Count?beat["time"][i]:k>=next?beatStart+(k-next)*clock.Period:TimeOf(k);}
    public void Push(ReadOnlySpan<float> samples){foreach(var sample in samples){ring[total++&4095]=sample;if(total>=Size&&(total-Size)%Hop==0)Frame((total-Size)/Hop);}}
    private void Frame(long global)
    {
        var start=global*Hop;double rms=0,peak=0;for(var j=0;j<Size;j++){var s=ring[(start+j)&4095];real[j]=s*Hann[j];imag[j]=0;rms+=s*s;if(j>=Size-Hop)peak=Math.Max(peak,Math.Abs(s));}
        var energy=Math.Sqrt(rms/Size);
        if(energy<.0003)silentFrames++;else{if(SongGap>0&&silentFrames*Dt>=SongGap&&songFrame!=null&&Time>=30)Reset();silentFrames=0;}
        if(songFrame==null){if(energy<.0003)return;songFrame=global;Array.Clear(previous);}
        Listening=silentFrames*Dt<1;var f=checked((int)(global-songFrame.Value));AudioAnalysis.Fft(real,imag);
        double lo=0,hi=0,onset=0,low=0,high=0;rawBands.Reserve(f+1);var basis=f*Bands;Array.Clear(rawBands.Data,basis,Bands);
        for(var j=1;j<Size/2;j++)
        {
            var freq=j*(double)Rate/Size;var mag=Math.Log(1+Math.Sqrt((double)real[j]*real[j]+(double)imag[j]*imag[j]));rawBands.Data[basis+BandOf[j]]+=(float)mag;
            if(freq<220)lo+=mag;if(freq>2500)hi+=mag;var rise=Math.Max(0,mag-previous[j]);if(freq<5000)onset+=rise;if(freq<150)low+=rise;else if(freq>1500&&freq<5000)high+=rise;previous[j]=(float)mag;
        }
        rawBands.Count=f+1;raw["energy"].Add(energy);raw["bass"].Add(lo);raw["treble"].Add(hi);raw["flux"].Add(onset);raw["low"].Add(low);raw["high"].Add(high);raw["peak"].Add(peak);
        if(f<64&&f%4==0||f%43==0)Calibrate();
        foreach(var (key,value,reference) in new[]{("energy",energy,"energy"),("bass",lo,"bass"),("treble",hi,"treble"),("flux",onset,"flux"),("lowFlux",low,"low"),("highFlux",high,"high")})norm[key].Add(Clamp(value/refs[reference],0,1.5));
        var spectrum=norm["spectrum"];spectrum.Reserve(f+1);for(var b=0;b<Bands;b++)spectrum.Data[basis+b]=(float)Clamp(rawBands.Data[basis+b]/bandRefs[b]);spectrum.Count=f+1;
        motion+=(norm["energy"][f]-motion)*(1-Math.Exp(-Dt/.2));norm["motionEnergy"].Add(motion);kick.Update(norm["lowFlux"],f-2);snare.Update(norm["highFlux"],f-2);
        raw["pulse"].Add(onset+low*1.5);if(f>=12){var i=f-12;novelty.Add(Math.Max(0,raw["pulse"][i]-raw["pulse"].Mean(i-12,i+13)*.8));}
        if(f%43==42&&f*Dt>=6)EstimateTempo(f);Track(f);norm["buildCurve"].Add(held);
    }
    private static double Reference(Series s,double p){var stride=Math.Max(1,s.Count/3000);return Math.Max(1e-6,Quantile(Enumerable.Range(0,(s.Count+stride-1)/stride).Select(i=>s.Data[i*stride]),p));}
    private void Calibrate()
    {
        foreach(var key in refs.Keys.ToArray())refs[key]=Reference(raw[key],.98);
        var stride=Math.Max(1,rawBands.Count/1500);for(var b=0;b<Bands;b++)bandRefs[b]=(float)Math.Max(1e-6,Quantile(Enumerable.Range(0,(rawBands.Count+stride-1)/stride).Select(i=>rawBands.Data[i*stride*Bands+b]),.98));
        if(norm["lowFlux"].Count>43){kick.Calibrate(norm["lowFlux"]);snare.Calibrate(norm["highFlux"]);}
    }
    private void EstimateTempo(int f)
    {
        var end=f-12;var start=Math.Max(0,end-Round(12/Dt));var count=end-start;var n=novelty.Data.AsSpan(start,count).ToArray();double bestBpm=120,bestScore=double.NegativeInfinity,totalScore=0;var tried=0;
        for(double bpm=70;bpm<=180;bpm+=.5)
        {
            var lag=60/bpm/Dt;double score=0;for(var i=(int)Math.Ceiling(lag*2);i<count-1;i++){var p=i-lag;var k=(int)Math.Floor(p);var mix=p-k;score+=n[i]*(n[k]*(1-mix)+n[k+1]*mix)+n[i]*n[Round(i-lag*2)]*.4;}
            score*=1+.08*Math.Exp(-Math.Pow((bpm-125)/30,2));totalScore+=score;tried++;if(score>bestScore){bestScore=score;bestBpm=bpm;}
        }
        var certainty=Clamp((bestScore/(totalScore/tried+1e-9)-1)/1.5);if(bestScore<=0)return;confidence=certainty;
        var smooth=n.Select((v,i)=>(float)(v+(i>0?n[i-1]:0)*.5+(i+1<count?n[i+1]:0)*.5)).ToArray();var known=clock==null?0:60/clock.Base;double phase=0,phaseScore=-1,bpmOut=bestBpm;
        foreach(var center in new[]{bestBpm,bestBpm*2,bestBpm/2,known}.Where(b=>b>=70&&b<=180))for(var bpm=Math.Max(70,center-1.5);bpm<=Math.Min(180,center+1.5);bpm+=.1)
        {
            var period=60/bpm;for(double ph=0;ph<period;ph+=Dt){double sum=0;var number=0;for(var t=ph;t<count*Dt;t+=period){var p=t/Dt;var i=(int)Math.Floor(p);var u=p-i;sum+=smooth[i]*(1-u)+(i+1<count?smooth[i+1]:0)*u;number++;}var score=sum/Math.Sqrt(Math.Max(1,number))*(known!=0&&Math.Abs(bpm-known)<1.6?1.04:1);if(score>phaseScore){phaseScore=score;bpmOut=bpm;phase=ph;}}
        }
        var low=raw["low"];var half=60/bpmOut/2;
        double KickAt(double ph){double sum=0;for(var t=ph;t<count*Dt;t+=60/bpmOut){var i=start+Round(t/Dt);sum+=Math.Max(i>0?low[i-1]:0,Math.Max(low[i],i+1<low.Count?low[i+1]:0));}return sum;}
        if(KickAt((phase+half)%(2*half))>KickAt(phase)*1.15)phase=(phase+half)%(2*half);
        var beatsIn=Math.Max(1,Math.Floor(count*Dt*bpmOut/60));var firm=KickAt(phase)/beatsIn>=refs["low"]*.3;
        var clarity=!firm?0:KickAt(phase)/((KickAt((phase+half/2)%(2*half))+KickAt((phase+half)%(2*half))+KickAt((phase+half*1.5)%(2*half)))/3+1e-9);
        var outPeriod=60/bpmOut;var origin=start*Dt+phase+Latency;var now=f*Dt;Steer(bpmOut,origin+Round((now-1-origin)/outPeriod)*outPeriod,certainty,now,clarity);
    }
    private void Steer(double bpm,double measuredBeat,double certainty,double now,double clarity)
    {
        var period=60/bpm;var clear=clarity>=1.4;if(clock==null){if(certainty<.08||!clear&&now<14)return;Lock(period,measuredBeat,now);return;}
        var c=clock;var ratio=period/c.Base;if(!clear){flip=0;return;}
        if(Math.Abs(ratio-1)<.03){c.Base+=(period-c.Base)*.25;candidate=null;}
        else
        {
            candidate=candidate is{} prior&&Math.Abs(prior.Period/period-1)<.02?(period,prior.Count+1):(period,1);if(candidate.Value.Count<3||certainty<.08)return;candidate=null;
            if(drops.Count==0){Lock(period,measuredBeat,now);return;}if(Math.Abs(ratio-2)<.08||Math.Abs(ratio-.5)<.04)return;Retime(now,period,period);Changed("tempo",true);return;
        }
        var b=BeatAt(measuredBeat);var error=b-Round(b);var far=Math.Abs(error)>.2;flip=far&&Math.Sign(error)==Math.Sign(lastError)?flip+1:far?1:0;lastError=error;if(far&&flip<2)error=0;
        var before=60/c.Period;var corr=.5*error*c.Base;Retime(now,c.Base,c.Base*(1+(far?Clamp(corr,-.12,.12):Clamp(corr,-.05,.05))));if(Math.Abs(60/c.Base-before)>1.5)Changed("tempo");
    }
    private void Lock(double period,double measuredBeat,double now)
    {
        var first=measuredBeat+Math.Floor((now-measuredBeat)/period)*period;var relock=clock!=null;clock=new(){T0=first,K0=0,Period=period,Base=period};next=(int)Math.Ceiling(BeatAt(now)+1e-9);beatStart=TimeOf(next);lockedAt=next;anchor=next;acc=new();evaluated=-1;
        ResetBeats();votes=new double[16];build=null;builds=[];held=0;flip=0;phrases=[new(){Start=next,End=next+16,Kind="intro"}];
        var levels=new List<(int K,double Level)>();for(var k=(int)Math.Ceiling(BeatAt(0));k<next;k++){var a=(int)Math.Floor(TimeOf(k)/Dt);var b=Math.Max(a+1,(int)Math.Floor(TimeOf(k+1)/Dt));levels.Add((k,Level(raw["energy"].Mean(a,Math.Min(b,Frames)),raw["bass"].Mean(a,Math.Min(b,Frames)))));}
        for(var j=2;j<levels.Count;j++)votes[(int)Mod(levels[j].K-lockedAt,16)]+=Math.Pow(Math.Max(0,levels[j].Level-(levels[j-1].Level+levels[j-2].Level)/2),2);Changed(relock?"relock":"tempo",true);
    }
    private void Retime(double now,double basis,double period){var k=BeatAt(now);clock!.T0=now;clock.K0=k;clock.Base=basis;clock.Period=period;}
    private double Level(double e,double b)=>.45*e/refs["energy"]+.55*b/refs["bass"];
    private double I(int k)=>Level(beat["E"][k-lockedAt],beat["B"][k-lockedAt]);private double HeadI(int k)=>Level(beat["headE"][k-lockedAt],beat["headB"][k-lockedAt]);
    private double Peak(int end,bool head=false){double top=0,sum=0;for(var j=lockedAt;j<end;j++){sum+=head?HeadI(j):I(j);if(j-4>=lockedAt)sum-=head?HeadI(j-4):I(j-4);if(j-3>=lockedAt)top=Math.Max(top,sum/4);}return top;}
    private static double Finite(double x)=>double.IsFinite(x)?x:0;
    private void Track(int f)
    {
        if(clock==null)return;var center=f*Dt+Latency;while(BeatAt(center)>=next+1)CompleteBeat();if(BeatAt(center)<next)return;
        var e=raw["energy"][f];var b=raw["bass"][f];var t=raw["treble"][f];acc.E+=e;acc.B+=b;acc.T+=t;acc.N++;
        if(center-beatStart<Math.Min(.2,.45*clock.Period)){acc.He+=e;acc.Hb+=b;acc.Hn++;}else if(evaluated<next&&acc.Hn>0){evaluated=next;DetectDrop(next,acc.He/acc.Hn,acc.Hb/acc.Hn);}
        TrackGap(f,center);if(build!=null){var progress=Clamp((BeatAt(center)-build.Start)/Math.Max(1,build.End-build.Start));held=Math.Max(held,Clamp(.6*Math.Pow(progress,1.5)+.4*build.Tension));if(build.Gap!=null)held=1;}else held=0;
    }
    private void CompleteBeat()
    {
        var k=next;var n=Math.Max(1,acc.N);var hn=Math.Max(1,acc.Hn);beat["time"].Add(beatStart);beat["E"].Add(acc.E/n);beat["B"].Add(acc.B/n);beat["T"].Add(acc.T/n);beat["headE"].Add(acc.Hn>0?acc.He/hn:acc.E/n);beat["headB"].Add(acc.Hn>0?acc.Hb/hn:acc.B/n);
        var to=TimeOf(k+1);var snares=0;for(var i=snare.Times.Count-1;i>=0&&snare.Times[i]>=beatStart-.03;i--)if(snare.Times[i]<to-.03)snares++;beat["S"].Add(snares);next=k+1;beatStart=to;acc=new();var ix=k-lockedAt;
        if(ix>=2)votes[ix%16]+=Math.Pow(Math.Max(0,I(k)-(I(k-1)+I(k-2))/2),2);ConfirmDrops(k);UpdateBuild(k);UpdatePhrase(k+1);
    }
    private double Tension(int k)
    {
        var i=k-lockedAt;if(i<11)return 0;var bassRef=Math.Max(dropBass,Reference(beat["B"],.9));var withheld=Clamp((.8-beat["B"].Mean(i-3,i+1)/bassRef)/.5);
        var rise=Clamp((beat["T"].Mean(i-3,i+1)/(beat["T"].Mean(i-11,i-3)+1e-9)-1.03)/.25);var lift=Clamp((beat["E"].Mean(i-3,i+1)/(beat["E"].Mean(i-11,i-3)+1e-9)-1.03)/.3);
        var dense=Math.Max(3,UsualOnsets()+2);var rolls=0;for(var j=i-7;j<=i;j++)if(beat["S"][j]>=dense)rolls++;return withheld*(.3+.7*Math.Max(rise,Math.Max(lift,Clamp(rolls/4d))));
    }
    private double UsualOnsets()=>beat["S"].Count>0?Quantile(beat["S"].Values(),.5):1;
    private int RollOf(double n){var usual=UsualOnsets();return n>=Math.Max(4,usual+3)?4:n>=Math.Max(3,usual+2)?2:1;}
    private void UpdateBuild(int k)
    {
        var tension=Tension(k);beat["tension"].Add(tension);var last=drops.LastOrDefault();var since=last==null?double.PositiveInfinity:k-last.Beat;
        if(build==null)
        {
            if(tension>=.5&&beat["tension"][k-1-lockedAt]>=.45&&k-lockedAt>=16&&since>=8){var start=k-1;while(start>k-32&&beat["tension"][start-1-lockedAt]>=.4)start--;if(last!=null)start=Math.Max(start,last.Beat+8);build=new(){Start=start,End=ExpectDrop(start,k),Tension=tension};for(var j=start;j<=k;j++)build.Rolls.Add(RollOf(Finite(beat["S"][j-lockedAt])));phrases[^1].Kind="build";Changed("build",true);}return;
        }
        build.Tension=Math.Max(build.Tension*.98,tension);build.Rolls.Add(RollOf(beat["S"][k-lockedAt]));
        if(k>=build.End){if(build.Extended<2&&tension>=.3){build.End+=build.Extended>0?8:4;build.Extended++;build.Gap=null;Changed("build-extend");}else CancelBuild();}
        else if(tension<.15&&build.Gap==null&&k-build.Start>=6)CancelBuild();
    }
    private void CancelBuild(){build=null;held=0;if(phrases.LastOrDefault() is{} p&&p.Kind=="build")p.Kind=PhraseKind();Changed("build-cancel",true);}
    private int ExpectDrop(int start,int k){var top=votes.Max();if(drops.Count==0&&top<.01)return start+16>=k+3?start+16:start+32;var at=drops.Count>0?anchor:lockedAt+Array.IndexOf(votes,top);var b=at+(int)Math.Ceiling((Math.Max(k+3,start+8)-at)/16d)*16;return b-start>32?Math.Max(k+3,start+32):b;}
    private void TrackGap(int f,double center)
    {
        if(build==null)return;var i=next-lockedAt;var recent=beat["E"].Mean(i-6,i-1);var span=Math.Max(3,Round(clock!.Period*.3/Dt));double now=0;for(var j=f-span+1;j<=f;j++)now=Math.Max(now,raw["energy"][Math.Max(0,j)]);var b=BeatAt(center);
        if(build.Gap==null&&recent>0&&now<recent*.45&&b>=build.Start+4){build.Gap=center-Latency;build.End=(int)Math.Ceiling(b+.5);Changed("gap",true);}else if(build.Gap is{} gap&&b-BeatAt(gap)>4){build.Gap=null;Changed("gap-cleared");}
    }
    private void DetectDrop(int k,double headE,double headB)
    {
        var i=k-lockedAt;var last=drops.LastOrDefault();var post=Level(headE,headB);var moves=last!=null&&k-last.Beat<24;
        if(i<24||k<quietUntil||moves&&(last!.Manual||k-last.Beat<4||post<last.Head*1.15))return;
        var gap=0;while(gap<6&&i-1-gap>=0&&I(k-1-gap)<post*.55)gap++;var start=k-gap;double pre=0,preE=0,preB=0,preTension=0;var n=0;
        for(var j=start-16;j<start;j++){if(j<lockedAt)continue;pre+=HeadI(j);preE+=beat["headE"][j-lockedAt];preB+=beat["headB"][j-lockedAt];n++;preTension=Math.Max(preTension,Finite(beat["tension"][j-lockedAt]));}
        if(n<8)return;pre/=n;preE/=n;preB/=n;var peakHead=Peak(start,true);double recent=0;for(var j=k-4;j<k;j++)recent+=HeadI(j)/4;
        var gain=post>=pre*1.15&&post>=recent*1.25&&(headB>=preB*1.15||headE>=preE*1.3);var loud=post>=peakHead*.7;var bassRef=Math.Max(dropBass,Reference(beat["headB"],.9));if(headB<bassRef*.6)return;
        var built=build!=null||gap>0||preTension>=.35||post>=pre*1.4;if(!gain||!loud||!built)return;if(moves)RemoveDrop(last!,"drop-moved");
        var strength=Clamp(.55+.45*Math.Min(1,post/Math.Max(1e-6,peakHead*1.1)));double preFull=0;var m=0;for(var j=Math.Max(lockedAt,start-16);j<start;j++){preFull+=I(j);m++;}
        AddDrop(new(){Beat=k,Time=beatStart,Head=post,Start=start,Pre=preFull/Math.Max(1,m),Peak=Peak(start),Strength=strength,Pending=true,Score=post/pre});
    }
    private void AddDrop(LiveDrop drop)
    {
        var k=drop.Beat;drops.Add(drop);if(build!=null){build.End=k;build.Drop=drops.Count-1;builds.Add(build);build=null;}held=0;
        var phrase=phrases.LastOrDefault();if(phrase!=null&&phrase.Start<k){phrase.End=k;if(phrase.Kind=="drop")phrase.Kind="groove";phrases.Add(new(){Start=k,End=k+16,Kind="drop"});}else if(phrase!=null){phrase.Kind="drop";phrase.End=k+16;}anchor=k;Changed("drop",true);
    }
    private (double Score,bool Level,bool Held,bool Withheld) DropScore(LiveDrop drop,int k)
    {
        var count=k+1-lockedAt;var rawLevels=Enumerable.Range(0,count).Select(j=>I(lockedAt+j)).ToArray();var energy=beat["E"].Data.Take(count).ToArray();var lo=Quantile(rawLevels,.05);var hi=Quantile(rawLevels,.95);var eLo=Quantile(energy,.05);var eHi=Quantile(energy,.95);
        double Intensity(int j)=>Clamp((rawLevels[j-lockedAt]-lo)/(hi-lo+1e-6),0,1.25);double En(int j)=>Clamp((energy[j-lockedAt]-eLo)/(eHi-eLo+1e-6),0,1.25);
        double Avg(Func<int,double> f,int a,int b){double sum=0;var n=0;for(var j=Math.Max(lockedAt,a);j<b;j++){sum+=f(j);n++;}return n>0?sum/n:0;}
        var b=drop.Beat;var start=drop.Start;var post8=Avg(Intensity,b,b+8);var gainE=Avg(En,b,b+8)-Avg(En,start-16,start);var gainI=post8-Avg(Intensity,start-16,start);double area=0;for(var j=b-32;j<b;j++)area+=Clamp(post8-(j>=lockedAt?Intensity(j):post8));
        var rise=Math.Max(0,Avg(En,start-4,start)-Avg(En,start-16,start-8));var intensities=Enumerable.Range(lockedAt,count).Select(Intensity).ToArray();var level=Math.Max(Quantile(intensities,.5),.65*Quantile(intensities,.95));
        return(gainE+.5*gainI+.6*area/32+.4*rise,post8>=level,Avg(Intensity,b+4,b+8)>=Avg(Intensity,b,b+4)*.75,Avg(Intensity,start-8,start)<=post8*.78);
    }
    public int MarkDrop(double? at=null)
    {
        if(clock==null)return drops.Count;var k=Math.Max(lockedAt,Math.Min(next,Round(BeatAt(at??Time))));var near=drops.FirstOrDefault(d=>Math.Abs(d.Beat-k)<8);if(near!=null)RemoveDrop(near,"drop-moved");
        AddDrop(new(){Beat=k,Time=BeatTime(k),Head=double.PositiveInfinity,Start=k,Strength=.9,Manual=true,Pending=false,Score=1});drops.Sort((a,b)=>a.Beat.CompareTo(b.Beat));return drops.Count;
    }
    public int UnmarkDrop(){if(drops.LastOrDefault() is{} last){RemoveDrop(last,"retract");quietUntil=next+16;}return drops.Count;}
    private void ConfirmDrops(int k)
    {
        foreach(var drop in drops){if(!drop.Pending||drop.Manual||k<drop.Beat+7)continue;var judged=DropScore(drop,k);bestScore=Math.Max(bestScore,judged.Score);drop.Score=judged.Score;
            if(judged.Level&&judged.Held&&judged.Withheld&&judged.Score>=Math.Max(MinimumScore,bestScore*.4)){drop.Pending=false;drop.Post=Level(beat["E"].Mean(drop.Beat-lockedAt,drop.Beat-lockedAt+8),beat["B"].Mean(drop.Beat-lockedAt,drop.Beat-lockedAt+8));dropBass=Math.Max(dropBass*.5,beat["B"].Mean(drop.Beat-lockedAt,drop.Beat-lockedAt+8));continue;}RemoveDrop(drop,"retract");return;}
    }
    private void RemoveDrop(LiveDrop drop,string reason)
    {
        var index=drops.IndexOf(drop);drops.RemoveAt(index);var old=builds.FindIndex(b=>b.Drop==index);if(old>=0){var restored=builds[old];builds.RemoveAt(old);if(reason=="drop-moved"&&build==null){restored.End=next;build=restored;}}
        foreach(var b in builds)if(b.Drop>index)b.Drop--;if(phrases.FirstOrDefault(p=>p.Start==drop.Beat) is{} p)p.Kind=PhraseKind();Changed(reason,true);
    }
    private string PhraseKind()
    {
        var i=next-lockedAt;if(build!=null)return "build";var levels=Enumerable.Range(0,Math.Min(256,i)).Select(j=>I(next-1-j)).ToArray();var level=levels.Take(8).DefaultIfEmpty(0).Average();var previous=phrases.Count>1?phrases[^2]:null;var last=drops.LastOrDefault();
        if(previous?.Kind=="drop"&&last!=null&&level>=(double.IsNaN(last.Post)?last.Peak:last.Post)*.8)return "drop";return level<=Quantile(levels,.3)?drops.Count==0&&i<48?"intro":"break":"groove";
    }
    private void UpdatePhrase(int k){if(phrases.LastOrDefault() is not{} p||k<p.End)return;var nextPhrase=new LivePhrase{Start=p.End,End=p.End+16,Kind="groove"};phrases.Add(nextPhrase);nextPhrase.Kind=PhraseKind();Changed("phrase");}
    public AnalysisData Snapshot(double? at=null)
    {
        var now=at??Time;var from=Math.Max(0,Frames-Round(90/Dt));var current=(int)Math.Floor(BeatAt(now));var horizon=current+Horizon;var period=clock?.Period??.5;
        var d=new AnalysisData{Live=true,Session=Session,Version=Version,Urgent=urgent,FrameStart=from,Dt=Dt,BandCount=Bands,Confidence=confidence,Silent=clock==null,Bpm=clock==null?120:60/period,Offset=clock==null?0:clock.T0-clock.K0*period,Clock=clock==null?null:new(){T0=clock.T0,K0=clock.K0,Period=period},Duration=clock==null?now+8:Math.Max(now+1,BeatTime(horizon)),KeepBeat=current+2,From=clock==null?0:Math.Max(0,BeatTime(current-64)),Energy=norm["energy"].Copy(from),MotionEnergy=norm["motionEnergy"].Copy(from),Bass=norm["bass"].Copy(from),Treble=norm["treble"].Copy(from),Flux=norm["flux"].Copy(from),LowFlux=norm["lowFlux"].Copy(from),HighFlux=norm["highFlux"].Copy(from),BuildCurve=norm["buildCurve"].Copy(from),Spectrum=norm["spectrum"].Copy(from),Hits=new(){["kick"]=kick.Copy(from*Dt),["snare"]=snare.Copy(from*Dt),["vocal"]=new()},Waveform=Waveform(),PhraseShift=(int)Mod(anchor,16),Downbeat=anchor%4};urgent=false;
        var list=phrases.Select(p=>new LivePhrase{Start=p.Start,End=p.End,Kind=p.Kind}).ToList();while(list.Count>0&&list[^1].End<horizon){var last=list[^1];list.Add(new(){Start=last.End,End=last.End+16,Kind=last.Kind=="build"?"groove":last.Kind});}
        double EnergyOver(double a,double b)=>norm["energy"].Mean((int)Math.Floor(a/Dt),Math.Min(Frames,(int)Math.Ceiling(b/Dt)));
        for(var index=0;index<list.Count;index++){var p=list[index];var start=BeatTime(p.Start);var end=Math.Min(BeatTime(p.End),d.Duration);var energy=EnergyOver(start,Math.Min(end,Time));if(energy==0)energy=EnergyOver(BeatTime(phrases.LastOrDefault()?.Start??p.Start),Time);var pace=energy<.08?.25:p.Kind is "intro" or "break" or "outro"||energy<.45?.5:1;if(end>start)d.Phrases.Add(new(){Start=start,End=end,Kind=p.Kind,Energy=energy,Level=energy,Pace=pace,StartBeat=p.Start,Move=new[]{1,2,0,3}[index%4],Camera=p.Kind=="drop"?index%2+1:index%3,Index=index});}
        if(d.Phrases.Count==0)d.Phrases.Add(new(){Start=0,End=d.Duration,Kind="intro",Pace=.5});
        foreach(var p in d.Phrases){var last=d.Sections.LastOrDefault();if(last!=null&&last.Kind==p.Kind&&p.Kind!="drop")last.End=p.End;else d.Sections.Add(new(){Start=p.Start,End=p.End,Kind=p.Kind,Energy=p.Energy});}
        d.Drops=drops.Select(x=>new Drop{Beat=x.Beat,Time=x.Time,Score=x.Score,Strength=x.Strength,Pending=x.Pending,Manual=x.Manual}).ToList();d.Cues=d.Drops.Select(x=>new Cue{Time=x.Time,Prepare=Math.Max(0,x.Time-16*period),Type="impact",Label="Buildup → release",Strength=x.Strength}).ToList();
        foreach(var p in d.Phrases.Skip(1).Where(p=>p.Kind!="drop"))d.Cues.Add(new(){Time=p.Start,Prepare=Math.Max(0,p.Start-4*period),Type="transition",Label=p.Kind=="build"?"Energy rise":"Scene transition",Strength=.5});
        if(build!=null){var cue=new Cue{Time=BeatTime(build.End),Prepare=BeatTime(build.Start),Type="expected",Label="Drop expected",Strength=build.Tension,Expected=true};d.Expected=[cue];d.Cues.Add(cue);}d.Cues.Sort((a,b)=>a.Time.CompareTo(b.Time));
        Build Shape(LiveBuild b)=>new(){Start=BeatTime(b.Start),End=BeatTime(b.End),StartBeat=b.Start,EndBeat=b.End,Rolls=b.Rolls.Count>0?b.Rolls.ToArray():[1],Gap=b.Gap,Drop=b==build?d.Drops.Count:b.Drop};d.Builds=builds.Select(Shape).ToList();if(build!=null)d.Builds.Add(Shape(build));return d;
    }
    public float[] Waveform(int bins=1000)
    {
        var peaks=raw["peak"];var result=new float[bins];var n=peaks.Count;if(n==0)return result;double top=1e-6;
        for(var i=0;i<bins;i++){double m=0;for(var j=i*n/bins;j<Math.Max(i*n/bins+1,(i+1)*n/bins);j++)m=Math.Max(m,peaks[Math.Min(n-1,j)]);result[i]=(float)m;top=Math.Max(top,m);}for(var i=0;i<bins;i++)result[i]=(float)Math.Min(1,result[i]/top);return result;
    }
}
