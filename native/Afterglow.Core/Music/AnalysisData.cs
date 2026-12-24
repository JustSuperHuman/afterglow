namespace Afterglow.Core.Music;

public static class MathEx
{
    public static double Clamp(double x, double low = 0, double high = 1) => Math.Clamp(x, low, high);
    public static double Smooth(double x) { x = Clamp(x); return x*x*x*(x*(x*6-15)+10); }
    public static double Ease(double x) { x = Clamp(x); return x*x*(3-2*x); }
    public static double Mod(double x, double n = 1) => (x % n + n) % n;
    public static double Noise(double n) { var x = Math.Sin(n*127.1+311.7)*43758.5453; return x-Math.Floor(x); }
    public static int Round(double x) => (int)Math.Floor(x+.5);
    public static double Quantile(IEnumerable<float> values, double p) => Quantile(values.Select(x => (double)x), p);
    public static double Quantile(IEnumerable<double> values, double p)
    {
        var a=values.Where(double.IsFinite).Order().ToArray(); return a.Length == 0 ? 0 : a[Math.Clamp((int)Math.Floor(a.Length*p),0,a.Length-1)];
    }
    public static double Mean(float[] a,int from,int to)
    {
        from=Math.Max(0,from); to=Math.Min(a.Length,to); double sum=0; for(var i=from;i<to;i++)sum+=a[i]; return to>from ? sum/(to-from) : 0;
    }
    public static float[] Boxcar(float[] a,int radius)
    {
        var result=new float[a.Length]; double sum=0;
        for(var i=0;i<a.Length+radius;i++) { if(i<a.Length)sum+=a[i]; if(i-2*radius-1>=0)sum-=a[i-2*radius-1]; var center=i-radius; if(center>=0&&center<a.Length)result[center]=(float)(sum/(Math.Min(i,a.Length-1)-Math.Max(0,center-radius)+1)); }
        return result;
    }
}
public sealed class Hits { public float[] Times { get; set; } = []; public float[] Strengths { get; set; } = []; }
public sealed class Beat { public double Time { get; set; } public int Index { get; set; } public double Strength { get; set; } public double Slope { get; set; } }
public class Drop { public int Beat { get; set; } public double Time { get; set; } public double Score { get; set; } public double Strength { get; set; } public bool Manual { get; set; } public bool Pending { get; set; } }
public sealed class Build { public double Start { get; set; } public double End { get; set; } public int StartBeat { get; set; } public int EndBeat { get; set; } public int[] Rolls { get; set; } = []; public double? Gap { get; set; } public int Drop { get; set; } }
public sealed class Section { public double Start { get; set; } public double End { get; set; } public string Kind { get; set; } = "groove"; public double Energy { get; set; } }
public sealed class Phrase { public double Start { get; set; } public double End { get; set; } public double Energy { get; set; } public double Bass { get; set; } public double Level { get; set; } public double Vocal { get; set; } public string Kind { get; set; } = "groove"; public double Pace { get; set; } = 1; public double StartBeat { get; set; } public int Move { get; set; } public int Camera { get; set; } public int Index { get; set; } }
public sealed class Cue { public double Time { get; set; } public double Prepare { get; set; } public string Type { get; set; } = "transition"; public string Label { get; set; } = "Scene transition"; public double Strength { get; set; } public bool Expected { get; set; } }
public sealed class VocalSegment { public double Start { get; set; } public double End { get; set; } public double Strength { get; set; } }
public class BeatClock { public double T0 { get; set; } public double K0 { get; set; } public double Period { get; set; } = .5; }
public sealed class AnalysisData
{
    public double Duration { get; set; }
    public double Dt { get; set; } = 256.0/11025;
    public double Bpm { get; set; } = 120;
    public double Offset { get; set; }
    public double AutomaticBpm {get;set;}
    public double AutomaticOffset {get;set;}
    public double Confidence { get; set; }
    public bool Silent { get; set; }
    public bool Live { get; set; }
    public double From { get; set; }
    public int FrameStart { get; set; }
    public int Version { get; set; }
    public int Session { get; set; }
    public BeatClock? Clock { get; set; }
    public float[] Energy { get; set; } = [];
    public float[] MotionEnergy { get; set; } = [];
    public float[] Bass { get; set; } = [];
    public float[] Treble { get; set; } = [];
    public float[] Flux { get; set; } = [];
    public float[] LowFlux { get; set; } = [];
    public float[] HighFlux { get; set; } = [];
    public float[] Vocal { get; set; } = [];
    public float[] Waveform { get; set; } = [];
    public float[] Spectrum { get; set; } = [];
    public int BandCount { get; set; } = 24;
    public Dictionary<string, Hits> Hits { get; set; } = [];
    public List<Beat> Beats { get; set; } = [];
    public List<Drop> Drops { get; set; } = [];
    public List<Build> Builds { get; set; } = [];
    public float[] BuildCurve { get; set; } = [];
    public int Downbeat { get; set; }
    public int PhraseShift { get; set; }
    public List<Section> Sections { get; set; } = [];
    public List<Phrase> Phrases { get; set; } = [];
    public List<Cue> Cues { get; set; } = [];
    public List<Cue> Expected {get;set;}=[];
    public double KeepBeat {get;set;}
    public bool Urgent {get;set;}
    public List<VocalSegment> Vocals { get; set; } = [];
    public TrackEdits? DropEdits { get; set; }
}
public sealed class MusicFrame
{
    public double Time, Energy, MotionEnergy, Bass, Treble, Beat, Kick, Snare, KickHit, SnareHit, Vocal, VocalHit, Build, Roll = 1, Gap, BeatPosition, BeatPhase, Anticipation, Impact;
    public ReadOnlyMemory<float> Bands;
    public Phrase? Phrase, PreviousPhrase;
    public Section? Section;
    public Cue? NextCue;
}
