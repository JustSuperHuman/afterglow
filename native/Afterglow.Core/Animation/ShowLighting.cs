using Afterglow.Core.Music;
using static Afterglow.Core.Music.MathEx;
namespace Afterglow.Core.Animation;

public readonly record struct ShowLighting(double Tension,double Release,double Key,double Rim,double Exposure,double Bloom)
{
    public static ShowLighting Sample(AnalysisData? data,MusicFrame? frame,StudioSettings settings,double time,bool overlay)
    {
        double tension=frame?.Build??0,release=0;var bpm=data?.Bpm??110;
        foreach(var cue in data?.Cues??[])
        {
            if(cue.Type!="impact")continue;var distance=(time-cue.Time)*bpm/60;
            if(distance>=0)tension=Math.Max(tension,1-Smooth(distance/1.5));
            release=Math.Max(release,distance<0?Smooth(1+distance/.4):1-Smooth(distance/6));
        }
        var only=overlay&&settings.OverlayPreset=="dancer";var soft=overlay&&settings.OverlayPreset=="soft";var clean=only||soft;
        var energy=(frame?.Energy??.25)*settings.Intensity;var bass=(frame?.Bass??.2)*settings.Intensity;var impact=(frame?.Impact??0)*settings.Intensity;var build=frame?.Build??0;var gap=frame?.Gap??0;var pop=(frame?.SnareHit??0)*build*settings.Intensity*(1-gap);
        return new(tension,release,clean?2.1:(1.8-tension*.15+release*.35)*(1-gap*.45),clean?0:(5+bass*5+release*9+pop*16+build*4)*(1-gap*.6),clean?1.05:1.05+impact*.22*settings.Motion-gap*.18,
            only?0:settings.Bloom*(.7+energy*.25+impact*.25+release*.18+build*.2+pop*.35)*(1-gap*.5)*(soft?.45:1));
    }
}
