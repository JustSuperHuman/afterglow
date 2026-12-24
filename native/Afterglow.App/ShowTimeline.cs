using Afterglow.Core.Music;
using Microsoft.UI.Xaml;
using Microsoft.UI.Xaml.Automation;
using Microsoft.UI.Xaml.Controls;
using Microsoft.UI.Xaml.Media;
using Microsoft.UI.Xaml.Shapes;
using Windows.Foundation;

namespace Afterglow.App;

public sealed class ShowTimeline:Grid
{
    private readonly Canvas drawing=new();
    private readonly Line cursor=new(){Stroke=new SolidColorBrush(Microsoft.UI.Colors.White),StrokeThickness=1.5,Y1=0,Y2=54};
    private AnalysisData? data;private int version=-1,session=-1,tick=-1;private double duration;
    public event Action<double>? SeekRequested;
    public event Action<double>? DropEditRequested;
    public ShowTimeline()
    {
        Height=54;Margin=new Thickness(0,4,0,0);Background=new SolidColorBrush(Windows.UI.Color.FromArgb(255,20,20,34));CornerRadius=new CornerRadius(6);Children.Add(drawing);Children.Add(cursor);
        AutomationProperties.SetName(this,"Song timeline with phrases, builds and drops");SizeChanged+=(_,_)=>Draw();
        PointerPressed+=(_,e)=>{if(data==null||data.Live)return;var time=Math.Clamp(e.GetCurrentPoint(this).Position.X/Math.Max(1,ActualWidth),0,1)*duration;var shift=Microsoft.UI.Input.InputKeyboardSource.GetKeyStateForCurrentThread(Windows.System.VirtualKey.Shift).HasFlag(Windows.UI.Core.CoreVirtualKeyStates.Down);if(shift)DropEditRequested?.Invoke(time);else SeekRequested?.Invoke(time);e.Handled=true;};
    }
    public void Update(AnalysisData? score,double time)
    {
        if(score==null){if(data!=null){data=null;drawing.Children.Clear();}cursor.Visibility=Visibility.Collapsed;return;}
        var redraw=score.Live?version!=score.Version||session!=score.Session||tick!=(int)(time/4):!ReferenceEquals(score,data)||version!=score.Version;
        data=score;version=score.Version;session=score.Session;tick=(int)(time/4);if(redraw)Draw();cursor.Visibility=Visibility.Visible;cursor.X1=cursor.X2=Math.Clamp(time/Math.Max(1,duration),0,1)*ActualWidth;
    }
    private static SolidColorBrush Color(byte r,byte g,byte b,byte a=255)=>new(Windows.UI.Color.FromArgb(a,r,g,b));
    private void Draw()
    {
        drawing.Children.Clear();if(data==null||ActualWidth<1)return;duration=Math.Max(1,data.Duration);var w=ActualWidth;
        foreach(var phrase in data.Phrases)
        {
            var rect=new Rectangle{Width=Math.Max(0,(phrase.End-phrase.Start)/duration*w-1),Height=54,Fill=phrase.Kind switch{"drop"=>Color(196,84,224,42),"build"=>Color(255,177,80,38),"break"=>Color(88,139,179,26),_=>Color(154,123,244,20)}};Canvas.SetLeft(rect,Math.Max(0,phrase.Start/duration*w));drawing.Children.Add(rect);
        }
        var waveform=data.Waveform;if(waveform.Length>0)
        {
            var shape=new PathFigure{StartPoint=new(0,27),IsClosed=true,IsFilled=true};var segments=new PolyLineSegment();var count=Math.Min(500,waveform.Length);
            for(var i=0;i<count;i++)segments.Points.Add(new Point(i/(double)(count-1)*w,27-waveform[i*waveform.Length/count]*21));for(var i=count-1;i>=0;i--)segments.Points.Add(new Point(i/(double)(count-1)*w,27+waveform[i*waveform.Length/count]*21));shape.Segments.Add(segments);var geometry=new PathGeometry();geometry.Figures.Add(shape);drawing.Children.Add(new Microsoft.UI.Xaml.Shapes.Path{Data=geometry,Fill=Color(175,152,244,160)});
        }
        foreach(var drop in data.Drops)
        {
            var marker=new Line{X1=drop.Time/duration*w,X2=drop.Time/duration*w,Y1=0,Y2=54,Stroke=Color(255,170,227),StrokeThickness=2,Opacity=drop.Pending?.5:1};ToolTipService.SetToolTip(marker,$"Drop {data.Drops.IndexOf(drop)+1} · {TimeSpan.FromSeconds(drop.Time):m\\:ss}");drawing.Children.Add(marker);
        }
    }
}
