using System.Diagnostics;
using System.Runtime.InteropServices;
using Afterglow.Core;
using Afterglow.Rendering;
using Microsoft.UI.Windowing;
using Microsoft.UI.Xaml;
using Microsoft.UI.Xaml.Automation;
using Microsoft.UI.Xaml.Controls;
using Microsoft.UI.Xaml.Controls.Primitives;
using Microsoft.UI.Xaml.Input;
using Microsoft.UI.Xaml.Media;
using Microsoft.UI.Xaml.Media.Animation;
using Microsoft.UI.Xaml.Media.Imaging;
using Windows.Graphics;
using System.Runtime.InteropServices.WindowsRuntime;

namespace Afterglow.App;

/// <summary>A small, independently clickable control surface, docked to any monitor edge.</summary>
internal sealed class EdgeController:Window
{
    private readonly StudioRuntime runtime;
    private readonly Func<IReadOnlyList<DesktopDancer>> dancers;
    private readonly Action restore,stop;
    private readonly Action<bool> setClean;
    private readonly Func<Task> addDancer;
    private readonly Border shell=new();
    private readonly Grid root=new(){RequestedTheme=ElementTheme.Dark};
    private readonly Grid expandedBody=new(){Width=304,Height=454,Padding=new Thickness(20),RowSpacing=10};
    private readonly Button pebble=new(){Padding=new Thickness(0),BorderThickness=new Thickness(0),HorizontalAlignment=HorizontalAlignment.Stretch,VerticalAlignment=VerticalAlignment.Stretch};
    private readonly TextBlock title=new(){FontSize=14,FontWeight=Microsoft.UI.Text.FontWeights.SemiBold,TextTrimming=TextTrimming.CharacterEllipsis,MaxLines=1};
    private readonly TextBlock subtitle=new(){FontSize=11,Opacity=.6,TextTrimming=TextTrimming.CharacterEllipsis,MaxLines=1};
    private readonly TextBlock state=new(){FontSize=10,CharacterSpacing=80,Foreground=Brush(186,170,235),VerticalAlignment=VerticalAlignment.Center};
    private readonly Button play=new();
    private readonly ToggleButton clean=new(){HorizontalAlignment=HorizontalAlignment.Stretch,HorizontalContentAlignment=HorizontalAlignment.Left,Padding=new Thickness(12,7,12,7),CornerRadius=new CornerRadius(14)};
    private readonly Slider size=new(){Minimum=25,Maximum=170,StepFrequency=1,Height=28,Margin=new Thickness(0,-4,0,0)};
    private readonly Slider volume=new(){Minimum=0,Maximum=100,StepFrequency=1,Height=28,Margin=new Thickness(0,-6,0,0)};
    private readonly TextBlock sizeValue=new(){FontSize=11,Opacity=.6,HorizontalAlignment=HorizontalAlignment.Right};
    private readonly ComboBox effects=new(){ItemsSource=new[]{"Full light show","Soft bursts","Dancers only"},FontSize=12,HorizontalAlignment=HorizontalAlignment.Stretch,CornerRadius=new CornerRadius(12),MinHeight=34};
    private readonly ComboBox target=new(){ItemsSource=new[]{"All dancers"},SelectedIndex=0,FontSize=11,MinHeight=24,Padding=new Thickness(0),BorderThickness=new Thickness(0),Background=new SolidColorBrush(Microsoft.UI.Colors.Transparent),MaxWidth=160};
    private readonly DispatcherTimer refresh=new(){Interval=TimeSpan.FromMilliseconds(250)};
    private readonly DispatcherTimer animation=new(){Interval=TimeSpan.FromMilliseconds(16)};
    private readonly Stopwatch transition=new();
    private readonly nint hwnd;
    private DockRect work,position,from,to;
    private string edge;
    private double offset,scale=1;
    private bool expanded=true,updating,disposed,dragged,dragging;
    private NativePoint dragStart;
    private nint currentMonitor;
    private bool finishing;
    public bool Expanded=>expanded;
    public string DockedEdge=>edge;
    public bool IsDisposed=>disposed;
    public event Action? Dismissed;
    private static SolidColorBrush Brush(byte r,byte g,byte b,byte a=255)=>new(Windows.UI.Color.FromArgb(a,r,g,b));

    public EdgeController(StudioRuntime runtime,Func<IReadOnlyList<DesktopDancer>> dancers,Action<bool> setClean,Action restore,Action stop,Func<Task> addDancer,nint owner)
    {
        this.runtime=runtime;this.dancers=dancers;this.setClean=setClean;this.restore=restore;this.stop=stop;this.addDancer=addDancer;
        edge=EdgeDock.Edges.Contains(runtime.Settings.ControllerEdge)?runtime.Settings.ControllerEdge:"right";offset=double.IsFinite(runtime.Settings.ControllerOffset)?Math.Clamp(runtime.Settings.ControllerOffset,0,1):.5;
        Title="Afterglow · edge controls";hwnd=WinRT.Interop.WindowNative.GetWindowHandle(this);
        var presenter=OverlappedPresenter.Create();presenter.SetBorderAndTitleBar(false,false);presenter.IsAlwaysOnTop=true;presenter.IsResizable=false;presenter.IsMaximizable=false;presenter.IsMinimizable=false;AppWindow.SetPresenter(presenter);AppWindow.IsShownInSwitchers=false;
        var ex=GetWindowLongPtr(hwnd,-20).ToInt64();SetWindowLongPtr(hwnd,-20,(nint)((ex|0x80)&~0x40000));
        var noRound=1;DwmSetWindowAttribute(hwnd,33,ref noRound,4);
        var background=new LinearGradientBrush{StartPoint=new(0,0),EndPoint=new(1,1)};
        background.GradientStops.Add(new(){Color=Windows.UI.Color.FromArgb(255,51,44,70),Offset=0});background.GradientStops.Add(new(){Color=Windows.UI.Color.FromArgb(255,28,27,43),Offset=.42});background.GradientStops.Add(new(){Color=Windows.UI.Color.FromArgb(255,20,23,34),Offset=1});
        var rim=new LinearGradientBrush{StartPoint=new(0,0),EndPoint=new(1,1)};rim.GradientStops.Add(new(){Color=Windows.UI.Color.FromArgb(150,195,177,255),Offset=0});rim.GradientStops.Add(new(){Color=Windows.UI.Color.FromArgb(30,180,190,240),Offset=.6});rim.GradientStops.Add(new(){Color=Windows.UI.Color.FromArgb(60,136,172,209),Offset=1});
        shell.Background=background;shell.BorderBrush=rim;shell.BorderThickness=new Thickness(1);shell.Child=root;Content=shell;
        BuildExpanded();BuildPebble();root.Children.Add(expandedBody);root.Children.Add(pebble);pebble.Visibility=Visibility.Collapsed;
        var monitor=FindSavedMonitor(runtime.Settings.ControllerMonitor);ReadMonitor(monitor!=0?monitor:MonitorFromWindow(owner,2));
        ApplyPlacement(false);root.Loaded+=(_,_)=>{scale=root.XamlRoot.RasterizationScale;ApplyPlacement(false);};
        refresh.Tick+=(_,_)=>Refresh();refresh.Start();animation.Tick+=(_,_)=>TickAnimation();Refresh();
        Closed+=(_,_)=>{disposed=true;animation.Stop();refresh.Stop();if(!finishing){setClean(false);stop();}Dismissed?.Invoke();};
        AppWindow.Show(false);
    }
    private void BuildExpanded()
    {
        foreach(var h in new[]{26,46,48,48,52,38,38,34})expandedBody.RowDefinitions.Add(new(){Height=new GridLength(h)});
        var header=new Grid{ColumnSpacing=8};header.ColumnDefinitions.Add(new(){Width=GridLength.Auto});header.ColumnDefinitions.Add(new(){Width=new GridLength(1,GridUnitType.Star)});header.ColumnDefinitions.Add(new(){Width=GridLength.Auto});
        var grip=new StackPanel{Orientation=Orientation.Horizontal,Spacing=7,Background=Brush(0,0,0,0),VerticalAlignment=VerticalAlignment.Stretch};grip.Children.Add(new TextBlock{Text="✦",FontSize=20,Foreground=Brush(202,181,255),VerticalAlignment=VerticalAlignment.Center});grip.Children.Add(new TextBlock{Text="AFTERGLOW",FontSize=10,CharacterSpacing=160,FontWeight=Microsoft.UI.Text.FontWeights.SemiBold,VerticalAlignment=VerticalAlignment.Center});WireDrag(grip);ToolTipService.SetToolTip(grip,"Drag to any screen edge or monitor");header.Children.Add(grip);Grid.SetColumn(state,1);state.HorizontalAlignment=HorizontalAlignment.Right;header.Children.Add(state);
        var fold=IconButton("\uE70D","Collapse to the edge",()=>SetExpanded(false),28);fold.Background=Brush(255,255,255,0);Grid.SetColumn(fold,2);header.Children.Add(fold);Add(header,0);
        var track=new StackPanel{Spacing=3,VerticalAlignment=VerticalAlignment.Center};track.Children.Add(title);track.Children.Add(subtitle);Add(track,1);
        var transport=new Grid{ColumnSpacing=12};foreach(var width in new[]{44,1,52,1,44})transport.ColumnDefinitions.Add(new(){Width=new GridLength(width,width==1?GridUnitType.Star:GridUnitType.Pixel)});
        var restart=IconButton("\uE72C","Restart track or reset live song",()=>{if(runtime.IsLive)runtime.Live?.NewSong();else runtime.Audio.Seek(0);},40);transport.Children.Add(restart);
        StyleButton(play,48);play.Background=Brush(209,192,255);play.Foreground=Brush(39,29,62);play.Click+=(_,_)=>{if(runtime.IsLive)runtime.MarkDrop();else runtime.TogglePlay();};Grid.SetColumn(play,2);transport.Children.Add(play);
        var drop=IconButton("\uE129","Mark a drop",runtime.MarkDrop,40);Grid.SetColumn(drop,4);transport.Children.Add(drop);Add(transport,2);
        clean.Click+=(_,_)=>{if(!updating)setClean(clean.IsChecked==true);Refresh();};AutomationProperties.SetName(clean,"Clean mode. Dancers pass clicks through; this controller stays available.");Add(clean,3);
        var sizing=new Grid{RowSpacing=2};sizing.RowDefinitions.Add(new(){Height=new GridLength(24)});sizing.RowDefinitions.Add(new(){Height=new GridLength(28)});sizing.Children.Add(target);sizing.Children.Add(sizeValue);Grid.SetRow(size,1);sizing.Children.Add(size);AutomationProperties.SetName(target,"Which dancer to resize");AutomationProperties.SetName(size,"Dancer size, percent");
        target.SelectionChanged+=(_,_)=>Refresh();size.ValueChanged+=(_,e)=>{if(updating)return;var all=dancers();if(target.SelectedIndex>0&&target.SelectedIndex<=all.Count)all[target.SelectedIndex-1].ResizePercent(e.NewValue);else foreach(var dancer in all)dancer.ResizePercent(e.NewValue);sizeValue.Text=$"{e.NewValue:0}%";};Add(sizing,4);
        effects.SelectionChanged+=(_,_)=>{if(updating)return;runtime.Settings.OverlayPreset=new[]{"effects","soft","dancer"}[Math.Max(0,effects.SelectedIndex)];runtime.Save();};AutomationProperties.SetName(effects,"Desktop light effects");Add(effects,5);
        var sound=new Grid();sound.ColumnDefinitions.Add(new(){Width=new GridLength(26)});sound.ColumnDefinitions.Add(new(){Width=new GridLength(1,GridUnitType.Star)});sound.Children.Add(new FontIcon{Glyph="\uE767",FontSize=14,Opacity=.6,VerticalAlignment=VerticalAlignment.Center});Grid.SetColumn(volume,1);sound.Children.Add(volume);volume.VerticalAlignment=VerticalAlignment.Center;volume.ValueChanged+=(_,e)=>{if(!updating){runtime.Settings.Volume=e.NewValue/100;runtime.Save();}};AutomationProperties.SetName(volume,"Track volume");ToolTipService.SetToolTip(volume,"Live audio uses your system volume");Add(sound,6);
        var footer=new Grid{ColumnSpacing=6};foreach(var width in new[]{1,34,34})footer.ColumnDefinitions.Add(new(){Width=new GridLength(width,width==1?GridUnitType.Star:GridUnitType.Pixel)});
        var studio=new Button{Content="Open Studio  ↗",FontSize=11,Padding=new Thickness(10,6,10,6),CornerRadius=new CornerRadius(12),Background=Brush(255,255,255,10),BorderThickness=new Thickness(0),HorizontalAlignment=HorizontalAlignment.Left};studio.Click+=(_,_)=>{SetExpanded(false);restore();};footer.Children.Add(studio);
        var dock=IconButton("\uE745","Dock and dancer options",()=>{},32);var menu=new MenuFlyout();foreach(var side in EdgeDock.Edges){var item=new MenuFlyoutItem{Text=char.ToUpperInvariant(side[0])+side[1..]+" edge"};item.Click+=(_,_)=>Dock(side,.5);menu.Items.Add(item);}menu.Items.Add(new MenuFlyoutSeparator());var add=new MenuFlyoutItem{Text="Add second dancer",Icon=new SymbolIcon(Symbol.Add)};add.Click+=async(_,_)=>{add.IsEnabled=false;try{await addDancer();}catch(Exception error){title.Text="Dancer could not load";subtitle.Text=error.Message;}finally{add.IsEnabled=dancers().Count<2;}};menu.Opening+=(_,_)=>add.IsEnabled=dancers().Count<2;menu.Items.Add(add);dock.Flyout=menu;Grid.SetColumn(dock,1);footer.Children.Add(dock);
        var end=IconButton("\uE8BB","End desktop mode",()=>stop(),32);Grid.SetColumn(end,2);footer.Children.Add(end);Add(footer,7);
    }
    private void Add(FrameworkElement element,int row){Grid.SetRow(element,row);expandedBody.Children.Add(element);}
    private static void StyleButton(Button button,int size){button.Width=size;button.Height=size;button.Padding=new Thickness(0);button.CornerRadius=new CornerRadius(size/2.0);button.BorderThickness=new Thickness(1);button.BorderBrush=Brush(255,255,255,20);button.Background=Brush(255,255,255,8);}
    private static Button IconButton(string glyph,string label,Action action,int size)
    {
        var b=new Button{Content=new FontIcon{Glyph=glyph,FontSize=size>40?19:14}};StyleButton(b,size);AutomationProperties.SetName(b,label);ToolTipService.SetToolTip(b,label);b.Click+=(_,_)=>action();return b;
    }
    private void BuildPebble()
    {
        pebble.Background=Brush(255,255,255,0);pebble.CornerRadius=new CornerRadius(40);
        AutomationProperties.SetName(pebble,"Expand Afterglow controls. Drag to dock on another screen edge.");ToolTipService.SetToolTip(pebble,"Afterglow · open controls\nDrag to any edge");
        pebble.Click+=(_,_)=>{if(!dragged)SetExpanded(true);dragged=false;};WireDrag(pebble);
    }
    private void UpdateShape()
    {
        var radius=expanded?32:40;
        var corner=edge switch{"left"=>new CornerRadius(0,radius,radius,0),"top"=>new CornerRadius(0,0,radius,radius),"bottom"=>new CornerRadius(radius,radius,0,0),_=>new CornerRadius(radius,0,0,radius)};shell.CornerRadius=corner;
        var stack=new StackPanel{Orientation=edge is "left" or "right"?Orientation.Vertical:Orientation.Horizontal,Spacing=12,HorizontalAlignment=HorizontalAlignment.Center,VerticalAlignment=VerticalAlignment.Center};
        stack.Children.Add(new TextBlock{Text="✦",FontSize=23,Foreground=Brush(212,191,255),HorizontalAlignment=HorizontalAlignment.Center,VerticalAlignment=VerticalAlignment.Center});
        var dots=new StackPanel{Orientation=edge is "left" or "right"?Orientation.Vertical:Orientation.Horizontal,Spacing=3,HorizontalAlignment=HorizontalAlignment.Center,VerticalAlignment=VerticalAlignment.Center};for(var i=0;i<3;i++)dots.Children.Add(new Border{Width=3,Height=3,CornerRadius=new CornerRadius(2),Background=Brush(176,167,202,(byte)(150-i*25))});stack.Children.Add(dots);pebble.Content=stack;
    }
    public void SetExpanded(bool value,bool animate=true)
    {
        if(disposed)return;expanded=value;expandedBody.Visibility=value?Visibility.Visible:Visibility.Collapsed;pebble.Visibility=value?Visibility.Collapsed:Visibility.Visible;ApplyPlacement(animate);
        if(value){var fade=new DoubleAnimation{From=.15,To=1,Duration=new Duration(TimeSpan.FromMilliseconds(220)),EnableDependentAnimation=true};Storyboard.SetTarget(fade,expandedBody);Storyboard.SetTargetProperty(fade,"Opacity");var story=new Storyboard();story.Children.Add(fade);story.Begin();}else expandedBody.Opacity=1;
    }
    public void Dock(string side,double along=.5)
    {
        if(!EdgeDock.Edges.Contains(side))return;edge=side;offset=Math.Clamp(along,0,1);Persist();ApplyPlacement(true);
    }
    public void ShowControls(){AppWindow.Show(false);SetExpanded(true);SetWindowPos(hwnd,new nint(-1),0,0,0,0,0x0001|0x0002|0x0010);}
    private void ApplyPlacement(bool animate)
    {
        UpdateShape();to=EdgeDock.Place(work,edge,offset,expanded,scale);animation.Stop();
        if(animate&&position.Width>0&&new Windows.UI.ViewManagement.UISettings().AnimationsEnabled){from=position;transition.Restart();animation.Start();}else Move(to);
    }
    private void TickAnimation()
    {
        var t=Math.Clamp(transition.Elapsed.TotalMilliseconds/220,0,1);var eased=1-Math.Pow(1-t,3);int Lerp(int a,int b)=>(int)Math.Round(a+(b-a)*eased);Move(new(Lerp(from.X,to.X),Lerp(from.Y,to.Y),Lerp(from.Width,to.Width),Lerp(from.Height,to.Height)));if(t>=1)animation.Stop();
    }
    private void Move(DockRect rect)
    {
        position=rect;AppWindow.MoveAndResize(new RectInt32(rect.X,rect.Y,rect.Width,rect.Height));
        // Round the exposed corners and let the flush side merge into the screen edge.
        var radius=(int)((expanded?32:40)*scale);var left=edge=="left"?-radius:0;var top=edge=="top"?-radius:0;var right=rect.Width+(edge=="right"?radius:0);var bottom=rect.Height+(edge=="bottom"?radius:0);
        var region=CreateRoundRectRgn(left,top,right+1,bottom+1,radius*2,radius*2);if(SetWindowRgn(hwnd,region,true)==0)DeleteObject(region);
    }
    private void WireDrag(UIElement grip)
    {
        grip.AddHandler(UIElement.PointerPressedEvent,new PointerEventHandler((_,e)=>{if(!e.GetCurrentPoint(grip).Properties.IsLeftButtonPressed)return;GetCursorPos(out dragStart);dragging=true;dragged=false;grip.CapturePointer(e.Pointer);}),true);
        grip.AddHandler(UIElement.PointerMovedEvent,new PointerEventHandler((_,e)=>
        {
            if(!dragging)return;GetCursorPos(out var at);if(!dragged&&Math.Abs(at.X-dragStart.X)+Math.Abs(at.Y-dragStart.Y)<8)return;dragged=true;
            ReadMonitor(MonitorFromPoint(at,2));edge=EdgeDock.Nearest(work,at.X,at.Y);offset=EdgeDock.Offset(work,edge,at.X,at.Y);ApplyPlacement(false);
        }),true);
        grip.AddHandler(UIElement.PointerReleasedEvent,new PointerEventHandler((_,e)=>{if(!dragging)return;dragging=false;grip.ReleasePointerCapture(e.Pointer);if(dragged)Persist();}),true);
        grip.PointerCaptureLost+=(_,_)=>{dragging=false;};
    }
    private void Refresh()
    {
        if(disposed||updating)return;updating=true;
        try
        {
            title.Text=runtime.IsLive?"Dancing to your desktop":runtime.Audio.SourcePath==null?"Your music. In motion.":runtime.TrackName;
            subtitle.Text=runtime.CrewActivity.Length>0?runtime.CrewActivity:runtime.CharacterName;state.Text=runtime.IsLive?"LIVE":runtime.Audio.Playing?"PLAYING":"READY";
            play.Content=new FontIcon{Glyph=runtime.IsLive?"\uE945":runtime.Audio.Playing?"\uE769":"\uE768",FontSize=19};AutomationProperties.SetName(play,runtime.IsLive?"Mark the drop in live music":runtime.Audio.Playing?"Pause music":"Play music");ToolTipService.SetToolTip(play,runtime.IsLive?"Drop here":"Play / pause");play.IsEnabled=runtime.IsLive||runtime.Audio.Duration>0;
            clean.IsChecked=runtime.Settings.OverlayClean;var line=new StackPanel{Orientation=Orientation.Horizontal,Spacing=9};line.Children.Add(new FontIcon{Glyph=runtime.Settings.OverlayClean?"\uE72E":"\uE70F",FontSize=15,Foreground=Brush(205,187,255)});var text=new StackPanel{Spacing=1};text.Children.Add(new TextBlock{Text=runtime.Settings.OverlayClean?"Clean mode":"Arrange dancers",FontSize=12});text.Children.Add(new TextBlock{Text=runtime.Settings.OverlayClean?"Clicks pass through the dancers":"Drag dancers · scroll to resize",FontSize=10,Opacity=.58});line.Children.Add(text);clean.Content=line;
            var all=dancers();var options=new[]{"All dancers"}.Concat(all.Select(d=>$"{d.Slot+1} · {d.CharacterName}")).ToArray();if(!(target.ItemsSource as string[]??[]).SequenceEqual(options)){var selected=target.SelectedIndex;target.ItemsSource=options;target.SelectedIndex=Math.Clamp(selected,0,all.Count);}
            var dancer=all.ElementAtOrDefault(Math.Max(0,target.SelectedIndex-1));size.IsEnabled=dancer!=null;if(dancer!=null)size.Value=dancer.SizePercent;sizeValue.Text=$"{size.Value:0}%";
            effects.SelectedIndex=runtime.Settings.OverlayPreset switch{"soft"=>1,"dancer"=>2,_=>0};volume.Value=runtime.Settings.Volume*100;volume.IsEnabled=!runtime.IsLive;
            // Re-read the work area when a taskbar or display configuration changes.
            var info=ReadInfo(currentMonitor);if(info.Work.Right<=info.Work.Left){ReadMonitor(MonitorFromWindow(hwnd,2));ApplyPlacement(false);}else if(info.Work.ToDock()!=work){ReadMonitor(currentMonitor);ApplyPlacement(false);}
        }
        finally{updating=false;}
    }
    private void ReadMonitor(nint monitor)
    {
        currentMonitor=monitor;var info=ReadInfo(monitor);work=info.Work.ToDock();if(GetDpiForMonitor(monitor,0,out var dpi,out _)==0)scale=dpi/96.0;
    }
    private void Persist(){runtime.Settings.ControllerEdge=edge;runtime.Settings.ControllerOffset=offset;runtime.Settings.ControllerMonitor=ReadInfo(currentMonitor).Device;runtime.Store.Save(runtime.Settings);}
    public void Finish(){if(disposed)return;finishing=true;Close();}
    public async Task CaptureAsync(string file)
    {
        var bitmap=new RenderTargetBitmap();await bitmap.RenderAsync(shell);var data=(await bitmap.GetPixelsAsync()).ToArray();var raw=Path.ChangeExtension(file,".bgra");await File.WriteAllBytesAsync(raw,data);await Afterglow.Core.Audio.MediaTools.RunAsync(["-v","error","-y","-f","rawvideo","-pixel_format","bgra","-video_size",$"{bitmap.PixelWidth}x{bitmap.PixelHeight}","-i",raw,"-frames:v","1",file]);
    }
    private static MonitorInfo ReadInfo(nint monitor){var info=new MonitorInfo{Size=Marshal.SizeOf<MonitorInfo>(),Device=""};GetMonitorInfo(monitor,ref info);return info;}
    private static nint FindSavedMonitor(string name){nint result=0;if(string.IsNullOrEmpty(name))return 0;EnumDisplayMonitors(0,0,(nint monitor,nint dc,ref NativeRect bounds,nint data)=>{if(ReadInfo(monitor).Device==name)result=monitor;return true;},0);return result;}
    [StructLayout(LayoutKind.Sequential)]private struct NativePoint{public int X,Y;}
    [StructLayout(LayoutKind.Sequential)]private struct NativeRect{public int Left,Top,Right,Bottom;public readonly DockRect ToDock()=>new(Left,Top,Right-Left,Bottom-Top);}
    [StructLayout(LayoutKind.Sequential,CharSet=CharSet.Unicode)]private struct MonitorInfo{public int Size;public NativeRect Monitor,Work;public uint Flags;[MarshalAs(UnmanagedType.ByValTStr,SizeConst=32)]public string Device;}
    private delegate bool MonitorCallback(nint monitor,nint dc,ref NativeRect bounds,nint data);
    [DllImport("user32")]private static extern bool EnumDisplayMonitors(nint dc,nint clip,MonitorCallback callback,nint data);
    [DllImport("user32",CharSet=CharSet.Unicode)]private static extern bool GetMonitorInfo(nint monitor,ref MonitorInfo info);
    [DllImport("user32")]private static extern nint MonitorFromWindow(nint window,uint flags);
    [DllImport("user32")]private static extern nint MonitorFromPoint(NativePoint point,uint flags);
    [DllImport("user32")]private static extern bool GetCursorPos(out NativePoint point);
    [DllImport("user32",EntryPoint="GetWindowLongPtrW")]private static extern nint GetWindowLongPtr(nint hwnd,int index);
    [DllImport("user32",EntryPoint="SetWindowLongPtrW")]private static extern nint SetWindowLongPtr(nint hwnd,int index,nint value);
    [DllImport("user32")]private static extern bool SetWindowPos(nint hwnd,nint after,int x,int y,int width,int height,uint flags);
    [DllImport("user32")]private static extern int SetWindowRgn(nint hwnd,nint region,bool redraw);
    [DllImport("gdi32")]private static extern nint CreateRoundRectRgn(int left,int top,int right,int bottom,int ellipseWidth,int ellipseHeight);
    [DllImport("gdi32")]private static extern bool DeleteObject(nint obj);
    [DllImport("shcore")]private static extern int GetDpiForMonitor(nint monitor,int type,out uint x,out uint y);
    [DllImport("dwmapi")]private static extern int DwmSetWindowAttribute(nint hwnd,uint attribute,ref int value,uint size);
}
