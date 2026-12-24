using Microsoft.UI;
using Microsoft.UI.Xaml;
using Microsoft.UI.Xaml.Controls;
using Microsoft.UI.Xaml.Controls.Primitives;
using Microsoft.UI.Xaml.Media;
using Microsoft.UI.Xaml.Media.Imaging;
using Microsoft.UI.Xaml.Automation;
using Microsoft.UI.Xaml.Input;
using Afterglow.Core;
using Afterglow.Core.Audio;
using Afterglow.Rendering;
using Windows.Storage.Pickers;
using Windows.System;
using Windows.Graphics;
using System.Runtime.InteropServices.WindowsRuntime;

namespace Afterglow.App;

public sealed partial class StudioWindow:Window
{
    private readonly StudioRuntime runtime;
    private readonly Grid root=new(){RequestedTheme=ElementTheme.Dark};
    private readonly StudioViewport canvas=new();
    private Button? resetView;
    private ComboBox? mouthPose;
    private readonly TextBlock status=new(){Text="Preparing your stage…",TextTrimming=TextTrimming.CharacterEllipsis};
    private readonly TextBlock performer=new(){FontSize=22,FontWeight=Microsoft.UI.Text.FontWeights.SemiBold};
    private readonly TextBlock motion=new(){FontSize=12,Opacity=.65};
    private readonly TextBlock track=new(){FontSize=16,FontWeight=Microsoft.UI.Text.FontWeights.SemiBold,TextTrimming=TextTrimming.CharacterEllipsis};
    private readonly TextBlock clock=new(){Text="0:00 / 0:00",FontSize=12,Opacity=.7};
    private readonly TextBlock fps=new(){FontSize=11,Opacity=.5};
    private readonly Slider seek=new(){Minimum=0,Maximum=1,IsEnabled=false};
    private readonly Button play=new(){Content=new SymbolIcon(Symbol.Play),Width=52,Height=44};
    private readonly InfoBar notice=new(){IsClosable=true};
    private readonly ProgressBar progress=new(){IsIndeterminate=true,Visibility=Visibility.Collapsed,Height=3};
    private readonly ContentControl inspector=new(){HorizontalContentAlignment=HorizontalAlignment.Stretch};
    private readonly ComboBox source=new(){ItemsSource=new[]{"Track","Live audio"},SelectedIndex=0,MinWidth=138};
    private readonly ComboBox input=new(){DisplayMemberPath="Name",MinWidth=300,MaxWidth=450};
    private readonly StackPanel liveControls=new(){Orientation=Orientation.Horizontal,Spacing=8,Visibility=Visibility.Collapsed};
    private readonly ShowTimeline timeline=new();
    private readonly SymbolIcon playIcon=new(Symbol.Play);
    private bool switchingSource;
    private readonly List<DesktopDancer> desktops=[];
    private EdgeController? edgeController;
    private StudioRuntime? companion;
    private bool desktopLoading;
    private CancellationTokenSource? exportCancellation;
    private Task? activeExport;
    private bool closingDesktops;
    private readonly DispatcherTimer timer=new(){Interval=TimeSpan.FromMilliseconds(100)};
    private RenderSurface? surface;
    private bool updating;
    private CancellationTokenSource? loading;
    private static SolidColorBrush Brush(byte r,byte g,byte b,byte a=255)=>new(Windows.UI.Color.FromArgb(a,r,g,b));

    public StudioWindow()
    {
        Title="Afterglow Studio · Native";SystemBackdrop=new MicaBackdrop();
        AppWindow.Resize(new SizeInt32(1500,980));
        runtime=new(new Workspace());
        runtime.Changed+=()=>DispatcherQueue.TryEnqueue(Refresh);
        runtime.Error+=error=>DispatcherQueue.TryEnqueue(()=>ShowError(error));
        root.RowDefinitions.Add(new(){Height=new GridLength(58)});root.RowDefinitions.Add(new(){Height=GridLength.Auto});root.RowDefinitions.Add(new(){Height=new GridLength(1,GridUnitType.Star)});root.RowDefinitions.Add(new(){Height=GridLength.Auto});
        Content=root;
        BuildHeader();BuildSourceBar();BuildWorkspace();BuildTransport();
        root.Loaded+=async(_,_)=>
        {
            try
            {
                surface=runtime.AddSurface();SwapChainHost.Attach(canvas,surface);ResizeStage();
                var character=runtime.Workspace.Characters.FirstOrDefault(c=>c.Id==runtime.Settings.Character)??runtime.Workspace.Characters.First();
                await runtime.LoadCharacterAsync(character);
                if(Environment.GetCommandLineArgs().Contains("--library-diagnostics")){await RunLibraryDiagnostics();return;}
                source.SelectedIndex=1;
                if(Environment.GetCommandLineArgs().Contains("--diagnostics"))await RunDiagnostics();
            }
            catch(Exception e){ShowError(e);}
        };
        canvas.SizeChanged+=(_,_)=>ResizeStage();canvas.CompositionScaleChanged+=(_,_)=>ResizeStage();
        canvas.ZoomRequested+=(steps,cursor,aspect)=>
        {
            if(surface==null)return;
            lock(runtime.Graphics.Gate)surface.ViewerCamera.ZoomAt(steps,cursor,aspect);
            if(resetView!=null)resetView.IsEnabled=surface.ViewerCamera.Active;
        };
        canvas.PanRequested+=(pixels,height)=>
        {
            if(surface==null)return;
            lock(runtime.Graphics.Gate)surface.ViewerCamera.PanBy(pixels,height);
            if(resetView!=null)resetView.IsEnabled=surface.ViewerCamera.Active;
        };
        timer.Tick+=(_,_)=>Refresh();timer.Start();
        Closed+=(_,_)=>{timer.Stop();loading?.Cancel();CloseDesktops(false);runtime.Save();runtime.Dispose();};
        AppWindow.Closing+=async(_,e)=>{if(activeExport is{IsCompleted:false}){e.Cancel=true;exportCancellation?.Cancel();try{await activeExport;}catch(OperationCanceledException){}catch(Exception error){ShowError(error);}Close();}};
        var keyboard=new KeyboardAccelerator{Key=VirtualKey.Space};keyboard.Invoked+=(_,e)=>{if(IsTyping()||FocusManager.GetFocusedElement(root.XamlRoot) is ButtonBase or ComboBox)return;runtime.TogglePlay();e.Handled=true;};root.KeyboardAccelerators.Add(keyboard);
        Shortcut(VirtualKey.D,VirtualKeyModifiers.None,()=>runtime.MarkDrop());Shortcut(VirtualKey.D,VirtualKeyModifiers.Shift,()=>runtime.UnmarkDrop());Shortcut(VirtualKey.N,VirtualKeyModifiers.None,()=>runtime.Live?.NewSong());
        Shortcut(VirtualKey.F11,VirtualKeyModifiers.None,()=>AppWindow.SetPresenter(AppWindow.Presenter.Kind==Microsoft.UI.Windowing.AppWindowPresenterKind.FullScreen?Microsoft.UI.Windowing.AppWindowPresenterKind.Overlapped:Microsoft.UI.Windowing.AppWindowPresenterKind.FullScreen));
        play.Content=playIcon;
        root.AllowDrop=true;root.DragOver+=(_,e)=>{if(e.DataView.Contains(Windows.ApplicationModel.DataTransfer.StandardDataFormats.StorageItems)){e.AcceptedOperation=Windows.ApplicationModel.DataTransfer.DataPackageOperation.Copy;e.DragUIOverride.Caption="Open music or a performer";}};
        root.Drop+=async(_,e)=>{try{if(!e.DataView.Contains(Windows.ApplicationModel.DataTransfer.StandardDataFormats.StorageItems))return;var items=await e.DataView.GetStorageItemsAsync();if(items.FirstOrDefault() is Windows.Storage.StorageFile file){if(Workspace.IsAudio(file.Path))await LoadTrack(file.Path);else if(new[]{".glb",".gltf",".fbx"}.Contains(file.FileType.ToLowerInvariant()))await runtime.ImportCharacterAsync(file.Path);}}catch(Exception error){ShowError(error);}};
    }
    private bool IsTyping()=>FocusManager.GetFocusedElement(root.XamlRoot) is TextBox or PasswordBox or AutoSuggestBox or NumberBox;
    private void Shortcut(VirtualKey key,VirtualKeyModifiers modifiers,Action action){var shortcut=new KeyboardAccelerator{Key=key,Modifiers=modifiers};shortcut.Invoked+=(_,e)=>{if(key!=VirtualKey.F11&&IsTyping())return;action();e.Handled=true;};root.KeyboardAccelerators.Add(shortcut);}
    private void BuildHeader()
    {
        var header=new Grid{Padding=new Thickness(28,0,150,0),ColumnSpacing=16};header.ColumnDefinitions.Add(new(){Width=GridLength.Auto});header.ColumnDefinitions.Add(new(){Width=new GridLength(1,GridUnitType.Star)});header.ColumnDefinitions.Add(new(){Width=GridLength.Auto});
        var mark=new TextBlock{Text="✦",FontSize=28,Foreground=Brush(177,143,255),VerticalAlignment=VerticalAlignment.Center};header.Children.Add(mark);
        var title=new TextBlock{Text="AFTERGLOW",FontSize=16,CharacterSpacing=180,FontWeight=Microsoft.UI.Text.FontWeights.SemiBold,VerticalAlignment=VerticalAlignment.Center};Grid.SetColumn(title,1);header.Children.Add(title);
        var note=new TextBlock{Text="Your music. In motion.",FontSize=12,Opacity=.6,VerticalAlignment=VerticalAlignment.Center};Grid.SetColumn(note,2);header.Children.Add(note);root.Children.Add(header);
        ExtendsContentIntoTitleBar=true;SetTitleBar(header);
    }
    private void BuildSourceBar()
    {
        var area=new StackPanel{Spacing=8,Margin=new Thickness(24,10,24,18)};Grid.SetRow(area,1);root.Children.Add(area);
        var bar=new Grid{ColumnSpacing=12};bar.ColumnDefinitions.Add(new(){Width=GridLength.Auto});bar.ColumnDefinitions.Add(new(){Width=new GridLength(1,GridUnitType.Star)});bar.ColumnDefinitions.Add(new(){Width=GridLength.Auto});bar.ColumnDefinitions.Add(new(){Width=GridLength.Auto});
        AutomationProperties.SetName(source,"Audio mode");bar.Children.Add(source);
        source.SelectionChanged+=(_,_)=>SwitchSource();
        track.Text="Bring your music to life";track.VerticalAlignment=VerticalAlignment.Center;Grid.SetColumn(track,1);bar.Children.Add(track);
        var import=ActionButton("Open track",Symbol.OpenFile,async()=>await OpenTrack());Grid.SetColumn(import,2);bar.Children.Add(import);
        var library=ActionButton("Music library",Symbol.MusicInfo,async()=>await MusicLibrary());Grid.SetColumn(library,3);bar.Children.Add(library);
        input.ItemsSource=LiveInput.Inputs();input.SelectedIndex=0;AutomationProperties.SetName(input,"Live audio device");input.SelectionChanged+=(_,_)=>{if(runtime.IsLive&&!switchingSource)SwitchSource();};liveControls.Children.Add(input);
        liveControls.Children.Add(ActionButton("Drop here",Symbol.Flag,()=>{runtime.MarkDrop();return Task.CompletedTask;},"Mark drop · D"));liveControls.Children.Add(ActionButton("Undo drop",Symbol.Undo,()=>{runtime.UnmarkDrop();return Task.CompletedTask;},"Undo last drop · Shift+D"));liveControls.Children.Add(ActionButton("New song",Symbol.Refresh,()=>{runtime.Live?.NewSong();return Task.CompletedTask;},"New song · N"));
        area.Children.Add(bar);area.Children.Add(liveControls);area.Children.Add(progress);area.Children.Add(notice);
    }
    private void SwitchSource()
    {
        if(switchingSource)return;switchingSource=true;
        try{if(source.SelectedIndex==1&&input.SelectedItem is AudioInput selected){loading?.Cancel();runtime.StartLive(selected);}else runtime.StopLive();liveControls.Visibility=runtime.IsLive?Visibility.Visible:Visibility.Collapsed;}
        catch(Exception error){source.SelectedIndex=0;liveControls.Visibility=Visibility.Collapsed;ShowError(error);}finally{switchingSource=false;}
    }
    private void BuildWorkspace()
    {
        var body=new Grid{Margin=new Thickness(24,0,24,16),ColumnSpacing=20};body.ColumnDefinitions.Add(new(){Width=new GridLength(1,GridUnitType.Star)});body.ColumnDefinitions.Add(new(){Width=new GridLength(320)});Grid.SetRow(body,2);root.Children.Add(body);
        var stage=new Grid();stage.RowDefinitions.Add(new(){Height=new GridLength(1,GridUnitType.Star)});stage.RowDefinitions.Add(new(){Height=GridLength.Auto});body.Children.Add(stage);
        var frame=new Border{Background=Brush(8,8,19),CornerRadius=new CornerRadius(18),BorderBrush=Brush(255,255,255,20),BorderThickness=new Thickness(1),Child=canvas};stage.Children.Add(frame);
        var under=new Grid{Margin=new Thickness(2,16,2,0),ColumnSpacing=12};under.ColumnDefinitions.Add(new(){Width=new GridLength(1,GridUnitType.Star)});under.ColumnDefinitions.Add(new(){Width=GridLength.Auto});Grid.SetRow(under,1);stage.Children.Add(under);
        var caption=new StackPanel{Spacing=3};caption.Children.Add(performer);caption.Children.Add(motion);caption.Children.Add(fps);under.Children.Add(caption);
        var hint=new TextBlock{Text="Wheel to zoom · Middle-drag to pan",FontSize=12,Foreground=Brush(190,184,205)};caption.Children.Add(hint);
        var viewActions=new StackPanel{Orientation=Orientation.Horizontal,Spacing=8,VerticalAlignment=VerticalAlignment.Top};Grid.SetColumn(viewActions,1);under.Children.Add(viewActions);
        resetView=ActionButton("Reset view",Symbol.Refresh,()=>{if(surface!=null)lock(runtime.Graphics.Gate)surface.ViewerCamera.Reset();resetView!.IsEnabled=false;return Task.CompletedTask;},"Restore the full dancer and automatic camera");resetView.IsEnabled=false;viewActions.Children.Add(resetView);
        var change=ActionButton("Change performer",Symbol.People,async()=>await CharacterLibrary());viewActions.Children.Add(change);
        var panel=new Grid();panel.RowDefinitions.Add(new(){Height=GridLength.Auto});panel.RowDefinitions.Add(new(){Height=new GridLength(1,GridUnitType.Star)});Grid.SetColumn(panel,1);body.Children.Add(panel);
        var tabs=new Grid{ColumnSpacing=4,Margin=new Thickness(0,0,0,12)};var tabButtons=new List<ToggleButton>();var labels=new[]{"Look","Motion","Layers","Output"};
        for(var i=0;i<4;i++){var index=i;tabs.ColumnDefinitions.Add(new(){Width=new GridLength(1,GridUnitType.Star)});var button=new ToggleButton{Content=labels[i],Padding=new Thickness(4,10,4,10),HorizontalAlignment=HorizontalAlignment.Stretch,IsChecked=i==0};button.Click+=(_,_)=>{foreach(var b in tabButtons)b.IsChecked=ReferenceEquals(b,button);ShowInspector(index);};Grid.SetColumn(button,i);tabs.Children.Add(button);tabButtons.Add(button);}panel.Children.Add(tabs);
        var scroll=new ScrollViewer{Content=inspector,HorizontalScrollBarVisibility=ScrollBarVisibility.Disabled,VerticalScrollBarVisibility=ScrollBarVisibility.Auto};Grid.SetRow(scroll,1);panel.Children.Add(scroll);ShowInspector(0);
    }
    private void ShowInspector(int tab)
    {
        var stack=new StackPanel{Spacing=18,Padding=new Thickness(0,2,12,20)};inspector.Content=stack;
        void Heading(string title,string subtitle){stack.Children.Add(new TextBlock{Text=title,FontSize=22,FontWeight=Microsoft.UI.Text.FontWeights.SemiBold});stack.Children.Add(new TextBlock{Text=subtitle,TextWrapping=TextWrapping.Wrap,Opacity=.6,Margin=new Thickness(0,-10,0,0)});}
        if(tab==0)
        {
            Heading("Set the atmosphere","Build a world around your music.");
            Select(stack,"Palette",nameof(StudioSettings.Palette),runtime.Workspace.Catalog.Palettes.Keys.ToArray());
            Select(stack,"World",nameof(StudioSettings.Environment),["auto","auto-classic","auto-retro","0","1","2","3","4","5","6","7","8","9"],["Automatic journey","Classic worlds","Retro arcade","Nebula sanctuary","Aurora curtains","Hyperspace","Neon cathedral","Solar eclipse","Prism garden","Outrun horizon","Copper bars","Plasma arcade","Checker tunnel"]);
            Select(stack,"Color movement",nameof(StudioSettings.ColorMode),["phrase","spectrum","locked"],["Silk palette journey","Liquid spectrum","Fixed palette"]);
            Range(stack,"Color flow",nameof(StudioSettings.ColorPace),.4,1.5);Range(stack,"Energy",nameof(StudioSettings.Intensity),0,1);Range(stack,"Bloom",nameof(StudioSettings.Bloom),0,1.2);Range(stack,"Timed effects",nameof(StudioSettings.Effects),0,1);Range(stack,"Performer lighting",nameof(StudioSettings.ModelLighting),0,2);
            Select(stack,"Screen finish",nameof(StudioSettings.Finish),["auto","crt","vhs","off"],["Automatic","Subtle CRT","VHS tape","Clean"]);Range(stack,"Finish strength",nameof(StudioSettings.FinishStrength),0,1.5);
            Toggle(stack,"Scanlines",nameof(StudioSettings.FinishScan));Toggle(stack,"Beat fringing",nameof(StudioSettings.FinishFringe));Toggle(stack,"Tape tracking",nameof(StudioSettings.FinishTrack));Toggle(stack,"Grain and vignette",nameof(StudioSettings.FinishGrain));
        }
        else if(tab==1)
        {
            Heading("Direct the dance","Shape the movement, keep the musical timing.");
            Select(stack,"Dance style",nameof(StudioSettings.DanceStyle),["cinematic","street","flow","club"],["Cinematic","Street / hip-hop","Fluid / lyrical","Club / footwork"]);
            Select(stack,"Dance pace",nameof(StudioSettings.DancePace),["auto","half","full"],["Follow the music","Half-time","Full groove"]);
            mouthPose=Select(stack,"Mouth pose",nameof(StudioSettings.MouthPose),["neutral","soft","ah","oh","wide"],["Neutral","Soft open","Ah","Oh","Wide open"]);mouthPose.IsEnabled=runtime.MouthPosesAvailable;
            Range(stack,"Flow between moves",nameof(StudioSettings.Fluidity),0,1);Range(stack,"Combined moves",nameof(StudioSettings.Complexity),0,1);Range(stack,"Joint beat accents",nameof(StudioSettings.JointSync),0,1);
            Select(stack,"Backup dancers",nameof(StudioSettings.BackupDancers),new[]{"off","same"}.Concat(runtime.Workspace.Characters.Select(c=>c.Id)).ToArray(),new[]{"Off","Same as lead"}.Concat(runtime.Workspace.Characters.Select(c=>c.Name)).ToArray());
            Toggle(stack,"Stagger backup dancers",nameof(StudioSettings.BackupStagger));Toggle(stack,"Marshmallow crew",nameof(StudioSettings.MarshmallowMode));
            stack.Children.Add(ActionButton("Import dance",Symbol.OpenFile,async()=>await ImportContent(true)));
            stack.Children.Add(ActionButton("Restore shared dance library",Symbol.Refresh,async()=>await runtime.ResetMotionsAsync()));
            Select(stack,"Camera",nameof(StudioSettings.Camera),["director","orbit","locked"],["Music director","Slow orbit","Locked camera"]);Range(stack,"Camera and world motion",nameof(StudioSettings.Motion),0,1);
        }
        else if(tab==2)
        {
            Heading("Make room for the music","Choose the layers that belong in your scene.");
            Toggle(stack,"Performer",nameof(StudioSettings.Dancer));Toggle(stack,"Portal and rings",nameof(StudioSettings.Portal));Toggle(stack,"Scene geometry",nameof(StudioSettings.Geometry));Toggle(stack,"Atmosphere",nameof(StudioSettings.Atmosphere));Toggle(stack,"Foreground effects",nameof(StudioSettings.Foreground));Toggle(stack,"Hand trails",nameof(StudioSettings.HandTrails));
            Select(stack,"Retro motion",nameof(StudioSettings.RetroTempo),["half","beat","double"],["Half-time","On the beat","Double-time"]);Range(stack,"Retro beat pulse",nameof(StudioSettings.RetroPulse),0,1.5);
        }
        else
        {
            Heading("Make it yours","Balance detail, motion and playback timing.");
            Select(stack,"Render quality",nameof(StudioSettings.Quality),["auto","balanced","high","ultra"],["Automatic · efficient detail","Balanced · lower GPU use","High","Ultra · full supersampling"]);
            stack.Children.Add(new TextBlock{Text="Automatic caps large desktop surfaces while retaining all effects. Ultra preserves full supersampling and shadow detail.",TextWrapping=TextWrapping.Wrap,Opacity=.6});
            Range(stack,"Visual sync (seconds)",nameof(StudioSettings.VisualSync),-.15,.15);Toggle(stack,"Match audio device latency",nameof(StudioSettings.LatencyCompensation));Range(stack,"Look ahead (seconds)",nameof(StudioSettings.Lookahead),0,16);
            stack.Children.Add(ActionButton("Track timing and drops",Symbol.Edit,async()=>await TrackTiming()));
            stack.Children.Add(ActionButton("Dance on desktop",Symbol.View,OpenDesktop));
            var second=new ComboBox{Header="Second desktop performer",ItemsSource=runtime.Workspace.Characters,DisplayMemberPath="Name",SelectedValuePath="Id",SelectedValue=runtime.Settings.SecondCharacter,HorizontalAlignment=HorizontalAlignment.Stretch};second.SelectionChanged+=async(_,_)=>{if(second.SelectedItem is Character selected){runtime.Settings.SecondCharacter=selected.Id;runtime.Save();if(companion!=null)try{await companion.LoadCharacterAsync(selected);}catch(Exception error){ShowError(error);}}};stack.Children.Add(second);
            Toggle(stack,"Stagger desktop light bursts",nameof(StudioSettings.StaggerEffects));
            stack.Children.Add(ActionButton("Export music video",Symbol.Video,async()=>await ExportVideo()));
            Select(stack,"Desktop effects",nameof(StudioSettings.OverlayPreset),["effects","soft","dancer"],["Full stage effects","Soft bursts","Performer only"]);
            stack.Children.Add(new TextBlock{Text="A small controller lives on the screen edge. Drag its grip to any edge or monitor; tap the star to expand it. Clean mode lets clicks pass through dancers. Resize them from the controller at any time.",TextWrapping=TextWrapping.Wrap,Opacity=.65});
            stack.Children.Add(ActionButton("Reset creative settings",Symbol.Refresh,async()=>await ResetSettings()));
            stack.Children.Add(ActionButton("Discover characters",Symbol.World,DiscoverCharacters));
        }
    }
    private void RestoreStudio(){if(surface!=null)surface.Enabled=true;AppWindow.Show();Activate();}
    private void SetClean(bool clean){runtime.Settings.OverlayClean=clean;foreach(var dancer in desktops.ToArray())dancer.ClickThrough=clean;runtime.Store.Save(runtime.Settings);}
    private async Task OpenDesktop()
    {
        if(desktopLoading)return;if(desktops.Count>=2){edgeController?.ShowControls();return;}desktopLoading=true;
        try
        {
        var slot=desktops.Any(d=>d.Slot==0)?1:0;var cast=runtime;if(slot==1){if(companion==null){companion=new StudioRuntime(runtime.Workspace,runtime);companion.Error+=error=>DispatcherQueue.TryEnqueue(()=>ShowError(error));}await companion.LoadCharacterAsync(runtime.Workspace.Characters.FirstOrDefault(c=>c.Id==runtime.Settings.SecondCharacter)??runtime.Workspace.Characters.First());cast=companion;}
        var desktop=new DesktopDancer(cast,RestoreStudio,WinRT.Interop.WindowNative.GetWindowHandle(this),slot,SetClean);desktops.Add(desktop);
        desktop.Closed+=()=>{desktops.Remove(desktop);if(!closingDesktops&&desktops.Count==0)CloseDesktops();};
        if(edgeController==null||edgeController.IsDisposed){edgeController=new(runtime,()=>desktops,SetClean,RestoreStudio,()=>CloseDesktops(),OpenDesktop,WinRT.Interop.WindowNative.GetWindowHandle(this));edgeController.Dismissed+=()=>{edgeController=null;};}else edgeController.ShowControls();
        if(surface!=null)surface.Enabled=false;AppWindow.Hide();
        }
        finally{desktopLoading=false;}
    }
    private void CloseDesktops(bool restore=true)
    {
        closingDesktops=true;foreach(var desktop in desktops.ToArray())desktop.Dispose();desktops.Clear();edgeController?.Finish();edgeController=null;companion?.Dispose();companion=null;closingDesktops=false;if(restore)RestoreStudio();
    }
    private async Task RunDiagnostics()
    {
        var folder=Environment.GetEnvironmentVariable("AFTERGLOW_DIAGNOSTICS")??Path.Combine(runtime.Workspace.UserData,"diagnostics");Directory.CreateDirectory(folder);
        try
        {
            await Task.Delay(1500);var bitmap=new RenderTargetBitmap();await bitmap.RenderAsync(root);var pixels=(await bitmap.GetPixelsAsync()).ToArray();var raw=Path.Combine(folder,"studio.bgra");await File.WriteAllBytesAsync(raw,pixels);
            await MediaTools.RunAsync(["-v","error","-y","-f","rawvideo","-pixel_format","bgra","-video_size",$"{bitmap.PixelWidth}x{bitmap.PixelHeight}","-i",raw,"-frames:v","1",Path.Combine(folder,"studio.png")]);
            await OpenDesktop();await OpenDesktop();await Task.Delay(1000);
            if(edgeController is{} controller)
            {
                foreach(var edge in EdgeDock.Edges){controller.Dock(edge);controller.SetExpanded(true,false);await Task.Delay(300);await controller.CaptureAsync(Path.Combine(folder,$"controller-{edge}-expanded.png"));controller.SetExpanded(false,false);await Task.Delay(300);await controller.CaptureAsync(Path.Combine(folder,$"controller-{edge}-collapsed.png"));}
                SetClean(true);if(desktops.Any(d=>!d.ClickThrough))throw new InvalidOperationException("Clean mode did not reach every dancer.");var dancer=desktops[0];dancer.ResizePercent(55);if(Math.Abs(dancer.SizePercent-55)>.1)throw new InvalidOperationException("Resize failed in clean mode.");SetClean(false);if(desktops.Any(d=>d.ClickThrough))throw new InvalidOperationException("Dancers did not unlock.");
            }
            edgeController?.Close();if(desktops.Count!=0)throw new InvalidOperationException("Closing the controller left desktop dancers behind.");
            await File.WriteAllTextAsync(Path.Combine(folder,"result.json"),System.Text.Json.JsonSerializer.Serialize(new{ui=new{width=bitmap.PixelWidth,height=bitmap.PixelHeight},renderer=runtime.Graphics.AdapterName,fps=runtime.Fps,frameMs=runtime.FrameMilliseconds,live=runtime.IsLive,liveFailure=runtime.Live?.Failure?.Message,character=runtime.CharacterName,overlayCreatedAndDisposed=true,independentDancers=2,controllerEdges=4,cleanAndResizePassed=true}));
        }
        catch(Exception e){await File.WriteAllTextAsync(Path.Combine(folder,"failure.txt"),e.ToString());}
        finally{Close();}
    }
    private void BuildTransport()
    {
        var area=new Grid{Padding=new Thickness(28,16,28,18),Background=Brush(15,15,25,180),ColumnSpacing=16};area.ColumnDefinitions.Add(new(){Width=GridLength.Auto});area.ColumnDefinitions.Add(new(){Width=new GridLength(1,GridUnitType.Star)});area.ColumnDefinitions.Add(new(){Width=GridLength.Auto});Grid.SetRow(area,3);root.Children.Add(area);
        var buttons=new StackPanel{Orientation=Orientation.Horizontal,Spacing=8,VerticalAlignment=VerticalAlignment.Center};buttons.Children.Add(ActionButton("",Symbol.Previous,()=>{runtime.Audio.Seek(0);return Task.CompletedTask;},"Restart"));play.Click+=(_,_)=>runtime.TogglePlay();AutomationProperties.SetName(play,"Play or pause");buttons.Children.Add(play);area.Children.Add(buttons);
        var middle=new StackPanel{Spacing=0};middle.Children.Add(timeline);timeline.DropEditRequested+=runtime.ToggleDropAt;timeline.SeekRequested+=t=>{if(!runtime.IsLive)runtime.Audio.Seek(t);};middle.Children.Add(seek);middle.Children.Add(clock);middle.Children.Add(status);Grid.SetColumn(middle,1);area.Children.Add(middle);
        AutomationProperties.SetName(seek,"Song position");seek.ValueChanged+=(_,e)=>{if(!updating)runtime.Audio.Seek(e.NewValue);};
        var sound=new StackPanel{Width=180,Spacing=6};Range(sound,"Volume",nameof(StudioSettings.Volume),0,1);Toggle(sound,"Loop track",nameof(StudioSettings.Loop));Grid.SetColumn(sound,2);area.Children.Add(sound);
    }
    private ComboBox Select(StackPanel target,string title,string property,string[] values,string[]? labels=null)
    {
        var p=typeof(StudioSettings).GetProperty(property)!;var control=new ComboBox{Header=title,HorizontalAlignment=HorizontalAlignment.Stretch,ItemsSource=labels??values.Select(v=>char.ToUpperInvariant(v[0])+v[1..]).ToArray(),SelectedIndex=Math.Max(0,Array.IndexOf(values,(string)p.GetValue(runtime.Settings)!))};
        control.SelectionChanged+=(_,_)=>{if(control.SelectedIndex<0)return;p.SetValue(runtime.Settings,values[control.SelectedIndex]);runtime.Save();if(property==nameof(StudioSettings.Quality))ResizeStage();};target.Children.Add(control);return control;
    }
    private void Range(StackPanel target,string title,string property,double min,double max)
    {
        var p=typeof(StudioSettings).GetProperty(property)!;var control=new Slider{Header=title,Minimum=min,Maximum=max,StepFrequency=(max-min)/100,Value=(double)p.GetValue(runtime.Settings)!};control.ValueChanged+=(_,e)=>{p.SetValue(runtime.Settings,e.NewValue);runtime.Save();};target.Children.Add(control);
    }
    private void Toggle(StackPanel target,string title,string property)
    {
        var p=typeof(StudioSettings).GetProperty(property)!;var control=new ToggleSwitch{Header=title,IsOn=(bool)p.GetValue(runtime.Settings)!,OffContent="Off",OnContent="On"};control.Toggled+=(_,_)=>{p.SetValue(runtime.Settings,control.IsOn);runtime.Save();};target.Children.Add(control);
    }
    private Button ActionButton(string text,Symbol symbol,Func<Task> action,string? name=null)
    {
        var row=new StackPanel{Orientation=Orientation.Horizontal,Spacing=8};row.Children.Add(new SymbolIcon(symbol){Width=18,Height=18});if(text.Length>0)row.Children.Add(new TextBlock{Text=text,VerticalAlignment=VerticalAlignment.Center});var b=new Button{Content=row,VerticalAlignment=VerticalAlignment.Center};AutomationProperties.SetName(b,name??text);
        b.Click+=async(_,_)=>{try{await action();}catch(Exception e){ShowError(e);}};return b;
    }
    private async Task OpenTrack()
    {
        var picker=new FileOpenPicker();WinRT.Interop.InitializeWithWindow.Initialize(picker,WinRT.Interop.WindowNative.GetWindowHandle(this));foreach(var ext in new[]{".mp3",".m4a",".wav",".flac",".ogg",".aac"})picker.FileTypeFilter.Add(ext);var file=await picker.PickSingleFileAsync();if(file!=null)await LoadTrack(file.Path);
    }
    private async Task LoadTrack(string path)
    {
        source.SelectedIndex=0;
        loading?.Cancel();loading=new();progress.Visibility=Visibility.Visible;
        try{await runtime.LoadTrackAsync(path,new Progress<double>(value=>{progress.IsIndeterminate=false;progress.Value=value*100;}),loading.Token);seek.IsEnabled=true;}
        catch(OperationCanceledException){}
        finally{progress.Visibility=Visibility.Collapsed;}
    }
    private async Task MusicLibrary(Func<ContentDialog,ListView,TextBox,Task>? inspect=null)
    {
        var tracks=Array.Empty<MusicTrack>();var list=new ListView{MinWidth=480,MaxHeight=430,SelectionMode=ListViewSelectionMode.Single};var search=new TextBox{PlaceholderText="Search your music",Margin=new Thickness(0,0,0,12)};var body=new StackPanel{Spacing=8};body.Children.Add(search);body.Children.Add(list);var paths=new TextBlock{Opacity=.65,FontSize=12,TextWrapping=TextWrapping.Wrap,MaxWidth=520};body.Children.Add(paths);
        void Populate()
        {
            var next=runtime.Workspace.MusicLibrary(runtime.Settings.MusicFolders,search.Text);
            paths.Text=next.Length==0?"No songs found. Add a music folder or try another search.":$"{next.Length} tracks · folders update automatically";
            if(tracks.SequenceEqual(next))return;
            var selected=tracks.ElementAtOrDefault(list.SelectedIndex)?.Path;tracks=next;
            list.Items.Clear();foreach(var item in tracks)
            {
                var row=new Grid{Tag=item,Padding=new Thickness(4,10,4,10),ColumnSpacing=14};row.ColumnDefinitions.Add(new(){Width=new GridLength(32)});row.ColumnDefinitions.Add(new(){Width=new GridLength(1,GridUnitType.Star)});
                row.Children.Add(new SymbolIcon(Symbol.MusicInfo){Opacity=.65,VerticalAlignment=VerticalAlignment.Center});
                var detail=new StackPanel{Spacing=4};detail.Children.Add(new TextBlock{Text=item.Title,FontSize=15,FontWeight=Microsoft.UI.Text.FontWeights.SemiBold,TextWrapping=TextWrapping.Wrap,MaxWidth=420});detail.Children.Add(new TextBlock{Text=item.Format+" · "+new DirectoryInfo(Path.GetDirectoryName(item.Path)!).Name,FontSize=12,Opacity=.6});Grid.SetColumn(detail,1);row.Children.Add(detail);AutomationProperties.SetName(row,item.Title);ToolTipService.SetToolTip(row,item.Path);list.Items.Add(row);
            }
            list.SelectedIndex=Array.FindIndex(tracks,t=>string.Equals(t.Path,selected,StringComparison.OrdinalIgnoreCase));
        }
        search.TextChanged+=(_,_)=>Populate();Populate();var poll=new DispatcherTimer{Interval=TimeSpan.FromSeconds(2)};poll.Tick+=(_,_)=>Populate();poll.Start();
        body.Children.Add(ActionButton("Open MP3s folder",Symbol.Folder,async()=>await Launcher.LaunchFolderAsync(await Windows.Storage.StorageFolder.GetFolderFromPathAsync(runtime.Workspace.Music))));
        var dialog=new ContentDialog{Title="Your music",Content=body,PrimaryButtonText="Open track",IsPrimaryButtonEnabled=false,SecondaryButtonText="Add folder",CloseButtonText="Close",XamlRoot=root.XamlRoot,RequestedTheme=ElementTheme.Dark,DefaultButton=ContentDialogButton.Primary};
        list.SelectionChanged+=(_,_)=>dialog.IsPrimaryButtonEnabled=list.SelectedIndex>=0;
        dialog.SecondaryButtonClick+=async(_,e)=>{e.Cancel=true;var deferral=e.GetDeferral();try{var picker=new FolderPicker();picker.FileTypeFilter.Add("*");WinRT.Interop.InitializeWithWindow.Initialize(picker,WinRT.Interop.WindowNative.GetWindowHandle(this));var folder=await picker.PickSingleFolderAsync();if(folder!=null){if(!runtime.Settings.MusicFolders.Contains(folder.Path,StringComparer.OrdinalIgnoreCase))runtime.Settings.MusicFolders.Add(folder.Path);runtime.Save();Populate();}}catch(Exception error){ShowError(error);}finally{deferral.Complete();}};
        ContentDialogResult result;try{result=await ShowLibraryAsync(dialog,list,search,inspect);}finally{poll.Stop();}if(result==ContentDialogResult.Primary&&list.SelectedIndex>=0)await LoadTrack(tracks[list.SelectedIndex].Path);
    }
    private async Task CharacterLibrary(Func<ContentDialog,ListView,TextBox,Task>? inspect=null)
    {
        var all=runtime.Workspace.Characters.ToArray();var search=new TextBox{PlaceholderText="Search name, style or collection",Margin=new Thickness(0,0,0,12)};var list=new ListView{MinWidth=570,MaxHeight=Math.Clamp(root.ActualHeight-330,120,430),SelectionMode=ListViewSelectionMode.Single};
        Character[] visible=all;
        void Populate(string filter)
        {
            var selected=visible.ElementAtOrDefault(list.SelectedIndex)?.Id;
            visible=all.Where(c=>$"{c.Name} {c.Style} {c.Franchise}".Contains(filter,StringComparison.CurrentCultureIgnoreCase)).OrderByDescending(c=>runtime.Settings.Favorites.Contains(c.Id)).ThenBy(c=>c.Name).ToArray();
            list.Items.Clear();foreach(var c in visible)
            {
                var row=new Grid{Tag=c,Padding=new Thickness(4,8,4,8),ColumnSpacing=14};row.ColumnDefinitions.Add(new(){Width=new GridLength(76)});row.ColumnDefinitions.Add(new(){Width=new GridLength(1,GridUnitType.Star)});
                row.Children.Add(new CharacterPreview(runtime.Workspace,c));
                var detail=new StackPanel{Spacing=4,VerticalAlignment=VerticalAlignment.Center};detail.Children.Add(new TextBlock{Text=(runtime.Settings.Favorites.Contains(c.Id)?"★ ":"")+c.Name,FontSize=16,FontWeight=Microsoft.UI.Text.FontWeights.SemiBold});detail.Children.Add(new TextBlock{Text=c.Style,Opacity=.65,TextWrapping=TextWrapping.Wrap});Grid.SetColumn(detail,1);row.Children.Add(detail);list.Items.Add(row);
            }
            list.SelectedIndex=Array.FindIndex(visible,c=>c.Id==selected);
        }
        search.TextChanged+=(_,_)=>Populate(search.Text);Populate("");var body=new StackPanel();body.Children.Add(search);body.Children.Add(list);
        var actions=new StackPanel{Orientation=Orientation.Horizontal,Spacing=10,Margin=new Thickness(0,12,0,0)};var import=ActionButton("Import GLB / FBX",Symbol.OpenFile,()=>Task.CompletedTask);var credits=ActionButton("Source & credits",Symbol.Link,()=>Task.CompletedTask);actions.Children.Add(import);actions.Children.Add(credits);body.Children.Add(actions);
        var dialog=new ContentDialog{Title="Choose your performer",Content=body,PrimaryButtonText="Take the stage",IsPrimaryButtonEnabled=false,SecondaryButtonText="Favorite",CloseButtonText="Close",XamlRoot=root.XamlRoot,RequestedTheme=ElementTheme.Dark};
        list.SelectionChanged+=(_,_)=>dialog.IsPrimaryButtonEnabled=list.SelectedIndex>=0;
        import.Click+=async(_,_)=>{dialog.Hide();try{await ImportContent(false);}catch(Exception error){ShowError(error);}};
        credits.Click+=async(_,_)=>{if(list.SelectedIndex<0)return;var selected=visible[list.SelectedIndex];dialog.Hide();await new ContentDialog{Title=selected.Name,Content=new TextBlock{Text=$"{selected.Source}\n\n{selected.Rights}\n\n{selected.Url}",TextWrapping=TextWrapping.Wrap,IsTextSelectionEnabled=true,MaxWidth=520},CloseButtonText="Close",XamlRoot=root.XamlRoot}.ShowAsync();};
        dialog.SecondaryButtonClick+=(_,e)=>{e.Cancel=true;if(list.SelectedIndex>=0){var id=visible[list.SelectedIndex].Id;if(!runtime.Settings.Favorites.Add(id))runtime.Settings.Favorites.Remove(id);runtime.Save();Populate(search.Text);}};
        if(await ShowLibraryAsync(dialog,list,search,inspect)==ContentDialogResult.Primary&&list.SelectedIndex>=0)await runtime.LoadCharacterAsync(visible[list.SelectedIndex]);
    }
    private async Task ImportContent(bool dance)
    {
        var picker=new FileOpenPicker();WinRT.Interop.InitializeWithWindow.Initialize(picker,WinRT.Interop.WindowNative.GetWindowHandle(this));foreach(var ext in new[]{".glb",".gltf",".fbx"})picker.FileTypeFilter.Add(ext);var file=await picker.PickSingleFileAsync();if(file==null)return;progress.IsIndeterminate=true;progress.Visibility=Visibility.Visible;
        try{if(dance)await runtime.ImportMotionsAsync(file.Path);else await runtime.ImportCharacterAsync(file.Path);}finally{progress.Visibility=Visibility.Collapsed;}
    }
    private async Task DiscoverCharacters()
    {
        var list=new StackPanel{Spacing=20,MaxWidth=520};foreach(var entry in runtime.Workspace.Catalog.Discoveries)
        {
            string Read(string name)=>entry.TryGetProperty(name,out var value)?value.GetString()??"":"";
            var card=new StackPanel{Spacing=6};card.Children.Add(new TextBlock{Text=Read("name"),FontSize=19,FontWeight=Microsoft.UI.Text.FontWeights.SemiBold});card.Children.Add(new TextBlock{Text=Read("franchise")+" · "+Read("author"),Opacity=.6});card.Children.Add(new TextBlock{Text=Read("detail")+"\n"+Read("preparation"),TextWrapping=TextWrapping.Wrap});card.Children.Add(new TextBlock{Text=Read("rights"),FontSize=11,Opacity=.65,TextWrapping=TextWrapping.Wrap});
            if(Uri.TryCreate(Read("url"),UriKind.Absolute,out var uri)&&uri.Scheme is "https" or "http")card.Children.Add(new HyperlinkButton{Content="Visit creator ↗",NavigateUri=uri,Padding=new Thickness(0,4,0,4)});list.Children.Add(card);
        }
        await new ContentDialog{Title="Discover new performers",Content=new ScrollViewer{Content=list,MaxHeight=560},CloseButtonText="Close",XamlRoot=root.XamlRoot}.ShowAsync();
    }
    private async Task ResetSettings()
    {
        var dialog=new ContentDialog{Title="Reset creative settings?",Content="Your character favorites and saved tracks will stay in your library.",PrimaryButtonText="Reset",CloseButtonText="Keep settings",XamlRoot=root.XamlRoot};
        if(await dialog.ShowAsync()!=ContentDialogResult.Primary)return;var defaults=new StudioSettings();foreach(var p in typeof(StudioSettings).GetProperties().Where(p=>p.PropertyType==typeof(double)||p.PropertyType==typeof(bool)))p.SetValue(runtime.Settings,p.GetValue(defaults));runtime.Save();ShowInspector(3);
    }
    private async Task TrackTiming()
    {
        if(runtime.IsLive||runtime.Analysis==null){notice.Title="Choose a track first";notice.Message="Timing overrides are saved per track. Live mode has Drop here and Undo drop controls.";notice.Severity=InfoBarSeverity.Informational;notice.IsOpen=true;return;}
        var bpm=new NumberBox{Header="Tempo (BPM)",Minimum=40,Maximum=240,Value=runtime.Analysis.Bpm,SpinButtonPlacementMode=NumberBoxSpinButtonPlacementMode.Inline,SmallChange=.1};
        var offset=new NumberBox{Header="First beat offset (seconds)",Minimum=-2,Maximum=10,Value=runtime.Analysis.Offset,SpinButtonPlacementMode=NumberBoxSpinButtonPlacementMode.Inline,SmallChange=.01};
        var content=new StackPanel{Spacing=16,MinWidth=400};content.Children.Add(new TextBlock{Text="Adjust the beat grid for this track. Use D to mark a drop and Shift+D to undo the last one while listening.",TextWrapping=TextWrapping.Wrap});content.Children.Add(bpm);content.Children.Add(offset);
        var dialog=new ContentDialog{Title="Track timing",Content=content,PrimaryButtonText="Apply timing",SecondaryButtonText="Use automatic analysis",CloseButtonText="Cancel",XamlRoot=root.XamlRoot};var result=await dialog.ShowAsync();
        if(result==ContentDialogResult.Primary&&double.IsFinite(bpm.Value)&&double.IsFinite(offset.Value))runtime.SetTiming(bpm.Value,offset.Value);else if(result==ContentDialogResult.Secondary)runtime.ResetTiming();
    }
    private async Task ExportVideo()
    {
        if(runtime.Analysis==null||runtime.IsLive)throw new InvalidOperationException("Choose a track to export its complete show.");
        var size=new ComboBox{Header="Resolution",ItemsSource=new[]{"1920 × 1080 · Full HD","1280 × 720 · Compact","3840 × 2160 · 4K"},SelectedIndex=0,HorizontalAlignment=HorizontalAlignment.Stretch};var rate=new ComboBox{Header="Frame rate",ItemsSource=new[]{"60 FPS · smooth motion","30 FPS · smaller file"},SelectedIndex=0,HorizontalAlignment=HorizontalAlignment.Stretch};var options=new StackPanel{Spacing=16,MinWidth=360};options.Children.Add(size);options.Children.Add(rate);options.Children.Add(new TextBlock{Text="Export the complete track with synchronized audio. The video is rendered frame by frame, so recording speed does not affect its smoothness.",TextWrapping=TextWrapping.Wrap});
        var dialog=new ContentDialog{Title="Export music video",Content=options,PrimaryButtonText="Choose where to save",CloseButtonText="Cancel",XamlRoot=root.XamlRoot};if(await dialog.ShowAsync()!=ContentDialogResult.Primary)return;
        var picker=new FileSavePicker{SuggestedFileName=runtime.TrackName+" - Afterglow"};WinRT.Interop.InitializeWithWindow.Initialize(picker,WinRT.Interop.WindowNative.GetWindowHandle(this));picker.FileTypeChoices.Add("MP4 video",new[]{".mp4"});picker.FileTypeChoices.Add("WebM video",new[]{".webm"});var file=await picker.PickSaveFileAsync();if(file==null)return;
        var dimensions=new[]{(1920,1080),(1280,720),(3840,2160)}[size.SelectedIndex];using var cancel=new CancellationTokenSource();var bar=new ProgressBar{Minimum=0,Maximum=100};var label=new TextBlock{Text="Preparing the complete show…",Margin=new Thickness(0,0,0,12)};var content=new StackPanel{MinWidth=400};content.Children.Add(label);content.Children.Add(bar);
        var working=new ContentDialog{Title="Creating your video",Content=content,CloseButtonText="Cancel export",XamlRoot=root.XamlRoot};working.CloseButtonClick+=(_,e)=>{cancel.Cancel();e.Cancel=true;working.CloseButtonText="Cancelling…";};var shown=working.ShowAsync();
        try{exportCancellation=cancel;activeExport=runtime.ExportAsync(file.Path,dimensions.Item1,dimensions.Item2,rate.SelectedIndex==0?60:30,new Progress<double>(value=>{bar.Value=value*100;label.Text=$"Rendering · {value:P0}";}),cancel.Token);await activeExport;notice.Title="Video saved";notice.Message=file.Path;notice.Severity=InfoBarSeverity.Success;notice.IsOpen=true;}
        catch(OperationCanceledException){notice.Title="Export cancelled";notice.Message="No partial video was kept.";notice.Severity=InfoBarSeverity.Informational;notice.IsOpen=true;}
        finally{activeExport=null;exportCancellation=null;working.Hide();await shown;}
    }
    private void ResizeStage(){if(surface==null||canvas.ActualWidth<1||canvas.ActualHeight<1)return;surface.Resize((int)(canvas.ActualWidth*canvas.CompositionScaleX),(int)(canvas.ActualHeight*canvas.CompositionScaleY),runtime.Settings.Quality);using var swap=surface.SwapChain.QueryInterface<Vortice.DXGI.IDXGISwapChain2>();swap.MatrixTransform=new System.Numerics.Matrix3x2(1/canvas.CompositionScaleX,0,0,1/canvas.CompositionScaleY,0,0);}
    private void Refresh(){if(mouthPose!=null)mouthPose.IsEnabled=runtime.MouthPosesAvailable;performer.Text=runtime.CharacterName;motion.Text=runtime.MotionName;track.Text=runtime.TrackName;status.Text=runtime.Status;fps.Text=$"{runtime.Fps:0} FPS";updating=true;seek.IsEnabled=!runtime.IsLive&&runtime.Audio.Duration>0;play.IsEnabled=!runtime.IsLive&&runtime.Audio.Duration>0;seek.Maximum=Math.Max(1,runtime.Audio.Duration);seek.Value=runtime.Audio.Time;updating=false;clock.Text=runtime.IsLive?$"LIVE · {FormatTime(runtime.Time)}":$"{FormatTime(runtime.Audio.Time)} / {FormatTime(runtime.Audio.Duration)}";playIcon.Symbol=runtime.Audio.Playing?Symbol.Pause:Symbol.Play;timeline.Update(runtime.Analysis,runtime.Time);}
    private static string FormatTime(double seconds)=>$"{(int)seconds/60}:{(int)seconds%60:00}";
    private void ShowError(Exception error){notice.Title="Something needs your attention";notice.Message=error.Message;notice.Severity=InfoBarSeverity.Error;notice.IsOpen=true;File.AppendAllText(Path.Combine(runtime.Workspace.UserData,"errors.log"),error+Environment.NewLine);}
}

