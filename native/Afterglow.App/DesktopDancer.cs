using System.ComponentModel;
using System.Runtime.InteropServices;
using Afterglow.Rendering;
using Microsoft.UI.Dispatching;
using Microsoft.UI.Xaml;
using Vortice.DirectComposition;
using Vortice.DXGI;

namespace Afterglow.App;

/// <summary>A transparent DirectComposition surface. WinUI stays in the control window.</summary>
internal sealed class DesktopDancer:IDisposable
{
    private readonly StudioRuntime runtime;private readonly Action restore;
    private readonly RenderSurface surface;
    private readonly IDCompositionDevice composition;private readonly IDCompositionTarget target;private readonly IDCompositionVisual visual;
    private readonly DispatcherQueueTimer timer;private readonly WindowProc procedure;
    private nint hwnd;private string className;
    private Rect monitor;private StageFrame frame;private Point dragStart;private StageFrame? original;private bool resizing,transparent,disposed;
    private readonly int index;private readonly Action<bool> cleanRequested;
    private bool clickThrough;
    public bool IsDisposed=>disposed;
    public int Slot=>index;
    public string CharacterName=>runtime.CharacterName;
    public event Action? Changed;
    public event Action? Closed;
    public double SizePercent=>frame.Height/((monitor.Bottom-monitor.Top)*.85)*100;
    public bool ClickThrough
    {
        get=>clickThrough;
        set{clickThrough=value;if(value&&original!=null){original=null;ReleaseCapture();Persist();}UpdateHitTest();Changed?.Invoke();}
    }
    private const uint Callback=0x8001;
    public DesktopDancer(StudioRuntime runtime,Action restore,nint owner,int index,Action<bool> cleanRequested)
    {
        this.runtime=runtime;this.restore=restore;this.index=index;this.cleanRequested=cleanRequested;procedure=WndProc;className="AfterglowDesktop"+Guid.NewGuid().ToString("N");
        var wc=new WindowClass{Size=(uint)Marshal.SizeOf<WindowClass>(),Procedure=Marshal.GetFunctionPointerForDelegate(procedure),Instance=GetModuleHandle(null),Cursor=LoadCursor(0,32512),Name=className};if(RegisterClassEx(ref wc)==0)throw new Win32Exception();
        var info=new MonitorInfo{Size=Marshal.SizeOf<MonitorInfo>()};GetMonitorInfo(MonitorFromWindow(owner,2),ref info);monitor=info.Monitor;var width=monitor.Right-monitor.Left;var height=monitor.Bottom-monitor.Top;
        frame=new(width*.60f,height*.10f,Math.Min(800,width*.45f),height*.85f);
        if(runtime.Settings.DesktopLayouts.ElementAtOrDefault(index) is{} saved)frame=new((float)(saved.X*width),(float)(saved.Y*height),(float)Math.Clamp(saved.Width*width,160,width*1.5),(float)Math.Clamp(saved.Height*height,200,height*1.5));
        else if(index>0)frame=frame with{X=width*.05f};
        hwnd=CreateWindowEx(0x00200000|0x00000080|0x00000008|0x08000000,className,"Afterglow Desktop Dancer",0x80000000,monitor.Left,monitor.Top,width,height,0,0,wc.Instance,0);if(hwnd==0)throw new Win32Exception();
        surface=runtime.AddSurface(true);surface.Frame=frame;surface.EffectDelayBeats=index*2;surface.Resize(width,height,"auto");
        using var dxgi=runtime.Graphics.Device.QueryInterface<IDXGIDevice>();composition=DComp.DCompositionCreateDevice<IDCompositionDevice>(dxgi);composition.CreateTargetForHwnd(hwnd,true,out target).CheckError();visual=composition.CreateVisual();visual.SetContent(surface.SwapChain);target.SetRoot(visual);composition.Commit();
        var icon=Icon();ShellNotifyIcon(0,ref icon);RegisterHotKey(hwnd,1,0x4000|0x0002|0x0001,0x41);ShowWindow(hwnd,4);
        timer=DispatcherQueue.GetForCurrentThread().CreateTimer();timer.Interval=TimeSpan.FromMilliseconds(32);timer.Tick+=(_,_)=>UpdateHitTest();timer.Start();
        ClickThrough=runtime.Settings.OverlayClean;
    }
    public void ResizePercent(double percent)
    {
        if(disposed)return;var ratio=Math.Clamp(percent,25,170)/Math.Max(1,SizePercent);var width=(float)(frame.Width*ratio);var height=(float)(frame.Height*ratio);
        frame=frame with{X=frame.X+(frame.Width-width)/2,Y=frame.Y+frame.Height-height,Width=width,Height=height};surface.Frame=frame;Persist();Changed?.Invoke();
    }
    private void Persist()
    {
        var width=monitor.Right-monitor.Left;var height=monitor.Bottom-monitor.Top;
        while(runtime.Settings.DesktopLayouts.Count<=index)runtime.Settings.DesktopLayouts.Add(new());
        runtime.Settings.DesktopLayouts[index]=new(){X=frame.X/width,Y=frame.Y/height,Width=frame.Width/width,Height=frame.Height/height};runtime.Store.Save(runtime.Settings);
    }
    private void UpdateHitTest()
    {
        if(disposed||original!=null)return;GetCursorPos(out var mouse);var local=new Point{X=mouse.X-monitor.Left,Y=mouse.Y-monitor.Top};var inside=local.X>=frame.X&&local.X<=frame.X+frame.Width&&local.Y>=frame.Y&&local.Y<=frame.Y+frame.Height;var ignore=ClickThrough||!inside;
        if(ignore==transparent)return;transparent=ignore;var style=GetWindowLongPtr(hwnd,-20).ToInt64();SetWindowLongPtr(hwnd,-20,(nint)(ignore?style|0x20:style&~0x20));
    }
    private nint WndProc(nint window,uint message,nuint w,nint l)
    {
        try
        {
            switch(message)
            {
                case 0x0084:return 1; // the stage frame itself is the drag handle
                case 0x0021:return 3; // keep the user's current app focused
                case 0x0201:
                    if(ClickThrough)return 0;
                    GetCursorPos(out dragStart);original=frame;resizing=dragStart.X-monitor.Left>frame.X+frame.Width-48&&dragStart.Y-monitor.Top>frame.Y+frame.Height-48;SetCapture(window);return 0;
                case 0x0200:
                    if(original is{} start){GetCursorPos(out var at);var dx=at.X-dragStart.X;var dy=at.Y-dragStart.Y;frame=resizing?start with{Width=Math.Clamp(start.Width+dx,160,2000),Height=Math.Clamp(start.Height+dy,200,2000)}:start with{X=Math.Clamp(start.X+dx,-start.Width*.5f,monitor.Right-monitor.Left-start.Width*.5f),Y=Math.Clamp(start.Y+dy,-start.Height*.5f,monitor.Bottom-monitor.Top-100)};surface.Frame=frame;}return 0;
                case 0x0202:original=null;ReleaseCapture();Persist();Changed?.Invoke();return 0;
                case 0x001F:case 0x0215:if(original!=null){original=null;Persist();Changed?.Invoke();}return 0;
                case 0x020A:
                    if(!ClickThrough)ResizePercent(SizePercent*((short)(w>>16)>0?1.08:1/1.08));return 0;
                case 0x0205:Menu();return 0;
                case 0x0312:restore();return 0;
                case Callback:
                    if((uint)l is 0x0202 or 0x0203)restore();else if((uint)l==0x0205)Menu();return 0;
                case 0x0010:Dispose();return 0;
                case 0x007E:restore();Dispose();return 0; // display layout changed
            }
        }
        catch(Exception error){File.AppendAllText(Path.Combine(runtime.Workspace.UserData,"errors.log"),error+Environment.NewLine);restore();}
        return DefWindowProc(window,message,w,l);
    }
    private void Menu()
    {
        var menu=CreatePopupMenu();try{AppendMenu(menu,0,1,"Open Afterglow Studio");AppendMenu(menu,ClickThrough?8u:0u,2,"Clean mode · controls stay on the screen edge");AppendMenu(menu,0,3,"Play / pause track");AppendMenu(menu,0x800,0,"");AppendMenu(menu,0,4,"Close desktop dancer");GetCursorPos(out var at);SetForegroundWindow(hwnd);var command=TrackPopupMenu(menu,0x100|0x2,at.X,at.Y,0,hwnd,0);switch(command){case 1:restore();break;case 2:cleanRequested(!ClickThrough);break;case 3:runtime.TogglePlay();break;case 4:Dispose();break;}}finally{DestroyMenu(menu);}
    }
    private NotifyIcon Icon()=>new(){Size=(uint)Marshal.SizeOf<NotifyIcon>(),Window=hwnd,Id=1,Flags=1|2|4,Callback=Callback,Icon=LoadIcon(0,32512),Tip="Afterglow · Ctrl+Alt+A opens Studio"};
    public void Dispose()
    {
        if(disposed)return;Persist();disposed=true;timer?.Stop();var icon=Icon();ShellNotifyIcon(2,ref icon);UnregisterHotKey(hwnd,1);surface.Enabled=false;visual.SetContent(null!);composition.Commit();runtime.RemoveSurface(surface);visual.Dispose();target.Dispose();composition.Dispose();DestroyWindow(hwnd);UnregisterClass(className,GetModuleHandle(null));hwnd=0;Closed?.Invoke();
    }
    private delegate nint WindowProc(nint window,uint message,nuint w,nint l);
    [StructLayout(LayoutKind.Sequential,CharSet=CharSet.Unicode)] private struct WindowClass{public uint Size,Style;public nint Procedure;public int ClassExtra,WindowExtra;public nint Instance,Icon,Cursor,Background;public string? Menu,Name;public nint SmallIcon;}
    [StructLayout(LayoutKind.Sequential)]private struct Point{public int X,Y;}
    [StructLayout(LayoutKind.Sequential)]private struct Rect{public int Left,Top,Right,Bottom;}
    [StructLayout(LayoutKind.Sequential)]private struct MonitorInfo{public int Size;public Rect Monitor,Work;public uint Flags;}
    [StructLayout(LayoutKind.Sequential,CharSet=CharSet.Unicode)]private struct NotifyIcon{public uint Size;public nint Window;public uint Id,Flags,Callback;public nint Icon;[MarshalAs(UnmanagedType.ByValTStr,SizeConst=128)]public string Tip;public uint State,StateMask;[MarshalAs(UnmanagedType.ByValTStr,SizeConst=256)]public string? Info;public uint Version;[MarshalAs(UnmanagedType.ByValTStr,SizeConst=64)]public string? Title;public uint InfoFlags;public Guid Guid;public nint BalloonIcon;}
    [DllImport("user32",CharSet=CharSet.Unicode,SetLastError=true)]private static extern ushort RegisterClassEx(ref WindowClass wc);
    [DllImport("user32",CharSet=CharSet.Unicode)]private static extern bool UnregisterClass(string name,nint instance);
    [DllImport("kernel32",CharSet=CharSet.Unicode)]private static extern nint GetModuleHandle(string? name);
    [DllImport("user32",CharSet=CharSet.Unicode,SetLastError=true)]private static extern nint CreateWindowEx(uint ex,string name,string title,uint style,int x,int y,int width,int height,nint parent,nint menu,nint instance,nint parameter);
    [DllImport("user32")]private static extern nint DefWindowProc(nint hwnd,uint message,nuint w,nint l);
    [DllImport("user32")]private static extern bool DestroyWindow(nint hwnd);
    [DllImport("user32")]private static extern bool ShowWindow(nint hwnd,int command);
    [DllImport("user32",EntryPoint="GetWindowLongPtrW")]private static extern nint GetWindowLongPtr(nint hwnd,int index);
    [DllImport("user32",EntryPoint="SetWindowLongPtrW")]private static extern nint SetWindowLongPtr(nint hwnd,int index,nint value);
    [DllImport("user32")]private static extern bool GetCursorPos(out Point point);
    [DllImport("user32")]private static extern nint SetCapture(nint hwnd);
    [DllImport("user32")]private static extern bool ReleaseCapture();
    [DllImport("user32")]private static extern nint MonitorFromWindow(nint hwnd,uint flags);
    [DllImport("user32",CharSet=CharSet.Unicode)]private static extern bool GetMonitorInfo(nint monitor,ref MonitorInfo info);
    [DllImport("user32")]private static extern nint LoadCursor(nint instance,int name);
    [DllImport("user32")]private static extern nint LoadIcon(nint instance,int name);
    [DllImport("user32")]private static extern bool RegisterHotKey(nint hwnd,int id,uint modifiers,uint key);
    [DllImport("user32")]private static extern bool UnregisterHotKey(nint hwnd,int id);
    [DllImport("shell32",EntryPoint="Shell_NotifyIconW")]private static extern bool ShellNotifyIcon(uint message,ref NotifyIcon data);
    [DllImport("user32")]private static extern nint CreatePopupMenu();
    [DllImport("user32",CharSet=CharSet.Unicode)]private static extern bool AppendMenu(nint menu,uint flags,nuint id,string text);
    [DllImport("user32")]private static extern uint TrackPopupMenu(nint menu,uint flags,int x,int y,int reserved,nint hwnd,nint rect);
    [DllImport("user32")]private static extern bool DestroyMenu(nint menu);
    [DllImport("user32")]private static extern bool SetForegroundWindow(nint hwnd);
}
