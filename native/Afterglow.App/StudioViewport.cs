using System.Numerics;
using Microsoft.UI.Input;
using Microsoft.UI.Xaml.Controls;
using Microsoft.UI.Xaml.Media;
using Windows.Foundation;

namespace Afterglow.App;

internal sealed class StudioViewport : SwapChainPanel
{
    public event Action<float, Vector2, float>? ZoomRequested;
    public event Action<Vector2, float>? PanRequested;
    private uint? panPointer;
    private Point lastPoint;
    private readonly InputSystemCursor panCursor = InputSystemCursor.Create(InputSystemCursorShape.SizeAll);

    public StudioViewport()
    {
        PointerWheelChanged += (_, e) =>
        {
            var point = e.GetCurrentPoint(this);
            if (point.Properties.IsHorizontalMouseWheel || ActualWidth <= 0 || ActualHeight <= 0) return;
            var cursor = new Vector2((float)(point.Position.X / ActualWidth * 2 - 1), (float)(1 - point.Position.Y / ActualHeight * 2));
            ZoomRequested?.Invoke(point.Properties.MouseWheelDelta / 120f, cursor, (float)(ActualWidth / ActualHeight));
            e.Handled = true;
        };
        PointerPressed += (_, e) =>
        {
            var point = e.GetCurrentPoint(this);
            if (!point.Properties.IsMiddleButtonPressed || !CapturePointer(e.Pointer)) return;
            panPointer = e.Pointer.PointerId; lastPoint = point.Position;
            ProtectedCursor = panCursor; e.Handled = true;
        };
        PointerMoved += (_, e) =>
        {
            if (panPointer != e.Pointer.PointerId) return;
            var point = e.GetCurrentPoint(this);
            if (!point.Properties.IsMiddleButtonPressed) { EndPan(); return; }
            var delta = new Vector2((float)(point.Position.X - lastPoint.X), (float)(point.Position.Y - lastPoint.Y));
            lastPoint = point.Position;
            PanRequested?.Invoke(delta, (float)ActualHeight);
            e.Handled = true;
        };
        PointerReleased += (_, e) =>
        {
            if (panPointer != e.Pointer.PointerId) return;
            EndPan(); e.Handled = true;
        };
        PointerCanceled += (_, _) => EndPan();
        PointerCaptureLost += (_, _) => { panPointer = null; ProtectedCursor = null; };
        Unloaded += (_, _) => EndPan();
    }
    private void EndPan()
    {
        panPointer = null; ProtectedCursor = null;
        ReleasePointerCaptures();
    }
}
