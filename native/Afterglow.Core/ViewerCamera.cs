using System.Numerics;

namespace Afterglow.Core;

/// <summary>Per-view inspection camera. Pointer coordinates use the view's own size, independent of DPI.</summary>
public sealed class ViewerCamera
{
    public const float DefaultFieldOfView = 39 * MathF.PI / 180;
    public float Zoom { get; private set; } = 1;
    public Vector2 Pan { get; private set; }
    public bool Active { get; private set; }
    private Vector3 baseEye = new(0, 1.85f, 6.4f), baseTarget = new(0, 1.3f, -.2f);
    private float HalfHeight => Vector3.Distance(baseEye, baseTarget) * MathF.Tan(DefaultFieldOfView / 2) / Zoom;

    public void Track(Vector3 eye, Vector3 target)
    {
        // The first gesture freezes the current director angle. Inspection
        // stays still until Reset, rather than fighting the automatic camera.
        if (Active) return;
        baseEye = eye; baseTarget = target;
    }
    public void ZoomAt(float wheelSteps, Vector2 cursor, float aspect)
    {
        if (!float.IsFinite(wheelSteps) || !float.IsFinite(cursor.X) || !float.IsFinite(cursor.Y) || !float.IsFinite(aspect) || aspect <= 0 || wheelSteps == 0) return;
        var next = Math.Clamp(Zoom * MathF.Exp(Math.Clamp(wheelSteps, -100, 100) * .14f), .35f, 24);
        var change = HalfHeight * (1 - Zoom / next);
        Pan += new Vector2(Math.Clamp(cursor.X, -1, 1) * aspect, Math.Clamp(cursor.Y, -1, 1)) * change;
        Zoom = next; Active = true;
    }
    public void PanBy(Vector2 pixels, float viewHeight)
    {
        if (!float.IsFinite(pixels.X) || !float.IsFinite(pixels.Y) || !float.IsFinite(viewHeight) || viewHeight <= 0 || pixels == Vector2.Zero) return;
        Pan += new Vector2(-pixels.X, pixels.Y) * (2 * HalfHeight / viewHeight);
        Active = true;
    }
    public (Vector3 Eye, Vector3 Target, float FieldOfView) Pose()
    {
        var forward = Vector3.Normalize(baseTarget - baseEye);
        var right = Vector3.Normalize(Vector3.Cross(forward, Vector3.UnitY));
        var up = Vector3.Cross(right, forward);
        var offset = right * Pan.X + up * Pan.Y;
        var fov = Zoom == 1 ? DefaultFieldOfView : 2 * MathF.Atan(MathF.Tan(DefaultFieldOfView / 2) / Zoom);
        return (baseEye + offset, baseTarget + offset, fov);
    }
    public void Reset() { Zoom = 1; Pan = Vector2.Zero; Active = false; }
}
