namespace Afterglow.Core;

/// <summary>Screen-edge geometry in physical pixels; supports negative monitor origins.</summary>
public readonly record struct DockRect(int X,int Y,int Width,int Height);
public static class EdgeDock
{
    public static readonly string[] Edges=["left","top","right","bottom"];
    public static string Nearest(DockRect work,int x,int y)
    {
        var distances=new[]{Math.Abs(x-work.X),Math.Abs(y-work.Y),Math.Abs(x-work.X-work.Width),Math.Abs(y-work.Y-work.Height)};
        return Edges[Array.IndexOf(distances,distances.Min())];
    }
    public static double Offset(DockRect work,string edge,int x,int y)=>Math.Clamp(edge is "left" or "right"?(y-work.Y)/(double)Math.Max(1,work.Height):(x-work.X)/(double)Math.Max(1,work.Width),0,1);
    public static DockRect Place(DockRect work,string edge,double offset,bool expanded,double scale=1)
    {
        var vertical=edge is "left" or "right";
        var width=Math.Min(work.Width,(int)Math.Round((expanded?304:vertical?44:112)*scale));
        var height=Math.Min(work.Height,(int)Math.Round((expanded?454:vertical?112:44)*scale));
        var x=work.X+(int)Math.Clamp(work.Width*offset-width/2.0,0,work.Width-width);
        var y=work.Y+(int)Math.Clamp(work.Height*offset-height/2.0,0,work.Height-height);
        return edge switch
        {
            "left"=>new(work.X,y,width,height),"top"=>new(x,work.Y,width,height),
            "bottom"=>new(x,work.Y+work.Height-height,width,height),
            _=>new(work.X+work.Width-width,y,width,height)
        };
    }
}
