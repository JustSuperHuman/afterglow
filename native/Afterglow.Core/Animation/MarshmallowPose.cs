using Afterglow.Core.Music;
using static Afterglow.Core.Music.MathEx;

namespace Afterglow.Core.Animation;

public sealed class CrewPose
{
    public double X,Y,Z,Yaw,Pitch,Roll,Pivot,Sx=1,Sy=1,Sz=1,Height;
    public bool Visible,Stacked,Free,Cast;public CrewSpot Home=new(0,0);public RoutineCue? Routine;
}
public sealed record CrewObstacle(double X,double Z,double Radius,bool Backup=false);
public static partial class Marshmallows
{
    private static double Lerp(double a,double b,double u)=>a+(b-a)*u;
    private static double Hypot(double a,double b)=>Math.Sqrt(a*a+b*b);
    private static double Nonzero(double n)=>n==0?1:n;
    private static double OutCubic(double v)=>1-Math.Pow(1-Clamp(v),3);
    private static double InCubic(double v)=>Math.Pow(Clamp(v),3);
    private static double OutBack(double v){var u=Clamp(v)-1;return 1+2.4*u*u*u+1.4*u*u;}
    private static double Wobble(double dt,double rate=7,double freq=14)=>dt<0?0:Math.Exp(-dt*rate)*Math.Cos(dt*freq);
    private static double Hop(double u,double height)=>4*height*Clamp(u)*(1-Clamp(u));
    private static void Squash(CrewPose p,double amount){var k=1-Clamp(amount,-.6,.82);var side=1/Math.Sqrt(k);p.Sy*=k;p.Sx*=side;p.Sz*=side;}
    private static void Around(CrewPose p,CrewSpot from,CrewSpot to,double u)
    {
        var r0=Hypot(from.X,from.Z);var r1=Hypot(to.X,to.Z);var a0=Math.Atan2(from.X,from.Z);var da=Math.Atan2(to.X,to.Z)-a0;da=Math.Atan2(Math.Sin(da),Math.Cos(da));var basis=Lerp(r0,r1,Ease(u));var outside=Ease(u/.3)*Ease((1-u)/.3)*(Math.Abs(da)>.05?1:0);var r=basis+Math.Max(0,3.05-basis)*outside;var a=a0+da*Ease((u-.25)/.5);p.X=Math.Sin(a)*r;p.Z=Math.Cos(a)*r;
    }
    private static void Enter(CrewPose p,CrewMember m,string style,CrewSpot spot,double u)
    {
        var h=m.Height;var s=Nonzero(Math.Sign(spot.X));
        switch(style)
        {
            case "spring":p.Y=Lerp(-h*1.15,0,OutBack(u));Squash(p,-.35*(1-u));break;
            case "drop":p.Y=7*(1-u*u);Squash(p,-.25*(1-u));break;
            case "slide":p.X=Lerp(s*6.5,spot.X,OutCubic(u));p.Roll=s*.45*(1-OutCubic(u));p.Yaw=Lerp(-s*1.2,spot.Turn,OutCubic(u));break;
            case "walk":p.X=Lerp(s*6.5,spot.X,Ease(u));p.Yaw=Lerp(-s*Math.PI/2,spot.Turn,Ease((u-.7)/.3));p.Y=Math.Abs(Math.Sin(u*Math.PI*4))*h*.08;break;
            default:p.X=Lerp(0,spot.X,u);p.Z=Lerp(-5,spot.Z,u);p.Y=Hop(u,4.5);p.Pitch=Math.PI*2*Ease(u);p.Pivot=h*.5;break;
        }
    }
    private static void Leave(CrewPose p,CrewMember m,string style,CrewSpot spot,double u)
    {
        var h=m.Height;var s=Nonzero(Math.Sign(spot.X));
        switch(style)
        {
            case "walk":p.Yaw=Lerp(spot.Turn,s*Math.PI/2,Ease(u/.25));p.X=Lerp(spot.X,s*6.5,Ease((u-.15)/.85));p.Y=Math.Abs(Math.Sin(u*Math.PI*4))*h*.08;break;
            case "sink":p.Y=-h*1.15*Ease(u);Squash(p,-.3*Math.Sin(Math.PI*u));break;
            case "launch":var k=(u-.25)/.75;if(k<0)Squash(p,.35*Math.Sin(Math.PI*u/.25));else{p.Y=9*InCubic(k)+k*2;Squash(p,-.4*Clamp(k*4));}break;
            case "roll":var roll=Ease(u);p.X=Lerp(spot.X,s*6.5,roll);p.Roll=-s*Math.PI*3*roll;p.Pivot=h*.5;break;
            default:var yank=InCubic(u);p.Z=Lerp(spot.Z,-7,yank);p.Pitch=.5*Ease(u/.3);Squash(p,-.35*Ease(u/.4));p.Y=Hop(u,.3);break;
        }
        p.Visible=u<1;
    }
    private static void Domino(CrewPose p,CrewGag g,double b,int rank,CrewSpot spot)
    {
        var direction=spot.X<0?1:-1;var start=rank*.75;var recover=g.Beats-3.2;const double fall=1.45;double angle=0;
        if(b>=recover)angle=fall*(1-Ease((b-recover)/1.2))-.2*Math.Sin(Math.PI*Clamp(b-recover-1.2));else if(b>=start){var u=(b-start)/.6;angle=u<1?fall*u*u:fall-.12*Math.Abs(Wobble(b-start-.6,5,16));}p.Roll=-direction*angle;
    }
    private static void Flip(CrewPose p,CrewMember m,double b,int rank){var u=(b-rank*.75)/1.4;if(u<=0)return;if(u<1){p.Y+=Hop(u,m.Height*1.1);p.Pitch=-Math.PI*2*Ease(u);p.Pivot=m.Height*.5;}else Squash(p,.35*Wobble(u-1,3,10));}
    private static void Inflate(CrewPose p,CrewGag g,double b,int index,CrewSpot spot)
    {
        const double pop=4;var center=Spots[g.Spots[g.Star]];
        if(index==g.Star){if(b<pop){var grow=1+1.1*Ease(b/pop);p.Sx*=grow;p.Sy*=grow;p.Sz*=grow;p.Roll=Math.Sin(b*Math.PI*4)*.04*b;}else{var dt=b-pop;Squash(p,dt<.15?.8:.7*Math.Max(0,Wobble(dt-.15,2.2,5)));}return;}
        var dx=spot.X-center.X;var dz=spot.Z-center.Z;var d=Nonzero(Hypot(dx,dz));var lean=b<pop?Ease((b-1.5)/2.5)*.25:.25*(1-Ease((b-pop)/3));var blast=b>=pop?Math.Sin(Math.PI*Clamp((b-pop)/3))*1.1/Math.Max(1,d):0;p.X+=dx/d*blast;p.Z+=dz/d*blast;p.Y+=b>=pop?Hop((b-pop)/1.2,.6):0;p.Pitch=-lean*(dz/d);p.Roll=lean*(dx/d);
    }
    private static void Conga(CrewPose p,CrewMember m,CrewGag g,double b,int rank,CrewSpot spot,double beat)
    {
        var w=Ease(b/4)*(1-Ease((b-(g.Beats-4))/4));var offset=rank/(double)Math.Max(1,g.Cast.Count)*.85;double Loop(double t)=>(t/g.Beats*1.25-offset)*Math.PI*2;var a=Loop(b);var home=Math.Atan2(spot.X,spot.Z);var turn=Math.PI*2;
        var from=b<g.Beats/2?home+turn*Math.Floor((Loop(4)-home)/turn):home+turn*Math.Ceiling((Loop(g.Beats-4)-home)/turn);var angle=Lerp(from,a,Ease((w-.25)/.75));var radius=1/Hypot(Math.Sin(angle)/3.1,Math.Cos(angle)/2.6);var r=Lerp(Hypot(spot.X,spot.Z),radius,Ease(w/.25));p.X=Math.Sin(angle)*r;p.Z=Math.Cos(angle)*r;p.Yaw=Lerp(spot.Turn,a+Math.PI/2,w);p.Y+=w*Math.Abs(Math.Sin(Math.PI*beat))*m.Height*.12;
    }
    private static void Tower(CrewPose p,CrewMember m,CrewGag g,double b,int rank,CrewSpot spot)
    {
        var basis=Spots[g.Spots[g.Cast[0]]];double y=0;for(var k=0;k<rank;k++)y+=Crew[g.Cast[k]].Height*.78;var reach=Nonzero(Hypot(basis.X,basis.Z));var foot=new CrewSpot(basis.X*(1+.9/reach),basis.Z*(1+.9/reach));var walk=Clamp((b-rank*1.2)/2);var climb=b-rank*1.2-2;var down=b-10.5;
        if(down<0)
        {
            var u=Ease(climb);if(climb<=0)Around(p,spot,rank!=0?foot:basis,walk);else{p.X=Lerp(foot.X,basis.X,u);p.Z=Lerp(foot.Z,basis.Z,u);}if(rank==0&&climb>0){p.X=basis.X;p.Z=basis.Z;}p.Y=Lerp(0,y,u)+(climb>0&&climb<1?Hop(climb,.9):0);p.Yaw=Lerp(spot.Turn,0,Ease(walk));if(climb>=1)p.Roll=Math.Sin((b-4)*Math.PI)*.018*(rank+1)*Clamp((b-4)/6);if(climb>=1&&climb<2)Squash(p,.25*Wobble(climb-1,5,12));p.Stacked=climb>0;return;
        }
        var fallen=Ease(down/1.1);var up=Ease((down-2.4)/1.4);var home=Ease((down-3.4)/2);var outside=Nonzero(Hypot(basis.X,basis.Z));var ux=basis.X/outside;var uz=basis.Z/outside;var fan=(rank%2!=0?1:-1)*.35*rank;var fx=ux*(.6+rank*.45)+uz*fan;var fz=uz*(.6+rank*.45)-ux*fan;var f=Hypot(fx,fz);
        Around(p,new(basis.X+fx*fallen,basis.Z+fz*fallen),spot,home);p.Y=y*(1-fallen*fallen)+(home>0&&home<1?Hop(home,.5):0);var tip=1.4*fallen*(1-up);p.Pitch=fz/f*tip;p.Roll=-fx/f*tip;p.Yaw=Lerp(0,spot.Turn,home);p.Stacked=home<1;if(down>1.1&&down<2)Squash(p,.3*Wobble(down-1.1,4,12));
    }
    private static void Swap(CrewPose p,CrewMember m,CrewGag g,double b,int rank,CrewSpot spot)
    {
        var lag=rank*.2;var sink=Ease((b-lag)/1.4);var rise=(b-4-lag)/1.2;var n=g.Cast.Count;var other=Spots[g.Spots[g.Cast[(rank^1)<n?rank^1:Math.Max(0,rank-1)]]];
        if(b<4+lag){p.Y=-m.Height*1.1*sink;Squash(p,-.3*Math.Sin(Math.PI*sink));p.Visible=sink<.999;return;}var back=Ease((b-5.3-lag)/1.3);p.X=Lerp(other.X,spot.X,back);p.Z=Lerp(other.Z,spot.Z,back);p.Y=Lerp(-m.Height*1.1,0,OutBack(rise))+(back>0&&back<1?Hop(back,.7):0);p.Yaw=Lerp(other.Turn+Math.Sin(b*2.5)*.7*(1-back),spot.Turn,back);
    }
    private static CrewSpot[] Formation(int n)
    {
        var back=Math.Min(n,5);var slots=new List<CrewSpot>();for(var k=0;k<back;k++)slots.Add(new(back==1?0:Lerp(-2.8,2.8,k/(double)(back-1)),-2.5));var front=new[]{new CrewSpot(-2.3,1.3),new CrewSpot(2.3,1.3)};for(var k=0;k<n-back;k++)slots.Add(front[k]);return slots.ToArray();
    }
    private static void Team(CrewPose p,CrewGag g,double b,int rank,CrewSpot spot){var slot=Formation(g.Cast.Count)[rank];var into=Clamp(b/In);var outside=Clamp((b-(g.Beats-In))/In);if(b<g.Beats-In)Around(p,spot,slot,into);else Around(p,slot,spot,outside);p.Yaw=Lerp(spot.Turn,0,into*(1-outside));}
    private static CrewSpot PartnerOffset(CrewPair pair,string role,double time)
    {
        var a=pair.A.Path!;var b=pair.B.Path!;var n=Math.Min(a.Length,b.Length)/2;var f=Clamp(time*pair.Fps,0,n-1);var i=Math.Min(n-2,(int)Math.Floor(f));var u=f-i;double At(float[] path,int k)=>Lerp(path[i*2+k],path[i*2+2+k],u);var ax=At(a,0);var az=At(a,1);var bx=At(b,0);var bz=At(b,1);var mx=(ax+bx)/2;var mz=(az+bz)/2;return role=="a"?new(ax-mx,az-mz):new(bx-mx,bz-mz);
    }
    private static void Partners(CrewPose p,CrewMember m,CrewGag g,double b,int rank,CrewSpot spot,double period)
    {
        var couple=rank/2;var role=rank%2!=0?"b":"a";var pair=g.Pair!;var center=g.Centres[couple];var partner=Crew[g.Cast[rank^1]];var size=(m.Height+partner.Height)/2;var scale=size/1.75;var room=size*.42;var end=g.Beats-In;
        double Time(double t){var s=Math.Max(0,(t-In)*period);return pair.Loop?s%Cycle(pair.Duration):Math.Min(s,pair.Duration);}
        CrewSpot Place(double t){var o=PartnerOffset(pair,role,Time(t));var d=Hypot(o.X,o.Z)*scale;var k=d>1e-6?Math.Max(d,room)/d*scale:0;return new(center.X+(k!=0?o.X*k:role=="a"?-room:room),center.Z+o.Z*k);}
        if(b<In)Around(p,spot,Place(In),b/In);else if(b<end){var at=Place(b);p.X=at.X;p.Z=at.Z;}else Around(p,Place(end),spot,(b-end)/In);p.Yaw=Lerp(spot.Turn,-pair.Turn,Ease(b/In)*(1-Ease((b-end)/In)));p.Routine=new(pair.A.Pair+"/"+role,Time(Math.Min(b,end)),pair.Loop,RoutineWeight(b,g.Beats,In));
    }
    private static void MakeRoom(CrewPose[] poses,CrewObstacle[] obstacles,double beat)
    {
        bool Grounded(CrewPose p)=>p.Visible&&!p.Stacked&&p.Y<p.Height*.8;double Footing(CrewPose p)=>1-Ease(p.Y/(p.Height*.8));
        for(var pass=0;pass<2;pass++)for(var i=0;i<poses.Length;i++)for(var j=i+1;j<poses.Length;j++)
        {
            var a=poses[i];var b=poses[j];if(!Grounded(a)||!Grounded(b)||a.Cast&&b.Cast)continue;var d=Hypot(b.X-a.X,b.Z-a.Z);var min=(a.Height+b.Height)*.36;if(d>=min)continue;var hx=b.Home.X-a.Home.X;var hz=b.Home.Z-a.Home.Z;var h=Nonzero(Hypot(hx,hz));var push=(min-d)/2*Math.Min(Footing(a),Footing(b));a.X-=hx/h*push;a.Z-=hz/h*push;b.X+=hx/h*push;b.Z+=hz/h*push;
        }
        foreach(var p in poses)
        {
            if(!Grounded(p))continue;var r=p.Height*.4;var k=Footing(p);foreach(var o in obstacles)
            {
                var dx=p.X-o.X;var dz=p.Z-o.Z;var d=Hypot(dx,dz);var min=o.Radius+r;
                if(o.Backup&&p.Free&&d<min+1.3){var face=Ease(Math.Sin(Math.PI*beat/4)*3)*Ease((min+1.3-d)/.4);p.Yaw=Lerp(p.Yaw,Math.Atan2(o.X-p.X,o.Z-p.Z),face*.8);p.Y+=face*Math.Abs(Math.Sin(Math.PI*beat))*p.Height*.1;}
                if(d>=min)continue;var push=(min-d)*k;var nx=d>1e-6?dx/d:Nonzero(Math.Sign(p.X-o.X));var nz=d>1e-6?dz/d:0;p.X+=nx*push;p.Z+=nz*push;p.Y+=push*.35;p.Roll+=-nx*push*.5;
            }
        }
    }
    public static CrewPose[] Pose(double time,CrewSchedule schedule,MusicFrame? frame=null,CrewObstacle[]? obstacles=null)
    {
        var period=schedule.Period;var beat=frame?.Beat??0;var beatPosition=frame?.BeatPosition??time/period;var gag=schedule.Windows.FirstOrDefault(w=>time>=w.Start&&time<w.End);
        var poses=Crew.Select((m,index)=>
        {
            var stint=schedule.Stints[index].FirstOrDefault(s=>time>=s.Start&&time<s.End+Move*period);var p=new CrewPose{Height=m.Height};if(stint==null)return p;var spot=Spots[stint.Spot];p.X=spot.X;p.Z=spot.Z;p.Yaw=spot.Turn;p.Visible=true;p.Home=spot;var b=(time-stint.Start)/period;
            if(b<Move)Enter(p,m,stint.Enter,spot,b/Move);else if(time>=stint.End)Leave(p,m,stint.Exit,spot,(time-stint.End)/(Move*period));else
            {
                Squash(p,.4*Wobble(b-Move,1.8,4.5));var rank=gag?.Cast.IndexOf(index)??-1;
                if(rank>=0){p.Cast=true;var g=(time-gag!.Start)/period;switch(gag.Kind){case "domino":Domino(p,gag,g,rank,spot);break;case "flip":Flip(p,m,g,rank);break;case "inflate":Inflate(p,gag,g,index,spot);break;case "conga":Conga(p,m,gag,g,rank,spot,beatPosition);break;case "tower":Tower(p,m,gag,g,rank,spot);break;case "swap":Swap(p,m,gag,g,rank,spot);break;case "team":case "workout":Team(p,gag,g,rank,spot);p.Routine=GroupCue(gag,g,period);break;case "partners":Partners(p,m,gag,g,rank,spot,period);break;}}
                else p.Free=true;if(time>schedule.Finale){var u=Ease((time-Math.Max(schedule.Finale,stint.Start+Move*period))/(2*period));p.Y+=u*Math.Abs(Math.Sin(Math.PI*beatPosition))*m.Height*.3;p.Yaw=Lerp(p.Yaw,0,u);}
            }
            Squash(p,.07*beat);return p;
        }).ToArray();MakeRoom(poses,obstacles??[],beatPosition);return poses;
    }
}
