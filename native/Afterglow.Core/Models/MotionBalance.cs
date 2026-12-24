using System.Numerics;

namespace Afterglow.Core.Models;

internal sealed partial class MotionFit
{
    private sealed record Side(int Upper, int Collar, int Toe, int[] Shoe, int[] Sleeve, int[] Palm, int[] LegTree);

    // Local support in mirrored joint coordinates. No clock, history or
    // clip identity is needed, so seeking gives identical joint motion.
    private sealed class LocalSupport
    {
        private readonly float[] metric;
        private readonly List<(float cap,float[][] rows)> sets=[];
        public LocalSupport(float[][] raw,int width)
        {
            if (raw.Length is < 3 or > 8193 || raw[0].Length!=width ||
                raw[0].Any(v=>!float.IsFinite(v) || v<0))
                throw new InvalidDataException("Invalid adjustment basis.");
            metric=raw[0];
            for (int j=1;j<raw.Length;)
            {
                float[] header=raw[j++];
                if (header.Length!=2 || header[0]!=(int)header[0] || header[0]<1 ||
                    header[0]>raw.Length-j || !float.IsFinite(header[1]) || header[1]<=0 || header[1]>1)
                    throw new InvalidDataException("Invalid local contact control.");
                int n=(int)header[0];
                var rows=raw[j..(j+n)];
                if (rows.Any(r=>r.Length!=width+5 || r.Any(v=>!float.IsFinite(v)) ||
                    r[4]<=0 || r.Take(4).Any(v=>Math.Abs(v)>5)))
                    throw new InvalidDataException("Invalid local contact shape.");
                sets.Add((header[1],rows));
                j+=n;
            }
        }

        public void Apply(ReadOnlySpan<Vector3> axes,Quaternion inverse,float sign,Span<float> y)
        {
            Span<float> x=stackalloc float[51], z=stackalloc float[4];
            float scale=metric.Length==30 ? 180f/MathF.PI : 1;
            for (int j=0;j<metric.Length;j+=3)
            {
                var p=Vector3.Transform(axes[j/3],inverse);
                x[j]=sign*p.X*metric[j]; x[j+1]=p.Y*metric[j+1]; x[j+2]=p.Z*metric[j+2];
            }
            foreach (var (cap,rows) in sets)
            {
                z.Clear();
                foreach (var r in rows)
                {
                    float width2=r[4]*r[4], d=0;
                    for (int i=0;i<metric.Length && d<width2;i+=3)
                    {
                        float a=x[i]-r[i+5], b=x[i+1]-r[i+6], c=x[i+2]-r[i+7];
                        d+=a*a+b*b+c*c;
                    }
                    if (d>=width2) continue;
                    float u=MathF.Sqrt(d)/r[4], w=(1-u)*(1-u);
                    float k=w*w*(1+4*u);
                    for (int i=0;i<4;i++) z[i]+=k*r[i];
                }
                for (int i=0;i<4;i++) y[i]+=scale*cap*MathF.Tanh(z[i]/cap);
            }
        }
    }

    // Set once on model load. Transforms are evaluated into the instance's
    // world matrices. A shared rig never owns mutable per-character state.
    private sealed class Body
    {
        public readonly int Spine, Lumbar, Torso, Neck, Head;
        public readonly int[] Pelvis, Trunk, Cervical, SpineTree, Cranium;
        public readonly float[]? NeckLimit;
        public readonly Side[] Sides;
        public readonly ContactField? Footing, Posture, ArmPath;
        public readonly LocalSupport? Support, Tuck, Plane;
        public readonly StepSupport? Steps;
        public readonly float[][]? Swing;

        public Body(IReadOnlyDictionary<string,float[][]> rules, Func<string,int> bind, ModelNode[] nodes)
        {
            Footing=ContactField.Read(rules,"Footing",36,3,1);
            Posture=ContactField.Read(rules,"Posture",30,4,90,3);
            bool overhead=rules.TryGetValue("ArmPathShape",out var path) &&
                          path.Length==4 && path[3].Length==3;
            ArmPath=ContactField.Read(rules,"ArmPath",51,4,1,overhead ? 3 : 0);
            if (rules.TryGetValue("ArmPathLocal",out var local)) Support=new(local,51);
            if (rules.TryGetValue("ArmPlane",out var plane)) Plane=new(plane,51);
            if (rules.TryGetValue("PostureLocal",out var tuck)) Tuck=new(tuck,30);
            if (rules.TryGetValue("StepCrossing",out var steps)) Steps=new(steps);
            if (rules.TryGetValue("LegSwing",out var swing))
            {
                ReadOnlySpan<int> sizes=[4,5,5,5,5,5,5,1];
                if (swing.Length!=5 && swing.Length!=8)
                    throw new InvalidDataException("Invalid airborne leg control.");
                for (int i=0;i<swing.Length;i++)
                    if (swing[i].Length!=sizes[i] || swing[i].Any(v=>!float.IsFinite(v) || Math.Abs(v)>360 ||
                        ((i==0 || i==5) && v<=0)))
                        throw new InvalidDataException("Invalid airborne leg control.");
                Swing=swing;
            }
            if (ArmPath is { } arms && arms.Release.Any(size=>size<=0))
                throw new InvalidDataException("Invalid overhead clearance");
            Spine=bind("Spine"); Lumbar=bind("Spine1"); Torso=bind("Spine2");
            Neck=bind("Neck"); Head=bind("Head");
            // Group children once. Include accessory and toe joints even if
            // no animation channel or shape response uses them directly.
            int[] Branch(int root, params int[] except)
            {
                List<int> ids = [root];
                for (int j=0; j<ids.Count; j++)
                    for (int i=0; i<nodes.Length; i++)
                        if (nodes[i].Parent==ids[j] && !except.Contains(i))
                        {
                            if (ids.Count>=nodes.Length) throw new InvalidDataException("Cyclic skeleton.");
                            ids.Add(i);
                        }
                return ids.ToArray();
            }
            SpineTree=Branch(Spine);
            Pelvis=Branch(bind("CC_Base_Pelvis"));
            Trunk=Branch(Torso,Neck,bind("LeftArm"),bind("RightArm"));
            Cervical=Branch(Neck);
            Cranium=Branch(Head);
            if (rules.TryGetValue("NeckExtension",out var ext))
            {
                if (ext.Length!=1 || ext[0].Length!=3 || ext[0].Any(x=>!float.IsFinite(x)) ||
                    ext[0][0] is <0 or >90 || ext[0][1] is <=0 or >45 || ext[0][2] is <0 or >90)
                    throw new InvalidDataException("Invalid head extension limits.");
                NeckLimit=ext[0];
            }
            Sides=new Side[2];
            for (int j=0; j<2; j++)
            {
                string s=j==0 ? "Left":"Right";
                int arm=bind(s+"Arm"), hand=bind(s+"Hand");
                Sides[j]=new(arm,bind(s+"Shoulder"),bind(s+"ToeBase"),Branch(bind(s+"Foot")),Branch(arm,hand),Branch(hand),
                    Swing==null ? [] : Branch(bind(s+"UpLeg")));
            }
        }
    }

    // Descendants such as necklace links and facial joints need their world
    // matrices moved too. Only controls used by the pose code need a delta.
    private static void MoveBranch(ModelNode[] nodes, Span<Quaternion> delta, ReadOnlySpan<int> branch,
                                   Quaternion q, Vector3 origin, Vector3 shift)
    {
        var change = Matrix4x4.CreateFromQuaternion(q);
        change.Translation = origin+shift-Vector3.Transform(origin,q);
        foreach (int i in branch)
        {
            nodes[i].World *= change;
            if (delta[i].LengthSquared()>.5f) delta[i]=Quaternion.Normalize(q*delta[i]);
        }
    }

    private static Vector3 Rot(Vector3 point, Quaternion q) => Vector3.Transform(point,q);

    private static void MoveJoint(ModelNode[] nodes, Span<Quaternion> delta, int joint, Quaternion q, Vector3 p)
    {
        var v=nodes[joint].World*Matrix4x4.CreateFromQuaternion(q);
        v.Translation=p;
        nodes[joint].World=v;
        delta[joint]=Quaternion.Normalize(q*delta[joint]);
    }

    private static bool Direction(Vector3 v, out Vector3 u)
    {
        float l=v.Length();
        u=l>1e-7f ? v/l : Vector3.Zero;
        return l>1e-7f;
    }

    private static Quaternion Shortest(Vector3 a, Vector3 b)
    {
        if (!Direction(a,out a) || !Direction(b,out b)) return Quaternion.Identity;
        var q=new Quaternion(Vector3.Cross(a,b),1+Vector3.Dot(a,b));
        return q.LengthSquared()>1e-12f ? Quaternion.Normalize(q) : Quaternion.Identity;
    }

    // The pelvis turns about its local vertical. Keep the original ankle
    // anchors, original pole direction and both measured bone lengths.
    private void Lead(ModelNode[] nodes, Span<Quaternion> delta, Body rig, float theta, float mm)
    {
        if (Math.Abs(theta)<=1e-6f) return;
        var root=nodes[hips].World.Translation;
        var axis=Rot(Vector3.UnitY,delta[hips]);
        var cosine=MathF.Cos(theta);
        var sine=MathF.Sin(theta);
        float bound=1;
        for (int i=0;i<2;i++)
        {
            var chain=legs[i];
            var h=(nodes[chain.Thigh].World.Translation-root)*mm;
            var k=(nodes[chain.Shin].World.Translation-root)*mm;
            var f=(nodes[chain.Foot].World.Translation-root)*mm;
            var b=Vector3.Cross(axis,h);
            float rise=2*((1-cosine)*Vector3.Dot(f,Vector3.Cross(b,axis))-sine*Vector3.Dot(f,b));
            float limit=Vector3.Distance(h,k)+Vector3.Distance(k,f);
            float slack=limit*limit-Vector3.DistanceSquared(f,h);
            float ratio=rise>0 ? rise/Math.Max(.00002f,.83f*slack) : rise/Math.Max(.001f,46*limit);
            bound+=ratio*ratio*ratio*ratio;
        }
        theta/=MathF.Sqrt(MathF.Sqrt(bound));
        if (Math.Abs(theta)<1e-7f) return;
        var q=Quaternion.CreateFromAxisAngle(axis,theta);
        Span<Points> basis=stackalloc Points[2];
        Span<Vector3> hip=stackalloc Vector3[2], knee=stackalloc Vector3[2];
        for (int i=0;i<2;i++)
        {
            var chain=legs[i];
            var h=nodes[chain.Thigh].World.Translation;
            var k=nodes[chain.Shin].World.Translation;
            var f=nodes[chain.Foot].World.Translation;
            basis[i]=new(h,k,f);
            var start=hip[i]=root+Rot(h-root,q);
            if (!Direction(f-start,out var u)) return;
            var pole=k-h-u*Vector3.Dot(u,k-h);
            if (!Direction(pole,out pole)) return;
            float a=Vector3.DistanceSquared(k,h), b=Vector3.DistanceSquared(f,k);
            float d=Vector3.Distance(f,start);
            float x=(a+d*d-b)/(2*d);
            if (x*x>a+1e-6f) return;
            knee[i]=start+x*u+MathF.Sqrt(Math.Max(0,a-x*x))*pole;
        }
        MoveJoint(nodes,delta,hips,q,root);
        MoveBranch(nodes,delta,rig.Pelvis,q,root,Vector3.Zero);
        var r=nodes[rig.Spine].World.Translation-root;
        // Carry the translation of the spine origin, preserving the chest's orientation.
        var d0=Rot(r,q)-r;
        foreach (int idx in rig.SpineTree)
        {
            var world=nodes[idx].World;
            world.Translation+=d0;
            nodes[idx].World=world;
        }
        for (int i=0;i<2;i++)
        {
            var p=basis[i];
            MoveJoint(nodes,delta,legs[i].Thigh,Shortest(p.Knee-p.Hip,knee[i]-hip[i]),hip[i]);
            MoveJoint(nodes,delta,legs[i].Shin,Shortest(p.Ankle-p.Knee,p.Ankle-knee[i]),knee[i]);
        }
    }

    private void Footing(ModelNode[] nodes, Span<Quaternion> delta, Body rig, ContactField fit, float mm)
    {
        Span<Vector3> x=stackalloc Vector3[12];
        Span<Points> p=stackalloc Points[2];
        for (int i=0;i<2;i++)
        {
            var leg=legs[i];
            p[i]=new(nodes[leg.Thigh].World.Translation, nodes[leg.Shin].World.Translation,
                     nodes[leg.Foot].World.Translation);
            if (!Direction(p[i].Knee-p[i].Hip,out x[3*i]) || !Direction(p[i].Ankle-p[i].Knee,out x[3*i+1])) return;
            x[3*i+2]=Rot(Vector3.UnitZ,delta[leg.Thigh]);
        }
        Vector3 hip=(p[0].Hip-p[1].Hip)*mm, knee=(p[0].Knee-p[1].Knee)*mm, foot=(p[0].Ankle-p[1].Ankle)*mm;
        var toe=(nodes[rig.Sides[0].Toe].World.Translation-nodes[rig.Sides[1].Toe].World.Translation)*mm;
        var inverse=Quaternion.Conjugate(delta[hips]);
        var f=Rot(foot,inverse);
        float cross=Smooth((90-f.X)/257)*Smooth((760-Math.Abs(f.Z))/412)*Smooth((570-Math.Abs(f.Y))/275);
        x[6]=.49f*hip+.51f*knee;
        x[7]=knee;
        x[8]=.65f*knee+.35f*foot;
        float pole=1-(1-Smooth((271-x[6].Length())/143))*(1-Smooth((279-x[7].Length())/143))*(1-Smooth((263-x[8].Length())/143));
        float toeGate=1-(1-Smooth((246-(.71f*foot+.29f*toe).Length())/154))
            *(1-Smooth((246-toe.Length())/154))*(1-Smooth((246-(1.23f*toe-.23f*foot).Length())/154));
        if (cross+pole+toeGate<=0) return;
        x[9]=.62f*Rot(Vector3.UnitZ,delta[legs[0].Foot]);
        x[10]=.62f*Rot(Vector3.UnitZ,delta[legs[1].Foot]);
        x[11]=toe*.0021f;
        for (int j=6;j<=8;j++) x[j]*=.0039f;
        Span<float> y=stackalloc float[6];
        fit.Evaluate(x,inverse,1,y);
        for (int j=0;j<3;j++)
        {
            (x[j],x[j+3])=(x[j+3],x[j]);
            x[j+6]=-x[j+6];
        }
        (x[9],x[10])=(x[10],x[9]);
        x[11]=-x[11];
        fit.Evaluate(x,inverse,-1,y[3..]);
        for (int i=0;i<6;i++)
        {
            float g=i%3==0 ? cross : i%3==1 ? pole : toeGate;
            y[i]*=g*(i<3 ? 1 : -1);
            if (fit.Quiet>0) y[i]*=Smooth((Math.Abs(y[i])/fit.Quiet-.25f)/1.4f);
        }
        Lead(nodes,delta,rig,.5f*(y[0]+y[3]),mm);
        for (int i=0;i<2;i++)
        {
            var leg=legs[i];
            var h=nodes[leg.Thigh].World.Translation;
            var ankle=nodes[leg.Foot].World.Translation;
            if (Math.Abs(y[3*i+1])>1e-7f && Direction(ankle-h,out var u))
            {
                var q=Quaternion.CreateFromAxisAngle(u,y[3*i+1]);
                Turn(nodes,delta,leg.Thigh,q,h);
                Turn(nodes,delta,leg.Shin,q,h);
            }
            if (Math.Abs(y[3*i+2])>1e-7f)
                MoveBranch(nodes,delta,rig.Sides[i].Shoe,Quaternion.CreateFromAxisAngle(Vector3.UnitY,y[3*i+2]),
                           ankle,Vector3.Zero);
        }
    }

    // Read both ankle and toe heights from the incoming pose. Rotate the
    // complete free leg around its hip and leave the support foot alone.
    private void Airborne(ModelNode[] nodes, Span<Quaternion> delta, Body rig, float mm)
    {
        if (rig.Swing is not { } swing) return;
        static float Radial(float v)
        {
            if (v>=1) return 0;
            float t=1-v;
            return t*t*t*(1+3*v);
        }
        Vector3 Point(int i) => nodes[i].World.Translation;
        if (!Direction(Point(rig.Torso)-Point(hips),out var u) ||
            !Direction(Vector3.Cross(Point(legs[0].Thigh)-Point(legs[1].Thigh),u),out var forward) ||
            !Direction(Vector3.Cross(u,forward),out var left)) return;
        Span<float> foot=stackalloc float[2], toes=stackalloc float[2];
        for (int i=0;i<2;i++)
        {
            foot[i]=Point(legs[i].Foot).Y;
            toes[i]=Point(rig.Sides[i].Toe).Y;
        }
        for (int i=0;i<2;i++)
        {
            float lift=mm*MathF.Min(foot[i]-foot[1-i],toes[i]-toes[1-i]);
            float low=mm*MathF.Min(foot[i],toes[i]);
            float free=Smooth((lift-100)/185)*Smooth((low-75)/126);
            if (free<=0) continue;
            var leg=legs[i];
            var hip=Point(leg.Thigh);
            if (!Direction(Point(leg.Shin)-hip,out var d) ||
                !Direction(Point(leg.Foot)-Point(leg.Shin),out var shin)) continue;
            float bend=MathF.Acos(Math.Clamp(Vector3.Dot(d,shin),-1f,1f))*(180f/MathF.PI);
            float sign=i==0 ? 1f : -1f;
            float lateral=sign*Vector3.Dot(d,left), raised=Vector3.Dot(d,u), front=Vector3.Dot(d,forward);
            float tilt=sign*Vector3.Dot(u,Rot(Vector3.UnitX,delta[hips]));
            float pitch=Vector3.Dot(u,Rot(Vector3.UnitY,delta[hips]));
            float curl=Vector3.Dot(d,Rot(Vector3.UnitY,delta[rig.Spine]));
            float gate=free*Smooth((front-.16f)/.23f)*Smooth((raised-.05f)/.38f)*Smooth((bend-51)/22);
            float effort=0;
            for (int k=1;k<=4;k++)
            {
                float[] p=swing[k],m=swing[0];
                float x=(raised-p[0])*m[0],y=(tilt-p[1])*m[1],z=(pitch-p[2])*m[2],w=(curl-p[3])*m[3];
                effort+=p[4]*Radial(x*x+y*y+z*z+w*w);
            }
            float margin=MathF.Max(0f,gate*effort-.14f);
            float degrees=margin*margin/(margin+.13f);
            if (swing.Length==8)
            {
                float[] p=swing[6],m=swing[5];
                float x=(lateral-p[0])*m[0],y=(raised-p[1])*m[1],z=(tilt-p[2])*m[2];
                float w=(pitch-p[3])*m[3],v=(bend-p[4])*m[4];
                degrees+=free*swing[7][0]*Radial(x*x+y*y+z*z+w*w+v*v);
            }
            if (degrees<=1e-6f || !Direction(Vector3.Cross(d,.38f*sign*left-u),out var axis)) continue;
            var q=Quaternion.CreateFromAxisAngle(axis,MathF.Min(26,degrees)*(MathF.PI/180f));
            MoveBranch(nodes,delta,rig.Sides[i].LegTree,q,hip,Vector3.Zero);
        }
    }

    private void BendTorso(ModelNode[] nodes, Span<Quaternion> delta, Body rig, ContactField fit)
    {
        Span<Vector3> x=stackalloc Vector3[10];
        var inv=Quaternion.Conjugate(delta[hips]);
        var bottom=inv*delta[rig.Spine];
        var mid=inv*delta[rig.Lumbar];
        var top=inv*delta[rig.Torso];
        x[0]=Rot(Vector3.UnitY,bottom);
        x[1]=Rot(Vector3.UnitY,mid);
        x[2]=Rot(Vector3.UnitY,top);
        x[3]=Rot(Vector3.UnitZ,top);
        float free=(1-Smooth((x[0].Z-.205f)/.565f))*(1-Smooth((x[2].Z-.43f)/.47f));
        for (int i=0;i<2;i++)
        {
            var thigh=inv*delta[legs[i].Thigh];
            var u=Rot(-Vector3.UnitY,thigh);
            x[4+i*3]=u;
            x[5+i*3]=.68f*Rot(Vector3.UnitZ,thigh);
            x[6+i*3]=.64f*Rot(-Vector3.UnitY,inv*delta[legs[i].Shin]);
            free*=1-Smooth((u.Y+.55f)/.82f)*Smooth((u.Z+.08f)/.68f);
            free*=1-Smooth((Vector3.Dot(u,x[2])+.295f)/.764f)*Smooth((u.Z+.22f)/.6f);
        }
        if (free>=1) return;
        Span<float> y=stackalloc float[4], w=stackalloc float[4];
        fit.Evaluate(x,Quaternion.Identity,1,y);
        rig.Tuck?.Apply(x,Quaternion.Identity,1,y);
        for (int i=4;i<7;i++) (x[i],x[i+3])=(x[i+3],x[i]);
        fit.Evaluate(x,Quaternion.Identity,-1,w);
        rig.Tuck?.Apply(x,Quaternion.Identity,-1,w);
        float sum=0;
        for (int i=0;i<4;i++)
        {
            y[i]=(y[i]+w[i])*.5f*(1-free);
            sum+=y[i]*y[i];
        }
        float fade=fit.Quiet>0 ? Smooth((MathF.Sqrt(sum)/fit.Quiet-.33f)/1.84f) : 1;
        if (sum*fade*fade<1e-10f) return;
        var left=nodes[legs[0].Thigh].World.Translation;
        var right=nodes[legs[1].Thigh].World.Translation;
        if (!Direction(left-right,out var axis)) return;
        Span<Quaternion> q=stackalloc Quaternion[7];
        for (int i=0;i<7;i++)
        {
            float a=i<4 ? y[i] : y[3]*fit.Release[i-4];
            q[i]=Quaternion.CreateFromAxisAngle(axis,a*fade*(MathF.PI/180));
        }
        var pivot=.5f*(left+right);
        Turn(nodes,delta,hips,q[0],pivot);
        MoveBranch(nodes,delta,rig.Pelvis,q[0],pivot,Vector3.Zero);
        var lo=nodes[rig.Spine].World.Translation;
        var mp=nodes[rig.Lumbar].World.Translation;
        var hi=nodes[rig.Torso].World.Translation;
        var lo1=pivot+Rot(lo-pivot,q[0]);
        var mp1=lo1+Rot(mp-lo,q[1]);
        var hi1=mp1+Rot(hi-mp,q[2]);
        MoveJoint(nodes,delta,rig.Spine,q[1],lo1);
        MoveJoint(nodes,delta,rig.Lumbar,q[2],mp1);
        MoveBranch(nodes,delta,rig.Trunk,q[3],hi,hi1-hi);
        var n=nodes[rig.Neck].World.Translation;
        MoveBranch(nodes,delta,rig.Cervical,q[4],n,hi1+Rot(n-hi,q[3])-n);
        for (int i=0;i<2;i++)
        {
            var side=rig.Sides[i];
            var a=nodes[side.Upper].World.Translation;
            var h=nodes[arms[i].Wrist].World.Translation;
            var a1=hi1+Rot(a-hi,q[3]);
            MoveBranch(nodes,delta,side.Sleeve,q[5],a,a1-a);
            MoveBranch(nodes,delta,side.Palm,q[6],h,a1+Rot(h-a,q[5])-h);
        }
    }

    // Attenuate extension only near the separate scalp's rear rim. The
    // child's local pose, facial bones and neck orientation all stay intact.
    private static void ExtendHead(ModelNode[] nodes, Span<Quaternion> delta, Body b)
    {
        if (b.NeckLimit is not { } limit) return;
        var head=delta[b.Head];
        var rot=Quaternion.Conjugate(delta[b.Neck])*head;
        float c=Rot(Vector3.UnitX,rot).Y;
        float angle=MathF.Atan2(Rot(Vector3.UnitZ,rot).Y,Rot(Vector3.UnitY,rot).Y)*(180/MathF.PI);
        float t=(angle+limit[2]*c*c-limit[0])/limit[1];
        if (t<=0) return;
        float excess=limit[1]*t*(1-1/MathF.Sqrt(1+t*t))*(MathF.PI/180);
        var axis=Vector3.Normalize(Rot(Vector3.UnitX,head));
        var q=Quaternion.CreateFromAxisAngle(axis,excess);
        MoveBranch(nodes,delta,b.Cranium,q,nodes[b.Head].World.Translation,Vector3.Zero);
    }

    public void Balance(ModelNode[] nodes, Span<Quaternion> delta)
    {
        if (body==null) return;
        float thigh=Vector3.Distance(nodes[legs[0].Thigh].World.Translation,nodes[legs[0].Shin].World.Translation);
        if (thigh<1e-6f) return;
        if (body.Footing!=null) Footing(nodes,delta,body,body.Footing,length/thigh);
        if (body.Posture!=null) BendTorso(nodes,delta,body,body.Posture);
        if (body.Steps!=null) Crossing(nodes,delta,body,body.Steps,length/thigh);
        Airborne(nodes,delta,body,length/thigh);
        ExtendHead(nodes,delta,body);
    }

    private readonly record struct Reach(Vector3 A, Vector3 E, Vector3 H, Vector3 Palm,
                                         Vector3 I, Vector3 Knee, Vector3 Ankle);
    private static float ArmGate(Reach a, Reach other, Vector3 hip, Vector3 chest, Vector3 neck, Vector3 head)
    {
        ReadOnlySpan<Vector3> points = [hip,.52f*chest+.48f*hip,chest,.5f*(chest+neck),head,
            .69f*a.I+.31f*a.Knee,.22f*a.I+.78f*a.Knee,a.Knee,.5f*(a.Knee+a.Ankle),
            .48f*other.I+.52f*other.Knee,other.Knee,other.Palm,.44f*other.E+.56f*other.H,
            .62f*other.A+.38f*other.E,a.A];
        ReadOnlySpan<float> radii = [216,179,179,197,143,124,108,105,90,122,102,96,88,97,96];
        float free=1;
        var b=.46f*a.E+.54f*a.H;
        for (int i=0;i<points.Length;i++)
        {
            float t=108+radii[i];
            free*=1-Smooth((t+94-Vector3.Distance(a.Palm,points[i]))/110);
            free*=1-Smooth((t+54-Vector3.Distance(a.H,points[i]))/110);
            free*=1-Smooth((t+55-Vector3.Distance(b,points[i]))/110);
            if (free<=0) break;
        }
        return 1-free;
    }

    private static Quaternion Rotation(Vector3 v)
    {
        float a=v.Length();
        return a>1e-8f ? Quaternion.CreateFromAxisAngle(v/a,a) : Quaternion.Identity;
    }

    // Use both arms at the same instant. Rotating the rigid upper arm about
    // its socket plus one elbow bend preserves segment lengths and wrist roll.
    public void ArmClearance(ModelNode[] nodes, Span<Quaternion> delta)
    {
        if (body?.ArmPath is not { } field) return;
        float thigh=Vector3.Distance(nodes[legs[0].Thigh].World.Translation,nodes[legs[0].Shin].World.Translation);
        if (thigh<1e-6f) return;
        float mm=length/thigh;
        var chest=nodes[body.Torso].World.Translation;
        Vector3 Position(int j) => (nodes[j].World.Translation-chest)*mm;
        var center=Position(hips);
        var neck=Position(body.Neck);
        var head=Position(body.Head)+61*Rot(Vector3.UnitY,delta[body.Head]);
        var thorax=delta[body.Torso];
        Span<Reach> raw=stackalloc Reach[2];
        Span<float> y=stackalloc float[4];
        Span<Vector3> x=stackalloc Vector3[17];
        Span<float> relief=stackalloc float[4];
        for (int i=0;i<2;i++)
        {
            float s=i==0? 1:-1;
            var wrist=Position(arms[i].Wrist);
            raw[i]=new(Position(body.Sides[i].Upper),Position(arms[i].Forearm),wrist,
                       wrist+s*90*Rot(Vector3.UnitX,delta[arms[i].Wrist]),
                       Position(legs[i].Thigh),Position(legs[i].Shin),Position(legs[i].Foot));
        }
        for (int i=0;i<2;i++)
        {
            var a=raw[i];
            var b=raw[1-i];
            float gate=ArmGate(a,b,center,Vector3.Zero,neck,head);
            if (!Direction(a.E-a.A,out var u) || !Direction(a.H-a.E,out var v)) continue;
            // The upper arm may reach the temple while the hand is clear.
            if (field.Release.Length==3)
            {
                var dist=a.E-head;
                float along=Math.Clamp(Vector3.Dot(dist,u),0,1000*field.Release[2]);
                float separation=(dist-u*along).Length();
                float near=Smooth((1000*field.Release[0]-separation)/(1000*field.Release[1]));
                gate=1-(1-gate)*(1-near);
            }
            if (gate<=0 && body.Support==null && body.Plane==null) continue;
            float sign=i==0 ? 1:-1;
            int upper=body.Sides[i].Upper;
            int wrist=arms[i].Wrist;
            x[0]=u; x[1]=v;
            x[2]=.55f*Rot(Vector3.UnitZ,delta[upper]);
            x[3]=.68f*Rot(Vector3.UnitY,delta[wrist]);
            x[4]=.73f*Rot(Vector3.UnitZ,delta[wrist]);
            x[5]=.59f*Rot(Vector3.UnitY,delta[hips]);
            x[6]=.57f*Rot(Vector3.UnitZ,delta[hips]);
            x[7]=.0024f*a.Palm;
            x[8]=.0022f*a.E;
            x[9]=.0016f*(a.Palm-head);
            x[10]=.002f*(a.Palm-center);
            x[11]=.00165f*(a.Palm-.5f*(a.I+a.Knee));
            x[12]=.0011f*(a.Palm-a.Knee);
            x[13]=.00075f*(a.Palm-b.Knee);
            x[14]=.0015f*(a.Palm-b.Palm);
            x[15]=.00118f*(a.Palm-b.E);
            x[16]=.0019f*(.46f*a.E+.54f*a.H);
            field.Evaluate(x,Quaternion.Conjugate(thorax),sign,y);
            float mag=0;
            for (int j=0;j<4;j++) mag+=y[j]*y[j];
            if (field.Quiet>0) gate*=Smooth((MathF.Sqrt(mag)*gate/field.Quiet-.23f)/1.42f);
            float axial=0, protract=0, lift=0;
            if (body.Support!=null || body.Plane!=null)
            {
                for (int j=0;j<4;j++) y[j]*=gate;
                body.Support?.Apply(x,Quaternion.Conjugate(thorax),sign,y);
                if (body.Plane is { } plane)
                {
                    relief.Clear();
                    plane.Apply(x,Quaternion.Conjugate(thorax),sign,relief);
                    axial=sign*relief[0];
                    protract=sign*relief[2]; lift=sign*relief[3];
                    y[3]+=relief[1];
                }
                if (Math.Abs(axial)<=1e-7f && Math.Abs(protract)<=1e-7f && Math.Abs(lift)<=1e-7f && Math.Max(Math.Max(Math.Abs(y[0]),Math.Abs(y[1])),
                    Math.Max(Math.Abs(y[2]),Math.Abs(y[3])))<=1e-7f) continue;
                gate=1;
            }
            else if (gate*gate*mag<=1e-14f) continue;
            var axis=Vector3.Cross(u,v);
            axis/=MathF.Sqrt(.026f+axis.LengthSquared());
            var q=Rotation(gate*Rot(new Vector3(y[0],sign*y[1],sign*y[2]),thorax));
            var r=Quaternion.Normalize(q*Rotation((gate*y[3])*axis));
            var start=nodes[upper].World.Translation;
            var forearm=arms[i].Forearm;
            var elbow=nodes[forearm].World.Translation;
            var e=start+Rot(elbow-start,q);
            var h=e+Rot(nodes[wrist].World.Translation-elbow,r);
            if (protract!=0 || lift!=0)
            {
                int collar=body.Sides[i].Collar;
                var pivot=nodes[collar].World.Translation;
                var turn=Rotation(Rot(new Vector3(0,-protract,lift),thorax));
                var slide=Rot(start-pivot,turn)-(start-pivot);
                MoveJoint(nodes,delta,collar,turn,pivot);
                start+=slide; e+=slide; h+=slide;
            }
            // Preserve the solved endpoint while shifting rotation up the arm.
            if (axial!=0) q=Quaternion.Normalize(q*Quaternion.CreateFromAxisAngle(u,axial));
            MoveJoint(nodes,delta,upper,q,start);
            MoveJoint(nodes,delta,forearm,r,e);
            MoveJoint(nodes,delta,wrist,r,h);
            foreach (int k in arms[i].Fingers) delta[k]=Quaternion.Normalize(r*delta[k]);
        }
    }
}
