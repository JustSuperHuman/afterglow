using System.Numerics;

namespace Afterglow.Core.Models;

internal sealed partial class MotionFit
{
    private sealed class StepSupport
    {
        private readonly float[] metric, bounds;
        private readonly float[][] rows;

        public StepSupport(float[][] data)
        {
            if (data.Length is <3 or >4098 || data[0].Length!=39 || data[1].Length!=5 ||
                data[0].Any(x=>!float.IsFinite(x) || x<0) ||
                data[1].Where((x,i)=>!float.IsFinite(x) || x<=0 || x>(i<3?300:1)).Any() ||
                data.Skip(2).Any(r=>r.Length!=45 || r[5]<=0 || r.Any(v=>!float.IsFinite(v))))
                throw new InvalidDataException("Invalid stride correction field.");
            metric=data[0];
            bounds=data[1];
            rows=data[2..];
        }
        public void Evaluate(ReadOnlySpan<Vector3> axes, Quaternion inv, float sign, Span<float> val)
        {
            Span<float> x=stackalloc float[39];
            for (int i=0;i<39;i+=3)
            {
                var a=Rot(axes[i/3],inv);
                x[i]=a.X*sign*metric[i];
                x[i+1]=a.Y*metric[i+1];
                x[i+2]=a.Z*metric[i+2];
            }
            val.Clear();
            foreach (var row in rows)
            {
                float w=row[5],w2=w*w,d=0;
                for (int i=0;i<39 && d<w2;i+=3)
                {
                    float a=x[i]-row[i+6],b=x[i+1]-row[i+7],c=x[i+2]-row[i+8];
                    d+=a*a+b*b+c*c;
                }
                if (d>=w2) continue;
                float u=MathF.Sqrt(d)/w,k=(1-u)*(1-u),weight=k*k*(1+4*u);
                for (int i=0;i<5;i++) val[i]+=weight*row[i];
            }
            for (int i=0;i<5;i++) val[i]=bounds[i]*MathF.Tanh(val[i]);
        }
    }

    private void Crossing(ModelNode[] nodes, Span<Quaternion> delta, Body rig, StepSupport field, float mm)
    {
        Span<Vector3> x=stackalloc Vector3[13];
        Span<Points> anchors=stackalloc Points[2];
        for (int i=0;i<2;i++)
        {
            var leg=legs[i];
            var p=anchors[i]=new(nodes[leg.Thigh].World.Translation,nodes[leg.Shin].World.Translation,nodes[leg.Foot].World.Translation);
            if (!Direction(p.Knee-p.Hip,out x[i*3]) || !Direction(p.Ankle-p.Knee,out x[i*3+1])) return;
            x[i*3+2]=Rot(Vector3.UnitZ,delta[leg.Thigh]);
            x[9+i]=.62f*Rot(Vector3.UnitZ,delta[leg.Foot]);
        }
        var hip=delta[hips];
        var inv=Quaternion.Conjugate(hip);
        x[7]=(.0039f*mm)*(anchors[0].Knee-anchors[1].Knee);
        x[6]=(.0039f*.49f*mm)*(anchors[0].Hip-anchors[1].Hip)+.51f*x[7];
        x[8]=.65f*x[7]+(.0039f*.35f*mm)*(anchors[0].Ankle-anchors[1].Ankle);
        x[11]=(.0021f*mm)*(nodes[rig.Sides[0].Toe].World.Translation-nodes[rig.Sides[1].Toe].World.Translation);
        x[12]=Vector3.UnitY;
        Span<float> action=stackalloc float[10];
        field.Evaluate(x,inv,1,action[..5]);
        for (int j=0;j<3;j++)
        {
            (x[j],x[j+3])=(x[j+3],x[j]);
            x[6+j]=-x[6+j];
        }
        (x[9],x[10])=(x[10],x[9]);
        x[11]=-x[11];
        field.Evaluate(x,inv,-1,action[5..]);
        for (int i=0;i<2;i++)
        {
            var y=action.Slice(5*i,5);
            float sign=i==0?1:-1;
            if (Math.Abs(y[0])<=1e-5f && Math.Abs(y[1])<=1e-5f && Math.Abs(y[2])<=1e-5f &&
                Math.Abs(y[3])<=1e-7f && Math.Abs(y[4])<=1e-7f) continue;
            var p=anchors[i];
            var a=(p.Knee-p.Hip)*mm;
            var b=(p.Ankle-p.Knee)*mm;
            var span=a+b;
            if (!Direction(span,out var u)) continue;
            var pole=a-Vector3.Dot(a,u)*u;
            float radius=pole.Length();
            var motion=Rot(new Vector3(sign*y[0],0,y[2]),hip);
            motion.Y=Math.Max(0,y[1]);
            motion*=Smooth((radius-4)/34);
            float total=a.Length()+b.Length();
            float room=Math.Max(.001f,.91f*(total*total-span.LengthSquared()));
            float cost=Math.Max(0,2*Vector3.Dot(motion,span)+motion.LengthSquared())/room;
            motion/=MathF.Sqrt(1+cost*cost);
            var d=span+motion;
            if (!Direction(d,out var axis)) continue;
            var q=Quaternion.Normalize(Quaternion.CreateFromAxisAngle(axis,sign*y[3])*Shortest(u,axis));
            Vector3 knee;
            if (motion.LengthSquared()<1e-14f || radius<1e-8f) knee=Rot(a,q);
            else
            {
                float h=(d.LengthSquared()+a.LengthSquared()-b.LengthSquared())/(2*d.Length());
                knee=h*axis+MathF.Sqrt(Math.Max(0,a.LengthSquared()-h*h))/radius*Rot(pole,q);
            }
            MoveJoint(nodes,delta,legs[i].Thigh,Quaternion.Normalize(Shortest(Rot(a,q),knee)*q),p.Hip);
            MoveJoint(nodes,delta,legs[i].Shin,Quaternion.Normalize(Shortest(Rot(b,q),d-knee)*q),p.Hip+knee/mm);
            MoveBranch(nodes,delta,rig.Sides[i].Shoe,Quaternion.CreateFromAxisAngle(Vector3.UnitY,sign*y[4]),p.Ankle,motion/mm);
        }
    }
}
