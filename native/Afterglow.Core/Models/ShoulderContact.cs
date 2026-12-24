using System.Numerics;

namespace Afterglow.Core.Models;

/// <summary>Pose-dependent shoulder clearance in the chest frame. Source animation
/// keys remain untouched. Per-frame scratch state is local to each clone.</summary>
internal sealed class ShoulderContact
{
    private readonly record struct Shape(Vector3 Location, Vector3 Center, Vector3 Distortion, float Radius);
    private readonly Shape[] fields;
    private readonly float[][] detail;
    private readonly int spine, shoulder, arm, forearm, hand;
    private readonly float sign;
    private readonly Vector3 origin, mirror;
    private readonly float length, smooth, bound, goal, clavicle, cost, gradient, damping, soft, project;
    private readonly int passes;
    private readonly float[]? guide, front, carry;

    public ShoulderContact(int side, IReadOnlyDictionary<string, float[][]> rules, Func<string, int> find)
    {
        string name = side == 0 ? "Left" : "Right";
        spine = find("Spine2");
        shoulder = find(name + "Shoulder");
        arm = find(name + "Arm");
        forearm = find(name + "ForeArm");
        hand = find(name + "Hand");
        sign = side == 0 ? 1 : -1;
        mirror = new(sign, 1, 1);
        front=rules.GetValueOrDefault("Corridor")?.FirstOrDefault();
        carry=rules.GetValueOrDefault("Carry")?.FirstOrDefault();
        if (carry!=null && (carry.Length!=5 || carry.Any(v=>!float.IsFinite(v) || v<0) ||
            carry[0]>1 || carry[2]>1 || carry[4]>1))
            throw new InvalidDataException("Invalid reach.");
        if (front!=null && ((front.Length!=5 && (front.Length!=6 || front[5]!=4)) || front.Any(v=>!float.IsFinite(v)) ||
            front.Take(4).Any(v=>v<=0)))
            throw new InvalidDataException("Invalid forearm clearance.");
        guide=rules.GetValueOrDefault("Girdle")?.FirstOrDefault();
        if (guide is { } g && (g.Length != 11 || g.Any(v=>!float.IsFinite(v)) ||
            Math.Min(g[8],Math.Min(g[9],g[10])) <= 0 ||
            g[1]+Math.Min(g[5],0)-g[0]-Math.Max(g[4],0) <= .066f+2*g[8] ||
            g[3]-g[2]+Math.Min(0,g[7]-g[6]) <= .066f+2*g[8]))
            throw new InvalidDataException("Invalid shoulder travel.");
        var rows = rules["ShoulderField"];
        detail = rules["ShoulderDetail"];
        var anchor = rules["ShoulderAnchors"][side];
        var settings = rules["ShoulderSettings"][0];
        if (rows.Length is 0 or > 64 || detail.Length is 0 or > 256 || anchor.Length != 4 || settings.Length != 10 ||
            rows.Any(r => r.Length != 9) || detail.Any(r => r.Length != 15) ||
            rows.Concat(detail).Append(anchor).Append(settings).Any(r => r.Any(v => !float.IsFinite(v))))
            throw new InvalidDataException("Invalid shoulder contact profile.");
        origin = new(anchor[0], anchor[1], anchor[2]);
        length = anchor[3];
        fields = rows.Select(r => new Shape(new(r[0], r[1], r[2]), new(r[3], r[4], r[5]), new(1, r[7], r[8]), r[6])).ToArray();
        smooth = settings[0]; bound = settings[1]; goal = settings[2]; clavicle = settings[3]; cost = settings[4];
        passes = (int)settings[5]; gradient = settings[6]; damping = settings[7]; soft = settings[8]; project = settings[9];
        if (smooth <= 0 || bound <= 0 || clavicle <= 0 || cost <= 0 || damping <= 0 || soft <= 0 ||
            project <= 0 || passes != settings[5] || passes < 1 || passes > 24 || length <= 0)
            throw new InvalidDataException("Invalid shoulder calibration.");
    }

    private float Measure(Vector3 a, Vector3 d, Vector3 y, Vector3 z, out Vector3 ca, out Vector3 ua)
    {
        Span<Vector3> offset = stackalloc Vector3[fields.Length], normal = stackalloc Vector3[fields.Length];
        Span<float> distance = stackalloc float[fields.Length];
        float smallest = float.MaxValue;
        for (int i = 0; i < fields.Length; i++)
        {
            var shape = fields[i];
            offset[i] = shape.Location.X * d + shape.Location.Y * y + shape.Location.Z * z;
            var v = (a + offset[i] - shape.Center) * shape.Distortion;
            float size = Math.Max(.001f, v.Length());
            distance[i] = size - shape.Radius;
            smallest = Math.Min(smallest, distance[i]);
            normal[i] = v * shape.Distortion / size;
        }
        ca = ua = Vector3.Zero;
        if (smallest - smooth * MathF.Log(fields.Length) > goal + bound) return float.PositiveInfinity;
        float sum = 0;
        for (int i = 0; i < fields.Length; i++)
        {
            float w = MathF.Exp((smallest - distance[i]) / smooth);
            sum += w;
            ca += normal[i] * w;
            ua += Vector3.Cross(offset[i], normal[i]) * w;
        }
        ca /= sum;
        ua /= sum;
        // Bounded calibration fitted to the actual skinned surface.
        ReadOnlySpan<float> input = [(a.X - 181) / 65, a.Y / 65, a.Z / 65, d.X, d.Y, d.Z,
            y.X * .82f, y.Y * .82f, y.Z * .82f, z.X * .82f, z.Y * .82f, z.Z * .82f, sign * .22f];
        Span<float> derivative = stackalloc float[12];
        derivative.Clear();
        float value = 0;
        foreach (var row in detail)
        {
            float h = row[14];
            for (int i = 0; i < 13; i++) h += row[i+1] * input[i];
            h = MathF.Tanh(h);
            value += h * row[0];
            float t = row[0] * (1 - h*h);
            for (int i = 0; i < 12; i++) derivative[i] += t * row[i+1];
        }
        float slope = MathF.Tanh(value / bound);
        float f = (1 - slope*slope) * gradient;
        ca += new Vector3(derivative) * (f / 65);
        ca = Vector3.Cross(a - origin, ca);
        ua += Vector3.Cross(d, new Vector3(derivative[3..])) * f;
        ua += Vector3.Cross(y, new Vector3(derivative[6..])) * (.82f * f);
        ua += Vector3.Cross(z, new Vector3(derivative[9..])) * (.82f * f);
        return smallest - smooth * MathF.Log(sum) + slope * bound;
    }

    // All parameters are radians in the mirrored chest frame. Each projection
    // stays near the bounded animation input, even after multiple wrist passes.
    private readonly struct Arc
    {
        private readonly Vector3 axis;
        private readonly float yawMin, yawMax, pitchMin, pitchMax, yawSoft, pitchSoft;
        private static float Ease(float x)
        {
            float s = Math.Clamp(x,0f,1f);
            return s*s*(3-2*s);
        }
        private static float Limit(float x, float lo, float hi, float w)
        {
            if (x > hi-w) return hi-w + w*MathF.Tanh((x-hi+w)/w);
            if (x < lo+w) return lo+w + w*MathF.Tanh((x-lo-w)/w);
            return x;
        }
        private static float Pitch(Vector3 p) => MathF.Atan2(p.Y,MathF.Sqrt(p.X*p.X+p.Z*p.Z));
        private Quaternion TurnTo(float yaw, float pitch)
        {
            float tilt = MathF.Cos(pitch);
            Vector3 v = new(MathF.Cos(yaw)*tilt,MathF.Sin(pitch),MathF.Sin(yaw)*tilt);
            var q = new Quaternion(Vector3.Cross(axis,v),1+Vector3.Dot(axis,v));
            return q.LengthSquared()<1e-12f ? Quaternion.Identity : Quaternion.Normalize(q);
        }
        public Arc(float[] g, Vector3 anchor, Vector3 d, out Quaternion pose)
        {
            axis=Vector3.Normalize(anchor);
            float raised=Ease((d.Y+.76f)/1.51f);
            float back=g[0]+g[4]*raised, front=g[1]+g[5]*Ease((d.Z+.25f)/1.1f);
            float down=g[2]+g[6]*Ease((d.Y+.44f)/1.31f), top=g[3]+g[7]*raised;
            float az = MathF.Atan2(axis.Z,axis.X), el = Pitch(axis);
            float yaw = Limit(az,back+.033f,front-.033f,g[8]);
            float pitch = Limit(el,down+.033f,top-.033f,g[8]);
            yawMin=Math.Max(back,yaw-g[9]); yawMax=Math.Min(front,yaw+g[9]);
            pitchMin=Math.Max(down,pitch-g[10]); pitchMax=Math.Min(top,pitch+g[10]);
            yawSoft=Math.Min(.046f,.46f*Math.Min(yaw-yawMin,yawMax-yaw));
            pitchSoft=Math.Min(.046f,.46f*Math.Min(pitch-pitchMin,pitchMax-pitch));
            pose = Math.Max(Math.Abs(yaw-az),Math.Abs(pitch-el)) < 1e-10f
                ? Quaternion.Identity : TurnTo(yaw,pitch);
        }
        public Quaternion Project(Quaternion rotation)
        {
            var v=Vector3.Transform(axis,rotation);
            float az=MathF.Atan2(v.Z,v.X), el=Pitch(v);
            return TurnTo(Limit(az,yawMin,yawMax,yawSoft),Limit(el,pitchMin,pitchMax,pitchSoft));
        }
    }

    // The forearm must travel around the anterior rib surface before the
    // wrist can be recovered. Keep the original bend throughout this swing.
    private static float ForwardArc(float[] p, Vector3 a, Vector3 e, Vector3 h)
    {
        static float Smooth(float t)
        {
            t=Math.Clamp(t,0f,1f);
            return t*t*(3-2*t);
        }
        float reach=p[0], width=p[1], limit=p[2], gain=p[3], station=p[4];
        Vector3 mid=.55f*e+.45f*h;
        bool elastic=p.Length==6;
        float on=elastic ?
            Smooth((mid.Y+612)/226)*Smooth((27-mid.Y)/171)
            *Smooth((166-h.X)/194)*Smooth((331-e.X)/182)
            *Smooth((e.Z-station+85)/181)*Smooth((mid.Z-station+82)/152)
            *Smooth((a.Y-h.Y+8)/222)*Smooth((station+318-h.Z)/202) :
            Smooth((mid.Y+572)/158)*Smooth((51-mid.Y)/137)
            *Smooth((215-h.X)/125)*Smooth((347-e.X)/117)
            *Smooth((e.Z-station+20)/108)*Smooth((mid.Z-station+63)/103);
        if (on<=0) return 0;
        ReadOnlySpan<float> samples=[0,.235f,.48f,.70f,.94f];
        Span<float> arcs=stackalloc float[5];
        float peak=0;
        for (int i=0;i<arcs.Length;i++)
        {
            Vector3 v=e+(h-e)*samples[i];
            float u=v.X/width, d=1-u*u;
            float radius=MathF.Sqrt(.5f*(d+MathF.Sqrt(d*d+.0016f)));
            float deficit=Math.Max(0,station+(reach-.060f*Math.Max(-v.Y-101,0))*radius-v.Z);
            arcs[i]=elastic ? deficit*deficit*Smooth((a.Y-v.Y+18)/162)/((deficit+14)*MathF.Sqrt(77*77+(a.Y-v.Y)*(a.Y-v.Y))) :
                deficit*deficit/((deficit+6)*Math.Max(117,a.Y-v.Y));
            peak=Math.Max(peak,arcs[i]);
        }
        float sum=0,travel=0;
        foreach (float angle in arcs)
        {
            float w=MathF.Exp((elastic ? 15:32)*(angle-peak));
            sum+=w; travel+=w*angle;
        }
        return -on*limit*MathF.Tanh(travel*gain/(sum*limit));
    }

    private static Quaternion Turn(Quaternion q, Vector3 displacement, float limit)
    {
        float angle = displacement.Length();
        if (angle <= 1e-11f) return q;
        var swing = Quaternion.CreateFromAxisAngle(displacement / angle, limit * MathF.Tanh(angle / limit));
        return Quaternion.Normalize(swing * q);
    }
    private float Constraint(Vector3 a, Vector3 e, Vector3 h, out Vector3 hc, out Vector3 hu)
    {
        var aim = Vector3.Normalize(h-e);
        hc = Vector3.Cross(a-origin, aim);
        hu = Vector3.Cross(e-a, aim);
        return clavicle * hc.LengthSquared() + hu.LengthSquared();
    }

    private void Place(ModelNode node, ref Quaternion delta, Quaternion change, Vector3 pos, Quaternion basis, Vector3 start, float factor)
    {
        change = new(change.X, change.Y * sign, change.Z * sign, change.W);
        var spin = Quaternion.Normalize(basis * change * Quaternion.Conjugate(basis));
        delta = Quaternion.Normalize(spin * delta);
        // Rotate the existing basis to retain model scale without changing local keys.
        var matrix = node.World * Matrix4x4.CreateFromQuaternion(spin);
        matrix.Translation = start + Vector3.Transform((pos - origin) * mirror / factor, basis);
        node.World = matrix;
    }

    public void Apply(ModelNode[] nodes, Span<Quaternion> delta)
    {
        var basis = delta[spine];
        var inverse = Quaternion.Conjugate(basis);
        var start = nodes[shoulder].World.Translation;
        float size = Vector3.Distance(nodes[arm].World.Translation, nodes[forearm].World.Translation);
        if (size <= 1e-8f) return;
        float factor = length / size;
        Vector3 Read(int id) => origin + Vector3.Transform(nodes[id].World.Translation - start, inverse) * mirror * factor;
        var a = Read(arm);
        var e = Read(forearm);
        var h = Read(hand);
        var anchor = a - origin;
        var upper = e - a;
        var lower = h - e;
        var d = Vector3.Normalize(upper);
        var frame = inverse * delta[arm];
        var y0 = Vector3.Transform(Vector3.UnitY, frame) * mirror;
        var z0 = Vector3.Transform(Vector3.UnitZ, frame) * mirror;
        var y = y0;
        var z = z0;
        var c = Quaternion.Identity;
        var u = Quaternion.Identity;
        float advance=front==null ? 0 : ForwardArc(front,a,e,h);
        Arc travel=default;
        bool adjusted=false;
        if (guide!=null)
        {
            travel=new Arc(guide,anchor,d,out c);
            adjusted=c!=Quaternion.Identity;
            a=origin+Vector3.Transform(anchor,c);
            e=a+upper;
        }
        if (advance!=0)
        {
            adjusted=true;
            u=Quaternion.CreateFromAxisAngle(Vector3.UnitX,advance);
            h=origin+anchor+Vector3.Transform(h-origin-anchor,u);
            e=a+Vector3.Transform(upper,u);
            d=Vector3.Transform(d,u);
            y=Vector3.Transform(y,u); z=Vector3.Transform(z,u);
        }
        float proj2=project*project, reach=1;
        if (carry!=null)
        {
            // Preserve the incoming elbow plane when projecting a nearly
            // straight arm onto a shifted clavicle. Let the wrist slide.
            static float Blend(float x)
            {
                x=Math.Clamp(x,0,1);
                return x*x*(3-2*x);
            }
            Vector3 armSpan=h-origin-anchor;
            float distance=armSpan.Length();
            if (distance>1e-5f)
            {
                var parallel=armSpan/distance;
                Vector3 offset=a-origin-anchor;
                offset-=parallel*Vector3.Dot(parallel,offset);
                float tilt=Blend((distance-205)/259);
                var facing=Vector3.Normalize(armSpan-offset*(tilt*tilt*carry[0]));
                var change=Quaternion.Normalize(new Quaternion(Vector3.Cross(parallel,facing),1+Vector3.Dot(parallel,facing)));
                u=change*u;
                float cosine=Vector3.Dot(upper,lower)/(upper.Length()*lower.Length());
                float extended=Blend((cosine-.41f)/.54f), folded=Blend((.05f-cosine)/.73f);
                h=Vector3.Lerp(h,a+Vector3.Transform(armSpan,change),carry[2]+(1-carry[2])*extended);
                e=a+Vector3.Transform(upper,u);
                d=Vector3.Transform(Vector3.Normalize(upper),u);
                y=Vector3.Transform(y0,u); z=Vector3.Transform(z0,u);
                float locked=carry[1]*extended, bent=carry[3]*folded;
                proj2+=locked*locked+bent*bent;
                reach-=carry[4]*folded;
            }
        }
        float fore = lower.Length();
        for (int pass = 0; pass < passes; pass++)
        {
            float gap = Measure(a, d, y, z, out var ca, out var ua);
            if (pass == 0 && gap >= goal && !adjusted) return;
            if (gap < goal)
            {
                float depth = goal - gap;
                float denom = Constraint(a, e, h, out var hc, out var hu) + cost*cost;
                float bias = (Vector3.Dot(ca,hc) * clavicle + Vector3.Dot(ua,hu)) / denom;
                var ac = (ca - hc*bias) * clavicle;
                var au = ua - hu*bias;
                float gain = depth*depth / ((depth + damping) * (Vector3.Dot(ca,ac) + Vector3.Dot(ua,au) + soft*soft));
                c = Turn(c, ac * gain, .108f);
                u = Turn(u, au * gain, .078f);
            }
            if (guide!=null) c=travel.Project(c);
            a = origin + Vector3.Transform(anchor, c);
            e = a + Vector3.Transform(upper, u);
            for (int k = 0; k < (pass == passes-1 ? 2 : 1); k++)
            {
                float error = Vector3.Distance(h,e) - fore;
                float gain = error / (Constraint(a, e, h, out var hc, out var hu) + proj2);
                c = Turn(c, hc * (clavicle * gain), .09f);
                u = Turn(u, hu * gain, .09f);
                if (guide!=null) c=travel.Project(c);
                a = origin + Vector3.Transform(anchor, c);
                e = a + Vector3.Transform(upper, u);
            }
            d = Vector3.Transform(Vector3.Normalize(upper), u);
            y = Vector3.Transform(y0, u);
            z = Vector3.Transform(z0, u);
        }
        if (Vector3.Distance(a, origin + anchor) + Vector3.Distance(e, origin + anchor + upper) <= .00002f) return;
        // Share bend with humeral roll. The denominator stays positive as the elbow straightens.
        var f = Vector3.Transform(Vector3.Normalize(lower), u);
        var aim = Vector3.Normalize(h - e);
        if (reach<1) aim=Vector3.Normalize(Vector3.Lerp(aim,f,1-reach));
        float along = Vector3.Dot(Vector3.Cross(f, aim), d);
        float across = Vector3.Dot(f, aim) - Vector3.Dot(f,d)*Vector3.Dot(aim,d);
        float spin = .32f * MathF.Tanh(MathF.Atan2(along, Math.Max(.065f, across + .073f)) / .32f);
        var roll = Quaternion.CreateFromAxisAngle(d, spin);
        u = roll * u;
        f = Vector3.Transform(f, roll);
        var swing = new Quaternion(Vector3.Cross(f, aim), 1 + Vector3.Dot(f, aim));
        if (swing.LengthSquared() < 1e-12f) return;
        var b = Quaternion.Normalize(swing * u);
        h = e + Vector3.Transform(lower, b);
        Place(nodes[shoulder], ref delta[shoulder], c, origin, basis, start, factor);
        Place(nodes[arm], ref delta[arm], u, a, basis, start, factor);
        Place(nodes[forearm], ref delta[forearm], b, e, basis, start, factor);
        var matrix = nodes[hand].World;
        matrix.Translation = start + Vector3.Transform((h - origin) * mirror / factor, basis);
        nodes[hand].World = matrix;
    }
}
