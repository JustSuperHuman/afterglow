using System.Numerics;
using System.Text.RegularExpressions;
using Afterglow.Core.Models;
using Afterglow.Core.Music;
using static Afterglow.Core.Music.MathEx;

namespace Afterglow.Core.Animation;

public sealed class Pose
{
    public Quaternion[] Q;
    public Vector3[] P;
    public Pose(CharacterModel model){Q=model.Nodes.Select(n=>n.RestRotation).ToArray();P=model.Nodes.Select(n=>n.RestPosition).ToArray();}
    private Pose(Quaternion[] q,Vector3[] p){Q=q;P=p;}
    public Pose Copy()=>new((Quaternion[])Q.Clone(),(Vector3[])P.Clone());
    public void Set(Pose p){p.Q.CopyTo(Q,0);p.P.CopyTo(P,0);}
}
public sealed class PoseSampler(RetargetedClip clip,Pose rest)
{
    public RetargetedClip Clip {get;}=clip;
    public double Cycle=>Clip.Cycle;
    public int[] Animated {get;}=clip.Tracks.Where(t=>t.IsRotation).Select(t=>t.Node).ToArray();
    public void Sample(double phase,Pose pose)
    {
        var time=Mod(phase)*Cycle;pose.Set(rest);var mix=time<Clip.Seam?(float)Smooth(time/Clip.Seam):1;
        foreach(var t in Clip.Tracks)
        {
            if(t.IsRotation){var q=t.Rotation(time);pose.Q[t.Node]=Quaternion.Normalize(mix<1?Quaternion.Slerp(t.Rotation(time+Cycle),q,mix):q);}
            else {var p=t.Position(time);pose.P[t.Node]=mix<1?Vector3.Lerp(t.Position(time+Cycle),p,mix):p;}
        }
    }
    public void Exact(double time,Pose pose){pose.Set(rest);foreach(var t in Clip.Tracks){if(t.IsRotation)pose.Q[t.Node]=t.Rotation(Math.Clamp(time,0,Clip.Duration));else pose.P[t.Node]=t.Position(Math.Clamp(time,0,Clip.Duration));}}
}
public sealed class Contact {public Vector3[] Points=[],Anchors=[];public double[] Weights=[],SoleHeights=[];}
public sealed class DanceState {public string Move="Listening groove",Combo="Breathe & flow",Role="calm",Next="";public double Pace=.5,Tension,Release,Build,Gap,Vocal,Progress,Accent;public bool Blended;}
public sealed class Choreographer
{
    public CharacterModel Model {get;}
    public MotionProfile[] Profiles {get;}
    public List<Segment> Sequence {get;private set;}=[];
    public DanceState State {get;}=new();
    public NecklacePhysics? Necklace {get;}
    public FacialAnimation Face {get;}
    public Vector3 Position {get;private set;}
    public float Facing {get;private set;}
    public (PoseSampler Sampler,double Time,bool Loop,double Weight)? Routine {get;set;}
    private readonly Pose rest,first,second,upper,idlePose;
    private readonly float[] upperMask;
    private readonly int[] feet,toes;
    public FootSole[] Soles {get;}=[];
    public double[] FootPlantWeights {get;}=new double[2];
    private readonly double floor;
    private PoseSampler? idle;
    private AnalysisData? data;
    private readonly AnalysisData preview=new(){Bpm=110,Duration=128*60.0/110,Phrases=[new(){Start=0,End=1000,Pace=1,Energy=.55,Kind="groove"}]};
    private string lastOptions="";
    private int liveSession=-1;
    private sealed record Reference(Quaternion[] A,Quaternion[] B);
    private sealed record BlendPath(double Start,double Step,int[] Indices,Reference[] Frames);
    private Dictionary<int,BlendPath> transitions=[];
    private readonly Dictionary<int,Reference> upperRefs=[];
    private static readonly string[] SignatureJoints=["hips","spine","spine2","head","leftarm","leftforearm","lefthand","rightarm","rightforearm","rightupleg","rightleg","leftupleg","leftleg"];
    public Choreographer(CharacterModel model,RetargetedClip[] clips,MotionInfo[] metadata)
    {
        Model=model;rest=new(model);first=rest.Copy();second=rest.Copy();upper=rest.Copy();idlePose=rest.Copy();upperMask=new float[model.Nodes.Length];
        foreach(var(key,i)in model.Rig)upperMask[i]=Regex.IsMatch(key,"arm|hand|finger|thumb|index|middle|ring|pinky")?.95f:key.Contains("shoulder")?.8f:key=="spine2"?.38f:key=="spine1"?.2f:key=="spine"?.08f:key is "head" or "neck"?.25f:0;
        feet=new[]{"leftfoot","rightfoot"}.Where(model.Rig.ContainsKey).Select(k=>model.Rig[k]).ToArray();toes=new[]{"lefttoebase","righttoebase"}.Where(model.Rig.ContainsKey).Select(k=>model.Rig[k]).ToArray();
        if(model.Deformation!=null&&feet.Length==2)Soles=feet.Select(i=>FootSole.Capture(model,i)).ToArray();
        floor=Soles.Length>0?0:feet.Concat(toes).Select(i=>(double)Point(i).Y).Append(.06).Min();
        Profiles=clips.Select((clip,i)=>
        {
            var sampler=new PoseSampler(clip,rest);var profile=new MotionProfile{Info=i<metadata.Length?metadata[i]:new(){Id="imported-"+i,Label=clip.Id,Family="flow",Energy=.5},Sampler=sampler,Beats=Math.Max(4,Round(sampler.Cycle*2/4)*4)};
            MeasureContacts(profile);var cache=new Dictionary<int,PoseSignature>();
            profile.Signature=phase=>
            {
                var key=Round(Mod(phase)*10000);if(cache.TryGetValue(key,out var hit))return hit;
                sampler.Sample(phase,first);sampler.Sample(phase+.035/sampler.Cycle,second);var rotations=new Quaternion[SignatureJoints.Length];var velocities=new double[rotations.Length];
                for(var j=0;j<rotations.Length;j++){if(!model.Rig.TryGetValue(SignatureJoints[j],out var node)){rotations[j]=Quaternion.Identity;continue;}rotations[j]=first.Q[node];velocities[j]=2*Math.Acos(Math.Min(1,Math.Abs(Quaternion.Dot(first.Q[node],second.Q[node]))))/.035;}
                var result=new PoseSignature(rotations,velocities,profile.Contacts.Select(c=>ContactAt(c,phase).Weight).ToArray());cache[key]=result;return result;
            };
            return profile;
        }).ToArray();Apply(rest);Model.UpdateWorld();idle=Profiles.FirstOrDefault(p=>p.Info.Id=="listening")?.Sampler;Necklace=NecklacePhysics.Create(model);Face=new(model);
    }
    public PoseSampler Sampler(RetargetedClip clip)=>new(clip,rest);
    public void SetIdle(RetargetedClip clip)=>idle=new(clip,rest);
    public DanceState UpdateAnimated(double time,MusicFrame? frame,StudioSettings settings)
    {
        void SampleHistory(double earlier)
        {
            var currentRoutine=Routine;
            try
            {
                if(currentRoutine is{} cue)Routine=(cue.Sampler,Math.Max(0,cue.Time-(time-earlier)),cue.Loop,cue.Weight);
                Update(earlier,data==null?null:AudioAnalysis.Sample(data,earlier,settings.Lookahead),settings);
            }
            finally{Routine=currentRoutine;}
        }
        Matrix4x4[]? necklaceHistory=null;
        if(Necklace is{} necklace)
        {
            necklaceHistory=new Matrix4x4[NecklacePhysics.HistoryFrames];
            for(var i=0;i<necklaceHistory.Length-1;i++)
            {
                var earlier=Math.Max(0,time-(necklaceHistory.Length-1-i)*NecklacePhysics.HistoryStep);
                SampleHistory(earlier);
                necklaceHistory[i]=necklace.Capture(Position,Facing);
            }
        }
        DanceState Finish(DanceState result)
        {
            if(necklaceHistory!=null){necklaceHistory[^1]=Necklace!.Capture(Position,Facing);Necklace.Apply(necklaceHistory,Position,Facing);}
            Face.MouthPose=settings.MouthPose;Face.Apply(time,(float)(frame?.MotionEnergy??.4));
            return result;
        }
        var hair=Model.Nodes.Select((node,index)=>(node,index)).Where(x=>Regex.IsMatch(x.node.Name,@"^Hair_\d+_[0-2]$")).ToArray();
        if(hair.Length==0||!Model.Rig.TryGetValue("head",out var head))return Finish(Update(time,frame,settings));
        (Quaternion Rotation,Vector3 Position) Head(){var world=Model.Nodes[head].World*Model.Transform(Position,Facing);return(MotionLibrary.Rotation(world),world.Translation);}
        var history=new List<(Quaternion Rotation,Vector3 Position)>();foreach(var delay in new[]{.07,.14,.23}){var earlier=Math.Max(0,time-delay);SampleHistory(earlier);history.Add(Head());}
        var result=Update(time,frame,settings);var current=Head();var inverse=Quaternion.Inverse(current.Rotation);var gravity=Vector3.Transform(Vector3.UnitY,inverse);
        foreach(var(node,index)in hair)
        {
            var parts=node.Name.Split('_');var sector=int.Parse(parts[1]);var segment=int.Parse(parts[2]);var delayed=history[segment];var drift=Vector3.Transform(delayed.Position-current.Position,inverse);if(drift.Length()>.25)drift=Vector3.Normalize(drift)*.25f;
            var lag=inverse*delayed.Rotation;if(lag.W<0)lag=new(-lag.X,-lag.Y,-lag.Z,-lag.W);var angle=2*Math.Acos(Math.Clamp(lag.W,-1,1));var axis=new Vector3(lag.X,lag.Y,lag.Z);axis=axis.LengthSquared()>1e-10?Vector3.Normalize(axis):Vector3.UnitX;var follow=Quaternion.CreateFromAxisAngle(axis,(float)Math.Min(.16,angle*.32));
            var ripple=Math.Sin(time*3.2-segment*.7+sector*.35)*(.006+(frame?.MotionEnergy??.4)*.016);var x=(float)Math.Clamp(drift.Z*.35+gravity.Z*.045+ripple,-.085,.085);var z=(float)Math.Clamp(-drift.X*.35-gravity.X*.045+ripple*.3,-.085,.085);follow*=Quaternion.CreateFromAxisAngle(Vector3.UnitX,x)*Quaternion.CreateFromAxisAngle(Vector3.UnitZ,z);
            var world=MotionLibrary.Rotation(node.World*Model.Transform(Position,Facing));var delta=Quaternion.Inverse(world)*current.Rotation*follow*inverse*world;node.Rotation=Quaternion.Normalize(node.Rotation*delta);Model.UpdateWorld();
        }
        return Finish(result);
    }
    public void Plan(AnalysisData? analysis,StudioSettings settings)
    {
        var next=Choreography.Arrange(analysis??preview,Profiles,settings);
        if(analysis?.Live==true&&liveSession==analysis.Session&&Sequence.Count>0)next=Choreography.SpliceLive(Sequence,next,analysis.KeepBeat,analysis.Urgent,analysis.Offset,60/analysis.Bpm);
        liveSession=analysis?.Live==true?analysis.Session:-1;Prepare(next,analysis,settings);
    }
    public void Adopt(List<Segment> sequence,AnalysisData? analysis,StudioSettings settings)=>Prepare(sequence,analysis,settings);
    private void Prepare(List<Segment> sequence,AnalysisData? analysis,StudioSettings settings)
    {
        Sequence=sequence;data=analysis;transitions=[];upperRefs.Clear();
        foreach(var s in sequence.Where(s=>s.UpperWeight>0)){var beat=(s.StartBeat+s.EndBeat)/2;Profiles[s.Motion].Sampler.Sample(Choreography.PhaseAt(s,beat),first);Profiles[s.Upper].Sampler.Sample(Choreography.PhaseAt(s,beat,true),second);upperRefs[s.Index]=Ref(first,second);}
        for(var i=1;i<sequence.Count;i++)transitions[i]=Transition(i,analysis?.Bpm??110);
        lastOptions=$"{settings.DanceStyle}/{settings.Complexity}/{settings.DancePace}";
    }
    private static Quaternion Flip(Quaternion q)=>new(-q.X,-q.Y,-q.Z,-q.W);
    private Reference Ref(Pose a,Pose b)
    {
        var aq=(Quaternion[])a.Q.Clone();var bq=(Quaternion[])b.Q.Clone();for(var i=0;i<aq.Length;i++)if(Quaternion.Dot(aq[i],bq[i])<0)bq[i]=Flip(bq[i]);return new(aq,bq);
    }
    private BlendPath Transition(int index,double bpm)
    {
        var left=Sequence[index-1];var right=Sequence[index];var nodes=new[]{left.Motion,left.Upper,right.Motion,right.Upper}.SelectMany(i=>Profiles[i].Sampler.Animated).Distinct().ToArray();const int half=28;var step=bpm/60/60;var center=right.StartBeat;var frames=new Reference[half*2+1];
        void Sample(int f,Reference? previous)
        {
            var beat=center+(f-half)*step;SampleSegment(left,beat,first);SampleSegment(right,beat,second);var a=new Quaternion[nodes.Length];var b=new Quaternion[nodes.Length];
            for(var j=0;j<nodes.Length;j++){a[j]=first.Q[nodes[j]];b[j]=second.Q[nodes[j]];if(previous!=null){if(Quaternion.Dot(a[j],previous.A[j])<0)a[j]=Flip(a[j]);if(Quaternion.Dot(b[j],previous.B[j])<0)b[j]=Flip(b[j]);}else if(Quaternion.Dot(a[j],b[j])<0)b[j]=Flip(b[j]);}frames[f]=new(a,b);
        }
        Sample(half,null);for(var f=half+1;f<frames.Length;f++)Sample(f,frames[f-1]);for(var f=half-1;f>=0;f--)Sample(f,frames[f+1]);return new(center-half*step,step,nodes,frames);
    }
    private void Mix(Pose a,Pose b,double amount,float[]? mask=null,Reference? reference=null,int[]? nodes=null)
    {
        for(var i=0;i<a.Q.Length;i++)
        {
            var w=amount*(mask?[i]??1);if(w<=0)continue;var qa=a.Q[i];var qb=b.Q[i];var slot=nodes==null?i:Array.IndexOf(nodes,i);
            if(reference!=null&&slot>=0)
            {
                if(Quaternion.Dot(qa,reference.A[slot])<0)qa=Flip(qa);if(Quaternion.Dot(qb,reference.B[slot])<0)qb=Flip(qb);var dot=Clamp(Quaternion.Dot(qa,qb),-1,1);var angle=Math.Acos(dot);
                if(nodes!=null)w+=(1-w)*Smooth(w/.7)*Smooth((-dot-.2)/.6);if(dot<-.9999)qb=new(-qa.Y,qa.X,-qa.W,qa.Z);
                var wa=dot>.9999?1-w:dot<-.9999?Math.Cos(Math.PI*w):Math.Sin((1-w)*angle)/Math.Sin(angle);var wb=dot>.9999?w:dot<-.9999?Math.Sin(Math.PI*w):Math.Sin(w*angle)/Math.Sin(angle);a.Q[i]=Quaternion.Normalize(qa*(float)wa+qb*(float)wb);
            }
            else a.Q[i]=Quaternion.Normalize(Quaternion.Slerp(qa,qb,(float)w));
            if(mask==null)a.P[i]=Vector3.Lerp(a.P[i],b.P[i],(float)w);
        }
    }
    private void SampleSegment(Segment s,double beat,Pose pose)
    {
        Profiles[s.Motion].Sampler.Sample(Choreography.PhaseAt(s,beat),pose);if(s.UpperWeight<=0)return;Profiles[s.Upper].Sampler.Sample(Choreography.PhaseAt(s,beat,true),upper);Mix(pose,upper,s.UpperWeight,upperMask,upperRefs.GetValueOrDefault(s.Index));
    }
    private void Apply(Pose p)
    {
        Model.RetargetedPose = !ReferenceEquals(p, rest);
        for (var i = 0; i < Model.Nodes.Length; i++)
        {
            Model.Nodes[i].Rotation = Quaternion.Normalize(p.Q[i]);
            Model.Nodes[i].Position = p.P[i];
        }
    }
    private Vector3 Point(int i)=>Vector3.Transform(Model.Nodes[i].World.Translation,Model.Transform(Position,Facing));
    public DanceState Update(double time,MusicFrame? frame,StudioSettings settings)
    {
        Array.Clear(FootPlantWeights);
        if(Sequence.Count==0||lastOptions!=$"{settings.DanceStyle}/{settings.Complexity}/{settings.DancePace}")Plan(data,settings);
        var bpm=data?.Bpm??110;var beat=frame?.BeatPosition??Mod(time*110/60,128);var active=Choreography.Active(Sequence,beat,bpm,settings.Fluidity);if(active.Length==0)return State;var current=active.MaxBy(a=>a.Weight).Segment;
        SampleSegment(active[0].Segment,beat,first);if(active.Length>1){SampleSegment(active[1].Segment,beat,second);var path=transitions.GetValueOrDefault(active[1].Segment.Index);var reference=path?.Frames[Math.Clamp(Round((beat-path.Start)/path.Step),0,path.Frames.Length-1)];Mix(first,second,active[1].Weight,null,reference,path?.Indices);}
        var motionEnergy=frame?.MotionEnergy??.55;var idleContext=active.Sum(a=>a.Weight*(a.Segment.Role is "calm" or "release"?1:a.Segment.Role=="rise"?.5:0));var danceWeight=idle==null?1:1-(1-Smooth((motionEnergy-.025)/.48))*idleContext;
        if(idle!=null){idle.Sample(time/idle.Cycle*.6,idlePose);Mix(first,idlePose,1-danceWeight);}
        if(Routine is{} routine&&routine.Weight>0){if(routine.Loop)routine.Sampler.Sample(routine.Time/routine.Sampler.Cycle,second);else routine.Sampler.Exact(routine.Time,second);Mix(first,second,routine.Weight);danceWeight*=1-routine.Weight;}
        Apply(first);double tension=0,release=0,since=double.PositiveInfinity;
        foreach(var cue in data?.Cues.Where(c=>c.Type=="impact")??[]){var distance=(time-cue.Time)*bpm/60;if(distance>=0){since=Math.Min(since,distance);tension=Math.Max(tension,1-Smooth(distance/1.5));}release=Math.Max(release,distance<0?Smooth(1+distance/.4):1-Smooth(distance/6));}
        var build=frame?.Build??0;var gap=frame?.Gap??0;tension=Math.Max(tension,build);var amount=settings.JointSync*Math.Min(1,motionEnergy*1.5);double Pulse(double lag)=>Math.Exp(-Math.Pow((Mod(beat-lag+.5)-.5)/.15,2));
        var hits=(data?.Hits.GetValueOrDefault("kick")?.Times.Length??0)>0;var kick=(hits?Math.Max(frame?.KickHit??0,Pulse(0)*.3):Pulse(0))*amount*Math.Min(1,(frame?.Bass??.4)*1.3);var snare=(hits?Math.Max(frame?.SnareHit??0,Pulse(.07)*.3):Pulse(.07))*amount*Math.Min(1,(frame?.Treble??.3)*1.5);
        var sway=Math.Sin(beat*Math.PI*.5)*amount*(1+(frame?.Vocal??0)*.6);var coil=build*settings.JointSync*(1+gap*.35);var roll=build>.05?(hits?frame?.SnareHit??0:Math.Exp(-Math.Pow((Mod(beat*(frame?.Roll??1)+.5)-.5)/.14,2)))*build*settings.JointSync*(1-gap):0;var burst=since<1.5?Math.Exp(-since/.45)*(1-Math.Exp(-since/.04))*settings.JointSync:0;var syllable=(frame?.VocalHit??0)*settings.JointSync;var side=Round(beat*2)%2!=0?1:-1;
        Accent("hips",kick*.022+tension*.015+coil*.03,sway*.025,sway*.025);Accent("spine",-Pulse(.035)*amount*.027+tension*.02+coil*.06-burst*.05,-sway*.025,-sway*.018);Accent("spine1",-Pulse(.065)*amount*.022+coil*.04-burst*.06,sway*.014,Math.Sin(beat*Math.PI*.5-.35)*amount*.014);
        Accent("spine2",-snare*.038-release*.022+coil*.03-burst*.09,sway*.016,snare*.018+syllable*.02*side);Accent("leftshoulder",0,0,Pulse(.09)*amount*.03+roll*.07+coil*.03-burst*.04);Accent("rightshoulder",0,0,-Pulse(.09)*amount*.03-roll*.07-coil*.03+burst*.04);Accent("leftarm",0,0,roll*.09+burst*.22);Accent("rightarm",0,0,-roll*.09-burst*.22);Accent("head",Pulse(.13)*amount*.03+kick*.025+coil*.05-burst*.1,-sway*.015,-sway*.012+syllable*.07*side);
        var bounce=kick*.03*(1-build)*(current.Role=="suspense"?0:1);var hop=since<.6?Math.Sin(Math.PI*since/.6)*.06*settings.JointSync*(release>.3?1:0):0;var ground=active.Sum(a=>Profiles[a.Segment.Motion].Ground*a.Weight);Position=new(0,(float)(ground*danceWeight),0);
        var facing=active.Sum(a=>a.Segment.Facing*Math.Pow(Math.Sin(Math.PI*Clamp((beat-a.Segment.StartBeat)/(a.Segment.EndBeat-a.Segment.StartBeat))),2)*a.Weight);Facing=(float)((Math.Sin(beat*Math.PI/32)*.10+facing)*danceWeight);Model.UpdateWorld();
        if(feet.Length>0&&Soles.Length==0){var penetration=floor-feet.Concat(toes).Min(i=>Point(i).Y);Position+=new Vector3(0,(float)(Math.Log(1+Math.Exp(Clamp(penetration*65,-40,40)))/65),0);}
        var support=Position.Y;var airborne=Clamp(hop/.03);Position+=new Vector3(0,(float)(hop-bounce*danceWeight),0);
        for(var leg=0;leg<feet.Length;leg++)
        {
            double weight=0;var anchor=Vector3.Zero;foreach(var entry in active){var p=Profiles[entry.Segment.Motion];if(leg>=p.Contacts.Length)continue;var sample=ContactAt(p.Contacts[leg],Choreography.PhaseAt(entry.Segment,beat));var w=sample.Weight*entry.Weight*danceWeight;anchor+=sample.Point*(float)w;weight+=w;}
            FootPlantWeights[leg]=weight*(1-airborne);
            if(weight<=.01)continue;anchor/=(float)weight;anchor=Vector3.Transform(anchor,Quaternion.CreateFromAxisAngle(Vector3.UnitY,Facing));anchor.Y+=(float)(support-ground*danceWeight);var now=Point(feet[leg]);
            if(Soles.Length>0)anchor.Y=now.Y-Soles[leg].Minimum(Model,Model.Transform(Position,Facing))+(float)hop;
            var delta=anchor-now;if(delta.Length()>.12f)anchor=now+Vector3.Normalize(delta)*.12f;Plant(leg==0?"left":"right",anchor,(Soles.Length>0?Math.Min(1,weight):Math.Min(.8,weight*.8))*(1-airborne));
        }
        if (Soles.Length > 0)
        {
            // The leg solver can run out of reach near extension. Settle the remaining
            // short gap at the pelvis, easing off as the last supporting foot releases.
            Model.UpdateWorld();
            var placement = Model.Transform(Position, Facing);
            var sole = Soles.Min(s => s.Minimum(Model, placement));
            var planted = (float)Smooth((FootPlantWeights.Max() - .15) / .65);
            var settle = Math.Min(.025f, Math.Max(0, sole - (float)hop)) * planted;
            Position -= new Vector3(0, sole < 0 ? sole : settle, 0);
        }
        Model.UpdateWorld();State.Move=current.Label;State.Role=current.Role;State.Combo=current.Combo;State.Next=Sequence.ElementAtOrDefault(current.Index+1)?.Label??"Final pose";State.Tension=tension;State.Release=release;State.Build=build;State.Gap=gap;State.Vocal=frame?.Vocal??0;State.Blended=active.Length>1||current.UpperWeight>0;State.Progress=Clamp((beat-current.StartBeat)/(current.EndBeat-current.StartBeat));State.Accent=kick+snare;State.Pace=settings.DancePace=="half"?.5:settings.DancePace=="full"?1:current.Pace;return State;
    }
    private void Accent(string key,double x,double y,double z)
    {
        if(!Model.Rig.TryGetValue(key,out var i))return;var world=Model.Nodes[i].RestWorldRotation;var delta=Quaternion.CreateFromAxisAngle(Vector3.UnitX,(float)x)*Quaternion.CreateFromAxisAngle(Vector3.UnitY,(float)y)*Quaternion.CreateFromAxisAngle(Vector3.UnitZ,(float)z);Model.Nodes[i].Rotation=Quaternion.Normalize(Model.Nodes[i].Rotation*Quaternion.Inverse(world)*delta*world);
    }
    private void MeasureContacts(MotionProfile p)
    {
        if(feet.Length!=2)return;var samples=p.Info.Routine?Math.Max(96,(int)Math.Ceiling(p.Sampler.Cycle*30)):96;var minima=new float[samples];p.Contacts=feet.Select(_=>new Contact{Points=new Vector3[samples],Anchors=new Vector3[samples],Weights=new double[samples],SoleHeights=new double[samples]}).ToArray();
        for(var i=0;i<samples;i++){p.Sampler.Sample((double)i/samples,first);Apply(first);Model.UpdateWorld();minima[i]=Soles.Length>0?Soles.Min(s=>s.Minimum(Model,Model.Transform(Position,Facing))):feet.Concat(toes).Min(j=>Point(j).Y);for(var leg=0;leg<feet.Length;leg++){p.Contacts[leg].Points[i]=Point(feet[leg]);p.Contacts[leg].SoleHeights[i]=Soles.Length>0?Soles[leg].Minimum(Model,Model.Transform(Position,Facing)):Point(feet[leg]).Y;}}
        p.Ground=floor-Quantile(minima,.12);
        foreach(var c in p.Contacts)
        {
            for(var i=0;i<samples;i++)c.Points[i].Y+=(float)p.Ground;var low=Soles.Length>0?Quantile(c.SoleHeights,.12):Quantile(c.Points.Select(v=>(double)v.Y),.12);
            for(var i=0;i<samples;i++){var before=c.Points[(i+samples-1)%samples];var after=c.Points[(i+1)%samples];var speed=Math.Sqrt(Math.Pow(after.X-before.X,2)+Math.Pow(after.Z-before.Z,2))*samples/(p.Sampler.Cycle*2);c.Weights[i]=(1-Smooth(((Soles.Length>0?c.SoleHeights[i]:c.Points[i].Y)-low)/(Soles.Length>0?.055:.10)))*(1-Smooth(speed/.65));}
            for(var i=0;i<samples;i++){var anchor=Vector3.Zero;double total=0;for(var direction=-1;direction<=1;direction+=2)for(var j=direction<0?0:1;j<samples/4;j++){var index=(i+j*direction+samples)%samples;var w=c.Weights[index];if(w<.12)break;anchor+=c.Points[index]*(float)w;total+=w;}c.Anchors[i]=total>0?anchor/(float)total:c.Points[i];}
            if(Soles.Length>0)
            {
                // One fixed anchor per stance, including stances crossing the
                // loop boundary. A sliding average lets planted feet creep.
                var start=Array.FindIndex(c.Weights,w=>w<.2);
                if(start<0)start=0;
                var run=new List<int>();
                void Anchor(){if(run.Count==0)return;var anchor=Vector3.Zero;double total=0;foreach(var i in run){anchor+=c.Points[i]*(float)c.Weights[i];total+=c.Weights[i];}anchor/=(float)total;foreach(var i in run){c.Anchors[i].X=anchor.X;c.Anchors[i].Z=anchor.Z;}run.Clear();}
                for(var j=1;j<=samples;j++){var i=(start+j)%samples;if(c.Weights[i]>=.2)run.Add(i);else Anchor();}Anchor();
            }
        }
    }
    private static (double Weight,Vector3 Point) ContactAt(Contact c,double phase){var x=Mod(phase)*c.Points.Length;var i=(int)Math.Floor(x);var j=(i+1)%c.Points.Length;var t=x-i;return(c.Weights[i]*(1-t)+c.Weights[j]*t,Vector3.Lerp(c.Anchors[i],c.Anchors[j],(float)t));}
    public void Plant(string side,Vector3 target,double weight)
    {
        if(!Model.Rig.TryGetValue(side+"upleg",out var upper)||!Model.Rig.TryGetValue(side+"leg",out var lower)||!Model.Rig.TryGetValue(side+"foot",out var ankle))return;
        Matrix4x4.Invert(Model.Transform(Position,Facing),out var inverse);target=Vector3.Transform(target,inverse);var a=Model.Nodes[upper].World.Translation;var b=Model.Nodes[lower].World.Translation;var c=Model.Nodes[ankle].World.Translation;var rotation=MotionLibrary.Rotation(Model.Nodes[ankle].World);
        var goal=Vector3.Lerp(c,target,(float)weight);var direction=goal-a;var l1=Vector3.Distance(a,b);var l2=Vector3.Distance(b,c);if(l1<.001||l2<.001||direction.LengthSquared()<1e-12)return;
        var distance=Math.Clamp(direction.Length(),Math.Abs(l1-l2)+.001f,l1+l2-.001f);direction=Vector3.Normalize(direction);var pole=b-a-direction*Vector3.Dot(b-a,direction);if(pole.LengthSquared()<1e-7)pole=Vector3.UnitZ-direction*direction.Z;pole=Vector3.Normalize(pole);var along=(l1*l1-l2*l2+distance*distance)/(2*distance);var knee=a+direction*along+pole*MathF.Sqrt(Math.Max(0,l1*l1-along*along));
        RotateBone(Model,upper,b-a,knee-a);var newB=Model.Nodes[lower].World.Translation;var newC=Model.Nodes[ankle].World.Translation;RotateBone(Model,lower,newC-newB,goal-newB);var parent=Model.Nodes[ankle].Parent;Model.Nodes[ankle].Rotation=Quaternion.Inverse(parent<0?Quaternion.Identity:MotionLibrary.Rotation(Model.Nodes[parent].World))*rotation;
    }
    public static void RotateBone(CharacterModel model,int index,Vector3 from,Vector3 to)
    {
        if(from.LengthSquared()<1e-12||to.LengthSquared()<1e-12)return;from=Vector3.Normalize(from);to=Vector3.Normalize(to);var dot=Vector3.Dot(from,to);var cross=Vector3.Cross(from,to);var delta=dot<-.999999?Quaternion.CreateFromAxisAngle(Vector3.Normalize(Vector3.Cross(from,Math.Abs(from.Y)<.9?Vector3.UnitY:Vector3.UnitX)),MathF.PI):Quaternion.Normalize(new Quaternion(cross,1+dot));
        var n=model.Nodes[index];var world=delta*MotionLibrary.Rotation(n.World);n.Rotation=Quaternion.Inverse(n.Parent<0?Quaternion.Identity:MotionLibrary.Rotation(model.Nodes[n.Parent].World))*world;model.UpdateWorld();
    }
}
