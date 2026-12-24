using System.Diagnostics;
using System.Numerics;
using Afterglow.Core;
using Afterglow.Core.Audio;
using Afterglow.Core.Models;
using Afterglow.Core.Music;
using Afterglow.Core.Animation;

namespace Afterglow.Rendering;

public sealed class StudioRuntime:IDisposable
{
    public Workspace Workspace {get;}
    public SettingsStore Store {get;}
    public StudioSettings Settings {get;}
    public GraphicsEngine Graphics {get;}
    public AudioTransport Audio {get;}=new();
    public LiveInput? Live {get;private set;}
    public bool IsLive=>Live!=null;
    public AnalysisData? Analysis {get;private set;}
    public List<RenderActor> Actors {get;}=[];
    public string CharacterName {get;private set;}="Loading performer";
    public bool MouthPosesAvailable=>director?.Face.CanPoseMouth==true;
    public string MotionName {get;private set;}="Listening groove";
    public string TrackName {get;private set;}="Choose a track or listen live";
    public string Status {get;private set;}="Preparing your stage…";
    public double Fps {get;private set;}
    public double FrameMilliseconds {get;private set;}
    public bool Exporting {get;private set;}
    public double Time=>leader?.Time??(Live is{} live?Math.Max(0,live.Time-Settings.VisualSync-(Settings.LatencyCompensation?.04:0)):Analysis==null?clock.Elapsed.TotalSeconds:Audio.HeardTime(Settings.VisualSync,Settings.LatencyCompensation));
    public event Action? Changed;
    public event Action<Exception>? Error;
    private readonly Stopwatch clock=Stopwatch.StartNew();
    private readonly List<RenderSurface> surfaces=[];
    private readonly CancellationTokenSource lifetime=new();
    private readonly Task renderLoop;
    private Task<MotionLibrary> library;
    private RetargetedClip[] clips=[];
    private Choreographer? director;
    private AnalysisData? trackAnalysis;
    private int liveVersion=-1,liveSession=-1;
    private readonly List<(RenderActor Actor,Choreographer Director)> backups=[];
    private List<Segment>? adopted;
    private string backupKey="";private int backupGeneration;
    private Task backupTask=Task.CompletedTask,crewTask=Task.CompletedTask;
    private sealed record CrewActor(int Index,RenderActor Actor,Choreographer Director);
    private readonly List<CrewActor> crew=[];
    private string crewKey="";private int crewGeneration;
    private Task<MotionLibrary>? groupLibrary;
    private MotionLibrary? groupMoves;
    private CrewSchedule? crewSchedule;
    private AnalysisData? crewAnalysis;
    private int crewVersion=-1,crewSession=-1;
    private readonly Dictionary<Choreographer,Dictionary<string,PoseSampler>> routines=[];
    public string CrewActivity {get;private set;}="";
    private int generation;
    private bool disposed;
    private readonly StudioRuntime? leader;
    private string characterId="";
    private AnalysisData? followerData;
    private int followerVersion=-1,followerSession=-1;
    public StudioRuntime(Workspace workspace,StudioRuntime? leader=null)
    {
        this.leader=leader;Graphics=leader?.Graphics??new();Workspace=workspace;Store=new(workspace.UserData);Settings=leader?.Settings??Store.Load();Audio.Volume=(float)Settings.Volume;
        var custom=Path.Combine(workspace.UserData,"motions.json.gz");library=leader?.library??Task.Run(()=>Settings.CustomMotions&&File.Exists(custom)?new MotionLibrary(custom){Custom=true}:new MotionLibrary(Path.Combine(workspace.Assets,"motions","library.json.gz")));
        renderLoop=Task.Factory.StartNew(RenderLoop,lifetime.Token,TaskCreationOptions.LongRunning,TaskScheduler.Default);
    }
    public RenderSurface AddSurface(bool transparent=false)
    {
        lock(Graphics.Gate){var surface=new RenderSurface(Graphics,transparent);surfaces.Add(surface);return surface;}
    }
    public void RemoveSurface(RenderSurface surface){lock(Graphics.Gate){surfaces.Remove(surface);surface.Dispose();}}
    public async Task LoadCharacterAsync(Character character)
    {
        ObjectDisposedException.ThrowIf(disposed,this);
        var current=Interlocked.Increment(ref generation);Status="Preparing "+character.Name+"…";Changed?.Invoke();
        var model=await Task.Run(()=>CharacterModel.Load(Workspace.ModelPath(character)));
        var motions=await library;var retargeted=await Task.Run(()=>CharacterClips(motions,model));
        var choreographer=await Task.Run(()=>{var value=Director(model,retargeted,motions);value.Plan(Analysis,Settings);return value;});
        if(current!=generation||lifetime.IsCancellationRequested)return;
        await Task.Run(()=>{lock(Graphics.Gate)
        {
            if(current!=generation||lifetime.IsCancellationRequested)return;Graphics.Prepare(model);
            foreach(var old in Actors)Graphics.Release(old.Model);Actors.Clear();backups.Clear();crew.Clear();routines.Clear();crewKey=backupKey="";backupGeneration++;crewGeneration++;crewSchedule=null;Actors.Add(new(){Model=model});clips=retargeted;director=choreographer;
            characterId=character.Id;if(leader==null)Settings.Character=character.Id;else Settings.SecondCharacter=character.Id;CharacterName=character.Name;Status="Ready";
        }});
        Save();Changed?.Invoke();
    }
    private static RetargetedClip[] CharacterClips(MotionLibrary motions,CharacterModel model)
    {
        try{return motions.Retarget(model);}catch(InvalidDataException) when(model.Animations.Length>0){return model.Animations;}
    }
    private Choreographer Director(CharacterModel model,RetargetedClip[] retargeted,MotionLibrary motions,int variant=0)
    {
        var value=new Choreographer(model,retargeted,motions.Custom||ReferenceEquals(retargeted,model.Animations)?[]:Workspace.Catalog.Motions);
        value.Face.Variant=variant+(leader==null?0:17);
        if(model.Animations.Length>0)value.SetIdle(model.Animations.FirstOrDefault(c=>System.Text.RegularExpressions.Regex.IsMatch(c.Id,"idle|breath",System.Text.RegularExpressions.RegexOptions.IgnoreCase))??model.Animations[0]);return value;
    }
    public async Task ImportCharacterAsync(string path,CancellationToken cancellation=default)
    {
        Status="Importing your performer…";Changed?.Invoke();var file=await ContentImporter.ConvertAsync(path,Path.Combine(Workspace.UserData,"models"),cancellation);
        try{var character=Workspace.Characters.Single(c=>c.File==file);await LoadCharacterAsync(character);}catch{File.Delete(file);throw;}
    }
    public async Task ImportMotionsAsync(string path,CancellationToken cancellation=default)
    {
        Status="Preparing your dance…";Changed?.Invoke();var temporary=await ContentImporter.ConvertAsync(path,Path.Combine(Workspace.UserData,"staging"),cancellation);
        try
        {
            var entries=await Task.Run(()=>ContentImporter.ReadMotions(temporary),cancellation);if(entries.Length==0)throw new InvalidDataException("This file contains no animated dance. Choose an animated FBX or GLB.");var candidate=new MotionLibrary(entries);
            var character=Workspace.Characters.First(c=>c.Id==Settings.Character);var model=await Task.Run(()=>CharacterModel.Load(Workspace.ModelPath(character)),cancellation);candidate.Retarget(model);cancellation.ThrowIfCancellationRequested();
            candidate.Save(Path.Combine(Workspace.UserData,"motions.json.gz"));library=Task.FromResult(candidate);Settings.CustomMotions=true;await LoadCharacterAsync(character);
        }
        finally{File.Delete(temporary);}
    }
    public async Task ResetMotionsAsync(){library=Task.Run(()=>new MotionLibrary(Path.Combine(Workspace.Assets,"motions","library.json.gz")));Settings.CustomMotions=false;await LoadCharacterAsync(Workspace.Characters.First(c=>c.Id==Settings.Character));}
    public async Task LoadTrackAsync(string path,IProgress<double>? progress=null,CancellationToken cancellation=default,bool initializeAudioOutput=true)
    {
        using var linked=CancellationTokenSource.CreateLinkedTokenSource(cancellation,lifetime.Token);cancellation=linked.Token;
        StopLive();
        Status="Reading your track…";Changed?.Invoke();Audio.Pause();
        var samples=await Audio.LoadAsync(path,progress,cancellation,initializeAudioOutput);
        Status="Finding the beat and planning the show…";Changed?.Invoke();
        var data=await Task.Run(()=>AudioAnalysis.Analyze(samples,11025,progress,cancellation),cancellation);
        cancellation.ThrowIfCancellationRequested();data.AutomaticBpm=data.Bpm;data.AutomaticOffset=data.Offset;
        if(Settings.Tracks.TryGetValue(path,out var edits)){data.DropEdits=edits;AudioAnalysis.Plan(data,edits.Bpm,edits.Offset);}
        await Task.Run(()=>{lock(Graphics.Gate){Analysis=trackAnalysis=data;director?.Plan(data,Settings);TrackName=Workspace.TrackTitle(path);Status=$"{data.Bpm:0.#} BPM · {data.Drops.Count} drops · Ready to play";}});
        Changed?.Invoke();
    }
    public void TogglePlay(){if(Audio.Playing)Audio.Pause();else Audio.Play();Changed?.Invoke();}
    public void StartLive(AudioInput input)
    {
        StopLive();Audio.Pause();var live=new LiveInput(input);live.Error+=e=>Error?.Invoke(e);lock(Graphics.Gate){Live=live;liveVersion=liveSession=-1;TrackName=input.Name;Status="Listening · play music on this device";}Changed?.Invoke();
    }
    public void StopLive()
    {
        LiveInput? old;lock(Graphics.Gate){old=Live;Live=null;if(old!=null){Analysis=trackAnalysis;director?.Plan(Analysis,Settings);TrackName=Audio.SourcePath==null?"Choose a track or listen live":Workspace.TrackTitle(Audio.SourcePath);Status="Ready";}}old?.Dispose();if(old!=null)Changed?.Invoke();
    }
    public void MarkDrop(){if(Live is{} live){live.MarkDrop(Time);return;}EditTrack(e=>e.Add.Add(Time));}
    public void UnmarkDrop(){if(Live is{} live){live.UnmarkDrop();return;}if(Analysis?.Drops.LastOrDefault(d=>d.Time<=Time+.25) is{} drop)EditTrack(e=>e.Remove.Add(drop.Time));}
    public void SetTiming(double? bpm,double? offset)=>EditTrack(e=>{e.Bpm=bpm;e.Offset=offset;});
    public void ToggleDropAt(double time){if(IsLive||Analysis==null)return;var closest=Analysis.Drops.MinBy(d=>Math.Abs(d.Time-time));if(closest!=null&&Math.Abs(closest.Time-time)<60/Analysis.Bpm)EditTrack(e=>e.Remove.Add(closest.Time));else EditTrack(e=>e.Add.Add(time));}
    public void ResetTiming(){if(Audio.SourcePath is{} path){Settings.Tracks.Remove(path);if(trackAnalysis!=null){lock(Graphics.Gate){trackAnalysis.DropEdits=null;AudioAnalysis.Plan(trackAnalysis,trackAnalysis.AutomaticBpm>0?trackAnalysis.AutomaticBpm:null,trackAnalysis.AutomaticOffset);trackAnalysis.Version++;director?.Plan(trackAnalysis,Settings);}}Save();Changed?.Invoke();}}
    private void EditTrack(Action<TrackEdits> edit)
    {
        if(trackAnalysis==null||Audio.SourcePath==null)return;if(!Settings.Tracks.TryGetValue(Audio.SourcePath,out var edits))Settings.Tracks[Audio.SourcePath]=edits=new();edit(edits);
        lock(Graphics.Gate){trackAnalysis.DropEdits=edits;AudioAnalysis.Plan(trackAnalysis,edits.Bpm,edits.Offset);trackAnalysis.Version++;director?.Plan(trackAnalysis,Settings);}Save();Changed?.Invoke();
    }
    public void Save(){if(disposed)return;Audio.Volume=(float)Settings.Volume;Store.Save(Settings);_ = PrepareEnsembleAsync();}
    public Task PrepareEnsembleAsync()
    {
        if(disposed)return Task.CompletedTask;
        var id=Settings.BackupDancers is "same" or "lead"?characterId:Settings.BackupDancers;
        if(id+"/"+characterId!=backupKey)backupTask=SyncBackups();
        if((Settings.MarshmallowMode?characterId:"off")!=crewKey)crewTask=SyncCrew();
        return Task.WhenAll(backupTask,crewTask);
    }
    private StudioSettings CrewSettings(int index)=>new(){DanceStyle=Marshmallows.Crew[index].Style,DancePace=Settings.DancePace,Complexity=Settings.Complexity,Fluidity=Settings.Fluidity,JointSync=Settings.JointSync};
    private async Task SyncCrew()
    {
        var key=Settings.MarshmallowMode?characterId:"off";if(key==crewKey||director==null)return;crewKey=key;var generation=Interlocked.Increment(ref crewGeneration);
        lock(Graphics.Gate){foreach(var c in crew){Actors.Remove(c.Actor);Graphics.Release(c.Actor.Model);routines.Remove(c.Director);}crew.Clear();crewSchedule=null;}
        if(key=="off")return;
        try
        {
            groupLibrary??=Task.Run(()=>new MotionLibrary(Path.Combine(Workspace.Assets,"motions","group.json.gz")));var group=await groupLibrary;var motions=await library;var characters=Workspace.Characters;var built=await Task.Run(()=>Marshmallows.Crew.Select((member,index)=>(member,index)).Where(x=>x.member.Id!=characterId).Select(x=>
            {
                lifetime.Token.ThrowIfCancellationRequested();var character=characters.FirstOrDefault(c=>c.Id==x.member.Id);if(character==null)return null;var model=CharacterModel.Load(Workspace.ModelPath(character));var d=Director(model,CharacterClips(motions,model),motions,x.index+3);d.Plan(Analysis,CrewSettings(x.index));return new CrewActor(x.index,new(){Model=model,Visible=false},d);
            }).Where(c=>c!=null).Cast<CrewActor>().ToArray());
            lock(Graphics.Gate){if(lifetime.IsCancellationRequested||generation!=crewGeneration)return;groupMoves=group;foreach(var c in built){Graphics.Prepare(c.Actor.Model);Actors.Add(c.Actor);crew.Add(c);}crewSchedule=null;PrepareCrew();}Changed?.Invoke();
        }
        catch(OperationCanceledException) when(lifetime.IsCancellationRequested){}
        catch(Exception e){if(!lifetime.IsCancellationRequested&&generation==crewGeneration)Error?.Invoke(e);}
    }
    private void PrepareCrew()
    {
        if(Analysis==null||crew.Count==0||groupMoves==null){crewSchedule=null;return;}var data=Analysis;
        if(crewSchedule!=null&&(data.Live?crewVersion==data.Version&&crewSession==data.Session:ReferenceEquals(crewAnalysis,data)&&crewVersion==data.Version))return;
        crewAnalysis=data;crewVersion=data.Version;crewSession=data.Session;crewSchedule=Marshmallows.Schedule(data,crew.Select(c=>c.Index).ToArray(),groupMoves.Entries);
        foreach(var c in crew)c.Director.Plan(data,CrewSettings(c.Index));
    }
    private void Cue(Choreographer? choreographer,RoutineCue? cue)
    {
        if(choreographer==null)return;if(cue==null||cue.Weight<=0||groupMoves==null){choreographer.Routine=null;return;}var move=groupMoves.Entries.FirstOrDefault(m=>m.Id==cue.Id);if(move==null){choreographer.Routine=null;return;}
        if(!routines.TryGetValue(choreographer,out var cache))routines[choreographer]=cache=[];if(!cache.TryGetValue(move.Id,out var sampler))
        {
            // Retarget against rest transforms, never against the currently dancing pose.
            var target=choreographer.Model.Clone();target.ResetPose();target.UpdateWorld();cache[move.Id]=sampler=choreographer.Sampler(MotionLibrary.Retarget(move,target));
        }
        choreographer.Routine=(sampler,cue.Time,cue.Loop,cue.Weight);
    }
    private void CueEnsemble(double time)
    {
        PrepareCrew();var cue=Settings.MarshmallowMode&&crewSchedule!=null?Marshmallows.EnsembleCue(time,crewSchedule):null;Cue(director,cue);foreach(var b in backups)Cue(b.Director,cue);
    }
    private void UpdateCrew(double time,MusicFrame? frame)
    {
        if(crewSchedule==null||Analysis==null){foreach(var c in crew)c.Actor.Visible=false;CrewActivity="";return;}
        var obstacles=new List<CrewObstacle>{new(Actors[0].Position.X,Actors[0].Position.Z,.6)};foreach(var b in backups.Where(b=>b.Actor.Visible)){var p=Vector3.Transform(b.Actor.Position,b.Actor.Placement);obstacles.Add(new(p.X,p.Z,.55,true));}var poses=Marshmallows.Pose(time,crewSchedule,frame,obstacles.ToArray());var activity=crewSchedule.Windows.FirstOrDefault(w=>time>=w.Start&&time<w.End);CrewActivity=activity==null?"":activity.Label.Length>0?activity.Label:activity.Kind;
        foreach(var c in crew)
        {
            var pose=poses[c.Index];c.Actor.Visible=pose.Visible;if(!pose.Visible)continue;var settings=CrewSettings(c.Index);var local=Math.Max(0,time-Marshmallows.Crew[c.Index].Lag*crewSchedule.Period);Cue(c.Director,pose.Routine);c.Director.UpdateAnimated(local,AudioAnalysis.Sample(Analysis,local,Settings.Lookahead),settings);c.Actor.Position=c.Director.Position;c.Actor.Turn=c.Director.Facing;
            var size=(float)(pose.Height/2.5);var scale=new Vector3(size*(float)pose.Sx,size*(float)pose.Sy,size*(float)pose.Sz);var rotation=Quaternion.CreateFromYawPitchRoll((float)pose.Yaw,(float)pose.Pitch,(float)pose.Roll);var pivot=new Vector3(0,(float)pose.Pivot,0);var position=new Vector3((float)pose.X,(float)pose.Y,(float)pose.Z)+pivot-Vector3.Transform(pivot,rotation);c.Actor.Placement=Matrix4x4.CreateScale(scale)*Matrix4x4.CreateFromQuaternion(rotation)*Matrix4x4.CreateTranslation(position);
        }
    }
    private async Task SyncBackups()
    {
        var id=Settings.BackupDancers is "same" or "lead"?characterId:Settings.BackupDancers;var key=id+"/"+characterId;if(key==backupKey||director==null)return;backupKey=key;var version=Interlocked.Increment(ref backupGeneration);
        lock(Graphics.Gate){foreach(var b in backups){Actors.Remove(b.Actor);Graphics.Release(b.Actor.Model);}backups.Clear();adopted=null;}
        if(id=="off")return;var character=Workspace.Characters.FirstOrDefault(c=>c.Id==id);if(character==null)return;
        try
        {
            var motions=await library;var built=await Task.Run(()=>{var original=CharacterModel.Load(Workspace.ModelPath(character));return Enumerable.Range(0,2).Select(i=>{var model=i==0?original:original.Clone();model.ResetPose();model.UpdateWorld();var choreographer=Director(model,CharacterClips(motions,model),motions,i+1);return (Actor:new RenderActor{Model=model,Visible=false},Director:choreographer);}).ToArray();});
            lock(Graphics.Gate){if(lifetime.IsCancellationRequested||version!=backupGeneration)return;foreach(var b in built){Graphics.Prepare(b.Actor.Model);Actors.Add(b.Actor);backups.Add(b);}adopted=null;}Changed?.Invoke();
        }
        catch(Exception e){if(!lifetime.IsCancellationRequested&&version==backupGeneration)Error?.Invoke(e);}
    }
    private void UpdateBackups(double time)
    {
        var data=Analysis;if(director==null||data==null){foreach(var b in backups)b.Actor.Visible=false;return;}var drop=data.Cues.Where(c=>c.Type=="impact").ElementAtOrDefault(2);if(drop==null){foreach(var b in backups)b.Actor.Visible=false;return;}
        var period=60/data.Bpm;var cue=Ensemble.Cue(time,data.Live?time+3600:data.Duration,drop.Time,period);
        if(!ReferenceEquals(adopted,director.Sequence)){foreach(var b in backups)b.Director.Adopt(director.Sequence,data,Settings);adopted=director.Sequence;}
        for(var i=0;i<backups.Count;i++)
        {
            var b=backups[i];var delay=Settings.BackupStagger?(i+1)*2*period:0;var entrance=(time-drop.Time-delay)/period/1.5;b.Actor.Visible=entrance>0;if(!b.Actor.Visible)continue;var local=Math.Max(0,time-delay*(1-cue.Together));b.Director.UpdateAnimated(local,AudioAnalysis.Sample(data,local,Settings.Lookahead),Settings);b.Actor.Position=b.Director.Position;b.Actor.Turn=b.Director.Facing;
            var ease=1-Math.Pow(1-Math.Min(1,entrance),3);var sign=i==0?-1:1;var position=new Vector3((float)(sign*(5.5+(1.75-5.5)*ease)),0,-1.05f);var turn=(float)(-sign*.2*ease);
            if(cue.Finale>0){position=Vector3.Lerp(position,new(sign*1.05f,0,0),(float)cue.Finale);turn*=(float)(1-cue.Finale);}b.Actor.Placement=Matrix4x4.CreateRotationY(turn)*Matrix4x4.CreateTranslation(position);
        }
        if(cue.Finale>0&&backups.Count==2&&backups.All(b=>b.Actor.Visible)){Ensemble.Settle(Actors[0],cue.Finale);for(var i=0;i<backups.Count;i++){Ensemble.Settle(backups[i].Actor,cue.Finale);Ensemble.FinalePair(Actors[0],backups[i].Actor,i==0?-1:1,cue.Progress);}}
    }
    private void RenderLoop()
    {
        var watch=Stopwatch.StartNew();var report=watch.Elapsed.TotalSeconds;var frames=0;double next=0;
        try
        {
            while(!lifetime.IsCancellationRequested)
            {
                if(Exporting){Thread.Sleep(5);continue;}
                var now=watch.Elapsed.TotalMilliseconds;if(now<next){Thread.Sleep(Math.Max(1,(int)(next-now)));continue;}next=Math.Max(next+1000.0/60,now);
                var begin=watch.Elapsed.TotalMilliseconds;
                lock(Graphics.Gate)
                {
                    if(leader!=null)
                    {
                        Analysis=leader.Analysis;var replan=Analysis?.Live==true?followerVersion!=Analysis.Version||followerSession!=Analysis.Session:!ReferenceEquals(followerData,Analysis)||followerVersion!=(Analysis?.Version??-1);
                        if(replan){director?.Plan(Analysis,Settings);followerData=Analysis;followerVersion=Analysis?.Version??-1;followerSession=Analysis?.Session??-1;}
                        _=PrepareEnsembleAsync();
                    }
                    if(Live?.State is{} liveState)
                    {
                        Analysis=liveState.Analysis;if(liveVersion!=Analysis.Version||liveSession!=Analysis.Session){director?.Plan(Analysis,Settings);liveVersion=Analysis.Version;liveSession=Analysis.Session;}
                        Status=!liveState.Listening?"Listening · waiting for music":Analysis.Silent?"Listening · finding the beat":$"Live · {Analysis.Bpm:0.#} BPM · {Analysis.Drops.Count} drops";
                    }
                    var time=Time;var frame=Analysis==null?null:AudioAnalysis.Sample(Analysis,time,Settings.Lookahead);
                    if(Actors.Count>0&&director!=null)
                    {
                        CueEnsemble(time);
                        var state=director.UpdateAnimated(time,frame,Settings);Actors[0].Position=director.Position;Actors[0].Turn=director.Facing;MotionName=state.Move;
                        UpdateBackups(time);
                        UpdateCrew(time,frame);
                    }
                    foreach(var surface in surfaces)Graphics.Render(surface,Actors,Settings,time,frame,true,Analysis);
                    if(leader==null&&!IsLive&&Settings.Loop&&Audio.Duration>0&&!Audio.Playing&&Audio.Time>=Audio.Duration-.01){Audio.Seek(0);Audio.Play();}
                }
                FrameMilliseconds=watch.Elapsed.TotalMilliseconds-begin;frames++;
                if(watch.Elapsed.TotalSeconds-report>=1){Fps=frames/(watch.Elapsed.TotalSeconds-report);report=watch.Elapsed.TotalSeconds;frames=0;}
            }
        }
        catch(Exception e){Error?.Invoke(e);}
    }
    /// <summary>Reconstruct a complete show frame, including ensemble entrances and routines.</summary>
    public void RenderFrame(RenderSurface surface,AnalysisData data,double time,bool present=false)
    {
        lock(Graphics.Gate)
        {
            if(!ReferenceEquals(Analysis,data)){Analysis=data;director?.Plan(data,Settings);adopted=null;}
            var frame=AudioAnalysis.Sample(data,time,Settings.Lookahead);CueEnsemble(time);
            if(director!=null&&Actors.Count>0){director.UpdateAnimated(time,frame,Settings);Actors[0].Position=director.Position;Actors[0].Turn=director.Facing;UpdateBackups(time);UpdateCrew(time,frame);}
            Graphics.Render(surface,Actors,Settings,time,frame,present,data);
        }
    }
    public async Task ExportAsync(string destination,int width,int height,int fps,IProgress<double>? progress=null,CancellationToken cancellation=default)
    {
        using var linked=CancellationTokenSource.CreateLinkedTokenSource(cancellation,lifetime.Token);cancellation=linked.Token;
        if(Exporting)throw new InvalidOperationException("An export is already running.");if(IsLive||trackAnalysis==null||Audio.SourcePath==null)throw new InvalidOperationException("Load a track before exporting a video.");
        var restoreTime=Audio.Time;var resume=Audio.Playing;Audio.Pause();Exporting=true;Changed?.Invoke();
        try
        {
            await PrepareEnsembleAsync();
            await Task.Run(async()=>
            {
                using var exportSurface=new RenderSurface(Graphics);exportSurface.Resize(width,height,Settings.Quality);var buffer=new byte[width*height*4];var data=trackAnalysis;
                await VideoExport.EncodeAsync(destination,Audio.SourcePath,data.Duration,width,height,fps,Settings.Volume,(time)=>
                {
                    cancellation.ThrowIfCancellationRequested();lock(Graphics.Gate){RenderFrame(exportSurface,data,time);return Graphics.ReadPixels(exportSurface,buffer);}
                },progress,cancellation);
            },cancellation);
            Status="Video saved · "+Path.GetFileName(destination);
        }
        finally{Exporting=false;Audio.Seek(restoreTime);if(resume)Audio.Play();Changed?.Invoke();}
    }
    public void Dispose(){if(disposed)return;disposed=true;lifetime.Cancel();renderLoop.GetAwaiter().GetResult();Live?.Dispose();Audio.Dispose();lock(Graphics.Gate){foreach(var surface in surfaces)surface.Dispose();if(leader==null)Graphics.Dispose();else foreach(var actor in Actors)Graphics.Release(actor.Model);}}
}

