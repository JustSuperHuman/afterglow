using System.Reflection;
using System.Text.Json;
using Afterglow.Core;
using Afterglow.Core.Music;
using Afterglow.Core.Models;
using Afterglow.Core.Animation;
if(args.Contains("--faces")) { await FacialChecks.Run(); return; }
if(args.Contains("--viewer")) { ViewerChecks.Run(); return; }
if(args.Contains("--color-rig")) { await ColorRigDiagnostics.Run(args.Last()); return; }
if(args.Contains("--color-surface")) { await ColorSurfaceReview.Run(args.Last()); return; }
if(args.Contains("--color-arm-volume")) { ColorArmVolumeChecks.Run(); return; }
if(args.Contains("--color-dancers")) { await ColorDancerChecks.Run(); return; }
if(args.Contains("--color-direct")) { ColorSamples.Direct(args[^3], args[^2], args[^1]); return; }
if(args.Contains("--color-cycles")) { ColorSamples.Cycles(args[^3], args[^2], int.Parse(args[^1]), args.Contains("--subdivide") ? 4 : 1); return; }
if(args.Contains("--color-samples")) { ColorSamples.Write(args.Last(), args.Contains("--validation")); return; }
if(args.Contains("--color-movement")) { ColorMovement.Render(args); return; }
if(args.Contains("--color-comparison")) { ColorComparison.Render(args.Last(), args.Contains("--preview")); return; }
if(args.Contains("--library"))
{
    var workspace=new Workspace();
    var tracks=workspace.MusicLibrary([]);
    foreach(var title in new[]{"Kesha - Blow (Cirkut Remix)","Star Monster - Crazy Brain","TVBOO — Something 4 Ur Mind","Daddy Yankee — Gasolina (DJ XAN Remix)","Ian Asher — Take Me (To The Moon)"})
        if(tracks.Count(t=>t.Title==title)!=1)throw new Exception($"Missing or duplicated library track: {title}");
    if(workspace.MusicLibrary([],"gasolina").Single().Title!="Daddy Yankee — Gasolina (DJ XAN Remix)")throw new Exception("Search only matches file IDs.");
    if(workspace.MusicLibrary([workspace.Music,workspace.Music.ToUpperInvariant()]).Length!=tracks.Length)throw new Exception("Repeated folders duplicate songs.");
    if(workspace.TrackTitle("Some Artist - My New Song.flac")!="Some Artist - My New Song")throw new Exception("User track filename fallback changed.");
    foreach(var character in workspace.Characters)if(workspace.ThumbnailPath(character)==null)throw new Exception($"Missing thumbnail for {character.Name}");
    if(workspace.ThumbnailPath(new Character{Id="unrecognized-import"})!=null)throw new Exception("Unknown import should use its preview placeholder.");
    Console.WriteLine($"PASS library: {tracks.Length} named tracks including Kesha, title search, folder deduplication, {workspace.Characters.Count} thumbnail paths; assets={workspace.Assets}");return;
}
if(args.Contains("--transport-offline"))
{
    var folder=Path.GetFullPath("artifacts/transport-offline");Directory.CreateDirectory(folder);
    var path=Path.Combine(folder,"tone.wav");
    await Afterglow.Core.Audio.MediaTools.RunAsync(["-v","error","-y","-f","lavfi","-i","sine=frequency=440:duration=2",path]);
    using(var transport=new Afterglow.Core.Audio.AudioTransport())
    {
        for(var i=0;i<2;i++)
        {
            var decoded=await transport.LoadAsync(path,initializeOutput:false);
            if(decoded.Length!=22050||Math.Abs(transport.Duration-2)>.001||transport.SourcePath!=path)throw new Exception("Offline decode changed source audio or duration.");
            transport.Seek(1.25);transport.Play();
            if(transport.Playing||Math.Abs(transport.Time-1.25)>.001)throw new Exception("Offline audio tried to play or lost seek position.");
        }
    }
    Console.WriteLine("PASS offline transport: real decode, duration, seeking, repeat load and disposal without a playback endpoint");return;
}
if(args.Contains("--transport"))
{
    var folder=Path.GetFullPath("artifacts/transport");Directory.CreateDirectory(folder);var path=Path.Combine(folder,"tone.wav");await Afterglow.Core.Audio.MediaTools.RunAsync(["-v","error","-y","-f","lavfi","-i","sine=frequency=440:duration=2",path]);using var transport=new Afterglow.Core.Audio.AudioTransport();transport.Volume=0;var decoded=await transport.LoadAsync(path);if(decoded.Length!=22050||Math.Abs(transport.Duration-2)>.001)throw new Exception("Decoded duration changed");transport.Play();await Task.Delay(160);if(!transport.Playing||transport.Time<.1)throw new Exception("WASAPI playback did not advance");transport.Pause();var at=transport.Time;await Task.Delay(80);if(transport.Time!=at)throw new Exception("Paused time advanced");transport.Seek(1.25);if(Math.Abs(transport.Time-1.25)>.001)throw new Exception("Seek was not applied");transport.Play();await Task.Delay(100);transport.Pause();if(transport.Time<1.3)throw new Exception("Playback did not resume after seek");Console.WriteLine("PASS transport: FFmpeg decode, WASAPI output, play/pause, seek and resume (muted)");return;
}
if(args.Contains("--imports"))
{
    var workspace=new Workspace();var folder=Path.GetFullPath("artifacts/imports");Directory.CreateDirectory(folder);foreach(var name in new[]{"silly-dancing","samba","hiphop"})
    {
        var path=await ContentImporter.ConvertAsync(Path.Combine(workspace.Assets,"models",name+".fbx"),folder);var moves=ContentImporter.ReadMotions(path);if(moves.Length==0)throw new Exception("FBX animation was lost.");var model=CharacterModel.Load(Path.Combine(workspace.Assets,"models","chibi-dance.glb"));var clips=new MotionLibrary(moves).Retarget(model);foreach(var clip in clips){clip.Apply(model,.33);model.UpdateWorld();if(model.Nodes.Any(n=>!float.IsFinite(n.Rotation.W)))throw new Exception("Imported motion is not finite");}var saved=Path.Combine(folder,name+".json.gz");new MotionLibrary(moves).Save(saved);if(new MotionLibrary(saved).Entries.Length!=moves.Length)throw new Exception("Imported motion did not persist");Console.WriteLine($"PASS FBX {name}: {moves.Length} animations converted, retargeted and persisted");
    }
    var original=CharacterModel.Load(Path.Combine(workspace.Assets,"models","chibi-dance.glb"));if(original.Animations.Length==0)throw new Exception("Embedded original animations were lost");var custom=new MotionLibrary(Path.Combine(folder,"samba.json.gz"));var director=new Choreographer(original,custom.Retarget(original),[]);director.Plan(null,new());director.Update(5,null,new());if(original.Nodes.Any(n=>!float.IsFinite(n.Rotation.W)))throw new Exception("Custom choreography is not finite");Console.WriteLine($"PASS embedded clips: {original.Animations.Length}; imported single-clip choreography");return;
}
if(args.Contains("--effects"))
{
    var data=new AnalysisData{Bpm=120,Duration=30,Cues=[new(){Time=10,Type="impact",Strength=1}],Phrases=[new(){Start=0,End=30,Kind="drop",Energy=1}]};var settings=new StudioSettings{Quality="balanced",Portal=false,Geometry=false,Atmosphere=false,HandTrails=false};var frame=new MusicFrame{Energy=.7,Impact=.65};var release=ShowLighting.Sample(data,frame,settings,11,false);if(Math.Abs(release.Release-MathEx.Smooth(2.0/3))>1e-10)throw new Exception("Drop release does not last six beats");
    using var engine=new Afterglow.Rendering.GraphicsEngine();using var surface=new Afterglow.Rendering.RenderSurface(engine,true);surface.Resize(960,540,"balanced");Directory.CreateDirectory("artifacts/effects");long full=0,soft=0;
    foreach(var preset in new[]{"effects","soft","dancer"})
    {
        settings.OverlayPreset=preset;engine.Render(surface,[],settings,10.5,frame,false,data);var pixels=engine.ReadPixels(surface);var coverage=pixels.Where((_,i)=>i%4==3).Sum(v=>(long)v);if(preset=="effects")full=coverage;if(preset=="soft")soft=coverage;if(preset=="dancer"&&coverage!=0)throw new Exception("Dancer-only overlay contains residual bloom");
        for(var i=0;i<pixels.Length;i+=4)if(pixels[i]>pixels[i+3]+1||pixels[i+1]>pixels[i+3]+1||pixels[i+2]>pixels[i+3]+1)throw new Exception("Overlay is not premultiplied correctly");var raw=$"artifacts/effects/{preset}.bgra";File.WriteAllBytes(raw,pixels);await Afterglow.Core.Audio.MediaTools.RunAsync(["-v","error","-y","-f","rawvideo","-pixel_format","bgra","-video_size","960x540","-i",raw,"-frames:v","1",Path.ChangeExtension(raw,".png")]);
    }
    if(full<10000||soft>=full||soft==0)throw new Exception($"Effect intensity was lost: full={full}, soft={soft}");settings.Bloom=0;settings.OverlayPreset="effects";engine.Render(surface,[],settings,10.5,frame,false,data);if(engine.ReadPixels(surface).All(b=>b==0))throw new Exception("Disabling bloom removed all effects");Console.WriteLine($"PASS effects: six-beat release, transparent glow, full/soft/dancer presets ({full}/{soft}/0 coverage), bloom disabled");return;
}
if(args.Contains("--dock"))
{
    var count=0;foreach(var work in new[]{new DockRect(0,0,1920,1040),new DockRect(-2560,-600,2560,1440),new DockRect(3840,0,1080,1880)})foreach(var scale in new[]{1d,1.25,1.5,2})foreach(var expanded in new[]{true,false})foreach(var edge in EdgeDock.Edges)foreach(var offset in new[]{0d,.25,.5,.9,1})
    {
        var rect=EdgeDock.Place(work,edge,offset,expanded,scale);if(rect.X<work.X||rect.Y<work.Y||rect.X+rect.Width>work.X+work.Width||rect.Y+rect.Height>work.Y+work.Height)throw new Exception("Controller left the work area.");
        if(edge=="left"&&rect.X!=work.X||edge=="top"&&rect.Y!=work.Y||edge=="right"&&rect.X+rect.Width!=work.X+work.Width||edge=="bottom"&&rect.Y+rect.Height!=work.Y+work.Height)throw new Exception("Controller is not flush with its docked edge.");count++;
    }
    Console.WriteLine($"PASS docking: {count} layouts across four edges, 100–200% DPI, negative origins and portrait monitors");return;
}
if(args.Contains("--ensemble"))
{
    var folder=Path.GetFullPath("artifacts/ensemble");Directory.CreateDirectory(folder);using var runtime=new Afterglow.Rendering.StudioRuntime(new Workspace(userData:Path.Combine(folder,"profile")));var failures=new List<Exception>();runtime.Error+=e=>failures.Add(e);runtime.Settings.Quality="balanced";runtime.Settings.BackupDancers="same";runtime.Settings.MarshmallowMode=true;await runtime.LoadCharacterAsync(runtime.Workspace.Characters.Single(c=>c.Id=="chibi-idle"));await runtime.PrepareEnsembleAsync();if(failures.Count>0)throw new AggregateException(failures);
    using var fixture=JsonDocument.Parse(File.ReadAllText("artifacts/fixtures/show.json"));var data=fixture.RootElement.GetProperty("data").Deserialize<AnalysisData>(Json.Options)!;var samples=(int)(data.Duration/data.Dt)+1;data.Energy=Enumerable.Repeat(.65f,samples).ToArray();data.Bass=Enumerable.Repeat(.6f,samples).ToArray();data.Treble=Enumerable.Repeat(.45f,samples).ToArray();
    using var surface=new Afterglow.Rendering.RenderSurface(runtime.Graphics);surface.Resize(960,540,"balanced");var times=new SortedSet<double>{29,31.5,109,110.5,111.25,114,418.5};foreach(var window in fixture.RootElement.GetProperty("windows").EnumerateArray().GroupBy(w=>w.GetProperty("kind").GetString()).Select(g=>g.First()))times.Add((window.GetProperty("start").GetDouble()+window.GetProperty("end").GetDouble())/2);
    var maxVisible=0;foreach(var time in times)
    {
        byte[] pixels;int visible;lock(runtime.Graphics.Gate){runtime.RenderFrame(surface,data,time);visible=runtime.Actors.Count(a=>a.Visible);maxVisible=Math.Max(maxVisible,visible);foreach(var actor in runtime.Actors){if(actor.Model.Nodes.Any(n=>!float.IsFinite(n.World.M41)||!float.IsFinite(n.World.M42)||!float.IsFinite(n.Rotation.W)))throw new Exception($"Non-finite ensemble pose at {time}");}if(time<30&&visible!=1)throw new Exception("Crew entered before its cue");pixels=runtime.Graphics.ReadPixels(surface);}
        var raw=Path.Combine(folder,$"show-{time:F2}.bgra");File.WriteAllBytes(raw,pixels);await Afterglow.Core.Audio.MediaTools.RunAsync(["-v","error","-y","-f","rawvideo","-pixel_format","bgra","-video_size","960x540","-i",raw,"-frames:v","1",Path.ChangeExtension(raw,".png")]);Console.WriteLine($"PASS ensemble {time:F2}s: {visible} visible actors, {runtime.CrewActivity}");
    }
    if(runtime.Actors.Count!=10||maxVisible<6)throw new Exception($"Incomplete ensemble: {runtime.Actors.Count} loaded, {maxVisible} visible");
    runtime.Settings.MarshmallowMode=false;runtime.Settings.BackupDancers="off";await runtime.PrepareEnsembleAsync();if(runtime.Actors.Count!=1)throw new Exception("Ensemble resources were not removed when disabled");Console.WriteLine("PASS ensemble: lead + two backups + seven marshmallows, all gag families, finale, and disable cleanup");return;
}
if(args.Contains("--import-api"))
{
    foreach(var t in new[]{typeof(SharpGLTF.Schema2.AnimationChannel),typeof(SharpGLTF.Schema2.MaterialChannel),typeof(Assimp.AssimpContext),typeof(Assimp.PostProcessSteps)}){Console.WriteLine(t);foreach(var m in t.GetMembers().Where(m=>m.Name.Contains("Sampler")||m.Name.Contains("Import")||m.Name.Contains("Export")||m.Name.Contains("Embed")||m.Name.Contains("Value")||m.Name.Contains("Name")))Console.WriteLine(m);}return;
}
if(args.Contains("--export"))
{
    Directory.CreateDirectory("artifacts/export");await Afterglow.Core.Audio.MediaTools.RunAsync(["-v","error","-y","-f","lavfi","-i","sine=frequency=440:duration=2","artifacts/export/tone.wav"]);using var engine=new Afterglow.Rendering.GraphicsEngine();using var surface=new Afterglow.Rendering.RenderSurface(engine);surface.Resize(640,360,"balanced");var workspace=new Workspace();var model=CharacterModel.Load(Path.Combine(workspace.Assets,"models","chibi-dance.glb"));engine.Prepare(model);var settings=new StudioSettings{Quality="balanced"};var pixels=new byte[640*360*4];var rendered=0;
    byte[] Frame(double t){engine.Render(surface,[new(){Model=model}],settings,t,null,false);rendered++;return engine.ReadPixels(surface,pixels);}
    foreach(var extension in new[]{"mp4","webm"}){rendered=0;await Afterglow.Rendering.VideoExport.EncodeAsync($"artifacts/export/show.{extension}","artifacts/export/tone.wav",2,640,360,12,.7,Frame);if(rendered!=24)throw new Exception("Export dropped frames");Console.WriteLine($"PASS {extension}: {rendered} frames rendered with original audio");}
    using var cancel=new CancellationTokenSource();cancel.CancelAfter(100);try{await Afterglow.Rendering.VideoExport.EncodeAsync("artifacts/export/cancelled.mp4","artifacts/export/tone.wav",30,640,360,60,.7,Frame,null,cancel.Token);throw new Exception("Export ignored cancellation");}catch(OperationCanceledException){if(File.Exists("artifacts/export/cancelled.mp4")||Directory.GetFiles("artifacts/export",".afterglow-*").Length>0)throw new Exception("Cancelled export left a partial file");Console.WriteLine("PASS cancellation: no partial file remains");}return;
}
if(args.Contains("--show"))
{
    var workspace=new Workspace();var moves=new MotionLibrary(Path.Combine(workspace.Assets,"motions","group.json.gz"));using var doc=JsonDocument.Parse(File.ReadAllText("artifacts/fixtures/show.json"));var root=doc.RootElement;var data=root.GetProperty("data").Deserialize<AnalysisData>(Json.Options)!;var schedule=Marshmallows.Schedule(data,[0,1,2,3,4,5,6],moves.Entries);var show=new ShowScore(data);double time=0;
    void Near(double a,double b,double tolerance,string label){if(!double.IsFinite(a)||Math.Abs(a-b)>tolerance)throw new Exception($"Show at {time:F3}: {label}: {a} versus {b}");}
    Near(schedule.Windows.Count,root.GetProperty("windows").GetArrayLength(),0,"gag count");for(var i=0;i<schedule.Windows.Count;i++){var actual=schedule.Windows[i];var expected=root.GetProperty("windows")[i];if(actual.Kind!=expected.GetProperty("kind").GetString()||!actual.Cast.SequenceEqual(expected.GetProperty("cast").EnumerateArray().Select(v=>v.GetInt32())))throw new Exception($"Crew schedule differs at gag {i}");Near(actual.Start,expected.GetProperty("start").GetDouble(),1e-8,"gag start");}
    var count=0;foreach(var f in root.GetProperty("frames").EnumerateArray())
    {
        time=f.GetProperty("time").GetDouble();var poses=Marshmallows.Pose(time,schedule,new(){Beat=.2,BeatPosition=time/(60/data.Bpm)},[new(0,0,.6),new(-1.75,-1.05,.55,true),new(1.75,-1.05,.55,true)]);
        for(var i=0;i<poses.Length;i++){var p=poses[i];var e=f.GetProperty("poses")[i];if(p.Visible!=e.GetProperty("visible").GetBoolean())throw new Exception($"Crew visibility differs {time} {i}");foreach(var field in typeof(CrewPose).GetFields().Where(x=>x.FieldType==typeof(double)))Near((double)field.GetValue(p)!,e.GetProperty(char.ToLowerInvariant(field.Name[0])+field.Name[1..]).GetDouble(),.00001,$"crew {i} {field.Name}");if(p.Routine!=null){var r=e.GetProperty("routine");if(p.Routine.Id!=r.GetProperty("id").GetString())throw new Exception("Routine differs");Near(p.Routine.Time,r.GetProperty("time").GetDouble(),.00001,"routine time");Near(p.Routine.Weight,r.GetProperty("weight").GetDouble(),.00001,"routine blend");}}
        var scene=show.Sample(time,"auto");var se=f.GetProperty("show");Near(scene.World,se.GetProperty("world").GetDouble(),0,"world");Near(scene.Previous,se.GetProperty("previous").GetDouble(),0,"previous world");Near(scene.Mix,se.GetProperty("mix").GetDouble(),1e-8,"crossfade");Near(scene.Active.Length,se.GetProperty("active").GetArrayLength(),0,"active effects");count++;
    }
    Console.WriteLine($"PASS show: {count} checkpoints, {schedule.Windows.Count} gags, all crew placements/routine timing and world transitions match");return;
}
if(args.Contains("--capture"))
{
    var inputs=Afterglow.Core.Audio.LiveInput.Inputs();Console.WriteLine($"WASAPI: {inputs.Count} available sources");using var input=new Afterglow.Core.Audio.LiveInput(inputs[0]);await Task.Delay(3000);if(input.Failure!=null)throw input.Failure;if(input.State==null)throw new Exception("Capture did not publish a state");Console.WriteLine($"PASS WASAPI loopback: active, {input.State.Analysis.Energy.Length} analyzed frames, listening={input.State.Listening}");return;
}
if(args.Contains("--live"))
{
    foreach(var file in Directory.GetFiles("artifacts/fixtures","*.f32"))
    {
        var bytes=File.ReadAllBytes(file);var samples=new float[bytes.Length/4];Buffer.BlockCopy(bytes,0,samples,0,bytes.Length);using var doc=JsonDocument.Parse(File.ReadAllText(Path.ChangeExtension(file,"live.json")));var live=new LiveAnalyzer();var offset=0;var checkpoints=0;var watch=System.Diagnostics.Stopwatch.StartNew();
        void Near(double a,double b,double tolerance,string label){if(!double.IsFinite(a)||Math.Abs(a-b)>tolerance)throw new Exception($"{Path.GetFileName(file)} at {live.Time:F2}s: {label}: {a} versus {b}");}
        foreach(var expected in doc.RootElement.GetProperty("checkpoints").EnumerateArray())
        {
            var end=expected.GetProperty("samples").GetInt32();while(offset<end){var n=Math.Min(110,end-offset);live.Push(samples.AsSpan(offset,n));offset+=n;}var data=live.Snapshot();
            Near(data.Bpm,expected.GetProperty("bpm").GetDouble(),.02,"BPM");Near(data.Offset,expected.GetProperty("offset").GetDouble(),.005,"phase");Near(data.Session,expected.GetProperty("session").GetDouble(),0,"session");Near(data.Drops.Count,expected.GetProperty("drops").GetArrayLength(),0,"drop count");Near(data.Builds.Count,expected.GetProperty("builds").GetArrayLength(),0,"build count");
            for(var i=0;i<data.Drops.Count;i++){var e=expected.GetProperty("drops")[i];Near(data.Drops[i].Time,e.GetProperty("time").GetDouble(),.03,"drop time");if(data.Drops[i].Pending==e.GetProperty("confirmed").GetBoolean())throw new Exception("Drop confirmation differs");}
            var actual=AudioAnalysis.Sample(data,Math.Max(0,live.Time-.1));var frame=expected.GetProperty("frame");Near(actual.Energy,frame.GetProperty("energy").GetDouble(),.0001,"energy");Near(actual.BeatPosition,frame.GetProperty("beatPosition").GetDouble(),.03,"dance clock");checkpoints++;
        }
        Console.WriteLine($"PASS live {Path.GetFileName(file)}: {checkpoints} checkpoints, {live.DropCount} drops, {watch.Elapsed.TotalSeconds:F2}s");
    }
    return;
}
if(args.Contains("--choreography"))
{
    var workspace=new Workspace();var library=new MotionLibrary(Path.Combine(workspace.Assets,"motions","library.json.gz"));
    var model=CharacterModel.Load(Path.Combine(workspace.Assets,"models","chibi-dance.glb"));var clips=library.Retarget(model);var watch=System.Diagnostics.Stopwatch.StartNew();
    var director=new Afterglow.Core.Animation.Choreographer(model,clips,workspace.Catalog.Motions);
    var bytes=File.ReadAllBytes("artifacts/fixtures/festival-128.f32");var samples=new float[bytes.Length/4];Buffer.BlockCopy(bytes,0,samples,0,bytes.Length);var data=AudioAnalysis.Analyze(samples);var settings=new StudioSettings();director.Plan(data,settings);
    var first=Array.Empty<System.Numerics.Quaternion>();
    foreach(var time in new[]{40d,80,15,120,40})
    {
        director.Update(time,AudioAnalysis.Sample(data,time),settings);var rotations=model.Nodes.Select(n=>n.Rotation).ToArray();if(rotations.Any(q=>!float.IsFinite(q.W)))throw new Exception("Non-finite pose");
        if(time==40&&first.Length==0)first=rotations;else if(time==40&&rotations.Where((q,i)=>Math.Abs(System.Numerics.Quaternion.Dot(q,first[i]))<.999999).Any())throw new Exception("Seeking changed the reconstructed pose");
    }
    Console.WriteLine($"PASS choreography: {director.Sequence.Count} segments, {director.Sequence.Count(s=>s.Routine)} full routines; deterministic seeking; prepared in {watch.Elapsed.TotalSeconds:F2}s");
    return;
}
if(args.Contains("--counted"))
{
    // The native planner must reserve the same routine windows as the original for every layout in the
    // fixture (node export-counted-fixtures.mjs): same take, span, exact rate and resumed phrase.
    var workspace=new Workspace();var library=new MotionLibrary(Path.Combine(workspace.Assets,"motions","library.json.gz"));
    var model=CharacterModel.Load(Path.Combine(workspace.Assets,"models","chibi-dance.glb"));var director=new Afterglow.Core.Animation.Choreographer(model,library.Retarget(model),workspace.Catalog.Motions);
    using var doc=JsonDocument.Parse(File.ReadAllText("artifacts/fixtures/counted.json"));var root=doc.RootElement;
    foreach(var beat in root.GetProperty("beats").EnumerateObject()){var profile=director.Profiles.First(p=>p.Info.Id==beat.Name);if(profile.Beats!=beat.Value.GetDouble())throw new Exception($"{beat.Name}: native counts {profile.Beats}, original {beat.Value.GetDouble()}");}
    int windows=0,counted=0,resumed=0;
    foreach(var layout in root.GetProperty("layouts").EnumerateArray())
    {
        var data=new AnalysisData{Bpm=layout.GetProperty("bpm").GetDouble(),Offset=0,Duration=layout.GetProperty("duration").GetDouble(),
            Phrases=layout.GetProperty("phrases").EnumerateArray().Select(p=>new Phrase{Start=p.GetProperty("start").GetDouble(),End=p.GetProperty("end").GetDouble(),Kind=p.GetProperty("kind").GetString()!,Energy=p.GetProperty("energy").GetDouble(),Pace=p.GetProperty("pace").GetDouble()}).ToList(),
            Cues=layout.GetProperty("drops").EnumerateArray().Select(t=>new Cue{Time=t.GetDouble(),Type="impact"}).ToList()};
        var settings=new StudioSettings{DanceStyle=layout.GetProperty("style").GetString()!,DancePace=layout.GetProperty("pace").GetString()!};
        var label=$"{layout.GetProperty("name").GetString()} / {settings.DanceStyle} / {settings.DancePace}";
        var actual=Afterglow.Core.Animation.Choreography.Arrange(data,director.Profiles,settings).Where(s=>s.Routine).ToArray();var expected=layout.GetProperty("routines").EnumerateArray().ToArray();
        if(actual.Length!=expected.Length)throw new Exception($"{label}: {actual.Length} routine windows, original {expected.Length}");
        for(var i=0;i<actual.Length;i++)
        {
            var a=actual[i];var e=expected[i];var info=director.Profiles[a.Motion].Info;
            if(info.Id!=e.GetProperty("id").GetString()||Math.Abs(a.StartBeat-e.GetProperty("startBeat").GetDouble())>1e-9||Math.Abs(a.EndBeat-e.GetProperty("endBeat").GetDouble())>1e-9||Math.Abs(a.Rate-e.GetProperty("rate").GetDouble())>1e-9||Math.Abs(a.Phase-e.GetProperty("phase").GetDouble())>1e-9)
                throw new Exception($"{label}: window {i} is {info.Id} {a.StartBeat}-{a.EndBeat} rate {a.Rate} phase {a.Phase}, original {e}");
            windows++;if(info.Counted){counted++;if(a.Phase>0)resumed++;if(a.Rate is not (.5 or 1 or 2))throw new Exception($"{label}: {info.Id} drifts off the beat at rate {a.Rate}");}
        }
    }
    Console.WriteLine($"PASS counted: {windows} routine windows match the original planner; {counted} captured takes on exact rates, {resumed} resumed by phrase");
    return;
}
if(args.Contains("--analysis"))
{
    var folder=Path.GetFullPath("artifacts/fixtures");
    foreach(var file in Directory.GetFiles(folder,"*.f32"))
    {
        var bytes=File.ReadAllBytes(file);var samples=new float[bytes.Length/4];Buffer.BlockCopy(bytes,0,samples,0,bytes.Length);
        var watch=System.Diagnostics.Stopwatch.StartNew();var actual=AudioAnalysis.Analyze(samples);
        using var doc=JsonDocument.Parse(File.ReadAllText(Path.ChangeExtension(file,"json")));var expected=doc.RootElement;
        void Near(double a,double b,double tolerance,string label){if(Math.Abs(a-b)>tolerance)throw new Exception($"{Path.GetFileName(file)}: {label}: {a} versus {b}");}
        Near(actual.Bpm,expected.GetProperty("bpm").GetDouble(),.051,"tempo");Near(actual.Offset,expected.GetProperty("offset").GetDouble(),.024,"beat phase");
        var drops=expected.GetProperty("drops");Near(actual.Drops.Count,drops.GetArrayLength(),0,"drop count");
        for(var i=0;i<actual.Drops.Count;i++)Near(actual.Drops[i].Beat,drops[i].GetProperty("beat").GetDouble(),0,"drop beat");
        foreach(var f in expected.GetProperty("frames").EnumerateArray())
        {
            var frame=AudioAnalysis.Sample(actual,f.GetProperty("time").GetDouble());
            Near(frame.Energy,f.GetProperty("energy").GetDouble(),.0001,"energy");Near(frame.Bass,f.GetProperty("bass").GetDouble(),.0001,"bass");Near(frame.BeatPosition,f.GetProperty("beatPosition").GetDouble(),.05,"dance clock");
        }
        Console.WriteLine($"PASS {Path.GetFileName(file)}: {actual.Bpm:F2} BPM, {actual.Drops.Count} drops, {watch.Elapsed.TotalSeconds:F2}s");
    }
    return;
}
if(args.Contains("--models"))
{
    var workspace=new Workspace();var library=new MotionLibrary(Path.Combine(workspace.Assets,"motions","library.json.gz"));
    foreach(var character in workspace.Characters)
    {
        var model=CharacterModel.Load(workspace.ModelPath(character));var clips=library.Retarget(model);
        foreach(var clip in clips){model.ResetPose();clip.Apply(model,.31);model.UpdateWorld();if(model.Nodes.Any(n=>!float.IsFinite(n.World.M41)||!float.IsFinite(n.Rotation.W)))throw new Exception("Non-finite pose: "+character.Name);}
        Console.WriteLine($"PASS {character.Name}: {model.Primitives.Length} meshes, {model.Rig.Count} joints, {clips.Length} motions");
    }
    return;
}
if(args.Contains("--gpu"))
{
    using var engine=new Afterglow.Rendering.GraphicsEngine();
    Console.WriteLine("Native Direct3D: "+engine.AdapterName);
    using var surface=new Afterglow.Rendering.RenderSurface(engine);surface.Resize(800,600,"high");
    var workspace=new Afterglow.Core.Workspace();
    var model=Afterglow.Core.Models.CharacterModel.Load(Path.Combine(workspace.Assets,"models","chibi-dance.glb"));
    engine.Prepare(model);
    Console.WriteLine($"Normalization: {model.Min} to {model.Max}; scale={model.Scale}");
    var posedMin=new System.Numerics.Vector3(float.PositiveInfinity);var posedMax=new System.Numerics.Vector3(float.NegativeInfinity);
    foreach(var p in model.Primitives)foreach(var v in p.Vertices){var pos=p.Joints.Length==0?System.Numerics.Vector3.Transform(v.Position,model.Nodes[p.Node].World):System.Numerics.Vector3.Transform(v.Position,p.InverseBind[(int)v.Joints.X]*model.Nodes[p.Joints[(int)v.Joints.X]].World)*v.Weights.X+System.Numerics.Vector3.Transform(v.Position,p.InverseBind[(int)v.Joints.Y]*model.Nodes[p.Joints[(int)v.Joints.Y]].World)*v.Weights.Y+System.Numerics.Vector3.Transform(v.Position,p.InverseBind[(int)v.Joints.Z]*model.Nodes[p.Joints[(int)v.Joints.Z]].World)*v.Weights.Z+System.Numerics.Vector3.Transform(v.Position,p.InverseBind[(int)v.Joints.W]*model.Nodes[p.Joints[(int)v.Joints.W]].World)*v.Weights.W;pos=System.Numerics.Vector3.Transform(pos,model.Transform(default));posedMin=System.Numerics.Vector3.Min(posedMin,pos);posedMax=System.Numerics.Vector3.Max(posedMax,pos);}Console.WriteLine($"Skinned bounds: {posedMin} to {posedMax}");
    var library=new MotionLibrary(Path.Combine(workspace.Assets,"motions","library.json.gz"));var director=new Afterglow.Core.Animation.Choreographer(model,library.Retarget(model),workspace.Catalog.Motions);director.Plan(null,new());director.Update(8,null,new());
    engine.Render(surface,[new(){Model=model,Position=director.Position,Turn=director.Facing}],new(),8,null,false);
    var pixels=engine.ReadPixels(surface);if(pixels.Where((_,i)=>i%4<3).Max()<50)throw new Exception("Renderer produced no visible content");Directory.CreateDirectory("artifacts/render");File.WriteAllBytes("artifacts/render/chibi.bgra",pixels);
    await Afterglow.Core.Audio.MediaTools.RunAsync(["-v","error","-y","-f","rawvideo","-pixel_format","bgra","-video_size","800x600","-i","artifacts/render/chibi.bgra","-frames:v","1","artifacts/render/chibi.png"]);
    Console.WriteLine($"Rendered {model.Primitives.Length} meshes / {model.Rig.Count} bones");
    return;
}
if(args.Contains("--api"))
{
    Type[] types = [typeof(SharpGLTF.Schema2.Skin), typeof(SharpGLTF.Schema2.MaterialChannel), typeof(SharpGLTF.Schema2.Node), typeof(Vortice.Direct3D11.D3D11), typeof(Vortice.D3DCompiler.Compiler), typeof(Vortice.DirectComposition.DComp), typeof(Vortice.Direct3D11.ID3D11Device)];
    foreach(var t in types) { Console.WriteLine(t.FullName); foreach(var m in t.GetMembers(BindingFlags.Public|BindingFlags.Instance|BindingFlags.Static|BindingFlags.DeclaredOnly).Where(m=>m.Name.Contains("Joint")||m.Name.Contains("Texture")||m.Name.Contains("Parameter")||m.Name.Contains("Curve")||m.Name.Contains("Compile")||m.Name.Contains("CreateDevice")||m.Name.Contains("CreateBuffer"))) Console.WriteLine(m); }
    return;
}
Console.WriteLine("Afterglow native verification");
