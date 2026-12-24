using System.Numerics;
using System.Text.Json;
using Afterglow.Core;
using Afterglow.Core.Animation;
using Afterglow.Core.Audio;
using Afterglow.Core.Models;
using Afterglow.Rendering;

internal static class ColorRigDiagnostics
{
    public static async Task Run(string label)
    {
        var workspace = new Workspace();
        var library = new MotionLibrary(Path.Combine(workspace.Assets, "motions", "library.json.gz"));
        var folder = Path.GetFullPath("artifacts/color-rig-" + label);
        Directory.CreateDirectory(folder);
        using var engine = new GraphicsEngine();
        using var surface = new RenderSurface(engine, true);
        surface.Resize(1000, 1000, "high");
        var settings = new StudioSettings { Camera="locked", OverlayPreset="dancer", Quality="high", Bloom=0, Effects=0, HandTrails=false,
            Portal=false, Geometry=false, Foreground=false, Atmosphere=false, Finish="off" };
        var reports = new List<object>();
        foreach(var id in new[]{"mr-color","ms-color"}.Where(id=>Environment.GetEnvironmentVariable("AFTERGLOW_CHECK_CHARACTER") is not{} selected||selected==id))
        {
            var model = CharacterModel.Load(Environment.GetEnvironmentVariable("AFTERGLOW_CHECK_MODELS") is{} modelFolder
                ? Path.Combine(modelFolder,id+".glb") : workspace.ModelPath(workspace.Characters.Single(c=>c.Id==id)));
            var clips = library.Retarget(model);
            engine.Prepare(model);
            Vector3 Point(string key) => Vector3.Transform(model.Nodes[model.Rig[key]].World.Translation, model.Transform(default));
            float Angle(Vector3 a, Vector3 b) => MathF.Acos(Math.Clamp(Vector3.Dot(Vector3.Normalize(a), Vector3.Normalize(b)),-1,1))*180/MathF.PI;
            object Hands() => new[]{"left","right"}.Select(side=>new{
                side, wristBend=Angle(Point(side+"hand")-Point(side+"forearm"),Point(side+"handmiddle1")-Point(side+"hand")),
                palmNormal=Vector3.Normalize(Vector3.Cross(Point(side+"handmiddle1")-Point(side+"hand"),Point(side+"handindex1")-Point(side+"handpinky1"))),
                fingers=new[]{"index","middle","ring","pinky"}.Select(finger=>new{finger,
                    curl=Angle(Point(side+"hand"+finger+"2")-Point(side+"hand"+finger+"1"),Point(side+"hand"+finger+"3")-Point(side+"hand"+finger+"2"))}).ToArray()
            }).ToArray();
            var poses = new List<object>();
            foreach(var (pose, time) in new[]{("bind",0d),("raised",0d),("dance",3.5),("dance",7d),("wave",1d),("calm",.7),("overhead",1.3)})
            {
                Vector3 offset = default; float facing = 0;
                model.ResetPose();model.UpdateWorld();
                if(pose=="dance")
                {
                    var director = new Choreographer(model, clips, workspace.Catalog.Motions);
                    director.Plan(null,settings);director.UpdateAnimated(time,null,settings);
                    offset=director.Position;facing=director.Facing;
                }
                if(pose=="wave"){clips[4].Apply(model,time/clips[4].Cycle);model.UpdateWorld();}
                if(pose=="calm"){clips[19].Apply(model,time/clips[19].Cycle);model.UpdateWorld();}
                if(pose=="overhead"){clips[40].Apply(model,time/clips[40].Cycle);model.UpdateWorld();}
                if(pose=="raised")foreach(var (side,sign) in new[]{("left",1),("right",-1)})
                {
                    var arm=model.Nodes[model.Rig[side+"arm"]];
                    var rotation=Quaternion.CreateFromAxisAngle(Vector3.UnitZ,sign*55*MathF.PI/180)*MotionLibrary.Rotation(arm.World);
                    arm.Rotation=Quaternion.Inverse(MotionLibrary.Rotation(model.Nodes[arm.Parent].World))*rotation;
                    model.UpdateWorld();
                }
                poses.Add(new{pose,time,hands=Hands(),offset,feet=new[]{"left","right"}.Select(side=>new{side,ankle=Point(side+"foot"),toe=Point(side+"toebase")}).ToArray()});
                foreach(var (part, zoom) in new[]{("body",1f),("lefthand",10f),("righthand",10f),("leftarm",3.2f),("leftarm-oblique",3.2f),("leftfoot",7f)})
                {
                    var target=part=="body"?new Vector3(0,1.3f,-.2f):Point(part.StartsWith("leftarm")?"leftarm":part);
                    if(part.StartsWith("leftarm"))target=Vector3.Lerp(Point("leftarm"),Point("lefthand"),.5f);
                    var rotation=Matrix4x4.Identity;
                    if(part=="leftarm-oblique")rotation=Matrix4x4.CreateRotationY(MathF.PI/3);
                    if(part.EndsWith("hand"))
                    {
                        var side=part[..^4];var along=Vector3.Normalize(Point(side+"handmiddle1")-Point(side+"hand"));
                        var across=Point(side+"handindex1")-Point(side+"handpinky1");across=Vector3.Normalize(across-along*Vector3.Dot(across,along));
                        var normal=Vector3.Normalize(Vector3.Cross(along,across));
                        rotation=new(along.X,across.X,normal.X,0,along.Y,across.Y,normal.Y,0,along.Z,across.Z,normal.Z,0,0,0,0,1);
                        target=(Point(side+"hand")+Point(side+"handmiddle3"))*.5f;
                    }
                    var placement=part=="body"?Matrix4x4.Identity:Matrix4x4.CreateTranslation(-target)*rotation*Matrix4x4.CreateScale(zoom)*Matrix4x4.CreateTranslation(0,1.3f,-.2f);
                    engine.Render(surface,[new(){Model=model,Position=part=="body"?offset:default,Turn=part=="body"?facing:0,Placement=placement}],settings,time,null,false);
                    var raw=Path.Combine(folder,$"{id}-{pose}-{time:F1}-{part}.bgra");
                    File.WriteAllBytes(raw,engine.ReadPixels(surface));
                    await MediaTools.RunAsync(["-v","error","-y","-f","rawvideo","-pixel_format","bgra","-video_size","1000x1000","-i",raw,"-frames:v","1",Path.ChangeExtension(raw,".png")]);
                }
            }
            reports.Add(new{id,poses});
            engine.Release(model);
        }
        File.WriteAllText(Path.Combine(folder,"measurements.json"),JsonSerializer.Serialize(reports,Json.Options));
        Console.WriteLine("Wrote Color rig diagnostics: "+folder);
    }
}
