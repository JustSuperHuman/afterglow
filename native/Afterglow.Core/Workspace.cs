using System.Reflection;
using System.Text.Json;

namespace Afterglow.Core;

public static class Json
{
    public static readonly JsonSerializerOptions Options = new() { PropertyNameCaseInsensitive = true, PropertyNamingPolicy = JsonNamingPolicy.CamelCase, WriteIndented = true, IncludeFields = true };
}

public sealed record Character
{
    public string Id { get; init; } = "";
    public string Name { get; init; } = "";
    public string Style { get; init; } = "";
    public string? File { get; init; }
    public string? Thumbnail { get; init; }
    public string? Source { get; init; }
    public string? Franchise { get; init; }
    public string? Url { get; init; }
    public string? Rights { get; init; }
    public string FileName => File ?? Id + ".glb";
    public override string ToString() => Name;
}
public sealed record MotionInfo
{
    public string Id { get; init; } = "";
    public string Label { get; init; } = "";
    public string Family { get; init; } = "";
    public double Energy { get; init; }
    public bool Upper { get; init; }
    public bool Routine { get; init; }
    public bool FullBody { get; init; }
    public string[]? Styles { get; init; }
    /// <summary>Captured takes: one clip count is exactly one beat, danced at <see cref="Tempo"/> BPM.</summary>
    public bool Counted { get; init; }
    public double Tempo { get; init; }
}
public sealed class Catalog
{
    public Character[] Characters { get; set; } = [];
    public DemoTrack[] DemoTracks { get; set; } = [];
    public MotionInfo[] Motions { get; set; } = [];
    public Dictionary<string, string[]> Palettes { get; set; } = [];
    public JsonElement[] Discoveries { get; set; } = [];
    public JsonElement[] Requested { get; set; } = [];
    public Dictionary<string,string[]> Pools {get;set;}=[];
    public Dictionary<string,int> DebutAct {get;set;}=[];
    public Dictionary<string,string> CombinationNames {get;set;}=[];
    public string[] ActNames {get;set;}=[];
    public Animation.Motif[] Motifs {get;set;}=[];
    public static Catalog Load()
    {
        using var stream = Assembly.GetExecutingAssembly().GetManifestResourceStream("Afterglow.Core.Data.catalog.json")!;
        return JsonSerializer.Deserialize<Catalog>(stream, Json.Options)!;
    }
}
public sealed record DemoTrack(string Id, string Name, string Label);
public sealed record MusicTrack(string Path, string Title)
{
    public string Format => System.IO.Path.GetExtension(Path).TrimStart('.').ToUpperInvariant();
}
public sealed class Workspace
{
    public string Assets { get; }
    public string UserData { get; }
    public string Music { get; }
    public Catalog Catalog { get; } = Catalog.Load();
    public Workspace(string? assets = null, string? userData = null)
    {
        Assets = assets ?? FindAssets();
        UserData = userData ?? Environment.GetEnvironmentVariable("AFTERGLOW_NATIVE_DATA") ?? Path.Combine(Environment.GetFolderPath(Environment.SpecialFolder.LocalApplicationData), "Afterglow.Native");
        Directory.CreateDirectory(UserData);
        Music = Path.Combine(Directory.GetParent(Path.GetFullPath(Assets))!.FullName, "MP3s");
        Directory.CreateDirectory(Music);
    }
    public IReadOnlyList<Character> Characters => Catalog.Characters.Where(c => System.IO.File.Exists(ModelPath(c))).Concat(ImportedCharacters()).ToArray();
    public string ModelPath(Character c) => Path.IsPathRooted(c.FileName) ? c.FileName : Path.Combine(Assets, "models", c.FileName);
    public string? ThumbnailPath(Character c)
    {
        var models = Path.Combine(Assets, "models");
        var thumbs = Path.Combine(models, "thumbs");
        var candidates = new List<string>();
        if (!string.IsNullOrWhiteSpace(c.Thumbnail))
        {
            candidates.Add(Path.Combine(thumbs, c.Thumbnail));
            candidates.Add(Path.Combine(models, c.Thumbnail));
        }
        foreach (var extension in new[] { ".png", ".jpg", ".jpeg" })
            candidates.Add(Path.Combine(thumbs, c.Id + extension));
        return candidates.FirstOrDefault(System.IO.File.Exists);
    }
    public string TrackTitle(string path) => Catalog.DemoTracks.FirstOrDefault(t =>
        string.Equals(t.Id, Path.GetFileNameWithoutExtension(path), StringComparison.OrdinalIgnoreCase))?.Name
        ?? Path.GetFileNameWithoutExtension(path);
    public MusicTrack[] MusicLibrary(IEnumerable<string> folders, string filter = "") => TracksIn(folders)
        .Select(path => new MusicTrack(path, TrackTitle(path)))
        .Where(track => track.Title.Contains(filter, StringComparison.CurrentCultureIgnoreCase)
            || Path.GetFileName(track.Path).Contains(filter, StringComparison.CurrentCultureIgnoreCase))
        .OrderBy(track => track.Title, StringComparer.CurrentCultureIgnoreCase).ToArray();
    public IEnumerable<string> Tracks => new[] { Music, Path.Combine(Assets, "audio") }.Where(Directory.Exists).SelectMany(p => Directory.EnumerateFiles(p)).Where(IsAudio).OrderBy(Path.GetFileName, StringComparer.CurrentCultureIgnoreCase);
    public string[] TracksIn(IEnumerable<string> folders)=>folders.Prepend(Music).Prepend(Path.Combine(Assets,"audio")).Distinct(StringComparer.OrdinalIgnoreCase).Where(Directory.Exists).SelectMany(folder=>{try{return Directory.GetFiles(folder).Where(IsAudio);}catch(IOException){return [];}catch(UnauthorizedAccessException){return [];}}).Distinct(StringComparer.OrdinalIgnoreCase).OrderBy(Path.GetFileName,StringComparer.CurrentCultureIgnoreCase).ToArray();
    public static bool IsAudio(string p) => new[] { ".mp3", ".m4a", ".wav", ".flac", ".ogg", ".aac", ".webm" }.Contains(Path.GetExtension(p).ToLowerInvariant());
    private IEnumerable<Character> ImportedCharacters()
    {
        var folder = Path.Combine(UserData, "models");
        return Directory.Exists(folder) ? Directory.EnumerateFiles(folder, "*.glb").Select(p => new Character { Id = "import-" + Path.GetFileNameWithoutExtension(p), Name = System.Text.RegularExpressions.Regex.Replace(Path.GetFileNameWithoutExtension(p),"-[a-f0-9]{8}$",""), File = p, Source = "Your imported character" }) : [];
    }
    private static string FindAssets()
    {
        var configured = Environment.GetEnvironmentVariable("AFTERGLOW_ASSETS");
        if (configured != null && Directory.Exists(configured)) return Path.GetFullPath(configured);
        for (var p = new DirectoryInfo(AppContext.BaseDirectory); p != null; p = p.Parent)
        {
            foreach (var suffix in new[] { "Assets", "assets/public" })
            {
                var candidate = Path.Combine(p.FullName, suffix);
                if (Directory.Exists(Path.Combine(candidate, "models"))) return candidate;
            }
        }
        throw new DirectoryNotFoundException("Afterglow's model library is missing. Place the Assets folder beside Afterglow.exe.");
    }
}

public sealed class StudioSettings
{
    public string Character { get; set; } = "spider-man-bnd";
    public string SecondCharacter { get; set; } = "arissa";
    public bool CustomMotions {get;set;}
    public HashSet<string> Favorites { get; set; } = [];
    public List<string> MusicFolders {get;set;}=[];
    public string Palette { get; set; } = "ultraviolet";
    public string Environment { get; set; } = "auto";
    public string Quality { get; set; } = "auto";
    public string Camera { get; set; } = "director";
    public string ColorMode { get; set; } = "phrase";
    public double ColorPace { get; set; } = .75;
    public double Intensity { get; set; } = .75;
    public double Bloom { get; set; } = .65;
    public double Effects { get; set; } = .85;
    public double ModelLighting { get; set; } = 1;
    public double Motion { get; set; } = 1;
    public double Lookahead { get; set; } = 8;
    public string DanceStyle { get; set; } = "cinematic";
    public string DancePace { get; set; } = "auto";
    public string MouthPose { get; set; } = "neutral";
    public double Fluidity { get; set; } = .85;
    public double Complexity { get; set; } = .8;
    public double JointSync { get; set; } = .7;
    public string BackupDancers { get; set; } = "off";
    public bool BackupStagger { get; set; } = true;
    public bool MarshmallowMode { get; set; }
    public string Finish { get; set; } = "auto";
    public double FinishStrength { get; set; } = 1;
    public bool FinishScan { get; set; } = true;
    public bool FinishFringe { get; set; } = true;
    public bool FinishTrack { get; set; } = true;
    public bool FinishGrain { get; set; } = true;
    public string RetroTempo { get; set; } = "beat";
    public double RetroPulse { get; set; } = 1;
    public double Volume { get; set; } = .7;
    public double VisualSync { get; set; }
    public bool LatencyCompensation { get; set; } = true;
    public bool Loop { get; set; }
    public bool Dancer { get; set; } = true;
    public bool Portal { get; set; } = true;
    public bool Geometry { get; set; } = true;
    public bool Atmosphere { get; set; } = true;
    public bool Foreground { get; set; } = true;
    public bool HandTrails { get; set; } = true;
    public bool StaggerEffects { get; set; } = true;
    public string OverlayPreset { get; set; } = "effects";
    public bool OverlayClean { get; set; }
    public string ControllerEdge { get; set; } = "right";
    public double ControllerOffset { get; set; } = .5;
    public string ControllerMonitor { get; set; } = "";
    public List<DesktopLayout> DesktopLayouts { get; set; } = [];
    public Dictionary<string, TrackEdits> Tracks { get; set; } = [];
}
public sealed class DesktopLayout
{
    public double X {get;set;}=.6;
    public double Y {get;set;}=.1;
    public double Width {get;set;}=.4;
    public double Height {get;set;}=.85;
}
public sealed class TrackEdits
{
    public double? Bpm { get; set; }
    public double? Offset { get; set; }
    public List<double> Add { get; set; } = [];
    public List<double> Remove { get; set; } = [];
}
public sealed class SettingsStore(string folder)
{
    private static readonly object WriteGate=new();
    private readonly string path = Path.Combine(folder, "settings.v1.json");
    public StudioSettings Load()
    {
        if (!File.Exists(path)) return new();
        try { return JsonSerializer.Deserialize<StudioSettings>(File.ReadAllText(path), Json.Options) ?? new(); }
        catch (JsonException) { File.Copy(path, path + ".corrupt-" + DateTime.UtcNow.Ticks); return new(); }
    }
    public void Save(StudioSettings settings)
    {
        lock(WriteGate)
        {
        Directory.CreateDirectory(folder);
        var temporary = path + ".tmp";
        File.WriteAllText(temporary, JsonSerializer.Serialize(settings, Json.Options));
        File.Move(temporary, path, true);
        }
    }
}
