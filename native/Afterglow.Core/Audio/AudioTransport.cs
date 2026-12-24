using System.Diagnostics;
using NAudio.Wave;
using NAudio.Wave.SampleProviders;

namespace Afterglow.Core.Audio;

public static class MediaTools
{
    public static string FFmpeg => Find("ffmpeg.exe");
    private static string Find(string file)
    {
        foreach(var folder in new[]{Path.Combine(AppContext.BaseDirectory,"tools"),AppContext.BaseDirectory}.Concat((Environment.GetEnvironmentVariable("PATH")??"").Split(Path.PathSeparator)))
        {var path=Path.Combine(folder,file);if(File.Exists(path))return path;}
        throw new FileNotFoundException("The audio and video components are missing. Restore the tools folder beside Afterglow.exe.");
    }
    public static async Task RunAsync(IEnumerable<string> arguments,CancellationToken cancellation=default)
    {
        var info=new ProcessStartInfo(FFmpeg){UseShellExecute=false,CreateNoWindow=true,RedirectStandardError=true,RedirectStandardOutput=true};foreach(var arg in arguments)info.ArgumentList.Add(arg);
        using var process=Process.Start(info)??throw new IOException("The media converter could not start.");
        using var registration=cancellation.Register(()=>{try{if(!process.HasExited)process.Kill(true);}catch(InvalidOperationException){}});
        var error=process.StandardError.ReadToEndAsync(cancellation);var output=process.StandardOutput.ReadToEndAsync(cancellation);
        await process.WaitForExitAsync(cancellation);await output;var detail=await error;
        if(process.ExitCode!=0)throw new IOException("The media file could not be processed. "+detail[^Math.Min(1600,detail.Length)..]);
    }
    public static async Task<float[]> AnalysisSamples(string input,CancellationToken cancellation=default)
    {
        var info=new ProcessStartInfo(FFmpeg){UseShellExecute=false,CreateNoWindow=true,RedirectStandardOutput=true,RedirectStandardError=true};
        foreach(var arg in new[]{"-v","error","-i",input,"-t","1201","-vn","-ac","1","-ar","11025","-f","f32le","pipe:1"})info.ArgumentList.Add(arg);
        using var process=Process.Start(info)!;using var registration=cancellation.Register(()=>{try{if(!process.HasExited)process.Kill(true);}catch(InvalidOperationException){}});
        var error=process.StandardError.ReadToEndAsync(cancellation);using var memory=new MemoryStream();await process.StandardOutput.BaseStream.CopyToAsync(memory,cancellation);await process.WaitForExitAsync(cancellation);
        if(process.ExitCode!=0)throw new IOException("Audio decoding failed. "+await error);await error;
        var samples=new float[memory.Length/4];Buffer.BlockCopy(memory.GetBuffer(),0,samples,0,(int)memory.Length);if(samples.Length>1200*11025)throw new InvalidDataException("Choose a track under 20 minutes.");if(samples.Length<5512)throw new InvalidDataException("Choose a track at least half a second long.");return samples;
    }
}
public sealed class AudioTransport:IDisposable
{
    private readonly object loadGate=new();
    private int loadGeneration;
    private bool disposed;
    private WasapiOut? output;
    private WaveFileReader? reader;
    private VolumeSampleProvider? volume;
    private string? temporary;
    private readonly Stopwatch elapsed=new();
    private double offset;
    private float gain=.7f;
    public string? SourcePath {get;private set;}
    public bool Playing=>output?.PlaybackState==PlaybackState.Playing;
    public double Duration=>reader?.TotalTime.TotalSeconds??0;
    public double Time=>Math.Min(Duration,offset+(Playing?elapsed.Elapsed.TotalSeconds:0));
    public double Latency=>.04;
    public float Volume{get=>gain;set{gain=Math.Clamp(value,0,1);if(volume!=null)volume.Volume=gain;}}
    public bool Loop {get;set;}
    public event Action? Ended;
    public async Task<float[]> LoadAsync(string path,IProgress<double>? progress=null,CancellationToken cancellation=default,bool initializeOutput=true)
    {
        ObjectDisposedException.ThrowIf(disposed,this);var version=Interlocked.Increment(ref loadGeneration);
        var file=new FileInfo(path);if(file.Length>250L*1024*1024)throw new InvalidDataException("Choose an audio file under 250 MB.");
        var samples=await MediaTools.AnalysisSamples(path,cancellation);progress?.Report(.1);
        var decoded=Path.Combine(Path.GetTempPath(),"afterglow-"+Guid.NewGuid().ToString("N")+".wav");
        try
        {
            await MediaTools.RunAsync(["-v","error","-y","-i",path,"-vn","-ac","2","-ar","48000","-c:a","pcm_f32le",decoded],cancellation);
            lock(loadGate)
            {
            cancellation.ThrowIfCancellationRequested();if(disposed||version!=loadGeneration)throw new OperationCanceledException("Audio load was superseded.");Unload();temporary=decoded;SourcePath=path;
            reader=new WaveFileReader(decoded);volume=new VolumeSampleProvider(reader.ToSampleProvider()){Volume=gain};
            // Offline video export needs decoded audio and timing, but must not
            // depend on a Windows playback endpoint (e.g. a disconnected RDP session).
            if(initializeOutput){output=new WasapiOut(NAudio.CoreAudioApi.AudioClientShareMode.Shared,true,40);output.Init(volume);output.PlaybackStopped+=OnStopped;}
            offset=0;elapsed.Reset();return samples;
            }
        }
        catch
        {
            // A failed output-device initialization can leave the decoded WAV
            // open. Release this load's resources before deleting its file, and
            // preserve the original error instead of masking it with a file lock.
            lock(loadGate)
            {
                if(temporary==decoded)
                {
                    try{output?.Dispose();}catch{}output=null;
                    reader?.Dispose();reader=null;volume=null;temporary=null;SourcePath=null;
                }
            }
            try{if(File.Exists(decoded))File.Delete(decoded);}catch(IOException){}
            throw;
        }
    }
    private void OnStopped(object? sender,StoppedEventArgs args)
    {
        if(reader==null||reader.Position<reader.Length)return;offset=Duration;elapsed.Stop();Ended?.Invoke();
    }
    public void Play(){if(reader==null||output==null||Playing)return;if(Time>=Duration-.01){reader.Position=0;offset=0;}elapsed.Restart();output.Play();}
    public void Pause(){if(!Playing)return;offset=Time;output!.Pause();elapsed.Reset();}
    public void Seek(double seconds){if(reader==null)return;var was=Playing;Pause();offset=Math.Clamp(seconds,0,Duration);reader.CurrentTime=TimeSpan.FromSeconds(offset);if(was)Play();}
    public double HeardTime(double delay,bool compensate)=>Playing?Math.Max(0,Time-(compensate?Latency:0)-delay):Time;
    private void Unload(){if(output!=null){output.PlaybackStopped-=OnStopped;output.Stop();output.Dispose();output=null;}reader?.Dispose();reader=null;if(temporary!=null){File.Delete(temporary);temporary=null;}}
    public void Dispose(){lock(loadGate){disposed=true;Interlocked.Increment(ref loadGeneration);Unload();}}
}
