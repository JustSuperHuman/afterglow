using System.Diagnostics;
using Afterglow.Core.Audio;

namespace Afterglow.Rendering;

public static class VideoExport
{
    /// <summary>Offline rendering uses exact frame times and the original audio file.</summary>
    public static async Task EncodeAsync(string destination,string audio,double duration,int width,int height,int fps,double volume,Func<double,byte[]> render,IProgress<double>? progress=null,CancellationToken cancellation=default)
    {
        if(width%2!=0||height%2!=0||fps is <1 or >120)throw new ArgumentOutOfRangeException(nameof(width));
        var extension=Path.GetExtension(destination).ToLowerInvariant();if(extension is not (".mp4" or ".webm"))throw new ArgumentException("Choose MP4 or WebM.",nameof(destination));
        var temporary=Path.Combine(Path.GetDirectoryName(Path.GetFullPath(destination))!,".afterglow-"+Guid.NewGuid().ToString("N")+extension);var webm=extension==".webm";
        var info=new ProcessStartInfo(MediaTools.FFmpeg){UseShellExecute=false,CreateNoWindow=true,RedirectStandardInput=true,RedirectStandardError=true};
        var args=new List<string>{"-hide_banner","-loglevel","error","-y","-f","rawvideo","-pixel_format","bgra","-video_size",$"{width}x{height}","-framerate",fps.ToString(),"-i","pipe:0","-i",audio,"-map","0:v:0","-map","1:a:0","-t",duration.ToString("R",System.Globalization.CultureInfo.InvariantCulture),"-af","volume="+volume.ToString("R",System.Globalization.CultureInfo.InvariantCulture)};
        args.AddRange(webm?["-c:v","libvpx-vp9","-deadline","realtime","-cpu-used","4","-b:v","16M","-c:a","libopus","-b:a","192k"]:["-c:v","libx264","-preset","veryfast","-crf","19","-c:a","aac","-b:a","192k","-movflags","+faststart"]);args.AddRange(["-pix_fmt","yuv420p","-shortest",temporary]);foreach(var arg in args)info.ArgumentList.Add(arg);
        try
        {
            using var process=Process.Start(info)??throw new IOException("The video encoder could not start.");using var registration=cancellation.Register(()=>{try{if(!process.HasExited)process.Kill(true);}catch(InvalidOperationException){}});var errors=process.StandardError.ReadToEndAsync();var frames=(int)Math.Ceiling(duration*fps);
            try{for(var i=0;i<frames;i++){cancellation.ThrowIfCancellationRequested();var bytes=render(i/(double)fps);await process.StandardInput.BaseStream.WriteAsync(bytes,cancellation);if(i%Math.Max(1,fps/2)==0)progress?.Report(i/(double)frames);}process.StandardInput.Close();await process.WaitForExitAsync(cancellation);}
            catch(Exception original){try{if(!process.HasExited)process.Kill(true);}catch(InvalidOperationException){}if(cancellation.IsCancellationRequested)throw new OperationCanceledException(cancellation);var detail=await errors;throw new IOException("Video export failed. "+detail[^Math.Min(1600,detail.Length)..],original);}
            var error=await errors;if(process.ExitCode!=0)throw new IOException("Video export failed. "+error[^Math.Min(1600,error.Length)..]);cancellation.ThrowIfCancellationRequested();File.Move(temporary,destination,true);progress?.Report(1);
        }
        finally{if(File.Exists(temporary))File.Delete(temporary);}
    }
}
