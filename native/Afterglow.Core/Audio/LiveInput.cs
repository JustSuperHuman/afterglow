using System.Buffers.Binary;
using System.Diagnostics;
using System.Threading.Channels;
using Afterglow.Core.Music;
using NAudio.CoreAudioApi;
using NAudio.Wave;

namespace Afterglow.Core.Audio;

public sealed record AudioInput(string Id,string Name,bool SystemAudio);
public sealed record LiveState(AnalysisData Analysis,double Time,bool Listening,long Timestamp);

/// <summary>WASAPI capture and a dedicated causal analyzer. Capture never waits for analysis.</summary>
public sealed class LiveInput:IDisposable
{
    private readonly WasapiCapture capture;
    private readonly MMDevice device;
    private readonly Channel<(byte[]? Bytes,Action<LiveAnalyzer>? Command)> queue=Channel.CreateBounded<(byte[]?,Action<LiveAnalyzer>?)>(new BoundedChannelOptions(128){SingleReader=true,SingleWriter=false});
    private readonly Task worker;
    private readonly CancellationTokenSource lifetime=new();
    private LiveState? state;
    private int stopped;
    public LiveState? State=>Volatile.Read(ref state);
    public AudioInput Input {get;}
    public Exception? Failure {get;private set;}
    public double Time=>State is{} s?s.Time+Math.Min(.1,Stopwatch.GetElapsedTime(s.Timestamp).TotalSeconds):0;
    public event Action<Exception>? Error;
    public static IReadOnlyList<AudioInput> Inputs()
    {
        using var enumerator=new MMDeviceEnumerator();var list=new List<AudioInput>{new("system","System audio · default speakers",true)};
        foreach(var flow in new[]{DataFlow.Render,DataFlow.Capture})foreach(var device in enumerator.EnumerateAudioEndPoints(flow,DeviceState.Active)){using(device)list.Add(new(device.ID,device.FriendlyName+(flow==DataFlow.Render?" · system audio":" · input"),flow==DataFlow.Render));}
        return list;
    }
    public LiveInput(AudioInput input)
    {
        Input=input;using var enumerator=new MMDeviceEnumerator();device=input.Id=="system"?enumerator.GetDefaultAudioEndpoint(DataFlow.Render,Role.Multimedia):enumerator.GetDevice(input.Id);
        capture=input.SystemAudio?new WasapiLoopbackCapture(device):new WasapiCapture(device);
        capture.DataAvailable+=OnData;capture.RecordingStopped+=OnStopped;worker=Task.Run(Process);try{capture.StartRecording();}catch{Dispose();throw;}
    }
    private void OnData(object? sender,WaveInEventArgs args)
    {
        if(stopped!=0)return;var packet=args.Buffer.AsSpan(0,args.BytesRecorded).ToArray();if(!queue.Writer.TryWrite((packet,null)))Fail(new IOException("Live audio processing fell behind. Restart Live audio or choose a lighter render quality."));
    }
    private void OnStopped(object? sender,StoppedEventArgs args){if(stopped==0&&args.Exception!=null)Fail(args.Exception);}
    private void Fail(Exception error){Failure=error;Error?.Invoke(error);}
    public void MarkDrop(double at)=>Command(a=>a.MarkDrop(at));
    public void UnmarkDrop()=>Command(a=>a.UnmarkDrop());
    public void NewSong()=>Command(a=>a.Reset());
    private void Command(Action<LiveAnalyzer> command){if(!queue.Writer.TryWrite((null,command)))Fail(new IOException("Live audio is busy. Try again in a moment."));}
    private async Task Process()
    {
        try
        {
            var analyzer=new LiveAnalyzer();var format=capture.WaveFormat;var converter=new LiveResampler(format.SampleRate);var floats=format.Encoding==WaveFormatEncoding.IeeeFloat||format is WaveFormatExtensible e&&e.SubFormat==new Guid("00000003-0000-0010-8000-00aa00389b71");
            var bytesPerSample=format.BitsPerSample/8;var last=0d;var watch=Stopwatch.StartNew();var quiet=watch.Elapsed.TotalSeconds;
            while(!lifetime.IsCancellationRequested)
            {
                // WASAPI loopback may stop delivering packets when no application plays.
                // Feed silence against the capture clock so paused music settles naturally.
                while(queue.Reader.TryRead(out var item))
                {
                    if(item.Command!=null){item.Command(analyzer);Publish();continue;}
                    var bytes=item.Bytes!;var mono=new float[bytes.Length/format.BlockAlign];for(var f=0;f<mono.Length;f++)
                    {
                        double sum=0;for(var c=0;c<format.Channels;c++){var at=f*format.BlockAlign+c*bytesPerSample;sum+=floats?BitConverter.ToSingle(bytes,at):format.BitsPerSample switch{16=>BinaryPrimitives.ReadInt16LittleEndian(bytes.AsSpan(at))/32768d,24=>((bytes[at]|bytes[at+1]<<8|bytes[at+2]<<16)<<8>>8)/8388608d,32=>BinaryPrimitives.ReadInt32LittleEndian(bytes.AsSpan(at))/2147483648d,8=>(bytes[at]-128)/128d,_=>throw new NotSupportedException("This audio device uses an unsupported sample format.")};}mono[f]=(float)(sum/format.Channels);
                    }
                    analyzer.Push(converter.Convert(mono));quiet=watch.Elapsed.TotalSeconds;
                }
                var now=watch.Elapsed.TotalSeconds;if(now-quiet>.1){analyzer.Push(new float[(int)((now-quiet)*LiveAnalyzer.Rate)]);quiet=now;}
                if(now-last>=.05){Publish();last=now;}await Task.Delay(8,lifetime.Token);
            }
            void Publish()=>Volatile.Write(ref state,new(analyzer.Snapshot(),analyzer.Time,analyzer.Listening,Stopwatch.GetTimestamp()));
        }
        catch(OperationCanceledException) when(lifetime.IsCancellationRequested){}
        catch(Exception e){Fail(e);}
    }
    public void Dispose()
    {
        if(Interlocked.Exchange(ref stopped,1)!=0)return;capture.DataAvailable-=OnData;capture.RecordingStopped-=OnStopped;capture.StopRecording();lifetime.Cancel();queue.Writer.TryComplete();worker.GetAwaiter().GetResult();capture.Dispose();device.Dispose();lifetime.Dispose();
    }
}

/// <summary>The original capture filter, with chunk-independent state.</summary>
public sealed class LiveResampler(int sampleRate)
{
    private readonly double step=sampleRate/(double)LiveAnalyzer.Rate,alpha=1-Math.Exp(-2*Math.PI*4200/sampleRate);
    private readonly float[] poles=new float[4];private double phase,previous;
    public float[] Convert(ReadOnlySpan<float> mono)
    {
        var output=new float[(int)Math.Ceiling(mono.Length/step)+2];var count=0;
        foreach(var sample in mono){double s=sample;for(var p=0;p<4;p++){poles[p]=(float)(poles[p]+(s-poles[p])*alpha);s=poles[p];}phase++;while(phase>=step){phase-=step;output[count++]=(float)(previous+(s-previous)*(1-phase));}previous=s;}
        return output.AsSpan(0,count).ToArray();
    }
}
