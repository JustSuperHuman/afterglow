using Afterglow.Core;
using Afterglow.Core.Audio;
using Microsoft.UI.Xaml;
using Microsoft.UI.Xaml.Controls;
using Microsoft.UI.Xaml.Media.Imaging;
using System.Runtime.InteropServices.WindowsRuntime;
using System.Text.Json;

namespace Afterglow.App;

public sealed partial class StudioWindow
{
    private static async Task<ContentDialogResult> ShowLibraryAsync(ContentDialog dialog, ListView list,
        TextBox search, Func<ContentDialog, ListView, TextBox, Task>? inspect)
    {
        var shown = dialog.ShowAsync();
        if (inspect == null) return await shown;
        try { await Task.Delay(350); await inspect(dialog, list, search); }
        finally { dialog.Hide(); await shown; }
        return ContentDialogResult.None;
    }

    private static async Task CaptureLibraryAsync(FrameworkElement element, string path)
    {
        element.UpdateLayout();
        var bitmap = new RenderTargetBitmap();
        await bitmap.RenderAsync(element);
        if (bitmap.PixelWidth == 0 || bitmap.PixelHeight == 0) throw new Exception("Library layout is empty.");
        var raw = Path.ChangeExtension(path, ".bgra");
        await File.WriteAllBytesAsync(raw, (await bitmap.GetPixelsAsync()).ToArray());
        await MediaTools.RunAsync(["-v", "error", "-y", "-f", "rawvideo", "-pixel_format", "bgra",
            "-video_size", $"{bitmap.PixelWidth}x{bitmap.PixelHeight}", "-i", raw, "-frames:v", "1", path]);
    }

    private async Task RunLibraryDiagnostics()
    {
        var folder = Environment.GetEnvironmentVariable("AFTERGLOW_DIAGNOSTICS")
            ?? Path.Combine(runtime.Workspace.UserData, "library-diagnostics");
        Directory.CreateDirectory(folder);
        try
        {
            string[] titles = [];
            var previews = 0;
            await MusicLibrary(async (dialog, list, search) =>
            {
                titles = list.Items.Cast<Grid>().Select(row => ((MusicTrack)row.Tag).Title).ToArray();
                if (!titles.Contains("Kesha - Blow (Cirkut Remix)")) throw new Exception("Kesha is missing.");
                if (!titles.Contains("Daddy Yankee — Gasolina (DJ XAN Remix)")) throw new Exception("Demo title was lost.");
                list.SelectedIndex = Array.IndexOf(titles, "Kesha - Blow (Cirkut Remix)");
                var selected = list.SelectedItem;
                await Task.Delay(2300); // Cover the automatic folder refresh.
                if (!ReferenceEquals(selected, list.SelectedItem)) throw new Exception("Refresh rebuilt the selected song.");
                if (!dialog.IsPrimaryButtonEnabled) throw new Exception("Selected track cannot be opened.");
                await CaptureLibraryAsync(dialog, Path.Combine(folder, "music-library.png"));
                search.Text = "Gasolina";
                await Task.Delay(150);
                await CaptureLibraryAsync(dialog, Path.Combine(folder, "music-search.png"));
                if (list.Items.Count != 1 || ((MusicTrack)((Grid)list.Items[0]).Tag).Title != "Daddy Yankee — Gasolina (DJ XAN Remix)")
                    throw new Exception($"Search did not match the demo's title: text={search.Text}, rows={string.Join(" | ",list.Items.Cast<Grid>().Select(row=>((MusicTrack)row.Tag).Title))}.");
                search.Text = "no song has this name";
                await Task.Delay(150);
                if (list.Items.Count != 0 || dialog.IsPrimaryButtonEnabled) throw new Exception("Empty search can open a stale song.");
            });
            await CharacterLibrary(async (dialog, list, search) =>
            {
                foreach (var row in list.Items.Cast<Grid>())
                {
                    var preview = row.Children.OfType<CharacterPreview>().Single();
                    await preview.Ready;
                    if (preview.Image.Source is not BitmapImage { PixelWidth: > 0, PixelHeight: > 0 })
                        throw new Exception($"Missing decoded preview for {((Character)row.Tag).Name}.");
                    previews++;
                }
                await CaptureLibraryAsync(dialog, Path.Combine(folder, "character-library.png"));
                search.Text = "Spider-Man";
                await Task.Delay(150);
                var selected = (Grid)list.Items.Single();
                await selected.Children.OfType<CharacterPreview>().Single().Ready;
                list.SelectedIndex = 0;
                await Task.Delay(150);
                await CaptureLibraryAsync(dialog, Path.Combine(folder, "spider-man-preview.png"));
            });
            var kesha = runtime.Workspace.MusicLibrary([]).Single(t => t.Title == "Kesha - Blow (Cirkut Remix)");
            await LoadTrack(kesha.Path);
            if (runtime.Audio.Duration < 240 || runtime.TrackName != kesha.Title) throw new Exception("Kesha did not load completely.");
            runtime.Audio.Volume = 0;
            runtime.Audio.Play();
            await Task.Delay(300);
            runtime.Audio.Pause();
            if (runtime.Audio.Time < .1) throw new Exception("Kesha playback did not advance.");
            var keshaDuration = runtime.Audio.Duration;
            await LoadTrack(runtime.Workspace.MusicLibrary([], "Gasolina").Single().Path);
            if (runtime.TrackName != "Daddy Yankee — Gasolina (DJ XAN Remix)") throw new Exception("Player reverted to the file ID.");
            await File.WriteAllTextAsync(Path.Combine(folder, "result.json"), JsonSerializer.Serialize(new
            {
                assets = runtime.Workspace.Assets, music = runtime.Workspace.Music, titles, decodedPreviews = previews,
                titleSearchPassed = true, stableSelectionPassed = true, emptySearchPassed = true,
                keshaDuration, mutedPlaybackPassed = true, playerTitle = runtime.TrackName
            }, Json.Options));
        }
        catch (Exception error) { await File.WriteAllTextAsync(Path.Combine(folder, "failure.txt"), error.ToString()); }
        finally { Close(); }
    }
}
