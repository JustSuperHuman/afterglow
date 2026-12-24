using Afterglow.Core;
using Microsoft.UI.Xaml;
using Microsoft.UI.Xaml.Controls;
using Microsoft.UI.Xaml.Media;
using Microsoft.UI.Xaml.Media.Imaging;
using Microsoft.UI.Xaml.Automation;

namespace Afterglow.App;

internal sealed class CharacterPreview : Grid
{
    private readonly SymbolIcon placeholder = new(Symbol.Contact) { Opacity = .4 };
    public Image Image { get; } = new() { Stretch = Stretch.Uniform };
    public Task Ready { get; }

    public CharacterPreview(Workspace workspace, Character character)
    {
        Width = 76; Height = 88;
        Background = new SolidColorBrush(Windows.UI.Color.FromArgb(255, 32, 28, 45));
        CornerRadius = new CornerRadius(10);
        Children.Add(placeholder);
        Children.Add(Image);
        AutomationProperties.SetName(this, character.Name + " preview");
        Ready = LoadAsync(workspace.ThumbnailPath(character));
    }

    private async Task LoadAsync(string? path)
    {
        if (path == null) return;
        try
        {
            // Portable assets are external files, so decode from a stream instead
            // of passing a file:// URI to WinUI's package image resolver.
            var file = await Windows.Storage.StorageFile.GetFileFromPathAsync(path);
            using var stream = await file.OpenReadAsync();
            var bitmap = new BitmapImage { DecodePixelHeight = 176 };
            await bitmap.SetSourceAsync(stream);
            Image.Source = bitmap;
            placeholder.Visibility = Visibility.Collapsed;
        }
        catch (Exception error) when (error is IOException or UnauthorizedAccessException or System.Runtime.InteropServices.COMException)
        {
            ToolTipService.SetToolTip(this, "Preview unavailable");
        }
    }
}
