using Microsoft.UI.Xaml;

namespace Afterglow.App;

public partial class App : Application
{
    private Window? window;
    public App()
    {
        InitializeComponent();
        UnhandledException += (_, e) => File.AppendAllText(Path.Combine(Path.GetTempPath(), "afterglow-native-error.log"), e.Exception + Environment.NewLine);
    }
    protected override void OnLaunched(LaunchActivatedEventArgs args)
    {
        window = new StudioWindow();
        window.Activate();
    }
}
