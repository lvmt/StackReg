using System;
using System.Diagnostics;
using System.IO;
using System.Reflection;
using System.Windows.Forms;

internal static class Launcher
{
    [STAThread]
    private static int Main()
    {
        string version = Assembly.GetExecutingAssembly().GetName().Version.ToString(3);
        string runtime = Path.Combine(AppDomain.CurrentDomain.BaseDirectory, "runtime-" + version);
        var start = new ProcessStartInfo(Path.Combine(runtime, "pythonw.exe"), "-B -m stackreg");
        start.WorkingDirectory = runtime;
        start.UseShellExecute = false;
        start.EnvironmentVariables["STACKREG_QT"] = "PySide6";
        start.EnvironmentVariables["QT_API"] = "pyside6";
        start.EnvironmentVariables.Remove("QT_PLUGIN_PATH");
        start.EnvironmentVariables.Remove("QT_QPA_PLATFORM_PLUGIN_PATH");
        try
        {
            Process.Start(start);
            return 0;
        }
        catch (System.ComponentModel.Win32Exception error)
        {
            MessageBox.Show(error.Message, "StackReg", MessageBoxButtons.OK, MessageBoxIcon.Error);
            return 1;
        }
    }
}
