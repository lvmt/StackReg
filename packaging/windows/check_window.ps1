param([string]$InstallDir, [string]$RuntimeDir)
$ErrorActionPreference = 'Stop'
$target = Join-Path $RuntimeDir 'pythonw.exe'
$deadline = [DateTime]::UtcNow.AddMinutes(5)
Start-Process (Join-Path $InstallDir 'StackReg.exe') -WindowStyle Hidden
try {
    do {
        Start-Sleep -Milliseconds 300
        $app = Get-Process -Name pythonw -ErrorAction SilentlyContinue |
            Where-Object { $_.Path -eq $target }
        if ($app.MainWindowHandle -and $app.MainWindowTitle -like 'StackReg *' -and $app.Responding) {
            Write-Output "Opened installed window: $($app.MainWindowTitle)"
            if (-not $app.CloseMainWindow() -or -not $app.WaitForExit(30000)) {
                throw 'The installed window did not close normally.'
            }
            exit 0
        }
    } while ([DateTime]::UtcNow -lt $deadline)
    throw 'The installed launcher did not open a responsive StackReg window.'
} finally {
    Get-Process -Name pythonw -ErrorAction SilentlyContinue |
        Where-Object { $_.Path -eq $target } | Stop-Process -Force
}
