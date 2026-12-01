[Setup]
AppId={{8EDDC9EF-7F85-4E43-B2B2-2529AC0AEE50}
AppName=StackReg
AppVersion={#AppVersion}
DefaultDirName={localappdata}\Programs\StackReg
DefaultGroupName=StackReg
PrivilegesRequired=lowest
ArchitecturesAllowed=x64compatible
ArchitecturesInstallIn64BitMode=x64compatible
MinVersion=10.0
OutputDir={#Output}
OutputBaseFilename=StackReg-{#AppVersion}-Windows-x64-Setup
SetupIconFile={#Stage}\StackReg.ico
UninstallDisplayIcon={app}\StackReg.exe
Compression=lzma2/fast
SolidCompression=yes
WizardStyle=modern
DisableProgramGroupPage=yes

[Tasks]
Name: desktopicon; Description: "{cm:CreateDesktopIcon}"; GroupDescription: "{cm:AdditionalIcons}"; Flags: unchecked

[Files]
Source: "{#Stage}\*"; DestDir: "{app}"; Flags: ignoreversion recursesubdirs createallsubdirs

[Icons]
Name: "{group}\StackReg"; Filename: "{app}\StackReg.exe"
Name: "{autodesktop}\StackReg"; Filename: "{app}\StackReg.exe"; Tasks: desktopicon

[Run]
Filename: "{app}\StackReg.exe"; Description: "{cm:LaunchProgram,StackReg}"; Flags: nowait postinstall skipifsilent
