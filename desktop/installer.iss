; Inno Setup script: iscc desktop\installer.iss  (after the PyInstaller build)
#define AppVersion GetEnv("ULTIIVS_VERSION")
#if AppVersion == ""
  #define AppVersion "1.0.0"
#endif

[Setup]
AppId={{6B1C2E8A-4F5D-4C1B-9E3A-ULTIIVS00001}
AppName=ULTIIVS Interpreter
AppVersion={#AppVersion}
AppPublisher=ULTIIVS
DefaultDirName={localappdata}\Programs\ULTIIVS Interpreter
DefaultGroupName=ULTIIVS Interpreter
PrivilegesRequired=lowest
OutputDir=..\dist
OutputBaseFilename=ULTIIVS-Interpreter-Setup-{#AppVersion}
SetupIconFile=ultiivs.ico
UninstallDisplayIcon={app}\ULTIIVS.exe
Compression=lzma2/max
SolidCompression=yes
ArchitecturesAllowed=x64compatible
ArchitecturesInstallIn64BitMode=x64compatible
WizardStyle=modern

[Tasks]
Name: "desktopicon"; Description: "{cm:CreateDesktopIcon}"; GroupDescription: "{cm:AdditionalIcons}"

[Files]
Source: "..\dist\ULTIIVS\*"; DestDir: "{app}"; Flags: ignoreversion recursesubdirs createallsubdirs

[Icons]
Name: "{group}\ULTIIVS Interpreter"; Filename: "{app}\ULTIIVS.exe"
Name: "{group}\{cm:UninstallProgram,ULTIIVS Interpreter}"; Filename: "{uninstallexe}"
Name: "{userdesktop}\ULTIIVS Interpreter"; Filename: "{app}\ULTIIVS.exe"; Tasks: desktopicon

[Run]
Filename: "{app}\ULTIIVS.exe"; Description: "{cm:LaunchProgram,ULTIIVS Interpreter}"; Flags: nowait postinstall skipifsilent
