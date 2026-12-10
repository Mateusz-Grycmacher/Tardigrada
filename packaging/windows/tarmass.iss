; Inno Setup 6 script of TarMass. Build (repository root, after PyInstaller produced dist\TarMass):
;   ISCC /DAppVersion=<version> packaging\windows\tarmass.iss
; Output: dist\TarMass-Setup-<version>.exe. packaging\windows\build.ps1 runs all the steps.

#ifndef AppVersion
  #error AppVersion is required: ISCC /DAppVersion=<version>
#endif

#define AppName "TarMass"
#define Root AddBackslash(SourcePath) + "..\.."

[Setup]
; Fixed forever: identifies the app for updates and the uninstaller (the same as in 1.0.0).
AppId={{7B0F6C1E-52D4-4B0C-9D39-6A1B8E0F3C75}
AppName={#AppName}
AppVersion={#AppVersion}
AppVerName={#AppName} {#AppVersion}
AppPublisher={#AppName}
AppPublisherURL=https://github.com/Mateusz-Grycmacher/Tardigrada
; Per-user install without administrator rights: {autopf} is %LOCALAPPDATA%\Programs then.
PrivilegesRequired=lowest
DefaultDirName={autopf}\{#AppName}
DefaultGroupName={#AppName}
DisableProgramGroupPage=yes
UsePreviousAppDir=yes
CloseApplications=yes
RestartApplications=no
ArchitecturesAllowed=x64compatible
ArchitecturesInstallIn64BitMode=x64compatible
MinVersion=10.0
LicenseFile={#Root}\LICENSE
UninstallDisplayIcon={app}\TarMass.exe
UninstallDisplayName={#AppName}
SetupIconFile={#Root}\src\gui\tarmass.ico
OutputDir={#Root}\dist
OutputBaseFilename=TarMass-Setup-{#AppVersion}
Compression=lzma2
SolidCompression=yes
LZMANumBlockThreads=4
WizardStyle=modern

[Languages]
Name: "english"; MessagesFile: "compiler:Default.isl"
Name: "polish"; MessagesFile: "compiler:Languages\Polish.isl"

[Tasks]
Name: "desktopicon"; Description: "{cm:CreateDesktopIcon}"; Flags: unchecked

[InstallDelete]
; the files of 1.0.0 (cx_Freeze) and of an older build are not mixed with the new ones; only the program's own folders,
; never the whole {app}, which a user may have chosen next to their own files
Type: filesandordirs; Name: "{app}\lib"
Type: files; Name: "{app}\library.zip"
Type: files; Name: "{app}\python*.dll"
Type: filesandordirs; Name: "{app}\models"
Type: filesandordirs; Name: "{app}\manual"
Type: filesandordirs; Name: "{app}\icons"
Type: filesandordirs; Name: "{app}\tabler"

[Files]
Source: "{#Root}\dist\TarMass\*"; DestDir: "{app}"; Flags: ignoreversion recursesubdirs createallsubdirs

[Icons]
Name: "{group}\{#AppName}"; Filename: "{app}\TarMass.exe"
Name: "{group}\{cm:UninstallProgram,{#AppName}}"; Filename: "{uninstallexe}"
Name: "{autodesktop}\{#AppName}"; Filename: "{app}\TarMass.exe"; Tasks: desktopicon

[Run]
Filename: "{app}\TarMass.exe"; Description: "{cm:LaunchProgram,{#AppName}}"; Flags: nowait postinstall skipifsilent

[UninstallDelete]
; the lib\__pycache__ left by 1.0.0, if it was installed over
Type: filesandordirs; Name: "{app}\lib"
Type: dirifempty; Name: "{app}"

; The log in %LOCALAPPDATA%\TarMass and the user's photos and results are never touched: the uninstaller removes only
; the folder of the program.
