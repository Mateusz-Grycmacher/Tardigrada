; Windows installer of TarMass (Inno Setup 6), made of the executable built with setup.py. In src/:
;   python setup.py build
;   iscc installer.iss          -> build\TarMass-<version>-setup.exe
; It installs for the current user (no administrator rights).
#define Version "1.0.0" ; as in version.py
#ifndef BuildDir
  #define BuildDir "build\exe.win-amd64-3.12"
#endif

[Setup]
AppId={{7B0F6C1E-52D4-4B0C-9D39-6A1B8E0F3C75}
AppName=TarMass
AppVersion={#Version}
AppPublisherURL=https://github.com/Mateusz-Grycmacher/Tardigrada
DefaultDirName={autopf}\TarMass
DefaultGroupName=TarMass
DisableProgramGroupPage=yes
PrivilegesRequired=lowest
ArchitecturesAllowed=x64compatible
ArchitecturesInstallIn64BitMode=x64compatible
LicenseFile=..\LICENSE
SetupIconFile=gui\tarmass.ico
OutputDir=build
OutputBaseFilename=TarMass-{#Version}-setup
Compression=lzma2/normal
SolidCompression=yes
WizardStyle=modern
UninstallDisplayIcon={app}\TarMass.exe

[Tasks]
Name: "desktopicon"; Description: "{cm:CreateDesktopIcon}"; Flags: unchecked

[Files]
Source: "{#BuildDir}\*"; DestDir: "{app}"; Flags: ignoreversion recursesubdirs createallsubdirs

[Icons]
Name: "{group}\TarMass"; Filename: "{app}\TarMass.exe"
Name: "{autodesktop}\TarMass"; Filename: "{app}\TarMass.exe"; Tasks: desktopicon

[Run]
Filename: "{app}\TarMass.exe"; Description: "{cm:LaunchProgram,TarMass}"; Flags: nowait postinstall skipifsilent

[UninstallDelete]
; __pycache__ that the program makes
Type: filesandordirs; Name: "{app}\lib"
Type: dirifempty; Name: "{app}"
