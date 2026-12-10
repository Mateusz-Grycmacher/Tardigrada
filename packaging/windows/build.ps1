# Builds the Windows installer of TarMass: dist\TarMass-Setup-<version>.exe. Run from the repository root in
# PowerShell, with uv and Inno Setup 6 installed and the models in place (tarmass_weights.zip unzipped in the root):
#   powershell -ExecutionPolicy Bypass -File packaging\windows\build.ps1 [-Test]
# -Test then installs it for the current user, runs `tarmass-cli selftest`, uninstalls it and checks that the
# uninstaller removed the program and kept the user's data.
param([switch]$Test)
$ErrorActionPreference = "Stop"
# Python writes UTF-8: the console of GitHub Actions is cp1252, in which progress bars (█) cannot be printed
$env:PYTHONUTF8 = "1"
$version = (Select-String -Path src\version.py -Pattern 'VERSION = "(.+)"').Matches[0].Groups[1].Value
"TarMass $version"

# the build environment: Python 3.12, the app (CPU PyTorch from PyPI on Windows), PyInstaller and mkdocs
uv venv --python 3.12 --allow-existing .venv-build
if ($LASTEXITCODE -ne 0) { throw "uv venv failed" }
$py = (Resolve-Path .venv-build\Scripts\python.exe).Path
uv pip install --python $py -r packaging\requirements-build.txt
if ($LASTEXITCODE -ne 0) { throw "installing the requirements failed" }

& $py -m mkdocs build --strict
if ($LASTEXITCODE -ne 0) { throw "mkdocs build failed" }

# the models of the scale reading: EasyOCR downloads them once to %USERPROFILE%\.EasyOCR\model
& $py -c "import easyocr; easyocr.Reader(['en'], gpu=False, verbose=False)"
if ($LASTEXITCODE -ne 0) { throw "downloading the EasyOCR models failed" }

& $py -m PyInstaller packaging\tarmass.spec --noconfirm --workpath build\pyinstaller --distpath dist
if ($LASTEXITCODE -ne 0) { throw "PyInstaller failed" }
& dist\TarMass\tarmass-cli.exe selftest
if ($LASTEXITCODE -ne 0) { throw "selftest of dist\TarMass failed" }

$iscc = @((Join-Path ${env:ProgramFiles(x86)} "Inno Setup 6\ISCC.exe"),
          (Join-Path $env:LOCALAPPDATA "Programs\Inno Setup 6\ISCC.exe")) | Where-Object { Test-Path $_ } | Select-Object -First 1
if (-not $iscc) { throw "Inno Setup 6 not found" }
& $iscc /Q "/DAppVersion=$version" packaging\windows\tarmass.iss
if ($LASTEXITCODE -ne 0) { throw "ISCC failed" }
$setup = Get-Item "dist\TarMass-Setup-$version.exe"
"$($setup.Name): $([math]::Round($setup.Length / 1MB)) MB"

if ($Test) {
    $data = Join-Path $env:LOCALAPPDATA "TarMass"
    New-Item -ItemType Directory -Force $data | Out-Null
    Set-Content (Join-Path $data "marker.txt") "user data"
    $p = Start-Process $setup.FullName -ArgumentList "/VERYSILENT","/SUPPRESSMSGBOXES","/CURRENTUSER","/NORESTART","/LOG=install.log" -Wait -PassThru
    if ($p.ExitCode -ne 0) { Get-Content install.log; throw "install failed: $($p.ExitCode)" }
    $app = Join-Path $env:LOCALAPPDATA "Programs\TarMass"
    if (-not (Test-Path "$app\TarMass.exe")) { throw "TarMass.exe not installed in $app" }
    & "$app\tarmass-cli.exe" --version
    & "$app\tarmass-cli.exe" selftest
    if ($LASTEXITCODE -ne 0) { throw "selftest of the installed app failed" }
    Start-Process "$app\unins000.exe" -ArgumentList "/VERYSILENT","/SUPPRESSMSGBOXES","/NORESTART" -Wait
    for ($i = 0; $i -lt 60 -and (Test-Path "$app\TarMass.exe"); $i++) { Start-Sleep 2 }
    if (Test-Path "$app\TarMass.exe") { throw "uninstall left $app\TarMass.exe" }
    if (-not (Test-Path (Join-Path $data "marker.txt"))) { throw "uninstall removed the user's data" }
    Remove-Item (Join-Path $data "marker.txt")
    "install, selftest and uninstall passed; user data kept"
}
