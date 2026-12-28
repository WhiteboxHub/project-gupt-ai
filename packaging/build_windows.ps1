param(
    [string]$GuptOutputDir = ""
)
$ErrorActionPreference = "Stop"
$RepoRoot = Split-Path -Parent $PSScriptRoot
Set-Location $RepoRoot

Write-Host "Building GUPT AI companion for Windows..."
$Py = Join-Path $RepoRoot ".venv312\Scripts\python.exe"
if (-not (Test-Path $Py)) {
    throw "Python 3.12 environment not found at .venv312. Create it and install requirements first."
}
& $Py -m pip install --upgrade pip
if ($LASTEXITCODE -ne 0) { throw "pip upgrade failed" }
& $Py -m pip install -r requirements.txt pyinstaller
if ($LASTEXITCODE -ne 0) { throw "Dependency installation failed" }

$BuildArgs = @(
    "-m", "PyInstaller", "--noconfirm", "--clean", "--onedir", "--windowed",
    "--name", "AIInterviewAssistant",
    "--hidden-import", "websocket",
    "--hidden-import", "uvicorn.logging",
    "--hidden-import", "uvicorn.loops.auto",
    "--hidden-import", "uvicorn.protocols.http.auto",
    "--hidden-import", "uvicorn.lifespan.on",
    "--add-data", "gupt_ai\prompts;gupt_ai\prompts",
    "desktop\main.py"
)
& $Py @BuildArgs
if ($LASTEXITCODE -ne 0) { throw "PyInstaller build failed" }

if ($GuptOutputDir) {
    if (-not (Test-Path $GuptOutputDir)) { New-Item -ItemType Directory -Force -Path $GuptOutputDir | Out-Null }
    $Destination = Join-Path $GuptOutputDir "AIInterviewAssistant"
    if (Test-Path $Destination) { Remove-Item -Recurse -Force $Destination }
    Copy-Item -Recurse -Force (Join-Path $RepoRoot "dist\AIInterviewAssistant") $Destination
    Write-Host "Packaged companion copied to $Destination"
}
Write-Host "Build complete: $RepoRoot\dist\AIInterviewAssistant\AIInterviewAssistant.exe"
