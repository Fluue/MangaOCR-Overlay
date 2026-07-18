<##
Downloads the standalone CPython build used by the local virtual environments.
It installs only under this release folder and does not change system Python.
##>

$ErrorActionPreference = "Stop"
Set-Location -Path $PSScriptRoot

$PythonUrl = "https://github.com/astral-sh/python-build-standalone/releases/download/20250612/cpython-3.12.11+20250612-x86_64-pc-windows-msvc-install_only.tar.gz"
$PythonDir = Join-Path $PSScriptRoot ".python312"
$PythonExe = Join-Path $PythonDir "python.exe"

if (Test-Path $PythonExe) {
    & $PythonExe --version
    if ($LASTEXITCODE -ne 0) { throw "The existing local Python failed to start." }
    exit 0
}

$id = [guid]::NewGuid().ToString("N")
$archive = Join-Path $env:TEMP "mangaocr-python312-$id.tar.gz"
$extract = Join-Path $env:TEMP "mangaocr-python312-$id"

try {
    Write-Host "Downloading local CPython 3.12..." -ForegroundColor Cyan
    Invoke-WebRequest -Uri $PythonUrl -OutFile $archive
    New-Item -ItemType Directory -Force -Path $extract | Out-Null
    tar -xf $archive -C $extract
    if ($LASTEXITCODE -ne 0) { throw "Extracting local Python failed with exit code $LASTEXITCODE." }

    $source = Join-Path $extract "python"
    if (-not (Test-Path (Join-Path $source "python.exe"))) {
        throw "The downloaded archive did not contain python.exe."
    }
    New-Item -ItemType Directory -Force -Path $PythonDir | Out-Null
    Copy-Item -Recurse -Force (Join-Path $source "*") $PythonDir
} finally {
    Remove-Item -Recurse -Force $extract -ErrorAction SilentlyContinue
    Remove-Item -Force $archive -ErrorAction SilentlyContinue
}

& $PythonExe --version
if ($LASTEXITCODE -ne 0) { throw "The local Python installation failed to start." }
