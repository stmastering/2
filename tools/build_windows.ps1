[CmdletBinding()]
param([string]$OutputDirectory = "dist", [string]$Target = "x86_64-pc-windows-msvc", [string]$OnnxRuntimeVersion = "1.23.2")
$ErrorActionPreference = "Stop"
$Root = (Resolve-Path (Join-Path $PSScriptRoot "..")).Path
$Out = if ([IO.Path]::IsPathRooted($OutputDirectory)) { $OutputDirectory } else { Join-Path $Root $OutputDirectory }
New-Item -ItemType Directory -Force -Path $Out | Out-Null
$Out = (Resolve-Path $Out).Path
foreach ($tool in @("cargo", "rustup")) { if (-not (Get-Command $tool -ErrorAction SilentlyContinue)) { throw "Required tool '$tool' not found in PATH." } }
$Work = Join-Path ([IO.Path]::GetTempPath()) ("RetouchStudio-single-" + [guid]::NewGuid().ToString("N"))
$Assets = Join-Path $Work "assets"
$Ort = Join-Path $Work "ort"
New-Item -ItemType Directory -Force -Path $Assets, $Ort | Out-Null
Push-Location $Root
try {
    rustup target add $Target
    if ($LASTEXITCODE -ne 0) { throw "rustup target add failed" }
    $Scrfd = Join-Path $Assets "scrfd_2.5g.onnx"
    Invoke-WebRequest "https://huggingface.co/WePrompt/buffalo_m/resolve/main/det_2.5g.onnx" -OutFile $Scrfd
    $Hash = (Get-FileHash $Scrfd -Algorithm SHA256).Hash.ToLowerInvariant()
    if ($Hash -ne "041f73f47371333d1d17a6fee6c8ab4e6aecabefe398ff32cca4e2d5eaee0af9") { throw "SCRFD SHA-256 mismatch: $Hash" }
    $Bi = Join-Path $Assets "face_parsing_resnet18_v2.onnx"
    Invoke-WebRequest "https://github.com/yakhyo/face-parsing/releases/download/weights/resnet18_v2.onnx" -OutFile $Bi
    $Hash = (Get-FileHash $Bi -Algorithm SHA256).Hash.ToLowerInvariant()
    if ($Hash -ne "e2be78c67f667d59d2ab4a21071b00954824c4c3b329dd92593afd319dd70a16") { throw "BiSeNet SHA-256 mismatch: $Hash" }
    $Nuget = Join-Path $Work "onnxruntime.nupkg"
    Invoke-WebRequest "https://api.nuget.org/v3-flatcontainer/microsoft.ml.onnxruntime/$OnnxRuntimeVersion/microsoft.ml.onnxruntime.$OnnxRuntimeVersion.nupkg" -OutFile $Nuget
    $NugetZip = Join-Path $Work "onnxruntime.zip"
    Copy-Item $Nuget $NugetZip
    Expand-Archive -LiteralPath $NugetZip -DestinationPath $Ort -Force
    $Native = Join-Path $Ort "runtimes\win-x64\native"
    foreach ($Dll in @("onnxruntime.dll", "onnxruntime_providers_shared.dll")) {
        $From = Join-Path $Native $Dll
        if (-not (Test-Path $From)) { throw "ONNX Runtime missing $Dll" }
        Copy-Item $From (Join-Path $Assets $Dll)
    }
    $env:RETOUCH_ASSET_DIR = $Assets
    $env:RUSTFLAGS = "-C target-feature=+crt-static"
    cargo test --locked --no-default-features --lib --target $Target
    if ($LASTEXITCODE -ne 0) { throw "Library tests failed" }
    cargo test --locked --no-default-features --features gui --bin retouch --target $Target
    if ($LASTEXITCODE -ne 0) { throw "GUI tests failed" }
    cargo build --locked --release --target $Target --bin retouch
    if ($LASTEXITCODE -ne 0) { throw "Single-file release build failed" }
    $Exe = Join-Path $Root "target\$Target\release\retouch.exe"
    if (-not (Test-Path $Exe)) { throw "EXE not found: $Exe" }
    $Version = [regex]::Match((Get-Content (Join-Path $Root "Cargo.toml") -Raw), '(?m)^version\s*=\s*"([^"]+)"').Groups[1].Value
    $Zip = Join-Path $Out "RetouchStudio-$Version-windows-x64-single.exe.zip"
    if (Test-Path $Zip) { Remove-Item $Zip -Force }
    Compress-Archive -LiteralPath $Exe -DestinationPath $Zip -CompressionLevel Optimal
    Add-Type -AssemblyName System.IO.Compression.FileSystem
    $Check = [IO.Compression.ZipFile]::OpenRead($Zip)
    try { if ($Check.Entries.Count -ne 1 -or $Check.Entries[0].Name -ne "retouch.exe") { throw "Package must contain exactly one EXE" } }
    finally { $Check.Dispose() }
    Write-Host "Created verified one-file package: $Zip"
} finally {
    Remove-Item Env:RETOUCH_ASSET_DIR -ErrorAction SilentlyContinue
    Remove-Item Env:RUSTFLAGS -ErrorAction SilentlyContinue
    Pop-Location
    if (Test-Path $Work) { Remove-Item $Work -Recurse -Force }
}
