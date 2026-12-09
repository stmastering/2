[CmdletBinding()]
param(
    [string]$OutputDirectory = "dist",
    [string]$Target = "x86_64-pc-windows-msvc",
    [string]$OnnxRuntimeVersion = "1.23.2"
)

$ErrorActionPreference = "Stop"
$Root = (Resolve-Path (Join-Path $PSScriptRoot "..")).Path
$Out = if ([System.IO.Path]::IsPathRooted($OutputDirectory)) {
    $OutputDirectory
} else {
    Join-Path $Root $OutputDirectory
}
New-Item -ItemType Directory -Force -Path $Out | Out-Null
$Out = (Resolve-Path $Out).Path

foreach ($tool in @("cargo", "rustup")) {
    if (-not (Get-Command $tool -ErrorAction SilentlyContinue)) {
        throw "Required tool '$tool' was not found in PATH. Install Rust stable with rustup first."
    }
}

Push-Location $Root
try {
    # Regenerate the dependency lock for the selected feature graph (OpenGL-only).
    # Cargo.toml is the source of truth; the previous lock included the removed wgpu backend.
    cargo generate-lockfile
    if ($LASTEXITCODE -ne 0) { throw "Cargo lockfile generation failed ($LASTEXITCODE)" }

    rustup target add $Target
    if ($LASTEXITCODE -ne 0) { throw "rustup target add failed ($LASTEXITCODE)" }

    cargo test --locked --no-default-features --lib --target $Target
    if ($LASTEXITCODE -ne 0) { throw "Rust library tests failed ($LASTEXITCODE)" }

    # Run the GUI's headless interaction tests too (thumbnail close, selection, top bar).
    cargo test --locked --no-default-features --features gui --bin retouch --target $Target
    if ($LASTEXITCODE -ne 0) { throw "GUI interaction tests failed ($LASTEXITCODE)" }

    cargo build --locked --release --target $Target --bin retouch --bin retouch-cli
    if ($LASTEXITCODE -ne 0) { throw "Release build failed ($LASTEXITCODE)" }

    $Release = Join-Path $Root "target\$Target\release"
    $GuiExe = Join-Path $Release "retouch.exe"
    $CliExe = Join-Path $Release "retouch-cli.exe"
    if (-not (Test-Path $GuiExe)) { throw "GUI executable not found: $GuiExe" }
    if (-not (Test-Path $CliExe)) { throw "CLI executable not found: $CliExe" }

    $Work = Join-Path ([System.IO.Path]::GetTempPath()) ("RetouchStudio-package-" + [guid]::NewGuid().ToString("N"))
    $Stage = Join-Path $Work "RetouchStudio"
    $OrtExtract = Join-Path $Work "ort"
    New-Item -ItemType Directory -Force -Path $Stage, $OrtExtract | Out-Null

    try {
        Copy-Item $GuiExe (Join-Path $Stage "RetouchStudio.exe")
        Copy-Item $CliExe (Join-Path $Stage "RetouchStudio-cli.exe")
        Copy-Item (Join-Path $Root "tools\RetouchStudio-OpenGL.cmd") $Stage
        Copy-Item (Join-Path $Root "README.txt") $Stage
        Copy-Item (Join-Path $Root "tools\\download_bisenet_model.ps1") (Join-Path $Stage "Download-BiSeNet-Model.ps1")
        Copy-Item (Join-Path $Root "BISeNET_EXPERIMENT_RU.md") (Join-Path $Stage "BISeNET_EXPERIMENT_RU.md")
        Copy-Item (Join-Path $Root "AUDIT_RU.md") $Stage
        if (Test-Path (Join-Path $Root "TRAINING_REPORT_RU.md")) { Copy-Item (Join-Path $Root "TRAINING_REPORT_RU.md") $Stage }

        # Runtime face models only. Experimental Glowlytics and research checkpoints are excluded.
        $FaceModelDir = Join-Path $Stage "models"
        New-Item -ItemType Directory -Force -Path $FaceModelDir | Out-Null
        # Sole face detector: SCRFD (InsightFace non-commercial research weights).
        $ScrfdPath = Join-Path $FaceModelDir "scrfd_2.5g.onnx"
        Invoke-WebRequest -Uri "https://huggingface.co/WePrompt/buffalo_m/resolve/main/det_2.5g.onnx" -OutFile $ScrfdPath
        $ScrfdHash = (Get-FileHash -LiteralPath $ScrfdPath -Algorithm SHA256).Hash.ToLowerInvariant()
        if ($ScrfdHash -ne "041f73f47371333d1d17a6fee6c8ab4e6aecabefe398ff32cca4e2d5eaee0af9") {
            throw "SHA-256 mismatch for SCRFD model: $ScrfdHash"
        }

        # Single runtime model only: BiSeNet ResNet18 v2 ONNX.
        $BiSeNetPath = Join-Path $FaceModelDir "face_parsing_resnet18_v2.onnx"
        Invoke-WebRequest -Uri "https://github.com/yakhyo/face-parsing/releases/download/weights/resnet18_v2.onnx" -OutFile $BiSeNetPath
        $BiSeNetHash = (Get-FileHash -LiteralPath $BiSeNetPath -Algorithm SHA256).Hash.ToLowerInvariant()
        if ($BiSeNetHash -ne "e2be78c67f667d59d2ab4a21071b00954824c4c3b329dd92593afd319dd70a16") {
            throw "SHA-256 mismatch for BiSeNet ResNet18 v2 ONNX: $BiSeNetHash"
        }
        Write-Host "Verified BiSeNet runtime model: $BiSeNetHash"

        @(
            "SCRFD 2.5G face detector: InsightFace pretrained weights; non-commercial research only.",
            "Source: https://github.com/deepinsight/insightface/tree/master/model_zoo",
            "SHA-256: $ScrfdHash",
            "BiSeNet ResNet18 v2 ONNX: runtime skin parser; SHA-256 verified.",
            "BiSeNet code: MIT; released weights trained on CelebAMask-HQ, for non-commercial research only.",
            "Use and redistribution of these weights must remain within the applicable dataset/model terms.",
            "Source: https://github.com/yakhyo/face-parsing"
        ) | Set-Content -LiteralPath (Join-Path $FaceModelDir "FACE-MODELS-LICENSE.txt") -Encoding utf8

        $NugetName = "microsoft.ml.onnxruntime.$OnnxRuntimeVersion.nupkg"
        $NugetUrl = "https://api.nuget.org/v3-flatcontainer/microsoft.ml.onnxruntime/$OnnxRuntimeVersion/$NugetName"
        $NugetFile = Join-Path $Work $NugetName
        Invoke-WebRequest -Uri $NugetUrl -OutFile $NugetFile
        $NugetZip = Join-Path $Work "onnxruntime.zip"
        Copy-Item $NugetFile $NugetZip
        Expand-Archive -LiteralPath $NugetZip -DestinationPath $OrtExtract -Force

        $Native = Join-Path $OrtExtract "runtimes\win-x64\native"
        foreach ($Dll in @("onnxruntime.dll", "onnxruntime_providers_shared.dll")) {
            $DllPath = Join-Path $Native $Dll
            if (-not (Test-Path $DllPath)) { throw "ONNX Runtime package is missing $Dll" }
            Copy-Item $DllPath $Stage
        }

        $Licenses = Join-Path $Stage "licenses"
        New-Item -ItemType Directory -Force -Path $Licenses | Out-Null
        foreach ($Pair in @(
            @{ Source = "LICENSE"; Destination = "ONNX-Runtime-LICENSE.txt" },
            @{ Source = "ThirdPartyNotices.txt"; Destination = "ONNX-Runtime-ThirdPartyNotices.txt" }
        )) {
            $Source = Join-Path $OrtExtract $Pair.Source
            if (Test-Path $Source) { Copy-Item $Source (Join-Path $Licenses $Pair.Destination) }
        }

        $CargoToml = Get-Content (Join-Path $Root "Cargo.toml") -Raw
        $VersionMatch = [regex]::Match($CargoToml, '(?m)^version\s*=\s*"([^"]+)"')
        if (-not $VersionMatch.Success) { throw "Could not read package version from Cargo.toml" }
        $Version = $VersionMatch.Groups[1].Value
        $ZipName = "RetouchStudio-$Version-windows-x64.zip"
        $ZipPath = Join-Path $Out $ZipName
        if (Test-Path $ZipPath) { Remove-Item $ZipPath -Force }
        Compress-Archive -Path (Join-Path $Stage "*") -DestinationPath $ZipPath -CompressionLevel Optimal
        Add-Type -AssemblyName System.IO.Compression.FileSystem
        $PackageZip = [System.IO.Compression.ZipFile]::OpenRead($ZipPath)
        try {
            if ($null -eq $PackageZip.GetEntry("models/face_parsing_resnet18_v2.onnx")) {
                throw "Packaged ZIP is missing the BiSeNet runtime model"
            }
            if ($PackageZip.Entries | Where-Object { $_.FullName -match 'bisenet-research|\\.pt$|face_landmarker|mediapipe' }) {
                throw "Package unexpectedly contains removed research/MediaPipe assets"
            }
        }
        finally {
            $PackageZip.Dispose()
        }
        Write-Host "Created: $ZipPath"
    }
    finally {
        if (Test-Path $Work) { Remove-Item $Work -Recurse -Force }
    }
}
finally {
    Pop-Location
}

