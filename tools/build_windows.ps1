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
        Copy-Item (Join-Path $Root "AUDIT_RU.md") $Stage
        if (Test-Path (Join-Path $Root "TRAINING_REPORT_RU.md")) { Copy-Item (Join-Path $Root "TRAINING_REPORT_RU.md") $Stage }

        # Glowlytics ONNX models (MIT). Pin exact hashes for reproducible packaging.
        $Models = Join-Path $Stage "models"
        New-Item -ItemType Directory -Force -Path $Models | Out-Null
        $ModelFiles = @(
            @{
                Name = "acne_detector.onnx"
                Url = "https://huggingface.co/mufasabrownie/glowlytics-skin-models/resolve/main/acne_detector.onnx"
                Sha256 = "de7b25f3d1e2af69ee18f2b55cb6d93edf3c8dd29662a1c64cf8d903c3fa8526"
            },
            @{
                Name = "skin_signals.onnx"
                Url = "https://huggingface.co/mufasabrownie/glowlytics-skin-models/resolve/main/skin_signals.onnx"
                Sha256 = "fcd60873fe5c4964d38f833b791890ee2a0b6507130890e005520625c872e5c6"
            }
        )
        foreach ($Model in $ModelFiles) {
            $ModelPath = Join-Path $Models $Model.Name
            Invoke-WebRequest -Uri $Model.Url -OutFile $ModelPath
            $ActualHash = (Get-FileHash -LiteralPath $ModelPath -Algorithm SHA256).Hash.ToLowerInvariant()
            if ($ActualHash -ne $Model.Sha256) {
                throw "SHA-256 mismatch for $($Model.Name): $ActualHash"
            }
        }
        @(
            "Glowlytics Skin Analysis Models",
            "Source: https://huggingface.co/mufasabrownie/glowlytics-skin-models",
            "License: MIT (see upstream model card)",
            "acne_detector.onnx: optional experimental detector, exposed by the app toggle",
            "skin_signals.onnx: four-signal model asset; inference is not yet exposed in the UI",
            "SHA-256 acne_detector: de7b25f3d1e2af69ee18f2b55cb6d93edf3c8dd29662a1c64cf8d903c3fa8526",
            "SHA-256 skin_signals: fcd60873fe5c4964d38f833b791890ee2a0b6507130890e005520625c872e5c6"
        ) | Set-Content -LiteralPath (Join-Path $Models "GLOWLYTICS-MODELS.txt") -Encoding utf8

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
        foreach ($File in @("YuNet-LICENSE.txt", "MediaPipe-LICENSE.txt", "MediaPipe-NOTICE.txt")) {
            $Source = Join-Path $Root "models\$File"
            if (Test-Path $Source) { Copy-Item $Source $Licenses }
        }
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
        Write-Host "Created: $ZipPath"
    }
    finally {
        if (Test-Path $Work) { Remove-Item $Work -Recurse -Force }
    }
}
finally {
    Pop-Location
}

