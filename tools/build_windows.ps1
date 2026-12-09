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

        # Glowlytics model bundle. Runtime ONNX files and original PyTorch checkpoints are kept separate.
        $ModelFiles = @(
            @{ Name = "acne_detector.onnx"; Directory = "models"; Sha256 = "de7b25f3d1e2af69ee18f2b55cb6d93edf3c8dd29662a1c64cf8d903c3fa8526" },
            @{ Name = "skin_signals.onnx"; Directory = "models"; Sha256 = "fcd60873fe5c4964d38f833b791890ee2a0b6507130890e005520625c872e5c6" },
            @{ Name = "structure_model.onnx"; Directory = "models/legacy"; Sha256 = "0f6bc1c943e9ef09248c2def6775ae13ea90f1b8b9e7f008b32c1a334f0d25f0" },
            @{ Name = "hydration_model.onnx"; Directory = "models/legacy"; Sha256 = "0baafe48cf5376bbef56ce82758fcc08d581a4b0bf7ec343ed28d7f79979045f" },
            @{ Name = "elasticity_model.onnx"; Directory = "models/legacy"; Sha256 = "44815cf377d4f3e798e760f9f77d5f0051dc321cdd665f941c1a5476ed4d217a" },
            @{ Name = "structure_best.pt"; Directory = "models/pytorch-weights"; Sha256 = "ea7b0bd2387ae4cdbc5ac7843b7a26dfa4621d27ad322aee1a86e893ef167fec" },
            @{ Name = "hydration_best.pt"; Directory = "models/pytorch-weights"; Sha256 = "54322ce58ed36c54227f6cf62540d003044708f5e3e5c9e86e0878fecbe3113a" },
            @{ Name = "elasticity_best.pt"; Directory = "models/pytorch-weights"; Sha256 = "621d77effec8ea91b71cfc5526c74670010f6aa14dfce3d094f643822106c9d8" },
            @{ Name = "skin_signals_best.pt"; Directory = "models/pytorch-weights"; Sha256 = "c6c3be4af15fc5e8c71b4298d4e37161f61a705d8bc2474023b471871ccce7d4" },
            @{ Name = "acne_detector_best.pt"; Directory = "models/pytorch-weights"; Sha256 = "6302b733236a88702bd093280ceeb93cc318bef2a62bf627e4e86c1a410a0361" },
            @{ Name = "lesion_yolov8_best.pt"; Directory = "models/pytorch-weights"; Sha256 = "2ed5a07e262564288d1e73a757e1f95544196d59a3edcbfe6260d69d0115fb5e" }
        )
        foreach ($Model in $ModelFiles) {
            $Destination = Join-Path $Stage $Model.Directory
            New-Item -ItemType Directory -Force -Path $Destination | Out-Null
            $ModelPath = Join-Path $Destination $Model.Name
            $ModelUrl = "https://huggingface.co/mufasabrownie/glowlytics-skin-models/resolve/main/$($Model.Name)"
            Invoke-WebRequest -Uri $ModelUrl -OutFile $ModelPath
            $ActualHash = (Get-FileHash -LiteralPath $ModelPath -Algorithm SHA256).Hash.ToLowerInvariant()
            if ($ActualHash -ne $Model.Sha256) {
                throw "SHA-256 mismatch for $($Model.Name): $ActualHash"
            }
        }
        # Face detectors: SCRFD (InsightFace non-commercial research weights) + MediaPipe Face Landmarker.
        $FaceModelDir = Join-Path $Stage "models"
        $ScrfdPath = Join-Path $FaceModelDir "scrfd_2.5g.onnx"
        Invoke-WebRequest -Uri "https://huggingface.co/WePrompt/buffalo_m/resolve/main/det_2.5g.onnx" -OutFile $ScrfdPath
        $ScrfdHash = (Get-FileHash -LiteralPath $ScrfdPath -Algorithm SHA256).Hash.ToLowerInvariant()
        if ($ScrfdHash -ne "041f73f47371333d1d17a6fee6c8ab4e6aecabefe398ff32cca4e2d5eaee0af9") {
            throw "SHA-256 mismatch for SCRFD model: $ScrfdHash"
        }

        $LandmarkerPath = Join-Path $FaceModelDir "face_landmarker.task"
        Invoke-WebRequest -Uri "https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/face_landmarker.task" -OutFile $LandmarkerPath
        $LandmarkerHash = (Get-FileHash -LiteralPath $LandmarkerPath -Algorithm SHA256).Hash.ToLowerInvariant()
        if ($LandmarkerHash -ne "64184e229b263107bc2b804c6625db1341ff2bb731874b0bcc2fe6544e0bc9ff") {
            throw "SHA-256 mismatch for MediaPipe Face Landmarker: $LandmarkerHash"
        }

        # Official MediaPipe Tasks C API wheel, pinned by SHA-256. Only its Windows x64 DLL is packaged.
        $MpWheel = Join-Path $Work "mediapipe-0.10.35-win_amd64.zip"
        $MpWheelUrl = "https://files.pythonhosted.org/packages/5b/f6/763477e9aeed98accc984ed6ee3f11a21a0c5fd1d1c6586b8d07067748ff/mediapipe-0.10.35-py3-none-win_amd64.whl"
        Invoke-WebRequest -Uri $MpWheelUrl -OutFile $MpWheel
        $MpWheelHash = (Get-FileHash -LiteralPath $MpWheel -Algorithm SHA256).Hash.ToLowerInvariant()
        if ($MpWheelHash -ne "b08f001cf3c3cd0d88d9ed68f3368dc8a4913f568281a93117f083115aa672ba") {
            throw "SHA-256 mismatch for MediaPipe runtime wheel: $MpWheelHash"
        }
        $MpExtract = Join-Path $Work "mediapipe"
        New-Item -ItemType Directory -Force -Path $MpExtract | Out-Null
        Expand-Archive -LiteralPath $MpWheel -DestinationPath $MpExtract -Force
        $MpDll = Get-ChildItem -LiteralPath $MpExtract -Recurse -Filter "libmediapipe.dll" | Select-Object -First 1
        if ($null -eq $MpDll) { throw "MediaPipe wheel does not contain libmediapipe.dll" }
        $MpDllTarget = Join-Path $Stage "libmediapipe.dll"
        Copy-Item $MpDll.FullName $MpDllTarget
        if (-not (Test-Path -LiteralPath $MpDllTarget) -or (Get-Item -LiteralPath $MpDllTarget).Length -eq 0) {
            throw "MediaPipe runtime DLL was not copied into the application package"
        }
        Write-Host "Packaged MediaPipe runtime: $MpDllTarget"

        @(
            "SCRFD 2.5G face detector: InsightFace pretrained weights.",
            "License scope: non-commercial research only; not approved for commercial distribution.",
            "Source: https://github.com/deepinsight/insightface/tree/master/model_zoo",
            "SHA-256: $ScrfdHash",
            "MediaPipe Face Landmarker: Google model, Apache-2.0.",
            "Source: https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/face_landmarker.task",
            "SHA-256: $LandmarkerHash",
            "MediaPipe Tasks C API runtime: official mediapipe 0.10.35 Windows x64 wheel; SHA-256 verified."
        ) | Set-Content -LiteralPath (Join-Path $FaceModelDir "FACE-MODELS-LICENSE.txt") -Encoding utf8

        @(
            "Glowlytics Skin Analysis Models — bundled for Retouch Studio 0.8",
            "Source: https://huggingface.co/mufasabrownie/glowlytics-skin-models",
            "See upstream model card and license before reuse.",
            "models/acne_detector.onnx: optional YOLOv8 acne detector; app toggle remains experimental.",
            "models/skin_signals.onnx: unified structure, hydration, sun-damage and elasticity model.",
            "models/legacy/*.onnx: separate v1 structure, hydration and elasticity models; retained for comparison, not selected by current UI.",
            "models/pytorch-weights/*.pt: original training checkpoints; not loaded by this Rust/ONNX Runtime application.",
            "All downloaded files are SHA-256 verified against the supplied archive."
        ) | Set-Content -LiteralPath (Join-Path $Stage "models\MODEL-BUNDLE.txt") -Encoding utf8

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
        foreach ($File in @("MediaPipe-LICENSE.txt", "MediaPipe-NOTICE.txt")) {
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
        Add-Type -AssemblyName System.IO.Compression.FileSystem
        $PackageZip = [System.IO.Compression.ZipFile]::OpenRead($ZipPath)
        try {
            if ($null -eq $PackageZip.GetEntry("libmediapipe.dll")) {
                throw "Packaged ZIP is missing libmediapipe.dll at its root"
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

