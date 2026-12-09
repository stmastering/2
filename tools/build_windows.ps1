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
        Copy-Item (Join-Path $Root "tools\\download_bisenet_model.ps1") (Join-Path $Stage "Download-BiSeNet-Model.ps1")
        Copy-Item (Join-Path $Root "BISeNET_EXPERIMENT_RU.md") (Join-Path $Stage "BISeNET_EXPERIMENT_RU.md")
        Copy-Item (Join-Path $Root "AUDIT_RU.md") $Stage
        if (Test-Path (Join-Path $Root "TRAINING_REPORT_RU.md")) { Copy-Item (Join-Path $Root "TRAINING_REPORT_RU.md") $Stage }

        # Runtime face models and the BiSeNet research checkpoint are shipped. Experimental Glowlytics,
        # legacy ONNX files and training checkpoints are deliberately excluded.
        $FaceModelDir = Join-Path $Stage "models"
        New-Item -ItemType Directory -Force -Path $FaceModelDir | Out-Null
        # Face detectors: SCRFD (InsightFace non-commercial research weights) + MediaPipe Face Landmarker.
        $ScrfdPath = Join-Path $FaceModelDir "scrfd_2.5g.onnx"
        Invoke-WebRequest -Uri "https://huggingface.co/WePrompt/buffalo_m/resolve/main/det_2.5g.onnx" -OutFile $ScrfdPath
        $ScrfdHash = (Get-FileHash -LiteralPath $ScrfdPath -Algorithm SHA256).Hash.ToLowerInvariant()
        if ($ScrfdHash -ne "041f73f47371333d1d17a6fee6c8ab4e6aecabefe398ff32cca4e2d5eaee0af9") {
            throw "SHA-256 mismatch for SCRFD model: $ScrfdHash"
        }

        # BiSeNet ResNet18 v2: ONNX for application inference + PyTorch checkpoint for research/fine-tuning.
        $BiSeNetOnnx = Join-Path $FaceModelDir "face_parsing_resnet18_v2.onnx"
        $BiSeNetPt = Join-Path $FaceModelDir "face_parsing_resnet18_v2.pt"
        Invoke-WebRequest -Uri "https://github.com/yakhyo/face-parsing/releases/download/weights/resnet18_v2.onnx" -OutFile $BiSeNetOnnx
        Invoke-WebRequest -Uri "https://github.com/yakhyo/face-parsing/releases/download/weights/resnet18_v2.pt" -OutFile $BiSeNetPt
        $BiSeNetOnnxHash = (Get-FileHash -LiteralPath $BiSeNetOnnx -Algorithm SHA256).Hash.ToLowerInvariant()
        if ($BiSeNetOnnxHash -ne "e2be78c67f667d59d2ab4a21071b00954824c4c3b329dd92593afd319dd70a16") {
            throw "SHA-256 mismatch for BiSeNet ONNX weights: $BiSeNetOnnxHash"
        }
        $BiSeNetPtHash = (Get-FileHash -LiteralPath $BiSeNetPt -Algorithm SHA256).Hash.ToLowerInvariant()
        if ($BiSeNetPtHash -ne "efa6d4753cd420a070306df89ac8e7df0810e238a25aeda3c7bfc972e64cea82") {
            throw "SHA-256 mismatch for BiSeNet PyTorch checkpoint: $BiSeNetPtHash"
        }
        Write-Host "Packaged verified BiSeNet ResNet18 v2 ONNX and PyTorch research weights."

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
            "MediaPipe Tasks C API runtime: official mediapipe 0.10.35 Windows x64 wheel; SHA-256 verified.",
            "BiSeNet Face Parsing ResNet18 v2 ONNX (runtime) and PyTorch checkpoint (research/fine-tuning).",
            "SHA-256 ONNX: $BiSeNetOnnxHash",
            "SHA-256 PyTorch: $BiSeNetPtHash",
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

