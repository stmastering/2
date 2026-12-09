$ErrorActionPreference = "Stop"
$Root = if (Test-Path (Join-Path $PSScriptRoot "RetouchStudio.exe")) { $PSScriptRoot } else { (Resolve-Path (Join-Path $PSScriptRoot "..")).Path }
$Dir = Join-Path $Root "models"
New-Item -ItemType Directory -Force -Path $Dir | Out-Null
$Url = "https://github.com/yakhyo/face-parsing/releases/download/weights/resnet18_v2.onnx"
$Out = Join-Path $Dir "face_parsing_resnet18_v2.onnx"
Invoke-WebRequest -Uri $Url -OutFile $Out
if ((Get-Item -LiteralPath $Out).Length -lt 1000000) { Remove-Item $Out -Force; throw "Downloaded BiSeNet model is unexpectedly small." }
Write-Host "BiSeNet model downloaded: $Out"
Write-Warning "Weights are trained on CelebAMask-HQ (non-commercial research terms). Review licensing before redistribution or commercial use."
