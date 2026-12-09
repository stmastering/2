$ErrorActionPreference = "Stop"
$Root = if (Test-Path (Join-Path $PSScriptRoot "RetouchStudio.exe")) { $PSScriptRoot } else { (Resolve-Path (Join-Path $PSScriptRoot "..")).Path }
$Dir = Join-Path $Root "models"
New-Item -ItemType Directory -Force -Path $Dir | Out-Null
$Destination = Join-Path $Dir "face_parsing_resnet18_v2.onnx"
$Url = "https://github.com/yakhyo/face-parsing/releases/download/weights/resnet18_v2.onnx"
Invoke-WebRequest -Uri $Url -OutFile $Destination
$Hash = (Get-FileHash -LiteralPath $Destination -Algorithm SHA256).Hash.ToLowerInvariant()
if ($Hash -ne "e2be78c67f667d59d2ab4a21071b00954824c4c3b329dd92593afd319dd70a16") {
    Remove-Item -LiteralPath $Destination -Force
    throw "SHA-256 mismatch for BiSeNet ResNet18 v2 ONNX: $Hash"
}
Write-Host "Verified runtime model: $Destination ($Hash)"
Write-Warning "CelebAMask-HQ-trained weights are restricted to non-commercial research. Preserve the accompanying attribution/license notice."
