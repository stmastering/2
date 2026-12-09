$ErrorActionPreference = "Stop"
$Root = if (Test-Path (Join-Path $PSScriptRoot "RetouchStudio.exe")) { $PSScriptRoot } else { (Resolve-Path (Join-Path $PSScriptRoot "..")).Path }
$Dir = Join-Path $Root "models"
New-Item -ItemType Directory -Force -Path $Dir | Out-Null
$Files = @(
    @{ Name = "face_parsing_resnet18_v2.onnx"; Url = "https://github.com/yakhyo/face-parsing/releases/download/weights/resnet18_v2.onnx"; Sha256 = "e2be78c67f667d59d2ab4a21071b00954824c4c3b329dd92593afd319dd70a16" },
    @{ Name = "face_parsing_resnet18_v2.pt"; Url = "https://github.com/yakhyo/face-parsing/releases/download/weights/resnet18_v2.pt"; Sha256 = "efa6d4753cd420a070306df89ac8e7df0810e238a25aeda3c7bfc972e64cea82" }
)
foreach ($File in $Files) {
    $Out = Join-Path $Dir $File.Name
    Invoke-WebRequest -Uri $File.Url -OutFile $Out
    $Hash = (Get-FileHash -LiteralPath $Out -Algorithm SHA256).Hash.ToLowerInvariant()
    if ($Hash -ne $File.Sha256) {
        Remove-Item -LiteralPath $Out -Force
        throw "SHA-256 mismatch for $($File.Name): $Hash"
    }
    Write-Host "Verified: $Out ($Hash)"
}
Write-Host "BiSeNet ResNet18 v2 ONNX runtime model and PyTorch research checkpoint are ready."
Write-Warning "These weights were trained on CelebAMask-HQ and are restricted to non-commercial research purposes. Preserve the accompanying attribution/license notice."
