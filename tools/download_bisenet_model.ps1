$ErrorActionPreference = "Stop"
$Root = if (Test-Path (Join-Path $PSScriptRoot "RetouchStudio.exe")) { $PSScriptRoot } else { (Resolve-Path (Join-Path $PSScriptRoot "..")).Path }
$Dir = Join-Path $Root "models"
$ResearchDir = Join-Path $Dir "bisenet-research"
New-Item -ItemType Directory -Force -Path $ResearchDir | Out-Null
$Files = @(
    @{ Name = "resnet18_v2.onnx"; Sha256 = "e2be78c67f667d59d2ab4a21071b00954824c4c3b329dd92593afd319dd70a16" },
    @{ Name = "resnet18_v2.pt"; Sha256 = "efa6d4753cd420a070306df89ac8e7df0810e238a25aeda3c7bfc972e64cea82" },
    @{ Name = "resnet34_v2.onnx"; Sha256 = "7db1099d5ef1a76ae9a43d123c7f1e1c41532df386e1e222220274245751ea4e" },
    @{ Name = "resnet34_v2.pt"; Sha256 = "1bb54e3f6a3a99d24d6c3beabf5b0c3a3837409dc261dd0bfb510f71ab4243e5" },
    @{ Name = "resnet18.onnx"; Sha256 = "0d9bd318e46987c3bdbfacae9e2c0f461cae1c6ac6ea6d43bbe541a91727e33f" },
    @{ Name = "resnet18.pt"; Sha256 = "18c44e06b77e47da86fe2b48fac78e0ccbd0b5241c829f9487ebf7fd4a6389e6" },
    @{ Name = "resnet34.onnx"; Sha256 = "5b805bba7b5660ab7070b5a381dcf75e5b3e04199f1e9387232a77a00095102e" },
    @{ Name = "resnet34.pt"; Sha256 = "5e9db39a894a3462eeed1a5bc32c24bd08a168f35a17fb95b06d7f0a9d59cb34" }
)
foreach ($File in $Files) {
    $Destination = if ($File.Name -eq "resnet18_v2.onnx") {
        Join-Path $Dir "face_parsing_resnet18_v2.onnx"
    } elseif ($File.Name -eq "resnet18_v2.pt") {
        Join-Path $Dir "face_parsing_resnet18_v2.pt"
    } else {
        Join-Path $ResearchDir $File.Name
    }
    $Url = "https://github.com/yakhyo/face-parsing/releases/download/weights/$($File.Name)"
    Invoke-WebRequest -Uri $Url -OutFile $Destination
    $Hash = (Get-FileHash -LiteralPath $Destination -Algorithm SHA256).Hash.ToLowerInvariant()
    if ($Hash -ne $File.Sha256) {
        Remove-Item -LiteralPath $Destination -Force
        throw "SHA-256 mismatch for $($File.Name): $Hash"
    }
    Write-Host "Verified: $Destination ($Hash)"
}
Write-Host "All eight BiSeNet weight files are ready; ResNet18 v2 ONNX is used by RetouchStudio."
Write-Warning "These weights were trained on CelebAMask-HQ and are restricted to non-commercial research purposes. Preserve the accompanying attribution/license notice."
