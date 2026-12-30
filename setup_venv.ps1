$ErrorActionPreference = "Stop"
$root = Split-Path -Parent $MyInvocation.MyCommand.Path
Set-Location $root

$py311 = "C:\Users\galang\AppData\Local\Programs\Python\Python311\python.exe"
if (-not (Test-Path $py311)) {
    $py311 = "python"
}

$uv = Get-Command uv -ErrorAction SilentlyContinue
if ($uv) {
    if (-not (Test-Path ".venv\Scripts\python.exe")) {
        & $uv.Source venv --python $py311 .venv
    }
    & $uv.Source pip install --python ".venv\Scripts\python.exe" torch --index-url https://download.pytorch.org/whl/cpu
    & $uv.Source pip install --python ".venv\Scripts\python.exe" pytest
} else {
    if (-not (Test-Path ".venv\Scripts\python.exe")) {
        & $py311 -m venv .venv
    }
    $py = ".\.venv\Scripts\python.exe"
    & $py -m pip install --upgrade pip
    & $py -m pip install --prefer-binary torch --index-url https://download.pytorch.org/whl/cpu
    & $py -m pip install --prefer-binary pytest
}

Write-Host "Setup PhoneControlLM .venv selesai."
