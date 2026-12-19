$ErrorActionPreference = 'Stop'
Push-Location -LiteralPath $PSScriptRoot
try {
    if (-not (Test-Path -LiteralPath 'assets/cattle_vision.ico')) {
        uv run --no-sync python scripts/generate_app_icon.py
    }

    $options = @(
        '--noconfirm', '--log-level=WARN', '--onedir', '--windowed',
        '--name', 'CattleVision',
        '--icon', 'assets/cattle_vision.ico',
        '--paths', 'src',
        '--add-data', 'models/manifest.json;models',
        '--add-data', 'models/cow_detector.onnx;models',
        '--add-data', 'models/posture_classifier.onnx;models',
        '--add-data', 'assets/cattle_vision.ico;assets',
        '--add-data', 'assets/cattle_vision.png;assets',
        '--exclude-module', 'torch',
        '--exclude-module', 'torchvision',
        '--exclude-module', 'ultralytics',
        '--exclude-module', 'timm',
        '--exclude-module', 'PySide6.QtWebEngineCore',
        '--exclude-module', 'PySide6.QtWebEngineWidgets',
        '--exclude-module', 'PySide6.QtPdf',
        '--exclude-module', 'matplotlib',
        '--exclude-module', 'pytest',
        'src/cattle_vision/ui/app.py'
    )

    if (Test-Path -LiteralPath 'models/posture_fast.onnx') {
        $options += @('--add-data', 'models/posture_fast.onnx;models')
    }

    uv run --with pyinstaller python -m PyInstaller @options
    if ($LASTEXITCODE -ne 0) { throw 'Windows paketi oluşturulamadı.' }
    Get-Item -LiteralPath 'dist/CattleVision/CattleVision.exe'
} finally {
    Pop-Location
}
