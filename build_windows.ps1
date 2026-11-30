$ErrorActionPreference = 'Stop'
Push-Location -LiteralPath $PSScriptRoot
try {
    $options = @(
        '--noconfirm', '--log-level=WARN', '--onefile', '--windowed',
        '--name', 'InekDurusAnalizi',
        '--add-data', 'models:models',
        '--add-data', 'evaluation/fresh.json:evaluation',
        '--add-data', 'evaluation/clips.json:evaluation',
        '--add-data', 'evaluation/fresh_results.json:evaluation',
        '--add-data', 'evaluation/photos:evaluation/photos',
        '--add-data', 'evaluation/clips:evaluation/clips',
        'uygulama.py'
    )
    uv run --with pyinstaller==6.22.3 python -m PyInstaller @options
    if ($LASTEXITCODE -ne 0) { throw 'Windows paketi oluşturulamadı.' }
    Get-Item -LiteralPath 'dist/InekDurusAnalizi.exe'
} finally {
    Pop-Location
}
