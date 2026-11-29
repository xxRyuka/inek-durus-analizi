$ErrorActionPreference = 'Stop'
Push-Location -LiteralPath $PSScriptRoot
try {
    $options = @(
        '--noconfirm', '--log-level=WARN', '--onefile', '--windowed',
        '--name', 'InekDurusAnalizi',
        '--add-data', 'outputs/model.xml:outputs',
        '--add-data', 'examples/ayakta.mp4:examples',
        '--add-data', 'examples/yatiyor.mp4:examples',
        'uygulama.py'
    )
    uv run --with pyinstaller==6.22.3 python -m PyInstaller @options
    if ($LASTEXITCODE -ne 0) { throw 'Windows paketi oluşturulamadı.' }
    Get-Item -LiteralPath 'dist/InekDurusAnalizi.exe'
} finally {
    Pop-Location
}
