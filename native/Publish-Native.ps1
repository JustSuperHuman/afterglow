param([switch]$SkipAssets)
$ErrorActionPreference = 'Stop'
Push-Location $PSScriptRoot
try {
    $destination = Join-Path $PSScriptRoot 'publish'
    $buildOutput = Join-Path $PSScriptRoot 'artifacts/publish-build/'
    & dotnet publish Afterglow.App -c Release -r win-x64 --self-contained true --nologo "-p:OutDir=$buildOutput" -o $destination
    if ($LASTEXITCODE -ne 0) { throw 'Native publication failed.' }
    # The self-contained build output is complete. Refresh it wholesale so a
    # previous failed incremental publish cannot retain stale native binaries.
    Get-ChildItem -LiteralPath $buildOutput -Force | ForEach-Object { Copy-Item -LiteralPath $_.FullName -Destination $destination -Recurse -Force }
    $toolsFolder = Join-Path $destination 'tools'
    New-Item -ItemType Directory -Force -Path $toolsFolder | Out-Null
    $ffmpegPath = (Get-Command ffmpeg.exe -ErrorAction Stop).Source
    $ffmpegOutput = Join-Path $toolsFolder 'ffmpeg.exe'
    if ([IO.Path]::GetFullPath($ffmpegPath) -ne [IO.Path]::GetFullPath($ffmpegOutput)) {
        Copy-Item -LiteralPath $ffmpegPath -Destination $ffmpegOutput -Force
    }
    & $ffmpegPath -hide_banner -L 2>&1 | Set-Content -LiteralPath (Join-Path $toolsFolder 'FFmpeg-LICENSE.txt')
    if (!$SkipAssets) {
        $sourceAssets = Join-Path (Split-Path $PSScriptRoot -Parent) 'assets/public'
        $assetOutput = Join-Path $destination 'Assets'
        New-Item -ItemType Directory -Force -Path $assetOutput | Out-Null
        foreach ($folder in @('models','motions','audio')) {
            $source = Join-Path $sourceAssets $folder
            if (Test-Path -LiteralPath $source) { Copy-Item -LiteralPath $source -Destination $assetOutput -Recurse -Force }
        }
        $sourceMusic = Join-Path (Split-Path $PSScriptRoot -Parent) 'assets/MP3s'
        if (Test-Path -LiteralPath $sourceMusic) {
            Copy-Item -LiteralPath $sourceMusic -Destination $destination -Recurse -Force
        }
    }
    Copy-Item -LiteralPath (Join-Path $PSScriptRoot 'README.md') -Destination $destination -Force
    Copy-Item -LiteralPath (Join-Path $PSScriptRoot 'MIGRATION.md') -Destination $destination -Force
    Copy-Item -LiteralPath (Join-Path (Split-Path $PSScriptRoot -Parent) 'ASSETS.md') -Destination $destination -Force
    Write-Host "Native app: $(Join-Path $destination 'Afterglow.exe')"
} finally { Pop-Location }
