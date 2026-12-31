param([switch] $Bootstrap)

$ErrorActionPreference = 'Stop'
$root = (Resolve-Path (Join-Path $PSScriptRoot '..\..')).Path
$runtime = if ($env:ARTPIPE_HOME) {
    [System.IO.Path]::GetFullPath([System.IO.Path]::Combine($root, $env:ARTPIPE_HOME))
} else { $root }
$managed = Join-Path $root 'data\artpipe\comfy\python'
$versionCheck = 'import sys; sys.exit(sys.version_info < (3, 11, 4))'

if (-not $Bootstrap) {
    # Older interpreters and absent py launcher versions can emit native stderr.
    $ErrorActionPreference = 'Continue'
    $names = @('python.exe', 'python3.exe', 'python3.11.exe', 'python3.12.exe', 'python3.13.exe', 'python3.14.exe', 'python3.15.exe')
    foreach ($folder in ($env:PATH -split ';')) {
        $folder = $folder.Trim('"')
        if (-not $folder -or $folder -match '[\\/]WindowsApps[\\/]?$') { continue }
        foreach ($name in $names) {
            $candidate = [System.IO.Path]::Combine($folder, $name)
            if (Test-Path -LiteralPath $candidate -PathType Leaf -ErrorAction SilentlyContinue) {
                & $candidate -I -B -S -c $versionCheck 2>$null | Out-Null
                if ($LASTEXITCODE -eq 0) { Write-Output $candidate; exit 0 }
            }
        }
    }
    $py = Get-Command py.exe -ErrorAction SilentlyContinue | Select-Object -First 1
    if ($py -and $py.Source -notmatch '[\\/]WindowsApps[\\/]') {
        foreach ($version in @('-3.15', '-3.14', '-3.13', '-3.12', '-3.11')) {
            $candidate = & $py.Source $version -I -B -S -c 'import sys; sys.exit(1) if sys.version_info < (3,11,4) else print(sys.executable)' 2>$null
            if ($LASTEXITCODE -eq 0 -and $candidate) { Write-Output $candidate; exit 0 }
        }
    }
    $candidates = @(@('comfyui\.venv\Scripts\python.exe', 'packages\cli\Scripts\python.exe', '.venv\Scripts\python.exe') |
        ForEach-Object { Join-Path $runtime $_ })
    $candidates += @(Get-ChildItem -LiteralPath $managed -Directory -Filter 'cpython-*-windows-x86_64' -ErrorAction SilentlyContinue |
        ForEach-Object { Join-Path $_.FullName 'python.exe' })
    foreach ($candidate in $candidates) {
        if (Test-Path -LiteralPath $candidate -PathType Leaf) {
            & $candidate -I -B -S -c $versionCheck 2>$null | Out-Null
            if ($LASTEXITCODE -eq 0) { Write-Output $candidate; exit 0 }
        }
    }
    exit 1
}

if ([Console]::IsInputRedirected -or [Console]::IsOutputRedirected) {
    Write-Output 'Guided setup needs an interactive terminal; use .\art setup for JSON.'
    exit 1
}
if (-not [Environment]::Is64BitOperatingSystem -or
    -not (Get-Command curl.exe -ErrorAction SilentlyContinue) -or
    -not (Get-Command tar.exe -ErrorAction SilentlyContinue)) {
    Write-Output 'Install 64-bit Python 3.11.4 or newer, then run .\art setup --guided again.'
    exit 1
}

try {
    $lock = Get-Content -Raw -LiteralPath (Join-Path $root 'setup.lock.json') | ConvertFrom-Json
    $pin = $lock.'windows-x86_64'.archives.python
    $target = Join-Path $managed "cpython-$($pin.version)-windows-x86_64"
    $free = (Get-Item -LiteralPath $root).PSDrive.Free
    if ($free -lt 200MB) { throw 'Free at least 200 MiB in this folder to install Python.' }
    while ($true) {
        $answer = (Read-Host "Download Python $($pin.version) ($($pin.bytes) bytes) into this folder? [yes]").Trim().ToLowerInvariant()
        if (-not $answer -or $answer -eq 'yes') { break }
        if ($answer -eq 'no') { exit 1 }
        Write-Output 'Enter yes or no.'
    }
    $cache = Join-Path $root 'data\artpipe\cache\setup'
    New-Item -ItemType Directory -Force -Path $cache, $managed | Out-Null
    $archive = Join-Path $cache "python-$($pin.version)"
    if (-not (Test-Path -LiteralPath $archive)) {
        & curl.exe -fLsS --continue-at - --output "$archive.part" $pin.url
        if ($LASTEXITCODE -ne 0) { throw 'Could not download Python; run setup --guided again to continue.' }
        Move-Item -LiteralPath "$archive.part" -Destination $archive
    }
    if ((Get-Item -LiteralPath $archive).Length -ne $pin.bytes -or (Get-FileHash -LiteralPath $archive -Algorithm SHA256).Hash -ne $pin.sha256) {
        throw 'The Python download did not match its pin; move the archive aside and run setup --guided again.'
    }
    $stage = Join-Path $managed ('.python-' + [Guid]::NewGuid())
    New-Item -ItemType Directory -Path $stage | Out-Null
    & tar.exe -xzf $archive -C $stage
    if ($LASTEXITCODE -ne 0) { throw 'Could not unpack Python; run setup --guided again to continue.' }
    $python = Join-Path $stage 'python\python.exe'
    if ((& $python -I -V) -ne "Python $($pin.version)") { throw 'The pinned Python did not start.' }
    $receipt = @{lock = $pin.sha256; files = @{'python.exe' = (Get-FileHash -LiteralPath $python -Algorithm SHA256).Hash.ToLowerInvariant()}}
    $receipt | ConvertTo-Json -Compress | Set-Content -Encoding ascii -LiteralPath (Join-Path $stage 'python\.artpipe.json')
    Move-Item -LiteralPath (Join-Path $stage 'python') -Destination $target
    Remove-Item -LiteralPath $stage
    $publish = @'
import sys
from pathlib import Path
root, archive = map(Path, sys.argv[1:])
sys.path.insert(0, str(root / 'tools/artpipe'))
from setup_runtime import pins
from setup_tools import record_archive
record_archive(root, 'python', pins()['archives']['python'], archive)
'@
    & (Join-Path $target 'python.exe') -I -B -c $publish $root $archive
    if ($LASTEXITCODE -ne 0) { throw 'Could not record the verified Python archive.' }
} catch {
    Write-Output $_.Exception.Message
    exit 1
}
