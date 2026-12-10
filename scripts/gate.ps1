# gate.ps1 - thin Windows wrapper for scripts/gate.sh.
#
# Runs the bash gate through Git Bash and passes its exit code through unchanged.
# Everything else (options, output, summary files) lives in scripts/gate.sh.
#
#   powershell -ExecutionPolicy Bypass -File scripts/gate.ps1
#   powershell -ExecutionPolicy Bypass -File scripts/gate.ps1 --quick --skip-build
#
param(
    [Parameter(ValueFromRemainingArguments = $true)]
    [string[]] $GateArgs
)

$ErrorActionPreference = 'Stop'

$repo = Split-Path -Parent $PSScriptRoot
$gate = Join-Path $repo 'scripts/gate.sh'
if (-not (Test-Path $gate)) {
    Write-Error "gate.ps1: $gate not found"
    exit 2
}

# Locate Git Bash: GIT_BASH env var, the standard Git for Windows path, then PATH.
$candidates = @()
if ($env:GIT_BASH) { $candidates += $env:GIT_BASH }
$candidates += 'C:\Program Files\Git\bin\bash.exe'
$candidates += 'C:\Program Files (x86)\Git\bin\bash.exe'
$onPath = Get-Command bash -ErrorAction SilentlyContinue
if ($onPath) { $candidates += $onPath.Source }

$bash = $candidates | Where-Object { $_ -and (Test-Path $_) } | Select-Object -First 1
if (-not $bash) {
    Write-Error 'gate.ps1: bash.exe not found (set GIT_BASH or put Git Bash on PATH)'
    exit 2
}

& $bash $gate @GateArgs
exit $LASTEXITCODE
