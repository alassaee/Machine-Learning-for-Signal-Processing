# Run from this checkout with the local, offline judges. See docs/DUELS_INTERNES.md.
[CmdletBinding()]
param(
    [switch]$Pause,
    [switch]$Status,
    [string]$Models = 'D:\mlsp\cache\models\local_judges',
    [string]$Device = 'Vulkan1'
)
$ErrorActionPreference = 'Stop'
$root = Split-Path -Parent $PSScriptRoot
$out = Join-Path $root 'outputs\local_pilot\duels_own'
$statusFile = Join-Path $out 'status.json'
if ($Status) {
    Get-Content -LiteralPath $statusFile -Raw -Encoding utf8 | ConvertFrom-Json
    return
}
if ($Pause) {
    Set-Content -LiteralPath (Join-Path $out 'PAUSE') -Value 'pause' -Encoding ascii
    Write-Output 'Pause demandee apres la requete en cours.'
    return
}
$python = Join-Path $root '.venv\Scripts\python.exe'
$server = Join-Path $Models 'llama-b13465\llama-server.exe'
foreach ($path in @($python, $server)) {
    if (-not (Test-Path -LiteralPath $path -PathType Leaf)) { throw "Fichier introuvable $path" }
}
New-Item -ItemType Directory -Path $out -Force | Out-Null
$stamp = Get-Date -Format 'yyyyMMdd_HHmmss_fff'
$log = Join-Path $out "run_$stamp"
$arguments = @('-B', '-u', 'scripts/run_own_duels.py', '--resume', '--models', ('"' + $Models + '"'),
               '--server', ('"' + $server + '"'), '--device', $Device)
$settings = @{
    FilePath = $python
    ArgumentList = $arguments
    WorkingDirectory = $root
    WindowStyle = 'Hidden'
    RedirectStandardOutput = "$log.stdout.log"
    RedirectStandardError = "$log.stderr.log"
    PassThru = $true
}
$previous = @{}
try {
    foreach ($name in @('HF_HUB_OFFLINE','TRANSFORMERS_OFFLINE','PYTHONUTF8','OMP_NUM_THREADS')) {
        $previous[$name] = [Environment]::GetEnvironmentVariable($name, 'Process')
        $value = if ($name -eq 'OMP_NUM_THREADS') { '3' } else { '1' }
        [Environment]::SetEnvironmentVariable($name, $value, 'Process')
    }
    $worker = Start-Process @settings
} finally {
    foreach ($name in $previous.Keys) {
        [Environment]::SetEnvironmentVariable($name, $previous[$name], 'Process')
    }
}
if ($worker.WaitForExit(2500) -and $worker.ExitCode -ne 0) {
    throw "Echec du lancement. Voir $log.stderr.log"
}
Write-Output "PID $($worker.Id)"
Write-Output (Join-Path $out 'SUIVI.md')
Write-Output "$log.stderr.log"
