param(
    [Parameter(Mandatory = $true)][string]$Python,
    [ValidateRange(1, 36)][int]$Jobs = 9
)
$ErrorActionPreference = 'Stop'
$RepoRoot = Split-Path -Parent $PSScriptRoot
$StatusPath = Join-Path $RepoRoot 'logs/w5_execution.json'
$Started = (Get-Date).ToString('o')
function Write-ExecutionStatus([string]$Stage, [int]$Code) {
    $Payload = [ordered]@{
        started = $Started
        updated = (Get-Date).ToString('o')
        stage = $Stage
        return_code = $Code
        jobs = $Jobs
        evidence_root = 'experiments/w5'
    } | ConvertTo-Json
    [IO.File]::WriteAllText($StatusPath, $Payload + "`n", [Text.UTF8Encoding]::new($false))
}
Push-Location $RepoRoot
try {
    $env:PYTHONIOENCODING = 'utf-8'
    Write-ExecutionStatus 'training' 0
    & $Python -u scripts/run_kscan.py --jobs $Jobs --threads 1 --output-root experiments/w5
    if ($LASTEXITCODE -ne 0) {
        Write-ExecutionStatus 'training_failed' $LASTEXITCODE
        exit $LASTEXITCODE
    }
    Write-ExecutionStatus 'building_artifacts' 0
    & $Python -u scripts/make_all.py --kscan-root experiments/w5
    if ($LASTEXITCODE -ne 0) {
        Write-ExecutionStatus 'artifact_build_failed' $LASTEXITCODE
        exit $LASTEXITCODE
    }
    Write-ExecutionStatus 'verified_artifacts_ready' 0
} catch {
    Write-ExecutionStatus 'supervisor_failed' 1
    throw
} finally {
    Pop-Location
}
