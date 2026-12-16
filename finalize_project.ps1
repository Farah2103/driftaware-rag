param(
    [ValidateRange(1,1000)][int]$NQueries = 30,
    [ValidateRange(1,1000)][int]$PolicyLimit = 30,
    [switch]$FullNlp,
    [switch]$SkipTests,
    [switch]$SkipComparison,
    [switch]$SkipV2Calibration,
    [switch]$SkipFinalRetrieval,
    [switch]$Trace
)
$ErrorActionPreference = 'Stop'
Set-Location $PSScriptRoot
$python = if (Test-Path '.venv/Scripts/python.exe') { (Resolve-Path '.venv/Scripts/python.exe').Path } else { 'python' }
$arguments = @('-m','scripts.finalize_project','--n-queries',"$NQueries",'--policy-limit',"$PolicyLimit")
if ($FullNlp) { $arguments += '--full-nlp' }
if ($SkipTests) { $arguments += '--skip-tests' }
if ($SkipComparison) { $arguments += '--skip-comparison' }
if ($SkipV2Calibration) { $arguments += '--skip-v2-calibration' }
if ($SkipFinalRetrieval) { $arguments += '--skip-final-retrieval' }
if ($Trace) { $arguments += '--trace' }
& $python @arguments
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
