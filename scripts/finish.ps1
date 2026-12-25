# Runs everything that is left, unattended: tests, benchmark, the reruns after the code review,
# charts, analysis and export.
# Usage, from the project folder:  powershell -ExecutionPolicy Bypass -File .\scripts\finish.ps1
# Output goes to results\finish.log. Finished runs are skipped, so it is safe to run again.
# To start from a later step:  .\scripts\finish.ps1 -From analysis   (matches the start of a step name)

param([string]$From = '')
Set-Location (Split-Path -Parent $PSScriptRoot)
$py  = '.\.venv\Scripts\python.exe'
$log = 'results\finish.log'
New-Item -ItemType Directory -Force results | Out-Null
"started $(Get-Date -Format 'yyyy-MM-dd HH:mm:ss') $From" | Out-File $log -Append -Encoding ascii

$steps = @(
    @('tests',                 '-m pytest -q'),
    @('benchmark',             '-m tinylm.bench'),
    @('phase 4b runs',         '-m tinylm.experiments run phase4b'),
    @('reruns after review',   '-m tinylm.experiments run fixes'),
    @('charts',                '-m tinylm.report'),
    @('analysis: final model', '-m tinylm.analyze --run ablate-final'),
    @('analysis: large model', '-m tinylm.analyze --run scaling-large-40m'),
    @('export',                '-m tinylm.export --run ablate-final --out web')
)
$started = -not $From
foreach ($s in $steps) {
    if (-not $started) {
        if ($s[0].StartsWith($From)) { $started = $true } else { continue }
    }
    $line = "=== $($s[0])  $(Get-Date -Format HH:mm:ss)"
    Write-Host $line
    $line | Out-File $log -Append -Encoding ascii
    cmd /c "$py $($s[1]) >> $log 2>&1"
    if ($LASTEXITCODE -ne 0) {
        Write-Host "FAILED: $($s[0]). See $log"
        "FAILED: $($s[0])" | Out-File $log -Append -Encoding ascii
        exit 1
    }
}
"ALL DONE $(Get-Date -Format 'yyyy-MM-dd HH:mm:ss')" | Out-File $log -Append -Encoding ascii
Write-Host 'All done. Results are in results\ and the demo model is in web\'
