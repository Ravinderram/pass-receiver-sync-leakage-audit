$ErrorActionPreference = "Stop"
$py = "python"  # Python of the environment in requirements.txt
$matches7 = "J03WPY","J03WOH","J03WQQ","J03WOY","J03WR9","J03WMX","J03WN1"
Set-Location (Split-Path $PSScriptRoot)
function Invoke-Step { & $py -B @args; if ($LASTEXITCODE -ne 0) { throw "failed: $args" } }
Invoke-Step scripts\run_01_dataset.py
foreach ($m in $matches7) { Invoke-Step scripts\run_02_build.py $m; Invoke-Step scripts\run_05_filters_match.py $m }
foreach ($s in "run_03_predict","run_04_selection","run_06_filters","run_07_sync","run_08_statistics","run_09_figures") { Invoke-Step "scripts\$s.py" }
