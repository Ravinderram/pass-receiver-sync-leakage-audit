$ErrorActionPreference = "Stop"
$py = "python"  # Python of the environment in requirements.txt
$matches7 = "J03WMX","J03WN1","J03WPY","J03WOH","J03WQQ","J03WOY","J03WR9"
Set-Location (Split-Path $PSScriptRoot)
function Invoke-Step { & $py @args; if ($LASTEXITCODE -ne 0) { throw "failed: $args" } }
Invoke-Step code\run_02_filter_design.py
foreach ($m in $matches7) {
    Invoke-Step code\run_01_reproduce.py $m
    Invoke-Step code\run_03_leakage_tests.py $m
    Invoke-Step code\run_04_databallpy.py $m
    Invoke-Step code\run_05_databallpy_dependency.py $m 10
    Invoke-Step code\run_07_metrics.py match $m
    Invoke-Step code\run_10_sweeps.py $m
    Invoke-Step code\run_11_verify_cache.py $m
    Invoke-Step code\run_13_databallpy_causal.py $m
    Invoke-Step code\run_15_proxy_real.py $m
}
Invoke-Step code\run_06_splits.py
Invoke-Step code\run_07_metrics.py table
Invoke-Step code\run_08_inference.py
Invoke-Step code\run_09_synthetic.py
Invoke-Step code\run_12_tables.py
Invoke-Step code\run_14_counts_and_proxy.py
Invoke-Step code\run_21_pool.py
Invoke-Step code\run_16_figures.py
Invoke-Step code\run_17_deliverables.py
Invoke-Step code\run_18_extra.py
