param([string]$Run = 'C:\Users\zyren\cs224w_ri_runs\runs\ri18_20261209_a')
$ErrorActionPreference = 'Stop'
$taskRoot = 'C:\Users\zyren\cs224w_ri_runs'
$codeRoot = Join-Path $taskRoot 'code'
$pythonPath = 'C:\Users\zyren\venvs\cs224w-cuda\Scripts\python.exe'
$env:CS224W_DATA = Join-Path $taskRoot 'data'
$env:PYTHONPATH = Join-Path $taskRoot 'dependencies'
$env:PYTHONUTF8 = '1'
$supervisorLock = Join-Path $Run 'supervisor.lock'
if (Test-Path -LiteralPath $supervisorLock) { throw 'Supervisor lock exists; verify it is stale before restarting.' }
[System.IO.File]::WriteAllText($supervisorLock, [string]$PID)
Add-Type -TypeDefinition @'
using System.Runtime.InteropServices;
public static class ResearchRunPower {
    [DllImport("kernel32.dll", SetLastError=true)]
    public static extern uint SetThreadExecutionState(uint flags);
}
'@
# Keep this supervised computation awake without changing the user's power plan.
$wakeResult = [ResearchRunPower]::SetThreadExecutionState([uint32]2147483649)
@{ pid=$PID; success=($wakeResult -ne 0); previous_state=$wakeResult } | ConvertTo-Json | Set-Content -LiteralPath (Join-Path $Run 'wake_request.json')
try {
    while (-not (Test-Path -LiteralPath (Join-Path $Run 'STOP'))) {
        $processes = Get-CimInstance Win32_Process -Filter "Name='python.exe'"
        $jobs = @(
            @{ Script='ri_continuous_zr.py'; Extra=@(); Marker='' },
            @{ Script='ri_cpu_zr.py'; Extra=@(); Marker=''; CompleteFile='cpu_results.json' },
            @{ Script='ri_score_zr.py'; Extra=@(); Marker='' },
            @{ Script='ri_graph_zr.py'; Extra=@(); Marker=''; CompleteFile='graph_results.json' },
            @{ Script='ri21_zr.py'; Extra=@(); Marker=''; CompleteFile='ri21_results.json' },
            @{ Script='ri_prepare_zr.py'; Extra=@(); Marker='' },
            @{ Script='ri15_lightgbm_zr.py'; Extra=@('--shards','2','--shard-index','0'); Marker='--shard-index 0'; CompleteFile='ri15_results.json' },
            @{ Script='ri15_lightgbm_zr.py'; Extra=@('--shards','2','--shard-index','1'); Marker='--shard-index 1'; CompleteFile='ri15_results.json' },
            @{ Script='ri01_enet_zr.py'; Extra=@('--shards','4','--shard-index','0'); Marker='--shard-index 0'; CompleteFile='ri01_results.json' },
            @{ Script='ri01_enet_zr.py'; Extra=@('--shards','4','--shard-index','1'); Marker='--shard-index 1'; CompleteFile='ri01_results.json' },
            @{ Script='ri01_enet_zr.py'; Extra=@('--shards','4','--shard-index','2'); Marker='--shard-index 2'; CompleteFile='ri01_results.json' },
            @{ Script='ri01_enet_zr.py'; Extra=@('--shards','4','--shard-index','3'); Marker='--shard-index 3'; CompleteFile='ri01_results.json' },
            @{ Script='ri01b_convergence_zr.py'; Extra=@('--shards','6','--shard-index','0'); Marker='--shard-index 0'; CompleteFile='ri01b_results.json' },
            @{ Script='ri01b_convergence_zr.py'; Extra=@('--shards','6','--shard-index','1'); Marker='--shard-index 1'; CompleteFile='ri01b_results.json' },
            @{ Script='ri01b_convergence_zr.py'; Extra=@('--shards','6','--shard-index','2'); Marker='--shard-index 2'; CompleteFile='ri01b_results.json' },
            @{ Script='ri01b_convergence_zr.py'; Extra=@('--shards','6','--shard-index','3'); Marker='--shard-index 3'; CompleteFile='ri01b_results.json' },
            @{ Script='ri01b_convergence_zr.py'; Extra=@('--shards','6','--shard-index','4'); Marker='--shard-index 4'; CompleteFile='ri01b_results.json' },
            @{ Script='ri01b_convergence_zr.py'; Extra=@('--shards','6','--shard-index','5'); Marker='--shard-index 5'; CompleteFile='ri01b_results.json' },
            @{ Script='ri01c_convergence_zr.py'; Extra=@('--data-root','C:\Users\zyren\cs224w_ri_runs\data'); Marker=''; CompleteRootFile='ri01c_complete.json' },
            @{ Script='ri01c_replay_zr.py'; Extra=@('--data-root','C:\Users\zyren\cs224w_ri_runs\data','--follow'); Marker=''; CompleteRootFile='ri01c_replay_audits.json' },
            @{ Script='ri18b_embeddings_zr.py'; Extra=@(); Marker=''; CompleteFile='ri18b_results.json' },
            @{ Script='ri09d_prepare_zr.py'; Extra=@('--shards','4','--shard-index','0'); Marker='--shard-index 0'; CompleteFile='ri09d_prepared.json'; ShardCount=4; ShardIndex=0 },
            @{ Script='ri09d_prepare_zr.py'; Extra=@('--shards','4','--shard-index','1'); Marker='--shard-index 1'; CompleteFile='ri09d_prepared.json'; ShardCount=4; ShardIndex=1 },
            @{ Script='ri09d_prepare_zr.py'; Extra=@('--shards','4','--shard-index','2'); Marker='--shard-index 2'; CompleteFile='ri09d_prepared.json'; ShardCount=4; ShardIndex=2 },
            @{ Script='ri09d_prepare_zr.py'; Extra=@('--shards','4','--shard-index','3'); Marker='--shard-index 3'; CompleteFile='ri09d_prepared.json'; ShardCount=4; ShardIndex=3 },
            @{ Script='ri09d_parent_zr.py'; Extra=@('--shards','2','--shard-index','0','--wait-for-ri16'); Marker='--shard-index 0'; CompleteFile='ri09d_parent_complete.json'; ShardCount=2; ShardIndex=0 },
            @{ Script='ri09d_parent_zr.py'; Extra=@('--shards','2','--shard-index','1','--wait-for-ri16'); Marker='--shard-index 1'; CompleteFile='ri09d_parent_complete.json'; ShardCount=2; ShardIndex=1 },
            @{ Script='ri09d_corrections_zr.py'; Extra=@('--shards','2','--shard-index','0'); Marker='--shard-index 0'; CompleteFile='ri09d_results.json'; ShardCount=2; ShardIndex=0 },
            @{ Script='ri09d_corrections_zr.py'; Extra=@('--shards','2','--shard-index','1'); Marker='--shard-index 1'; CompleteFile='ri09d_results.json'; ShardCount=2; ShardIndex=1 },
            @{ Script='ri18d_robust_rotations_zr.py'; Extra=@('--shards','2','--shard-index','0'); Marker='--shard-index 0'; CompleteFile='ri18d_results.json'; ShardCount=2; ShardIndex=0 },
            @{ Script='ri18d_robust_rotations_zr.py'; Extra=@('--shards','2','--shard-index','1','--wait-for-corrections'); Marker='--shard-index 1'; CompleteFile='ri18d_results.json'; ShardCount=2; ShardIndex=1 },
            @{ Script='ri21b_ple_zr.py'; Extra=@('--shards','2','--shard-index','0'); Marker='--shard-index 0'; CompleteFile='ri21b_results.json'; ShardCount=2; ShardIndex=0 },
            @{ Script='ri21b_ple_zr.py'; Extra=@('--shards','2','--shard-index','1'); Marker='--shard-index 1'; CompleteFile='ri21b_results.json'; ShardCount=2; ShardIndex=1 },
            @{ Script='ri11d_corrections_zr.py'; Extra=@('--shards','2','--shard-index','0'); Marker='--shard-index 0'; CompleteFile='ri11d_results.json'; ShardCount=2; ShardIndex=0 },
            @{ Script='ri11d_corrections_zr.py'; Extra=@('--shards','2','--shard-index','1'); Marker='--shard-index 1'; CompleteFile='ri11d_results.json'; ShardCount=2; ShardIndex=1 },
            @{ Script='ri04d_train_zr.py'; Extra=@('--prepare-only','--shards','2','--shard-index','0'); Marker='--prepare-only --shards 2 --shard-index 0'; CompleteFile='ri04d_graph_ready.json'; ShardCount=2; ShardIndex=0 },
            @{ Script='ri04d_train_zr.py'; Extra=@('--prepare-only','--shards','2','--shard-index','1'); Marker='--prepare-only --shards 2 --shard-index 1'; CompleteFile='ri04d_graph_ready.json'; ShardCount=2; ShardIndex=1 },
            @{ Script='ri04d_train_zr.py'; Extra=@('--train','--shards','2','--shard-index','0'); Marker='--train --shards 2 --shard-index 0'; CompleteFile='ri04d_results.json'; ShardCount=2; ShardIndex=0 },
            @{ Script='ri04d_train_zr.py'; Extra=@('--train','--shards','2','--shard-index','1'); Marker='--train --shards 2 --shard-index 1'; CompleteFile='ri04d_results.json'; ShardCount=2; ShardIndex=1 },
            @{ Script='ri05e_year_loss_zr.py'; Extra=@('--shards','2','--shard-index','0'); Marker='--shard-index 0'; CompleteFile='ri05e_results.json'; ShardCount=2; ShardIndex=0 },
            @{ Script='ri05e_year_loss_zr.py'; Extra=@('--shards','2','--shard-index','1'); Marker='--shard-index 1'; CompleteFile='ri05e_results.json'; ShardCount=2; ShardIndex=1 },
            @{ Script='ri04d_replay_zr.py'; Extra=@('--follow'); Marker=''; CompleteRootFile='ri04d_replay_audits.json' },
            @{ Script='ri05e_replay_zr.py'; Extra=@('--follow'); Marker=''; CompleteRootFile='ri05e_replay_audits.json' },
            @{ Script='ri18f_year_ple_zr.py'; Extra=@('--shards','2','--shard-index','0'); Marker='--shard-index 0'; CompleteFile='ri18f_results.json'; ShardCount=2; ShardIndex=0 },
            @{ Script='ri18f_year_ple_zr.py'; Extra=@('--shards','2','--shard-index','1'); Marker='--shard-index 1'; CompleteFile='ri18f_results.json'; ShardCount=2; ShardIndex=1 },
            @{ Script='ri18f_replay_zr.py'; Extra=@('--follow'); Marker=''; CompleteRootFile='ri18f_replay_audits.json' },
            @{ Script='ri16b_ple_rotations_zr.py'; Extra=@(); Marker=''; CompleteFile='ri16b_results.json' },
            @{ Script='ri16_rotations_zr.py'; Extra=@('--shards','2','--shard-index','0'); Marker='--shard-index 0'; CompleteFile='ri16_results.json'; ShardCount=2; ShardIndex=0 },
            @{ Script='ri16_rotations_zr.py'; Extra=@('--shards','2','--shard-index','1','--wait-for-ri21'); Marker='--shard-index 1'; CompleteFile='ri16_results.json'; ShardCount=2; ShardIndex=1 }
        )
        foreach ($job in $jobs) {
            $scriptName = $job.Script
            $matching = @($processes | Where-Object { $_.CommandLine -and $_.CommandLine.Contains($scriptName) -and $_.CommandLine.Contains($Run) -and (($job.Marker -eq '') -or $_.CommandLine.Contains($job.Marker)) })
            if ($job.CompleteRootFile) {
                $rootResult = Join-Path $Run $job.CompleteRootFile
                $rootComplete = $false
                if (Test-Path -LiteralPath $rootResult) { $rootComplete = (Get-Content -LiteralPath $rootResult -Raw | ConvertFrom-Json).all_passed -eq $true }
                if ($rootComplete) {
                    foreach ($completedWorker in $matching) { Stop-Process -Id $completedWorker.ProcessId -ErrorAction SilentlyContinue }
                    if ($matching.Count) { Add-Content -LiteralPath (Join-Path $Run 'supervisor.log') -Value "$(Get-Date -Format o) retired verified $scriptName" }
                    continue
                }
            }
            if ($job.CompleteFile) {
                $resultManifest = Get-Content -LiteralPath (Join-Path $Run 'manifest.json') -Raw | ConvertFrom-Json
                $resultsComplete = $true
                for ($resultUnit = 0; $resultUnit -lt $resultManifest.units; $resultUnit++) {
                    if ($job.ShardCount -and (($resultUnit % [int]$job.ShardCount) -ne [int]$job.ShardIndex)) { continue }
                    $resultSeed = [int][Math]::Floor($resultUnit / 5)
                    $resultFold = $resultUnit % 5
                    if (-not (Test-Path -LiteralPath (Join-Path $Run "s${resultSeed}_f${resultFold}\$($job.CompleteFile)"))) { $resultsComplete = $false }
                }
                if ($resultsComplete) {
                    foreach ($completedWorker in $matching) { Stop-Process -Id $completedWorker.ProcessId -ErrorAction SilentlyContinue }
                    if ($matching.Count) { Add-Content -LiteralPath (Join-Path $Run 'supervisor.log') -Value "$(Get-Date -Format o) retired completed $scriptName $($job.Marker)" }
                    continue
                }
            }
            if ($scriptName -in @('ri15_lightgbm_zr.py','ri01_enet_zr.py','ri01b_convergence_zr.py','ri09d_prepare_zr.py','ri01c_convergence_zr.py','ri01c_replay_zr.py')) {
                foreach ($activeWorker in $matching) {
                    $activeProcess = Get-Process -Id $activeWorker.ProcessId -ErrorAction SilentlyContinue
                    if ($activeProcess) {
                        try { $activeProcess.PriorityClass = 'BelowNormal' }
                        catch { Add-Content -LiteralPath (Join-Path $Run 'supervisor.log') -Value "Priority update failed for PID $($activeWorker.ProcessId): $($_.Exception.Message)" }
                    }
                }
            }
            if ($matching.Count -gt 0) { continue }
            if ($scriptName -eq 'ri_prepare_zr.py') {
                $prepManifest = Get-Content -LiteralPath (Join-Path $Run 'manifest.json') -Raw | ConvertFrom-Json
                $allPrepared = $true
                for ($prepUnit = 0; $prepUnit -lt $prepManifest.units; $prepUnit++) {
                    $prepSeed = [int][Math]::Floor($prepUnit / 5)
                    $prepFold = $prepUnit % 5
                    if (-not (Test-Path -LiteralPath (Join-Path $Run "s${prepSeed}_f${prepFold}\prepared.pt"))) { $allPrepared = $false }
                }
                if ($allPrepared) { continue }
            }
            if ($scriptName -eq 'ri_continuous_zr.py') {
                $manifest = Get-Content -LiteralPath (Join-Path $Run 'manifest.json') -Raw | ConvertFrom-Json
                $allDone = $true
                for ($unit = 0; $unit -lt $manifest.units; $unit++) {
                    $seed = [int][Math]::Floor($unit / 5)
                    $fold = $unit % 5
                    foreach ($cfg in $manifest.configs) {
                        for ($rep = 0; $rep -lt 3; $rep++) {
                            $donePath = Join-Path $Run "s${seed}_f${fold}\$($cfg.id)_r${rep}\done.pt"
                            if (-not (Test-Path -LiteralPath $donePath)) { $allDone = $false }
                        }
                    }
                }
                if ($allDone) { continue }
                # No matching runner remains: its queue lock is stale.
                $runnerLock = Join-Path $Run 'runner.lock'
                if (Test-Path -LiteralPath $runnerLock) { Remove-Item -LiteralPath $runnerLock }
            }
            $stamp = Get-Date -Format 'yyyyMMdd_HHmmss'
            $label = $scriptName + ($job.Marker -replace '[^a-zA-Z0-9]','_')
            $stdout = Join-Path $Run "restart_${label}_${stamp}.stdout.log"
            $stderr = Join-Path $Run "restart_${label}_${stamp}.stderr.log"
            $child = Start-Process -FilePath $pythonPath -ArgumentList (@("scripts\$scriptName",'--run',$Run) + $job.Extra) -WorkingDirectory $codeRoot -WindowStyle Hidden -RedirectStandardOutput $stdout -RedirectStandardError $stderr -PassThru
            Add-Content -LiteralPath (Join-Path $Run 'supervisor.log') -Value "$stamp restarted $label PID $($child.Id)"
        }
        Start-Sleep -Seconds 20
    }
} finally {
    $null = [ResearchRunPower]::SetThreadExecutionState([uint32]2147483648)
    Remove-Item -LiteralPath $supervisorLock -ErrorAction SilentlyContinue
}
