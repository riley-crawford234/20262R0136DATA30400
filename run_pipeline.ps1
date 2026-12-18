# Windows version of run_pipeline.sh. If a step fails, it is retried and continues
# from the last save. After a power-off, run this script again; finished steps are skipped.
#   powershell -ExecutionPolicy Bypass -File run_pipeline.ps1
$Host.UI.RawUI.WindowTitle = "TRAINING - DO NOT CLOSE"
Set-Location $PSScriptRoot
$python = "$env:USERPROFILE\anaconda3\envs\torchenv\python.exe"
$log = Join-Path $PSScriptRoot "outputs\logs\mpnet_base_pipeline.log"
New-Item -ItemType Directory -Force (Split-Path $log) | Out-Null
$env:PYTHONUNBUFFERED = "1"

$steps = @(
    "train_mpnet.py --epoch 2",       # stage 1, validate its epoch-2 checkpoint
    "train_mpnet_hard.py",            # stage 2, validate the final model
    "train_mpnet_hard.py --submit",   # final Kaggle CSV
    "train_mpnet.py --epoch 2 --submit"  # stage-1 Kaggle CSV for the results table
)
foreach ($step in $steps) {
    for ($attempt = 1; $attempt -le 5; $attempt++) {
        "=== $(Get-Date) START $step (attempt $attempt)" | Tee-Object -FilePath $log -Append
        cmd /c "`"$python`" $step 2>&1" | Tee-Object -FilePath $log -Append
        if ($LASTEXITCODE -eq 0) { break }
        "=== $(Get-Date) FAILED $step (exit $LASTEXITCODE)" | Tee-Object -FilePath $log -Append
        if ($attempt -eq 5) { "=== PIPELINE STOPPED" | Tee-Object -FilePath $log -Append; exit 1 }
        Start-Sleep -Seconds 60
    }
}
"=== $(Get-Date) PIPELINE DONE" | Tee-Object -FilePath $log -Append
