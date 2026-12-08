# Run the three residual-PPO experiments back to back.
#
# Sequential on purpose: each run wants all 16 threads for its simulators, so
# running them in parallel would only make all three slower.
#
# Redirect through Start-Process, NOT PowerShell's `>`. A native command's stdout
# piped through `>` is buffered until several kilobytes accumulate, which leaves a
# freshly started run's log empty and makes it impossible to watch.

$vpy  = "D:\smart-building\venv\Scripts\python.exe"
$root = "D:\smart-building"
$logs = "$root\logs"
New-Item -ItemType Directory -Force -Path $logs | Out-Null

$env:MPLBACKEND       = 'Agg'
$env:MPLCONFIGDIR     = "$root\tmp\mpl"
$env:PYTHONUNBUFFERED = '1'

$experiments = @(
  @{ tag = 'A_mask'; extra = @('--mask-rule-channels') },
  @{ tag = 'B_band'; extra = @('--zone-mode', 'band') },
  @{ tag = 'C_pred'; extra = @('--pred-coef', '0.25') },
  @{ tag = 'D_zdyn'; extra = @('--pred-coef', '0.25', '--zone-dyn-coef', '0.25', '--curriculum') }
)

$common = @(
  "-u", "$root\tools\train_ppo.py",
  "--base", "smart_rule", "--obs-norm", "--steps", "400000", "--workers", "16",
  "--rollout", "256", "--epochs", "4", "--lr", "3e-4",
  "--refresh-every", "20", "--eval-every", "30", "--eval-slices", "3",
  "--eval-split", "holdout_building", "--save-every", "5"
)

foreach ($e in $experiments) {
  $tag  = $e.tag
  $ckpt = "$root\checkpoints\ppo_$tag.pt"
  "[$(Get-Date -Format 'HH:mm:ss')] START $tag" |
    Tee-Object -FilePath "$logs\experiments.log" -Append

  $argList = $common + $e.extra + @("--save", $ckpt)
  $p = Start-Process -FilePath $vpy -ArgumentList $argList `
        -RedirectStandardOutput "$logs\exp_$tag.log" `
        -RedirectStandardError  "$logs\exp_$tag.err" `
        -WindowStyle Hidden -PassThru -Wait

  "[$(Get-Date -Format 'HH:mm:ss')] END   $tag  exit=$($p.ExitCode)" |
    Tee-Object -FilePath "$logs\experiments.log" -Append
}

"[$(Get-Date -Format 'HH:mm:ss')] ALL DONE" |
  Tee-Object -FilePath "$logs\experiments.log" -Append
