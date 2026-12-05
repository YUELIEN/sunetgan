# Windows version of run_all.sh: train and test the 9 models of sunetgan/train.py
# with seeds 0, 1, 2 on the local GPU, in the priority order of Reproduction_SPEC.md
# section 7 (or only the models given on the command line). Finished runs (DONE file,
# 944 test images made from the current final_G.pt) are skipped, and interrupted runs
# resume from checkpoint.pt, so the same command can simply be run again after a
# crash, reboot or Windows update.
#
#   powershell -ExecutionPolicy Bypass -File run_local.ps1 -Data D:\sunetgan\processed\unaligned -Runs D:\sunetgan\runs [model ...]
param(
    [Parameter(Mandatory = $true)][string]$Data,
    [Parameter(Mandatory = $true)][string]$Runs,
    [int[]]$Seeds = @(0, 1, 2),
    [Parameter(ValueFromRemainingArguments = $true)][string[]]$Models
)
$ErrorActionPreference = "Stop"
$Here = $PSScriptRoot
# A trailing backslash would escape the closing quote when the paths are passed to python.
$Data, $Runs = @($Data, $Runs) | ForEach-Object { $_.TrimEnd('\', '/') }
if (-not $Models) {
    $Models = @("sunetgan", "netD_A", "cyclegan", "netG_F", "netG_C", "netG_E", "netG_A", "netG_B", "netG_D")
}

foreach ($m in $Models) {
    foreach ($s in $Seeds) {
        $run = Join-Path $Runs "${m}_seed$s"
        $fake = Join-Path $run "test_fake_B"
        $nFake = 0
        if (Test-Path $fake) { $nFake = @(Get-ChildItem $fake -Filter *.png).Count }
        # Finished = trained (DONE), 944 test images, and test_fake_B/SOURCE names the current weights.
        $sourceOk = $false
        $weights = Join-Path $run "final_G.pt"
        $source = Join-Path $fake "SOURCE"
        if ((Test-Path $weights) -and (Test-Path $source)) {
            $want = "final_G.pt sha1=" + (Get-FileHash $weights -Algorithm SHA1).Hash.ToLower()
            $sourceOk = ((Get-Content $source -Raw).Trim() -eq $want)
        }
        if ((Test-Path (Join-Path $run "DONE")) -and $nFake -eq 944 -and $sourceOk) {
            Write-Host "skip $m seed $s (done)"
            continue
        }
        Write-Host "=== $m seed $s ==="
        if (-not (Test-Path (Join-Path $run "DONE"))) {
            python "$Here\sunetgan\train.py" --dataroot $Data --model $m --seed $s --out $Runs
            if ($LASTEXITCODE -ne 0) { throw "train.py failed ($m seed $s)" }
        }
        python "$Here\sunetgan\test.py" --dataroot $Data --run $run
        if ($LASTEXITCODE -ne 0) { throw "test.py failed ($m seed $s)" }
    }
}
