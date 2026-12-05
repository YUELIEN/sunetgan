# Windows: train and test the official U-GAT-IT (light) and Pix2Pix baselines with
# seeds 0, 1, 2 on the local GPU, then convert their outputs with collect_external.py
# into <Runs>\ugatit_seed<s>\ and <Runs>\pix2pix_seed<s>\. Same settings as the Colab
# notebooks (Reproduction_SPEC.md section 3). Seeds with 944 collected images are
# skipped. An interrupted U-GAT-IT seed resumes from its last saved model (every
# 10,000 iterations); an interrupted Pix2Pix seed is trained again from the start.
#
#   powershell -ExecutionPolicy Bypass -File run_baselines_local.ps1 -Data D:\sunetgan\processed -Runs D:\sunetgan\runs -Ext D:\sunetgan\external [ugatit] [pix2pix]
#
# -Ext must contain the two official repositories as prepared by colab_setup.ipynb
# section 6 (UGATIT.py already patched: no ".next()" left). Output of each step goes
# to <Ext>\logs\; watch it with: Get-Content <log> -Tail 3 -Wait
param(
    [Parameter(Mandatory = $true)][string]$Data,
    [Parameter(Mandatory = $true)][string]$Runs,
    [Parameter(Mandatory = $true)][string]$Ext,
    [Parameter(ValueFromRemainingArguments = $true)][string[]]$Which
)
$ErrorActionPreference = "Stop"
$Code = $PSScriptRoot
# A trailing backslash would escape the closing quote when the paths are passed to python.
$Data, $Runs, $Ext = @($Data, $Runs, $Ext) | ForEach-Object { $_.TrimEnd('\', '/') }
if (-not $Which) { $Which = @("ugatit", "pix2pix") }
$Logs = Join-Path $Ext "logs"
New-Item -ItemType Directory -Force $Logs | Out-Null

# Run python with the given arguments in folder $Dir; stdout and stderr go to log files.
function Invoke-Python($Dir, $PyArgs, $Log) {
    $quoted = $PyArgs | ForEach-Object { '"' + $_.TrimEnd('\') + '"' }
    $stamp = Get-Date -Format "yyyyMMdd_HHmmss"
    $out = Join-Path $Logs "${Log}_$stamp.log"
    Write-Host "  log: $out"
    $p = Start-Process python -ArgumentList $quoted -WorkingDirectory $Dir -NoNewWindow -Wait -PassThru `
        -RedirectStandardOutput $out -RedirectStandardError "$out.err"
    if ($p.ExitCode -ne 0) { throw "python failed (exit $($p.ExitCode)); see $out.err" }
    return $out
}

function Test-Collected($Kind, $Seed) {
    $d = Join-Path $Runs "${Kind}_seed$Seed\test_fake_B"
    return (Test-Path $d) -and (@(Get-ChildItem $d -Filter *.png).Count -eq 944)
}

$Seeded = Join-Path $Code "run_seeded.py"
$Collect = Join-Path $Code "collect_external.py"
$TestA = Join-Path $Data "unaligned\testA"

if ($Which -contains "ugatit") {
    $UG = Join-Path $Ext "UGATIT-pytorch"
    if (-not (Test-Path "$UG\UGATIT.py")) { throw "UGATIT-pytorch not found under $Ext" }
    if (Select-String -Path "$UG\UGATIT.py" -Pattern '\.next\(\)' -Quiet) {
        throw "UGATIT.py still uses .next(); apply the compatibility fix of colab_setup.ipynb section 6"
    }
    $UgRes = Join-Path $Ext "ugatit_results"
    foreach ($s in 0, 1, 2) {
        if (Test-Collected "ugatit" $s) { Write-Host "skip U-GAT-IT seed $s (done)"; continue }
        Write-Host "=== U-GAT-IT seed $s ==="
        $name = "CUFSF_seed$s"
        $ds = Join-Path $UG "dataset\$name"
        if (-not (Test-Path "$ds\testB")) {
            New-Item -ItemType Directory -Force (Join-Path $UG "dataset") | Out-Null
            Copy-Item -Recurse (Join-Path $Data "unaligned") $ds
        }
        $common = @("--dataset", $name, "--light", "True", "--iteration", "50000", "--save_freq", "10000",
                    "--result_dir", $UgRes)
        $final = Join-Path $UgRes "$name\model\${name}_params_0050000.pt"
        if (-not (Test-Path $final)) {
            Invoke-Python $UG (@($Seeded, "--seed", "$s", "main.py") + $common + @("--phase", "train", "--resume", "True")) "ugatit_seed${s}_train" | Out-Null
        }
        Invoke-Python $UG (@($Seeded, "--seed", "$s", "main.py") + $common + @("--phase", "test")) "ugatit_seed${s}_test" | Out-Null
        Invoke-Python $Code @($Collect, "ugatit", "--src", (Join-Path $UgRes "$name\test"), "--testA", $TestA,
                              "--out", $Runs, "--seed", "$s") "ugatit_seed${s}_collect" | Out-Null
        if (-not (Test-Collected "ugatit" $s)) { throw "U-GAT-IT seed ${s}: fewer than 944 collected images" }
    }
}

if ($Which -contains "pix2pix") {
    $P2P = Join-Path $Ext "pytorch-CycleGAN-and-pix2pix"
    if (-not (Test-Path "$P2P\train.py")) { throw "pytorch-CycleGAN-and-pix2pix not found under $Ext" }
    $help = Get-Content (Invoke-Python $P2P @("train.py", "--help") "pix2pix_help") -Raw
    $noDisplay = @()
    if ($help -match "--display_id") { $noDisplay = @("--display_id", "0") }   # no visdom server
    $Ckpt = Join-Path $Ext "p2p_checkpoints"
    $Res = Join-Path $Ext "p2p_results"
    foreach ($s in 0, 1, 2) {
        if (Test-Collected "pix2pix" $s) { Write-Host "skip Pix2Pix seed $s (done)"; continue }
        Write-Host "=== Pix2Pix seed $s ==="
        $name = "pix2pix_seed$s"
        $opts = @("--dataroot", (Join-Path $Data "aligned"), "--name", $name, "--model", "pix2pix",
                  "--direction", "AtoB", "--checkpoints_dir", $Ckpt)
        if (-not (Test-Path (Join-Path $Ckpt "$name\200_net_G.pth"))) {
            Invoke-Python $P2P (@($Seeded, "--seed", "$s", "train.py") + $opts + $noDisplay) "pix2pix_seed${s}_train" | Out-Null
        }
        Invoke-Python $P2P (@($Seeded, "--seed", "$s", "test.py") + $opts + @("--num_test", "1000", "--results_dir", $Res)) "pix2pix_seed${s}_test" | Out-Null
        Invoke-Python $Code @($Collect, "pix2pix", "--src", (Join-Path $Res "$name\test_latest\images"), "--testA", $TestA,
                              "--out", $Runs, "--seed", "$s") "pix2pix_seed${s}_collect" | Out-Null
        if (-not (Test-Collected "pix2pix" $s)) { throw "Pix2Pix seed ${s}: fewer than 944 collected images" }
    }
}
Write-Host "baselines finished"
