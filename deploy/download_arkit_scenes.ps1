# Download ARKitScenes 3DOD scene zips (official Apple CDN, no auth required).
# Selects the first N Training video_ids from 3dod_train_val_splits.csv, skipping
# already-downloaded scenes. Verified URL pattern from official download_data.py:
#   https://docs-assets.developer.apple.com/ml-research/datasets/arkitscenes/v1/threedod/Training/<id>.zip
# Read-only w.r.t. any existing data: skips existing extracted dirs, no overwrite.
param(
    [string]$Root = "C:\Users\JLY\Desktop\房屋\ARKitScenes_2scenes",
    [int]$TargetTotal = 10,
    [int]$TimeoutSec = 600
)

$ErrorActionPreference = 'Continue'
$base = 'https://docs-assets.developer.apple.com/ml-research/datasets/arkitscenes/v1/threedod/Training'
$log = Join-Path $Root 'download.log'
function Log($msg) {
    $line = "[{0}] {1}" -f (Get-Date -Format 'yyyy-MM-ddTHH:mm:ss'), $msg
    Write-Output $line
    Add-Content -Path $log -Value $line
}

$csv = Join-Path $Root '3dod_train_val_splits.csv'
$ids = Import-Csv $csv | Where-Object { $_.fold -eq 'Training' } | ForEach-Object { $_.video_id }
Log ("Training scenes in CSV: " + $ids.Count)

# existing = extracted dirs with a 3dod json
$existing = @{}
Get-ChildItem -Directory $Root | ForEach-Object { $existing[$_.Name] = $true }
Log ("Existing scenes: " + (($existing.Keys | Sort-Object) -join ','))

$downloaded = 0
$skipped = 0
$failed = @()
foreach ($id in $ids) {
    $count = $existing.Count
    if ($count -ge $TargetTotal) { Log "Reached target $TargetTotal scenes; stopping."; break }
    if ($existing.ContainsKey($id)) { $skipped++; continue }

    $zipPath = Join-Path $Root "$id.zip"
    $dstDir = Join-Path $Root $id
    $url = "$base/$id.zip"
    try {
        if (-not (Test-Path $zipPath)) {
            Log "DOWNLOAD $id -> $zipPath"
            Invoke-WebRequest -Uri $url -OutFile $zipPath -TimeoutSec $TimeoutSec -ErrorAction Stop
        } else {
            Log "ZIP EXISTS $id (resume/skip)"
        }
        if (-not (Test-Path $dstDir)) {
            Log "EXTRACT $id"
            Expand-Archive -LiteralPath $zipPath -DestinationPath $dstDir -Force
        }
        # verify a 3dod json exists inside
        $json = Get-ChildItem -Path $dstDir -Recurse -Filter '*_3dod_annotation.json' -ErrorAction SilentlyContinue | Select-Object -First 1
        if ($null -eq $json) { throw "no 3dod annotation json after extract" }
        $existing[$id] = $true
        $downloaded++
        Log "OK $id (json=$($json.FullName)) total=$($existing.Count)"
    } catch {
        $failed += $id
        Log "FAIL $id : $($_.Exception.Message)"
    }
}
Log ("DONE downloaded=$downloaded skipped=$skipped failed=$($failed.Count) total_scenes=$($existing.Count)")
Log ("SCENE_IDS " + (($existing.Keys | Sort-Object) -join ','))
