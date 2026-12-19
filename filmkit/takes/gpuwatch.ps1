# gpuwatch.ps1 [-LimitGB 2.5] [-Minutes 14] [-IdleSec 0] [-Url http://127.0.0.1:8188]
#
# Watches ComfyUI while a take renders (Windows; reads the GPU Process Memory performance counters). If ComfyUI's
# Python spills more than LimitGB of video memory into shared (system) memory on two checks in a row, it interrupts the
# running ComfyUI job: that state is a crawl at best, and a lipsync take that filled a 24 GB card that way once took
# the machine down. Ends when ComfyUI's queue is empty. Only ever calls /interrupt.
#
# -IdleSec N: for a batch, end only after the queue has stayed empty N seconds (takes go in one after another).
# -Url: the ComfyUI server (default: the COMFY_URL environment variable, else http://127.0.0.1:8188).
# Run it alongside takes/take.py, takes/lip.py or a batch:  powershell -File filmkit/takes/gpuwatch.ps1 -IdleSec 120
param([double]$LimitGB = 2.5, [int]$Minutes = 14, [int]$IdleSec = 0, [string]$Url = '')
if (-not $Url) { $Url = $env:COMFY_URL }
if (-not $Url) { $Url = 'http://127.0.0.1:8188' }
$Url = $Url.TrimEnd('/')
$idleSince = $null
$deadline = (Get-Date).AddMinutes($Minutes)
$over = 0; $peakShared = 0.0; $peakDed = 0.0; $tripped = $false; $seen = $false
while ((Get-Date) -lt $deadline) {
    Start-Sleep -Seconds 8
    try { $q = Invoke-RestMethod -Uri "$Url/queue" -TimeoutSec 30 } catch { continue }
    $busy = @($q.queue_running).Count + @($q.queue_pending).Count
    if ($busy -gt 0) { $seen = $true }
    if ($busy -gt 0) { $idleSince = $null }
    if ($busy -eq 0 -and $seen) {
        if ($IdleSec -le 0) { break }
        if ($null -eq $idleSince) { $idleSince = Get-Date }
        if (((Get-Date) - $idleSince).TotalSeconds -ge $IdleSec) { break }
        continue
    }
    $ded = 0.0; $sh = 0.0
    $c = Get-Counter '\GPU Process Memory(*)\Dedicated Usage','\GPU Process Memory(*)\Shared Usage' -ErrorAction SilentlyContinue
    $rows = @{}
    foreach ($s in $c.CounterSamples) {
        if ($s.InstanceName -match 'pid_(\d+)') {
            $procId = [int]$Matches[1]
            if (-not $rows.ContainsKey($procId)) { $rows[$procId] = @{d = 0.0; s = 0.0} }
            if ($s.Path -like '*dedicated*') { $rows[$procId].d += $s.CookedValue } else { $rows[$procId].s += $s.CookedValue }
        }
    }
    $others = 0.0
    foreach ($e in $rows.GetEnumerator()) {
        $n = (Get-Process -Id $e.Key -ErrorAction SilentlyContinue).ProcessName
        if ($n -eq 'python' -and $e.Value.d -gt 3GB) { $ded = $e.Value.d / 1GB; $sh = $e.Value.s / 1GB } else { $others += $e.Value.d / 1GB }
    }
    if ($sh -gt $peakShared) { $peakShared = $sh }
    if ($ded -gt $peakDed) { $peakDed = $ded }
    if ($sh -gt $LimitGB) { $over++ } else { $over = 0 }
    if ($over -ge 2 -and -not $tripped) {
        $tripped = $true
        Invoke-RestMethod -Uri "$Url/interrupt" -Method Post -TimeoutSec 30 | Out-Null
        '{0}  INTERRUPTED the take: ComfyUI at {1:N1} GB dedicated + {2:N1} GB shared, other programs {3:N1} GB' -f (Get-Date -Format 'HH:mm:ss'), $ded, $sh, $others
    }
}
'{0}  watch ended: peak ComfyUI {1:N1} GB dedicated, {2:N1} GB shared; interrupted: {3}; job seen: {4}' -f (Get-Date -Format 'HH:mm:ss'), $peakDed, $peakShared, $tripped, $seen
