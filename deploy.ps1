<#
.SYNOPSIS
  One-command deploy script for hyarto/sdxl-qnn-box (Box .16 Feed Studio / Qwen TE / Cluster Monitor, Box .17 DiT, GPU .22 Turbo).
.EXAMPLE
  .\deploy.ps1 -Target feed
  .\deploy.ps1 -Target qwen16
  .\deploy.ps1 -Target gpu22
#>
param(
    [ValidateSet("feed", "qwen16", "monitor16", "gpu22")]
    [string]$Target = "feed",
    [string]$SshKey = "C:\Users\075525493\.ssh\agent-lab-ed25519"
)

$ErrorActionPreference = "Stop"
$RepoRoot = Split-Path -Parent $MyInvocation.MyCommand.Path

function Push-SshFile([string]$RemoteHost, [string]$LocalPath, [string]$RemotePath) {
    $text = [IO.File]::ReadAllText($LocalPath) -replace "`r`n", "`n"
    $b64 = [Convert]::ToBase64String([Text.Encoding]::UTF8.GetBytes($text))
    $b64 | ssh -i $SshKey $RemoteHost "mkdir -p `$(dirname '$RemotePath') && base64 -d > '$RemotePath'"
    if ($LASTEXITCODE -ne 0) { throw "Failed deploying $LocalPath -> $RemoteHost`:$RemotePath" }
    Write-Host "  synced -> $RemoteHost`:$RemotePath"
}

if ($Target -eq "feed") {
    Write-Host "=== Deploying box16-feed-studio -> root@192.168.124.16:/data/sdxl_feed/ ==="
    $dir = Join-Path $RepoRoot "box16-feed-studio"
    foreach ($rel in @("feed_server.py", "feed_db.py", "hf_uploader.py", "feed_console.html", "story_theater.html")) {
        Push-SshFile "root@192.168.124.16" (Join-Path $dir $rel) "/data/sdxl_feed/$rel"
    }
    Get-ChildItem (Join-Path $dir "feed_studio\*.py") | ForEach-Object {
        Push-SshFile "root@192.168.124.16" $_.FullName "/data/sdxl_feed/feed_studio/$($_.Name)"
    }
    ssh -i $SshKey root@192.168.124.16 "python3 -m py_compile /data/sdxl_feed/feed_server.py /data/sdxl_feed/feed_db.py /data/sdxl_feed/feed_studio/*.py && systemctl restart sdxl-feed.service && sleep 2 && systemctl is-active sdxl-feed.service"
    if ($LASTEXITCODE -ne 0) { throw "Remote restart failed!" }
    Write-Host "=== Running smoke_test.py ==="
    python (Join-Path $dir "smoke_test.py") --url http://192.168.124.16:18090
    if ($LASTEXITCODE -ne 0) { throw "Smoke test failed!" }
}
elseif ($Target -eq "qwen16") {
    Write-Host "=== Deploying box16-qwen-image-21 -> root@192.168.124.16:/data/qwen_image_21/ ==="
    $dir = Join-Path $RepoRoot "box16-qwen-image-21"
    foreach ($rel in @("qwen_proxy.py", "te_guard.py", "console.html", "start_te_rpc.sh", "start_te_server.sh")) {
        Push-SshFile "root@192.168.124.16" (Join-Path $dir $rel) "/data/qwen_image_21/$rel"
    }
    ssh -i $SshKey root@192.168.124.16 "chmod +x /data/qwen_image_21/start_te_*.sh && python3 -m py_compile /data/qwen_image_21/te_guard.py /data/qwen_image_21/qwen_proxy.py && systemctl restart qwen-proxy.service && sleep 1 && systemctl is-active qwen-proxy.service"
}
elseif ($Target -eq "monitor16") {
    Write-Host "=== Deploying box16-cluster-monitor -> root@192.168.124.16:/data/cluster_monitor/ ==="
    $dir = Join-Path $RepoRoot "box16-cluster-monitor"
    foreach ($rel in @("agent.py", "dashboard_server.py", "dashboard.html")) {
        Push-SshFile "root@192.168.124.16" (Join-Path $dir $rel) "/data/cluster_monitor/$rel"
    }
    ssh -i $SshKey root@192.168.124.16 "python3 -m py_compile /data/cluster_monitor/agent.py /data/cluster_monitor/dashboard_server.py && systemctl restart cluster-agent.service cluster-dashboard.service && sleep 1 && systemctl is-active cluster-agent.service cluster-dashboard.service"
}
elseif ($Target -eq "gpu22") {
    Write-Host "=== Deploying gpu22-qwen-turbo-service -> .22 ws-app:/home/dev/qwen_turbo/service/ ==="
    $dir = Join-Path $RepoRoot "gpu22-qwen-turbo-service\service"
    foreach ($rel in @("engine.py", "server.py", "start_service.sh")) {
        $text = [IO.File]::ReadAllText((Join-Path $dir $rel)) -replace "`r`n", "`n"
        $b64 = [Convert]::ToBase64String([Text.Encoding]::UTF8.GetBytes($text))
        $b64 | ssh -i $SshKey reolink@192.168.124.22 "docker exec -i -u dev ws-app bash -lc 'base64 -d > /home/dev/qwen_turbo/service/$rel'"
        Write-Host "  synced -> .22:/home/dev/qwen_turbo/service/$rel"
    }
    ssh -i $SshKey reolink@192.168.124.22 "docker exec -u dev ws-app bash -lc 'chmod +x /home/dev/qwen_turbo/service/start_service.sh && /home/dev/qwen/.venv/bin/python -m py_compile /home/dev/qwen_turbo/service/engine.py /home/dev/qwen_turbo/service/server.py && TURBO_AUTOLOAD=1 bash /home/dev/qwen_turbo/service/start_service.sh'"
}
Write-Host "DEPLOY_DONE ($Target)"
