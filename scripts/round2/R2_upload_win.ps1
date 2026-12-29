param(
    [Parameter(Mandatory = $true)][string]$RemoteHost,
    [int]$Port = 0,
    [string]$RemoteDir = "~/gd/round2_scripts"
)
# Upload round2 scripts + gdit_upgrade_round2.zip to the a05 server.
# Usage:  .\R2_upload_win.ps1 -RemoteHost <a05>
# If you normally add a port: .\R2_upload_win.ps1 -RemoteHost <a05> -Port 22
$ErrorActionPreference = "Stop"
$Deliver = Split-Path -Parent $PSScriptRoot
$ScriptDir = Join-Path $Deliver "04_一键脚本"
$Zip = Join-Path $Deliver "03_代码升级\gdit_upgrade_round2.zip"
if (-not (Test-Path $Zip)) { throw "Missing zip: $Zip (run pack_round2.ps1 first)" }
$ShFiles = Get-ChildItem -Path $ScriptDir -Filter "R2_*.sh" -File | Sort-Object Name | ForEach-Object { $_.FullName }
$sshArgs = @(); $scpArgs = @()
if ($Port -gt 0) { $sshArgs += @("-p", "$Port"); $scpArgs += @("-P", "$Port") }
Write-Host ">> mkdir $RemoteDir on $RemoteHost" -ForegroundColor Cyan
& ssh @sshArgs $RemoteHost "mkdir -p $RemoteDir"
if ($LASTEXITCODE -ne 0) { throw "ssh mkdir failed" }
Write-Host ">> uploading zip + $($ShFiles.Count) scripts" -ForegroundColor Cyan
& scp @scpArgs $Zip $ShFiles "${RemoteHost}:${RemoteDir}/"
if ($LASTEXITCODE -ne 0) { throw "scp failed" }
& ssh @sshArgs $RemoteHost "chmod +x $RemoteDir/*.sh"
Write-Host "[OK] Uploaded. Next: ssh $RemoteHost 'GPU=1 bash $RemoteDir/R2_00_deploy_and_test.sh'" -ForegroundColor Green
