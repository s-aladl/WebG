<#
.SYNOPSIS
  Deploys CHESS to an Oracle Cloud VM: uploads the project, builds it there and starts it
  behind HTTPS at https://<ip-with-dashes>.sslip.io. Run it again to redeploy.
.EXAMPLE
  .\deploy\oracle\deploy.ps1 -Ip 129.146.12.34
.NOTES
  Games in progress end when you redeploy.
#>
param(
  [Parameter(Mandatory = $true)][string]$Ip,
  [string]$User = 'ubuntu',
  [string]$Key = "$env:USERPROFILE\.ssh\oracle_chess"
)
$ErrorActionPreference = 'Stop'

if ($Ip -notmatch '^\d{1,3}(\.\d{1,3}){3}$') { throw "Expected the VM's public IPv4 address, e.g. 129.146.12.34 (got '$Ip')." }
if (-not (Test-Path $Key)) { throw "SSH key not found: $Key" }
$domain = ($Ip -replace '\.', '-') + '.sslip.io'
$root = Resolve-Path (Join-Path $PSScriptRoot '..\..')
$archive = Join-Path $env:TEMP 'chess-deploy.tgz'
$ssh = @('-i', $Key, '-o', 'StrictHostKeyChecking=accept-new', '-o', 'ServerAliveInterval=30')

Write-Host "== Packaging $root"
if (Test-Path $archive) { Remove-Item $archive -Force }
tar.exe -czf $archive --exclude=node_modules --exclude=dist --exclude=training-runs --exclude=.venv --exclude=__pycache__ --exclude=.git --exclude=deploy/oracle/.env -C $root .
if ($LASTEXITCODE) { throw 'Packaging failed.' }
Write-Host ("   {0:N1} MB" -f ((Get-Item $archive).Length / 1MB))

Write-Host "== Uploading to $User@$Ip"
scp.exe @ssh $archive "${User}@${Ip}:chess.tgz"
if ($LASTEXITCODE) { throw 'Upload failed. Check the IP, that the VM is running, and that port 22 is open.' }

Write-Host '== Deploying on the VM'
$remote = "rm -rf ~/chess.new && mkdir ~/chess.new && tar --warning=no-unknown-keyword -xzf ~/chess.tgz -C ~/chess.new && rm ~/chess.tgz && bash ~/chess.new/deploy/oracle/remote-deploy.sh $domain"
ssh.exe @ssh "${User}@${Ip}" $remote
if ($LASTEXITCODE) { throw 'Deploy failed on the VM (see the output above).' }
Remove-Item $archive -Force

Write-Host "== Waiting for https://$domain (the first certificate can take a minute)"
for ($i = 0; $i -lt 36; $i++) {
  $status = curl.exe -s -o NUL -w '%{http_code}' --max-time 10 "https://$domain/healthz"
  if ($status -eq '200') { Write-Host "`nLive: https://$domain`n" -ForegroundColor Green; exit 0 }
  Start-Sleep -Seconds 5
}
Write-Warning "The site did not answer over HTTPS yet. Check that the VCN security list allows TCP 80 and 443, then run: ssh -i $Key $User@$Ip 'cd ~/chess/deploy/oracle && sudo docker compose logs --tail 50'"
exit 1
