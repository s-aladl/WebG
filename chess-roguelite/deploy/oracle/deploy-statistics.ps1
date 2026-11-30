<#
.SYNOPSIS
  Publishes ACS and Statistics Canada exports beside the chess game over HTTPS.
  Keeps older remote versions readable. Only Caddy is recreated; the game stays running.
.EXAMPLE
  .\deploy\oracle\deploy-statistics.ps1 -Ip 129.146.12.34
#>
param(
  [Parameter(Mandatory = $true)][string]$Ip,
  [string]$User = 'ubuntu',
  [string]$Key = "$env:USERPROFILE\.ssh\oracle_chess",
  [string]$DataDir = ''
)
$ErrorActionPreference = 'Stop'
if (-not $DataDir) { $DataDir = Join-Path $PSScriptRoot '..\..\..\statistics-server\data' }

if ($Ip -notmatch '^\d{1,3}(\.\d{1,3}){3}$') { throw "Expected the VM's public IPv4 address (got '$Ip')." }
if ($User -notmatch '^[a-z_][a-z0-9_-]*$') { throw 'Invalid SSH username.' }
if (-not (Test-Path -LiteralPath $Key)) { throw "SSH key not found: $Key" }
$domain = ($Ip -replace '\.', '-') + '.sslip.io'
$DataDir = (Resolve-Path -LiteralPath $DataDir).Path
$stageName = 'statistics-deploy-' + [guid]::NewGuid().ToString('N')
$stage = Join-Path $env:TEMP $stageName
$archive = Join-Path $stage 'statistics.tgz'
$ssh = @('-i', $Key, '-o', 'BatchMode=yes', '-o', 'ConnectTimeout=15', '-o', 'StrictHostKeyChecking=accept-new', '-o', 'ServerAliveInterval=30')
$versions = [ordered]@{}
$paths = @()

foreach ($source in 'acs', 'statcan') {
  $manifest = Join-Path $DataDir "$source/public/manifest.json"
  if (-not (Test-Path -LiteralPath $manifest)) { throw "Missing $manifest (run that importer's export first)." }
  $version = (Get-Content -LiteralPath $manifest -Raw | ConvertFrom-Json).version
  if ($version -notmatch '^\d{8}T\d{6}Z$') { throw "Invalid $source version: $version" }
  if (-not (Test-Path -LiteralPath (Join-Path $DataDir "$source/public/v/$version") -PathType Container)) {
    throw "$source manifest names version $version, which is not on disk."
  }
  Write-Host "   $source version $version"
  $versions[$source] = $version
  $paths += "$source/public/manifest.json", "$source/public/v/$version"
}

New-Item -ItemType Directory -Path $stage | Out-Null
try {
  $health = @{ service = 'propertyscout-statistics'; datasets = $versions } | ConvertTo-Json -Compress
  [IO.File]::WriteAllText((Join-Path $stage 'health.json'), $health, [Text.UTF8Encoding]::new($false))

  Write-Host '== Packaging published JSON (no databases or API keys)'
  tar.exe -czf $archive -C $DataDir @paths -C $stage health.json
  if ($LASTEXITCODE) { throw 'Packaging failed.' }
  Write-Host ("   {0:N1} MB" -f ((Get-Item -LiteralPath $archive).Length / 1MB))

  Write-Host "== Uploading to $User@$Ip"
  ssh.exe @ssh "${User}@${Ip}" "mkdir -m 700 ~/$stageName"
  if ($LASTEXITCODE) { throw 'Could not create the remote staging directory.' }
  scp.exe @ssh $archive (Join-Path $PSScriptRoot 'Caddyfile') (Join-Path $PSScriptRoot 'compose.yml') (Join-Path $PSScriptRoot 'remote-statistics.sh') "${User}@${Ip}:${stageName}/"
  if ($LASTEXITCODE) { throw "Upload failed. Remote staging directory: ~/$stageName" }

  Write-Host '== Validating and installing on the VM'
  ssh.exe @ssh "${User}@${Ip}" "bash ~/$stageName/remote-statistics.sh $stageName"
  if ($LASTEXITCODE) { throw 'Install failed on the VM (see output above).' }

  Write-Host "== Checking https://$domain/statistics/health"
  for ($i = 0; $i -lt 12; $i++) {
    try {
      $live = Invoke-RestMethod -Uri "https://$domain/statistics/health" -TimeoutSec 10
      if ($live.service -eq 'propertyscout-statistics' -and $live.datasets.acs -eq $versions.acs -and $live.datasets.statcan -eq $versions.statcan) {
        Write-Host "`nLive: https://$domain/statistics" -ForegroundColor Green
        Write-Host "VITE_STATISTICS_URL=https://$domain/statistics`n"
        exit 0
      }
    } catch { Write-Verbose $_ }
    Start-Sleep -Seconds 5
  }
  throw "HTTPS verification failed. Inspect the Caddy logs on $Ip."
} finally {
  # This is a unique directory created by this invocation, directly under TEMP.
  if (Test-Path -LiteralPath $stage) {
    $resolvedStage = [IO.Path]::GetFullPath($stage)
    $expectedStage = [IO.Path]::GetFullPath((Join-Path $env:TEMP $stageName))
    if ($resolvedStage -ne $expectedStage -or (Split-Path $resolvedStage -Leaf) -notmatch '^statistics-deploy-[a-f0-9]{32}$') {
      throw 'Refusing to remove an unexpected staging directory.'
    }
    Remove-Item -LiteralPath $resolvedStage -Recurse -Force
  }
}
