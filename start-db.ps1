# Starts the project's local Postgres if it is not already running.
$ErrorActionPreference = 'Stop'
$data = Join-Path $PSScriptRoot 'data'
$ctl = Join-Path $data 'pgsql\bin\pg_ctl.exe'
& $ctl -D "$data\pgdata" status | Out-Null
if ($LASTEXITCODE -eq 0) { 'Database is already running.'; exit 0 }
& $ctl -D "$data\pgdata" -l "$data\postgres.log" -o '-p 55432 -c listen_addresses=127.0.0.1' -w start
exit $LASTEXITCODE
