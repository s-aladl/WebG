#!/usr/bin/env bash
# Runs on the VM, started by deploy.ps1 after it uploads and unpacks the project into
# ~/chess.new. Usage: remote-deploy.sh <domain>
set -euo pipefail
DOMAIN="$1"
NEW="$HOME/chess.new"
APP="$HOME/chess"

# First deploy only: Docker, swap and firewall (setup-vm.sh is safe to repeat).
if ! command -v docker >/dev/null 2>&1 || [ ! -f "$HOME/.chess-setup-done" ]; then
  bash "$NEW/deploy/oracle/setup-vm.sh"
  touch "$HOME/.chess-setup-done"
fi

# Swap in the new code; keep the previous copy for a quick manual rollback.
rm -rf "$APP.previous"
if [ -d "$APP" ]; then mv "$APP" "$APP.previous"; fi
mv "$NEW" "$APP"
echo "DOMAIN=$DOMAIN" > "$APP/deploy/oracle/.env"

echo "== Building and starting (the first build takes a few minutes)"
cd "$APP/deploy/oracle"
sudo docker compose up -d --build --remove-orphans
sudo docker image prune -f >/dev/null
sudo docker compose ps
