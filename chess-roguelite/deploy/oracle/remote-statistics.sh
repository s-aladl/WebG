#!/usr/bin/env bash
# Called by deploy-statistics.ps1; installs only public files and the proxy config.
set -euo pipefail
[[ ${1:-} =~ ^statistics-deploy-[a-f0-9]{32}$ ]] || { echo 'Invalid staging directory' >&2; exit 1; }
STAGE="$HOME/$1"
STACK="$HOME/chess/deploy/oracle"
ROOT="$HOME/statistics"
test -f "$STACK/.env"
mkdir -p "$STAGE/unpack"
tar --warning=no-unknown-keyword -xzf "$STAGE/statistics.tgz" -C "$STAGE/unpack"
chmod -R a+rX "$STAGE/unpack"

# Validate before changing the live configuration. Use the already-running image.
cd "$STACK"
DOMAIN=$(sed -n 's/^DOMAIN=//p' .env | tr -d '\r')
test -n "$DOMAIN"
CADDY=$(sudo docker compose ps -q caddy)
test -n "$CADDY"
IMAGE=$(sudo docker inspect "$CADDY" --format '{{.Image}}')
sudo docker run --rm --env "DOMAIN=$DOMAIN" -v "$STAGE/Caddyfile:/etc/caddy/Caddyfile:ro" "$IMAGE" caddy validate --config /etc/caddy/Caddyfile --adapter caddyfile
sudo docker compose --env-file "$STACK/.env" -f "$STAGE/compose.yml" config --quiet
cp Caddyfile "$STAGE/Caddyfile.previous"
cp compose.yml "$STAGE/compose.yml.previous"
for source in acs statcan; do
  if [ -f "$ROOT/$source/manifest.json" ]; then cp "$ROOT/$source/manifest.json" "$STAGE/$source.previous.json"; fi
done
if [ -f "$ROOT/health.json" ]; then cp "$ROOT/health.json" "$STAGE/health.previous.json"; fi

CONFIG_CHANGED=0
rollback() {
  trap - ERR
  echo "Deploy failed; restoring previous manifests/config. Files retained in $STAGE" >&2
  for source in acs statcan; do
    if [ -f "$STAGE/$source.previous.json" ]; then
      cp "$STAGE/$source.previous.json" "$ROOT/$source/manifest.json.next"
      mv -f "$ROOT/$source/manifest.json.next" "$ROOT/$source/manifest.json"
    else
      rm -f "$ROOT/$source/manifest.json"
    fi
  done
  if [ -f "$STAGE/health.previous.json" ]; then
    cp "$STAGE/health.previous.json" "$ROOT/health.json.next"
    mv -f "$ROOT/health.json.next" "$ROOT/health.json"
  else
    rm -f "$ROOT/health.json"
  fi
  if [ "$CONFIG_CHANGED" = 1 ]; then
    cp "$STAGE/Caddyfile.previous" "$STACK/Caddyfile"
    cp "$STAGE/compose.yml.previous" "$STACK/compose.yml"
    sudo docker compose up -d --no-deps --force-recreate caddy || true
  fi
  exit 1
}
trap rollback ERR

# Keep the mounted root stable, copy complete versions first, publish manifests last.
# Never overwrite an immutable version with different content.
for source in acs statcan; do
  INCOMING="$STAGE/unpack/$source/public"
  VERSION=$(python3 -c 'import json,re,sys; v=json.load(open(sys.argv[1]))["version"]; assert re.fullmatch(r"[0-9]{8}T[0-9]{6}Z",v); print(v)' "$INCOMING/manifest.json")
  test -d "$INCOMING/v/$VERSION/geo"
  mkdir -p "$ROOT/$source/v"
  if [ -d "$ROOT/$source/v/$VERSION" ]; then
    diff -qr "$INCOMING/v/$VERSION" "$ROOT/$source/v/$VERSION"
  else
    mv "$INCOMING/v/$VERSION" "$ROOT/$source/v/$VERSION"
  fi
done
for source in acs statcan; do
  install -m 644 "$STAGE/unpack/$source/public/manifest.json" "$ROOT/$source/manifest.json.next"
  mv -f "$ROOT/$source/manifest.json.next" "$ROOT/$source/manifest.json"
done
install -m 644 "$STAGE/unpack/health.json" "$ROOT/health.json.next"
mv -f "$ROOT/health.json.next" "$ROOT/health.json"

CONFIG_CHANGED=1
cp "$STAGE/Caddyfile" Caddyfile
cp "$STAGE/compose.yml" compose.yml
STATISTICS_DIR="$ROOT" sudo --preserve-env=STATISTICS_DIR docker compose up -d --no-deps --force-recreate caddy
curl --fail --silent --show-error --connect-timeout 5 --max-time 15 --retry 8 --retry-all-errors --retry-delay 2 --resolve "$DOMAIN:443:127.0.0.1" "https://$DOMAIN/statistics/health"
curl --fail --silent --show-error --connect-timeout 5 --max-time 15 --retry 8 --retry-all-errors --retry-delay 2 --resolve "$DOMAIN:443:127.0.0.1" "https://$DOMAIN/healthz"
echo
sudo docker compose ps
du -sh "$ROOT"
trap - ERR
# STAGE was checked against a fixed prefix and a GUID above; retain no uploaded archive.
rm -rf -- "$STAGE"
