#!/usr/bin/env bash
# One-time setup of a fresh Oracle Cloud Ubuntu VM for the CHESS game server.
# deploy.ps1 runs it automatically (it is safe to run again).
set -euo pipefail

if [ "$(id -u)" -ne 0 ]; then exec sudo bash "$0" "$@"; fi
export DEBIAN_FRONTEND=noninteractive

echo "== Installing Docker (Ubuntu packages)"
apt-get update -q
apt-get install -y -q docker.io docker-compose-v2 iptables-persistent
systemctl enable --now docker
usermod -aG docker "${SUDO_USER:-ubuntu}"

# The 1 GB "E2.1.Micro" shape needs swap to build the app; ARM shapes have plenty of RAM.
if [ "$(awk '/MemTotal/ {print $2}' /proc/meminfo)" -lt 3000000 ] && ! swapon --show | grep -q /swapfile; then
  echo "== Adding 2 GB swap"
  fallocate -l 2G /swapfile
  chmod 600 /swapfile
  mkswap /swapfile
  swapon /swapfile
  grep -q '^/swapfile' /etc/fstab || echo '/swapfile none swap sw 0 0' >> /etc/fstab
fi

# Oracle's Ubuntu images ship iptables rules that reject everything except SSH.
# Allow HTTP (certificate checks and redirect) and HTTPS, ahead of the final REJECT.
echo "== Opening ports 80 and 443"
for rule in "-p tcp --dport 80" "-p tcp --dport 443" "-p udp --dport 443"; do
  # shellcheck disable=SC2086
  iptables -C INPUT -m state --state NEW $rule -j ACCEPT 2>/dev/null || iptables -I INPUT -m state --state NEW $rule -j ACCEPT
done
netfilter-persistent save

echo "== VM ready"
