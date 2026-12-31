#!/bin/bash
# Prints the settings to paste into Dokploy's Environment tab. It changes nothing.
#   bash make-env.sh avatar.example.com you@example.com [server IP]
set -euo pipefail
domain="${1:-}"; email="${2:-}"; ip="${3:-}"
[[ "$domain" =~ ^([a-zA-Z0-9]([a-zA-Z0-9-]*[a-zA-Z0-9])?\.)+[a-zA-Z]{2,}$ && "$email" =~ ^[^@[:space:]\"\'\$\`\\]+@[^@[:space:]\"\'\$\`\\]+\.[^@[:space:]\"\'\$\`\\]+$ ]] \
  || { echo "Use: bash make-env.sh <domain> <your email> [server IP]" >&2; exit 1; }
[[ -n "$ip" ]] || ip="$(curl -4 -fsS -m 10 https://checkip.amazonaws.com || true)"
[[ "$ip" =~ ^([0-9]{1,3}\.){3}[0-9]{1,3}$ ]] || { echo "The server's public IP address could not be found. Add it as the third value." >&2; exit 1; }
key() { openssl rand -hex 24; }
cat <<END
DOMAIN=${domain,,}
SERVER_IP=$ip
ADMIN_EMAIL=$email
ADMIN_PASSWORD=$(openssl rand -hex 12)
POSTGRES_PASSWORD=$(key)
REDIS_PASSWORD=$(key)
MINIO_PASSWORD=$(key)
JWT_SECRET=$(key)
TURN_SECRET=$(key)
MAX_CALLS=2
PAGE_ORIGINS=
END
