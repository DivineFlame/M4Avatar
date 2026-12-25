#!/bin/bash
# Sets up, or updates, Dograh and M4Avatar on this server. Safe to run again:
# passwords, agents, videos and recordings are kept.
#   SERVER_IP=<public ip> ADMIN_EMAIL=<you@...> ADMIN_PASSWORD=<...> ./install.sh
set -euo pipefail
cd "$(dirname "$(readlink -f "$0")")/dograh"
. scripts/lib/setup_common.sh
DOGRAH_DEPLOY_PROJECT_DIR="$PWD"
compose() { docker compose --profile remote "$@"; }

if [[ ! -f .env ]]; then
  : "${SERVER_IP:?}" "${ADMIN_EMAIL:?}" "${ADMIN_PASSWORD:?}"
  host="$(dograh_sslip_host_from_ip "$SERVER_IP")"
  umask 077
  cat > .env.new <<ENV
ENVIRONMENT=production
SERVER_IP=$SERVER_IP
PUBLIC_HOST=$host
PUBLIC_BASE_URL=https://$host
ENABLE_COTURN=true
FORCE_TURN_RELAY=false
TURN_SECRET=$(openssl rand -hex 32)
OSS_JWT_SECRET=$(openssl rand -hex 32)
POSTGRES_PASSWORD=$(openssl rand -hex 32)
REDIS_PASSWORD=$(openssl rand -hex 32)
MINIO_ROOT_USER=dograh$(openssl rand -hex 6)
MINIO_ROOT_PASSWORD=$(openssl rand -hex 32)
FASTAPI_WORKERS=2
ENABLE_TELEMETRY=false
ENABLE_SIGNUP=true
M4_PASSWORD=$ADMIN_PASSWORD
M4_MAX_CALLS=${M4_MAX_CALLS:-2}
ENV
  mv .env.new .env
  umask 022
fi
dograh_load_env_file .env

mkdir -p certs
if [[ ! -f certs/local.crt ]]; then      # placeholder until the real certificate arrives
  openssl req -x509 -nodes -newkey rsa:2048 -days 365 -subj "/CN=$PUBLIC_HOST" -keyout certs/local.key -out certs/local.crt 2>/dev/null
fi

echo "== Building the avatar app"
docker build ${M4_BUILD_ARGS:-} -t m4avatar:local ../../..

# The owner's Dograh account is made before the site is reachable, then sign-up is closed.
if [[ "${ENABLE_SIGNUP:-true}" == true ]]; then
  : "${ADMIN_EMAIL:?}" "${ADMIN_PASSWORD:?}"
  echo "== Starting Dograh for the first time"
  docker compose up -d api
  for i in $(seq 90); do curl -sf -o /dev/null http://127.0.0.1:8000/api/v1/health && break; sleep 4; done
  code="$(E="$ADMIN_EMAIL" P="$ADMIN_PASSWORD" python3 -c 'import json,os;print(json.dumps({"email":os.environ["E"],"password":os.environ["P"],"name":"Admin"}))' \
    | curl -s -o /tmp/signup.out -w '%{http_code}' -H 'Content-Type: application/json' --data-binary @- http://127.0.0.1:8000/api/v1/auth/signup)"
  # a second run after an interrupted first one finds the account already there
  if [[ "$code" != 2* ]] && ! grep -qi "already" /tmp/signup.out; then cat /tmp/signup.out; dograh_fail "Dograh did not create the account (answer $code)"; fi
  rm -f /tmp/signup.out
  dograh_set_env_key .env ENABLE_SIGNUP false
fi

echo "== Starting everything"
./remote_up.sh

echo "== Web certificate"
for i in $(seq 60); do curl -s -o /dev/null --max-time 3 http://127.0.0.1/ && break; sleep 2; done
certificate() { dograh_install_certbot && dograh_issue_letsencrypt_webroot "$PWD" "$1" ""; }
if [[ "${SKIP_CERT:-}" != 1 && ! -f "/etc/letsencrypt/live/$PUBLIC_HOST/fullchain.pem" ]]; then
  if ! certificate "$PUBLIC_HOST" && [[ "$PUBLIC_HOST" == *.sslip.io ]]; then
    # the free sslip.io names share one certificate allowance; nip.io is the same idea with its own
    echo "Trying nip.io instead of sslip.io"
    PUBLIC_HOST="${PUBLIC_HOST%.sslip.io}.nip.io"
    if certificate "$PUBLIC_HOST"; then
      dograh_set_env_key .env PUBLIC_HOST "$PUBLIC_HOST"; dograh_set_env_key .env PUBLIC_BASE_URL "https://$PUBLIC_HOST"
      export PUBLIC_HOST PUBLIC_BASE_URL="https://$PUBLIC_HOST"
      ./remote_up.sh
    fi
  fi
  if [[ -f "/etc/letsencrypt/live/$PUBLIC_HOST/fullchain.pem" ]]; then
    dograh_install_cert_renewal_hook "$PWD" "$PUBLIC_HOST"; compose restart nginx
  else
    echo "WARNING: no trusted certificate yet. Browsers will show a warning. Run this script again to retry."
  fi
fi
docker image prune -f >/dev/null
echo "== Finished: $(awk -F= '/^PUBLIC_BASE_URL=/{print $2}' .env)"
