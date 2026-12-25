#!/bin/bash
# Move the site to your own domain: sudo ./set-domain.sh avatar.example.com
# First point the domain's DNS A record at this server's address.
set -euo pipefail
domain="${1:?Give the domain, for example: sudo ./set-domain.sh avatar.example.com}"
[[ "$domain" =~ ^([a-zA-Z0-9]([a-zA-Z0-9-]*[a-zA-Z0-9])?\.)+[a-zA-Z]{2,}$ ]] || { echo "That is not a valid domain name."; exit 1; }
cd "$(dirname "$(readlink -f "$0")")/dograh"
. scripts/lib/setup_common.sh
DOGRAH_DEPLOY_PROJECT_DIR="$PWD"
dograh_load_env_file .env
found="$(getent ahostsv4 "$domain" | awk 'NR==1{print $1}')"
[[ "$found" == "$SERVER_IP" ]] || { echo "$domain points to '${found:-nothing}', but this server is $SERVER_IP. Fix the DNS record and try again."; exit 1; }
# certificate first: if it fails, the old address keeps working
dograh_install_certbot && dograh_issue_letsencrypt_webroot "$PWD" "$domain" "" || { echo "The certificate could not be issued. Nothing was changed."; exit 1; }
dograh_set_env_key .env PUBLIC_HOST "$domain"; dograh_set_env_key .env PUBLIC_BASE_URL "https://$domain"
dograh_install_cert_renewal_hook "$PWD" "$domain"
export PUBLIC_HOST="$domain" PUBLIC_BASE_URL="https://$domain"
./remote_up.sh
echo "Ready: https://$domain (Dograh) and https://$domain/avatar/ (avatar studio)"
echo "In Dograh, open the agent's widget settings and change the allowed domain to $domain, or the avatar cannot join its calls."
