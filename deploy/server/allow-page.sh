#!/bin/bash
# Lets a visitor page on another site start calls here: sudo ./allow-page.sh https://example.com
# Run it once per address. Pages already allowed stay allowed.
set -euo pipefail
page="${1:-}"; page="${page%/}"
[[ "$page" =~ ^https://[A-Za-z0-9.-]+$ ]] || { echo "Give the page's address, for example https://example.com"; exit 1; }
page="${page,,}"   # browsers send it in lower case
cd "$(dirname "$(readlink -f "$0")")/dograh"
. scripts/lib/setup_common.sh
all="$( (sed -n 's/^M4_PAGE_ORIGINS=//p' .env | tr ',' '\n'; echo "$page") | sed '/^$/d' | sort -u | paste -sd, -)"
dograh_set_env_key .env M4_PAGE_ORIGINS "$all"
docker compose --profile remote up -d --no-deps avatar
echo "Allowed pages: $all"
