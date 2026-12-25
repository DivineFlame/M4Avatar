#!/bin/sh
# Linux servers without a desktop also need: apt-get install libegl1 libgles2
set -e
cd "$(dirname "$0")"
[ -x .venv/bin/python ] || python3 -m venv .venv
[ -f .venv/installed ] || { .venv/bin/python -m pip install -r requirements.txt && touch .venv/installed; }
exec .venv/bin/python -m m4avatar.server
