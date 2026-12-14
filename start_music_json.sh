#!/usr/bin/env bash
# Szeptun Studio (okno): muzyka z pliku JSON, prosto przez ACE-Step. Uzycie: ./start_music_json.sh [plik.json]
# ACE-Step uruchamia samo Studio (katalog: ACESTEP_DIR w .env).
set -eu
PLIK="$(realpath "${1:-$(dirname "${BASH_SOURCE[0]}")/przyklady/muzyka.json}")"
cd "$(dirname "${BASH_SOURCE[0]}")"
[[ -x venv/bin/python ]] || { echo "[BLAD] brak venv - uruchom najpierw: ./instaluj.sh"; exit 1; }
[[ -f "$PLIK" ]] || { echo "[BLAD] nie ma pliku: $PLIK"; exit 1; }
venv/bin/python -u szeptun_studio.py --manifest "$PLIK" --auto
