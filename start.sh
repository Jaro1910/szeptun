#!/usr/bin/env bash
# Szeptun: serwer w tym oknie (log takze w logi/szeptun.log) + interfejs w przegladarce.
# ACE-Step i ComfyUI Szeptun uruchamia sam, gdy sa potrzebne. Zatrzymanie: Ctrl+C.
set -u
cd "$(dirname "${BASH_SOURCE[0]}")"
[[ -x venv/bin/python ]] || { echo "[BLAD] brak venv - uruchom najpierw: ./instaluj.sh"; exit 1; }
mkdir -p logi
URL="http://127.0.0.1:$(venv/bin/python -c 'import config; print(config.PORT)')"
if curl -sf -m 5 "$URL/api/v1/status" >/dev/null; then
    echo "Szeptun juz dziala: $URL"; xdg-open "$URL" >/dev/null 2>&1; exit 0
fi
( for _ in $(seq 60); do curl -sf -m 5 "$URL/" >/dev/null && { xdg-open "$URL" >/dev/null 2>&1; break; }; sleep 1; done ) &
venv/bin/python -u main.py 2>&1 | tee logi/szeptun.log
