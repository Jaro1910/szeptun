#!/usr/bin/env python3
# -*- coding: utf-8 -*-
r"""
batch_sfx.py - generuje efekty/muzyke z przyklady/efekty.json PROSTO PO API Szeptuna.
Omija przegladarke (koniec "Failed to fetch") i ma wlasne, dlugie limity czasu.

Uzycie (Szeptun musi dzialac: python main.py):
    python batch_sfx.py przyklady/efekty.json
    python batch_sfx.py przyklady/efekty.json --dry-run
    python batch_sfx.py przyklady/efekty.json --only steps_        # tylko wybrane id
    python batch_sfx.py przyklady/efekty.json --no-trim            # bez przycinania
    python batch_sfx.py przyklady/efekty.json --gen-duration 20    # dluzszy material zrodlowy

WYJSCIE: <SZEPTUN_OUTPUT>/tts_output/<nazwa_manifestu>/<file z manifestu>   (np. ui_click.ogg)

JAK ROZWIAZUJE PROBLEM KROTKICH FX:
ACE-Step i tak generuje dlugi material (LM potrafi narzucic 120 s), wiec ten skrypt
generuje raz, a potem LOKALNIE przycina do "duration" z manifestu i dokleja krotki
fade-out (domyslnie 80 ms), zeby ciecie nie trzaskalo. Pliki oznaczone jako petla
(steps_*) dostaja fade-in i fade-out po 30 ms - lagodniej sie zapetlaja.

Wznawialny: istniejacy plik w folderze wyjsciowym jest pomijany.
Wymaga ffmpeg/ffprobe w PATH.
"""
import argparse
import json
import os
import subprocess
import sys
import time
import urllib.parse
from pathlib import Path

import requests

from config import OUTPUT_DIR, PORT

SZEPTUN = f"http://127.0.0.1:{PORT}/api/v1"
OUT_BASE = str(OUTPUT_DIR / "tts_output")
HTTP_TIMEOUT = 1800        # 30 min na jedno zadanie - generacja bywa dluga
PROBY = 3                  # tyle podejsc na pozycje, zanim uznamy porazke
PAUZA_MIEDZY = 2.0         # oddech dla serwera miedzy zadaniami


def status() -> dict:
    return requests.get(f"{SZEPTUN}/status", timeout=30).json()


def generuj(item: dict, gen_duration: float) -> str:
    """Jedno zadanie -> nazwa pliku w OUTPUT_DIR Szeptuna."""
    payload = {
        "lyrics": "[instrumental]",
        "style_prompt": item.get("style", ""),
        "duration": max(30.0, float(gen_duration)),   # schemat SongRequest: duration >= 30
        "output_format": "wav",      # bez strat; na ogg konwertujemy lokalnie
    }
    r = requests.post(f"{SZEPTUN}/synthesize/song", json=payload, timeout=HTTP_TIMEOUT)
    if not r.ok:
        raise RuntimeError(f"HTTP {r.status_code}: {r.text[:300]}")
    res = r.json()
    for k in ("filename", "file", "output_file", "output_path", "path", "audio_file"):
        if res.get(k):
            return Path(str(res[k])).name
    raise RuntimeError(f"brak nazwy pliku w odpowiedzi: {res}")


def pobierz(nazwa: str, dst: Path) -> None:
    url = f"{SZEPTUN}/download/{urllib.parse.quote(nazwa)}"
    with requests.get(url, stream=True, timeout=300) as r:
        r.raise_for_status()
        with open(dst, "wb") as f:
            for chunk in r.iter_content(chunk_size=1 << 16):
                f.write(chunk)


def obrob(src: Path, dst: Path, sekundy: float | None, petla: bool) -> None:
    """Przytnij do zadanej dlugosci + fade, przekonwertuj do formatu dst."""
    filtry = []
    if sekundy:
        filtry.append(f"atrim=0:{sekundy}")
        filtry.append("asetpts=N/SR/TB")
        if petla:
            filtry.append("afade=t=in:st=0:d=0.03")
            filtry.append(f"afade=t=out:st={max(0.0, sekundy - 0.03):.3f}:d=0.03")
        else:
            filtry.append(f"afade=t=out:st={max(0.0, sekundy - 0.08):.3f}:d=0.08")
    cmd = ["ffmpeg", "-y", "-loglevel", "error", "-i", str(src)]
    if filtry:
        cmd += ["-af", ",".join(filtry)]
    cmd += ["-q:a", "4", str(dst)]
    subprocess.run(cmd, check=True)
    src.unlink(missing_ok=True)


def dlugosc(p: Path) -> float:
    try:
        out = subprocess.run(
            ["ffprobe", "-v", "error", "-show_entries", "format=duration",
             "-of", "default=noprint_wrappers=1:nokey=1", str(p)],
            capture_output=True, text=True, check=True).stdout.strip()
        return round(float(out), 2)
    except Exception:
        return 0.0


def main() -> int:
    global SZEPTUN
    ap = argparse.ArgumentParser(description="Szeptun: masowe FX/muzyka z manifestu JSON")
    ap.add_argument("json_path")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--only", default="", help="tylko id z tym prefiksem")
    ap.add_argument("--out-base", default=OUT_BASE)
    ap.add_argument("--gen-duration", type=float, default=30.0,
                    help="ile sekund generowac ZRODLOWO (API Szeptuna wymaga MIN 30); potem przycinamy")
    ap.add_argument("--no-trim", action="store_true", help="zapisz caly wygenerowany material")
    ap.add_argument("--url", default=SZEPTUN, help="adres API Szeptuna (domyslnie %(default)s)")
    args = ap.parse_args()
    SZEPTUN = args.url.rstrip("/")

    plik = Path(args.json_path)
    cfg = json.loads(plik.read_text(encoding="utf-8"))
    items = cfg.get("items", [])
    if args.only:
        items = [i for i in items if str(i.get("id", "")).startswith(args.only)]
    out_dir = Path(args.out_base) / plik.stem
    out_dir.mkdir(parents=True, exist_ok=True)
    print(f"Pozycji: {len(items)}  ->  {out_dir}{os.sep}")

    if not args.dry_run:
        try:
            st = status()
            print(f"Szeptun: {st.get('status')}, ACEStep: {st.get('acestep_server')}")
            if st.get("acestep_server") != "online":
                print("BLAD: ACEStep offline - uruchom serwer 8001 i poczekaj na zaladowanie modeli.")
                return 1
        except Exception as e:
            print(f"BLAD: Szeptun nie odpowiada na {SZEPTUN}\n  {str(e)[:200]}")
            print("  -> uruchom Szeptuna w OSOBNYM oknie: ./start.sh")
            print("  -> serwer musi dzialac PRZEZ CALY czas generowania")
            print("  -> inny adres/port podasz flaga --url http://127.0.0.1:PORT/api/v1")
            return 1

    raport, ok, pominiete, bledy = {}, 0, 0, []
    rap_path = out_dir / "manifest_wynik.json"
    if rap_path.exists():
        raport = json.loads(rap_path.read_text(encoding="utf-8"))

    for n, it in enumerate(items, 1):
        iid = str(it.get("id", f"item_{n}"))
        nazwa = str(it.get("file", iid + ".ogg"))
        dst = out_dir / nazwa
        tag = f"[{n}/{len(items)}] {iid}"
        sek = None if args.no_trim else float(it.get("duration") or 0) or None
        petla = iid.startswith("steps_") or "loop" in str(it.get("style", "")).lower()

        if dst.exists():
            print(f"{tag}  POMINIETY (juz jest)")
            pominiete += 1
            continue
        if args.dry_run:
            print(f"{tag}  -> {dst}  (przytnij do {sek or 'calosc'} s, petla={petla})")
            continue

        for proba in range(1, PROBY + 1):
            try:
                zdalna = generuj(it, args.gen_duration)
                tmp = out_dir / (dst.stem + Path(zdalna).suffix)
                pobierz(zdalna, tmp)
                obrob(tmp, dst, sek, petla)
                d = dlugosc(dst)
                raport[iid] = {"file": nazwa, "sekundy": d, "petla": petla}
                rap_path.write_text(json.dumps(raport, ensure_ascii=False, indent=2), encoding="utf-8")
                print(f"{tag}  OK -> {dst.name}  ({d:.2f} s)")
                ok += 1
                break
            except Exception as e:
                print(f"{tag}  proba {proba}/{PROBY} nieudana: {str(e)[:200]}")
                if proba == PROBY:
                    bledy.append(iid)
                else:
                    time.sleep(5)
        time.sleep(PAUZA_MIEDZY)

    print(f"\nGotowe: {ok} OK, {pominiete} pominietych, {len(bledy)} bledow")
    if bledy:
        print("Nieudane (odpal ponownie - gotowe pliki zostana pominiete):")
        for b in bledy:
            print("  -", b)
    return 0 if not bledy else 2


if __name__ == "__main__":
    sys.exit(main())
