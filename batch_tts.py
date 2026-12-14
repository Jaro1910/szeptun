r"""
batch_tts.py — dodatek do Szeptuna: masowe TTS z pliku JSON przez tryb ksiazki
(POST /api/v1/synthesize/book — ta sama sciezka co narracja w UI Szeptuna,
wiec glos jest KLONOWANY z Twojej probki, identycznie jak zwykle).

Ile pozycji w JSON, tyle plikow audio na wyjsciu (zero sklejania).

Uzycie (Szeptun musi dzialac: python main.py):
    python batch_tts.py przyklady/narracja.json
    python batch_tts.py przyklady/narracja.json --dry-run       # tylko pokaz plan
    python batch_tts.py przyklady/narracja.json --only intro    # tylko id zaczynajace sie od "intro"
    python batch_tts.py przyklady/narracja.json --out-base ~/audio # inna baza wyjsciowa

WYJSCIE: <SZEPTUN_OUTPUT>/tts_output/<nazwa_pliku_json>/. Istniejace pliki sa pomijane (wznawialnosc).
Konwersja do .ogg przez ffmpeg (musi byc w PATH).
"""
import argparse
import json
import os
import subprocess
import sys
import urllib.parse
from pathlib import Path

import requests

from config import OUTPUT_DIR, PORT

SZEPTUN_URL = f"http://127.0.0.1:{PORT}/api/v1"
OUT_BASE_DEFAULT = str(OUTPUT_DIR / "tts_output")
REQUEST_TIMEOUT = 900  # ksiazkowy tryb potrafi mielic dluzej


def synthesize(text: str, settings: dict, item_id: str, item: dict) -> str:
    """Jeden wpis -> jeden plik po stronie Szeptuna. Zwraca NAZWE pliku w OUTPUT_DIR."""
    voice = settings.get("voice", {})
    payload = {
        "text": text,
        "tone": voice.get("tone", "energiczny"),
        "tts_engine": settings.get("tts_engine", "voxcpm2"),
        "language": settings.get("language", "pl"),
        # KLONOWANIE GLOSU: ten sam parametr, ktorym poslugujesz sie w UI Szeptuna
        "xtts_speaker": voice.get("wav", ""),
        # wav jako format posredni - na .ogg konwertujemy lokalnie (Szeptun nie robi ogg)
        "output_format": "wav",
        # tytul = id wpisu, zeby plik w OUTPUT_DIR Szeptuna byl rozpoznawalny
        "book_title": item_id,
        "z_json": {"item": item, "settings": settings},   # glos VoxCPM2 z pliku (opis_glosu / vox)
    }
    r = requests.post(f"{SZEPTUN_URL}/synthesize/book", json=payload, timeout=REQUEST_TIMEOUT)
    if not r.ok:
        raise RuntimeError(f"HTTP {r.status_code}: {r.text[:300]}")
    result = r.json()
    # SynthesisResult: nazwa pliku moze siedziec pod roznymi kluczami zaleznie od wersji schemas
    for key in ("filename", "file", "output_file", "output_path", "path", "audio_file"):
        val = result.get(key)
        if val:
            return Path(str(val)).name
    raise RuntimeError(f"nie znalazlem nazwy pliku w odpowiedzi: {result}")


def download(filename: str, dst_tmp: Path) -> None:
    url = f"{SZEPTUN_URL}/download/{urllib.parse.quote(filename)}"
    with requests.get(url, stream=True, timeout=120) as r:
        r.raise_for_status()
        with open(dst_tmp, "wb") as f:
            for chunk in r.iter_content(chunk_size=1 << 16):
                f.write(chunk)


def audio_seconds(path: Path) -> float:
    """Dlugosc pliku audio w sekundach (ffprobe z pakietu ffmpeg). 0.0 gdy pomiar padnie."""
    try:
        out = subprocess.run(
            ["ffprobe", "-v", "error", "-show_entries", "format=duration",
             "-of", "default=noprint_wrappers=1:nokey=1", str(path)],
            capture_output=True, text=True, check=True,
        ).stdout.strip()
        return round(float(out), 2)
    except Exception:
        return 0.0


def to_ogg(src: Path, dst: Path) -> None:
    if src.suffix.lower() == dst.suffix.lower():
        src.replace(dst)
        return
    subprocess.run(
        ["ffmpeg", "-y", "-loglevel", "error", "-i", str(src), "-q:a", "4", str(dst)],
        check=True,
    )
    src.unlink(missing_ok=True)


def main() -> int:
    ap = argparse.ArgumentParser(description="Szeptun: masowe TTS z JSON (1 wpis = 1 plik)")
    ap.add_argument("json_path")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--only", default="", help="tylko wpisy o id z tym prefiksem")
    ap.add_argument("--out-base", default=OUT_BASE_DEFAULT,
        help=f"baza wyjsciowa (domyslnie {OUT_BASE_DEFAULT}); podfolder = nazwa pliku JSON")
    args = ap.parse_args()

    json_file = Path(args.json_path)
    cfg = json.loads(json_file.read_text(encoding="utf-8"))
    settings: dict = cfg.get("settings", {})
    items: list = cfg.get("items", [])
    if args.only:
        items = [it for it in items if str(it.get("id", "")).startswith(args.only)]

    out_dir = Path(args.out_base) / json_file.stem
    out_dir.mkdir(parents=True, exist_ok=True)
    print(f"Wpisow: {len(items)}  ->  {out_dir}{os.sep}")

    if not args.dry_run:
        try:
            st = requests.get(f"{SZEPTUN_URL}/status", timeout=5).json()
            print(f"Szeptun: {st.get('status')}, ACEStep: {st.get('acestep_server')}, "
                  f"probki glosu: {st.get('voice_names')}")
        except Exception as e:
            print(f"BLAD: Szeptun nie odpowiada na {SZEPTUN_URL} — uruchom go (python main.py). ({e})")
            return 1

    ok, skipped, failed = 0, 0, []
    fmt = settings.get("format", "ogg")
    # manifest wynikow: id -> plik, sekundy, znaki. Doczytywany przy wznowieniu,
    # wiec po kilku podejsciach ma komplet wpisow. Lezy OBOK audio, nie w wejsciowym JSON.
    manifest_path = out_dir / "manifest.json"
    manifest: dict = {}
    if manifest_path.exists():
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    for n, it in enumerate(items, start=1):
        item_id = str(it.get("id", f"item_{n}"))
        fname = str(it.get("file", f"{item_id}.{fmt}"))
        dst = out_dir / fname
        text = str(it.get("text", "")).strip()
        tag = f"[{n}/{len(items)}] {item_id}"

        if not text:
            print(f"{tag}  POMINIETY (pusty tekst)"); skipped += 1; continue
        if dst.exists():
            print(f"{tag}  POMINIETY (juz istnieje)"); skipped += 1; continue
        if args.dry_run:
            print(f"{tag}  -> {dst}  ({len(text)} znakow)"); continue

        try:
            remote_name = synthesize(text, settings, item_id, it)
            tmp = out_dir / (dst.stem + Path(remote_name).suffix)
            download(remote_name, tmp)
            to_ogg(tmp, dst)
            var_sec = audio_seconds(dst)
            manifest[item_id] = {"file": fname, "seconds": var_sec, "chars": len(text)}
            manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2),
                encoding="utf-8")   # zapis po KAZDYM pliku - przerwanie nie gubi pomiarow
            print(f"{tag}  OK -> {dst}  ({var_sec:.1f} s)")
            ok += 1
        except Exception as e:
            print(f"{tag}  BLAD: {e}")
            failed.append(item_id)

    print(f"\nGotowe: {ok} OK, {skipped} pominietych, {len(failed)} bledow")
    if failed:
        print("Nieudane (odpal ponownie — gotowe pliki zostana pominiete):")
        for f in failed:
            print("  -", f)
    return 0 if not failed else 2


if __name__ == "__main__":
    sys.exit(main())
