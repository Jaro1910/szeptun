"""
core/tekst_utworu.py - tekst i parametry, z ktorymi powstal plik w output/ (plik obok: <nazwa>.tekst.json).
Zapisywane przy generowaniu piosenki i przy edycji (repaint/cover dziedzicza tekst po zrodle, chyba ze podano
nowe slowa). Karta Timestampy wkleja ten tekst sama po wybraniu pliku.
"""
import json
from pathlib import Path


def plik(audio) -> Path:
    a = Path(audio)
    return a.with_name(a.stem + ".tekst.json")


def zapisz(audio, dane: dict) -> None:
    try:
        plik(audio).write_text(json.dumps(dane, ensure_ascii=False, indent=1), encoding="utf-8")
    except Exception as e:
        print(f"[tekst] nie zapisalem tekstu dla {Path(audio).name}: {e}", flush=True)


def wczytaj(audio) -> dict | None:
    try:
        return json.loads(plik(audio).read_text(encoding="utf-8"))
    except Exception:
        return None
