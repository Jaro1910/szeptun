"""
api/projekty.py - zapis i odczyt projektow karty Piosenka (tekst, styl, gatunki, wszystkie suwaki).

Projekt = projekty/<nazwa>.json (zawartosc ustala przegladarka: {"karta": "song", "stan": {...}}).
GET  /api/v1/projekty            lista (najnowsze pierwsze)
GET  /api/v1/projekty/{nazwa}    odczyt
POST /api/v1/projekty/{nazwa}    zapis (nadpisuje)
"""
import json
import re
import time
from pathlib import Path

from fastapi import APIRouter, Body, HTTPException

KATALOG = Path(__file__).resolve().parent.parent / "projekty"
router = APIRouter(prefix="/api/v1/projekty", tags=["projekty"])


def _plik(nazwa: str) -> Path:
    nazwa = nazwa.strip()
    if not re.fullmatch(r"[\w .\-ąćęłńóśźżĄĆĘŁŃÓŚŹŻ]{1,80}", nazwa) or nazwa.startswith("."):
        raise HTTPException(400, "nazwa: litery, cyfry, spacja, - _ . (do 80 znakow)")
    return KATALOG / f"{nazwa}.json"


@router.get("")
def lista():
    KATALOG.mkdir(exist_ok=True)
    pliki = sorted(KATALOG.glob("*.json"), key=lambda p: p.stat().st_mtime, reverse=True)
    return {"projekty": [{"nazwa": p.stem, "mtime": p.stat().st_mtime} for p in pliki]}


@router.get("/{nazwa}")
def odczyt(nazwa: str):
    p = _plik(nazwa)
    if not p.is_file():
        raise HTTPException(404, "brak projektu")
    return json.loads(p.read_text(encoding="utf-8"))


@router.post("/{nazwa}")
def zapis(nazwa: str, dane: dict = Body(...)):
    p = _plik(nazwa)
    KATALOG.mkdir(exist_ok=True)
    dane["zapisano"] = time.strftime("%Y-%m-%d %H:%M:%S")
    tmp = p.with_suffix(".tmp")
    tmp.write_text(json.dumps(dane, ensure_ascii=False, indent=1), encoding="utf-8")
    tmp.replace(p)
    print(f"[projekty] zapisano {p.name}", flush=True)
    return {"ok": True, "plik": str(p), "zapisano": dane["zapisano"]}
