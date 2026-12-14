"""Ustawienia efektow dzwiekowych - jedno zrodlo dla API, UI (GET /api/v1/fx/opcje) i batcha JSON.

Batch JSON: {"settings": {...}, "items": [{"id": ..., "prompt": ..., "model": ..., ...}]}
Kazdy efekt ma ustawienia ze swojego wpisu; czego nie poda, bierze z "settings" pliku, a potem z domyslnych swojego modelu.
Ustawienia z menu karty NIE sa uzywane (wyjatek: karta graficzna, ktora nie jest cecha efektu).
"""
from pathlib import Path

from config import FX_GPU
from core.karty import etykiety

FORMATY = ("ogg", "wav", "mp3", "flac")


def _karty(min_gb: float = 0) -> dict:
    return {f"cuda:{k}": v for k, v in etykiety(min_gb).items()}


KARTY = _karty()

_SEK = (1, 2, 3, 4, 5, 6, 7, 8, 10, 12, 15, 20, 25, 30, 45, 60, 90, 120, 180, 240, 300, 380)
_SA3_KROKI = [(4, "4 — najszybciej"), (6, "6"), (8, "8 — standard"), (12, "12"), (16, "16")]
# parametry: ustawienia, ktore dany model rozumie (poza sekundy, kroki, seed, format)
MODELE = {
    "sa3-medium": {"etykieta": "Stable Audio 3 Medium (stereo, do 380 s)", "max_s": 380, "parametry": [],
                   "domyslne": {"kroki": 8}, "kroki": _SA3_KROKI, "max_kroki": 100, "karty": list(KARTY)},
    "sa3-small-sfx": {"etykieta": "Stable Audio 3 Small SFX (stereo, do 120 s)", "max_s": 120, "parametry": [],
                      "domyslne": {"kroki": 8}, "kroki": _SA3_KROKI, "max_kroki": 100, "karty": list(KARTY)},
    "moss": {"etykieta": "MOSS SoundEffect v2 (mono, do 30 s)", "max_s": 30, "parametry": ["cfg", "sigma_shift", "negative"],
             "domyslne": {"kroki": 100, "cfg": 4.0, "sigma_shift": 5.0}, "max_kroki": 200,
             "kroki": [(25, "25 — szybko"), (50, "50"), (75, "75"), (100, "100 — standard"), (150, "150 — dokładnie")],
             "karty": list(_karty(min_gb=15.5))},                      # potrzebuje ok. 15 GB
}
DOMYSLNE = {"model": "sa3-medium", "sekundy": 5.0, "cfg": 4.0, "sigma_shift": 5.0, "seed": -1, "format": "ogg", "device": f"cuda:{FX_GPU}"}

PICKERY = {
    "model": [(k, m["etykieta"]) for k, m in MODELE.items()],
    "sekundy": [(v, f"{v} s") for v in _SEK],
    "cfg": [(2.0, "2.0 — swobodniej"), (3.0, "3.0"), (4.0, "4.0 — standard"), (5.0, "5.0"), (6.0, "6.0"), (7.0, "7.0 — ściśle wg opisu")],
    "sigma_shift": [(3.0, "3.0"), (4.0, "4.0"), (5.0, "5.0 — standard"), (6.0, "6.0"), (7.0, "7.0")],
    "seed": [(-1, "losowy"), (42, "42"), (1, "1"), (2, "2"), (3, "3"), (7, "7"), (123, "123"), (777, "777"),
             (1000, "1000"), (2024, "2024"), (42069, "42069")],
    "format": [("ogg", "OGG"), ("wav", "WAV (bez strat)"), ("mp3", "MP3"), ("flac", "FLAC (bez strat)")],
    "device": list(KARTY.items()),
}

# zakresy wartosci liczbowych (takze dla JSON, gdzie mozna podac dowolna liczbe); gorne granice dlugosci i krokow ma model
ZAKRES = {"sekundy": (0.5, max(m["max_s"] for m in MODELE.values())), "kroki": (1, 200), "cfg": (1.0, 15.0),
          "sigma_shift": (0.5, 15.0), "seed": (-1, 2**31 - 1)}
CALKOWITE = {"kroki", "seed"}
# nazwy pol w JSON -> ustawienie
POLA = {"model": "model", "duration": "sekundy", "seconds": "sekundy", "sekundy": "sekundy", "steps": "kroki", "kroki": "kroki",
        "cfg": "cfg", "cfg_scale": "cfg", "sigma_shift": "sigma_shift", "seed": "seed", "format": "format"}
POLA_PROMPT = ("prompt", "style")
POLA_NEG = ("negative", "negative_prompt")
ZNANE = {"id", "file", "type", *POLA, *POLA_PROMPT, *POLA_NEG}
TYPY_FX = {"", "fx", "sfx", "efekt", "effects"}


def dla_ui() -> dict:
    return {"domyslne": DOMYSLNE, "pickery": PICKERY,
            "modele": {k: {x: m[x] for x in ("max_s", "parametry", "domyslne", "kroki", "karty")} for k, m in MODELE.items()}}


def sprawdz_model(p: dict) -> None:
    """Granice zalezne od modelu. ValueError z opisem."""
    m = MODELE[p["model"]]
    if p["sekundy"] > m["max_s"]:
        raise ValueError(f"długość {p['sekundy']:g} s — model {p['model']} robi najwyżej {m['max_s']} s")
    if p["kroki"] > m["max_kroki"]:
        raise ValueError(f"kroki {p['kroki']} — model {p['model']} przyjmuje najwyżej {m['max_kroki']}")
    if p.get("device") and p["device"] not in m["karty"]:
        raise ValueError(f"model {p['model']} nie mieści się na {KARTY[p['device']]} — wybierz inną kartę albo model")


def _ustawienia(zrodlo: dict) -> dict:
    out = {}
    for k, v in zrodlo.items():
        u = POLA.get(k)
        if not u:
            continue
        if u in out:
            raise ValueError(f"„{k}”: to samo ustawienie podane dwa razy")
        if u in ("format", "model"):
            v = str(v).lower().lstrip(".")
            dozwolone = FORMATY if u == "format" else tuple(MODELE)
            if v not in dozwolone:
                raise ValueError(f"„{k}”: {v} — dozwolone: {', '.join(dozwolone)}")
        else:
            if isinstance(v, bool) or not isinstance(v, (int, float)):
                raise ValueError(f"„{k}”: {v!r} nie jest liczbą")
            lo, hi = ZAKRES[u]
            if not lo <= v <= hi:
                raise ValueError(f"„{k}”: {v} — dozwolone od {lo} do {hi}")
            if u in CALKOWITE:
                if v != int(v):
                    raise ValueError(f"„{k}”: {v} — wymagana liczba całkowita")
                v = int(v)
        out[u] = v
    return out


def _tekst(d: dict, pola: tuple) -> str:
    for k in pola:
        if d.get(k):
            if not isinstance(d[k], str):
                raise ValueError(f"„{k}” musi być tekstem")
            return d[k].strip()
    return ""


def rozwiaz(manifest: dict) -> list[dict]:
    """Efektywne ustawienia kazdego efektu wg id. Pozycja z bledem dostaje 'blad', nie-FX 'pominiety'."""
    if not isinstance(manifest, dict):
        raise ValueError("plik musi zawierać obiekt z listą „items”")
    items, settings = manifest.get("items"), manifest.get("settings") or {}
    if not isinstance(items, list) or not items:
        raise ValueError("brak listy „items”")
    if not isinstance(settings, dict):
        raise ValueError("„settings” musi być obiektem")
    try:
        wspolne = _ustawienia(settings)
        neg_wspolny = _tekst(settings, POLA_NEG)
    except ValueError as e:
        raise ValueError(f"settings: {e}")

    plan, ids, pliki = [], set(), set()
    for n, it in enumerate(items, 1):
        poz = {"id": f"pozycja {n}"}
        plan.append(poz)
        try:
            if not isinstance(it, dict) or it.get("id") in (None, ""):
                raise ValueError("brak „id”")
            poz["id"] = str(it["id"])
            typ = str(it.get("type") or "").lower()
            if typ not in TYPY_FX or (not typ and it.get("text")):
                poz["pominiety"] = f"typ „{typ or 'narracja'}” — to nie efekt"
                continue
            if poz["id"] in ids:
                raise ValueError("powtórzone „id”")
            ids.add(poz["id"])
            poz["prompt"] = _tekst(it, POLA_PROMPT)
            if not poz["prompt"]:
                raise ValueError("brak „prompt” (albo „style”)")
            wlasne = _ustawienia(it)
            model = wlasne.get("model") or wspolne.get("model") or DOMYSLNE["model"]
            m = MODELE[model]
            # "settings" pisane pod inny model nie narzucaja krokow/CFG efektowi, ktory sam wybral model
            wsp = {k: v for k, v in wspolne.items() if k not in ("kroki", "cfg", "sigma_shift")} \
                if model != (wspolne.get("model") or DOMYSLNE["model"]) else wspolne
            p = {**DOMYSLNE, **m["domyslne"], **wsp, **wlasne, "model": model}
            p.pop("device")
            sprawdz_model(p)
            plik = str(it.get("file") or f"{poz['id']}.{p['format']}")
            roz = Path(plik).suffix.lower().lstrip(".")
            if roz not in FORMATY:
                raise ValueError(f"„file”: {plik} — rozszerzenie musi być jednym z: {', '.join(FORMATY)}")
            if "format" in wlasne and wlasne["format"] != roz:
                raise ValueError(f"„format” {wlasne['format']} nie zgadza się z „file” {plik}")
            p["format"] = roz
            klucz = "".join(c for c in plik if c.isalnum() or c in "._-").lower()      # jak json_batch._safe
            if klucz in pliki:
                raise ValueError(f"powtórzony plik wyjściowy {plik}")
            pliki.add(klucz)
            neg_wlasny = any(k in it for k in POLA_NEG)
            neg = _tekst(it, POLA_NEG) if neg_wlasny else neg_wspolny
            uwagi = []
            martwe = [k for k in it if POLA.get(k) in ("cfg", "sigma_shift") and POLA[k] not in m["parametry"]]
            if "negative" not in m["parametry"]:
                martwe += [k for k in POLA_NEG if it.get(k)]
                neg = ""
            if martwe:
                uwagi.append(f"model {model} nie używa: " + ", ".join(martwe))
            obce = sorted(set(it) - ZNANE)
            if obce:
                uwagi.append("nieznane pola (pominięte): " + ", ".join(obce))
            poz.update(p, negative=neg, file=plik, parametry=m["parametry"])
            if uwagi:
                poz["uwaga"] = "; ".join(uwagi)
        except ValueError as e:
            poz["blad"] = str(e)
    return plan
