"""Wartosci pickerow VoxCPM2 - jedno zrodlo dla API (walidacja) i UI (GET /api/v1/tts/opcje).

Kazdy picker: lista (wartosc, etykieta). Opisy stylu ida do modelu po angielsku, w UI sa po polsku.
"""
from pathlib import Path

from config import TTS_GPU
from core.karty import etykiety

ROZSZERZENIA = {".wav", ".mp3", ".flac"}

TRYB = [("transkrypcja", "Klon + transkrypcja (najwierniejszy głos)"),
        ("styl", "Klon + styl (emocje i tempo z listy)"),
        ("opis", "Głos z opisu (bez próbki)")]

# klucz -> (etykieta PL, opis EN dla modelu)
PLEC = {"kobieta": ("kobieta", "woman"), "mezczyzna": ("mężczyzna", "man")}
WIEK = {"dziecko": ("dziecko", "child"), "mlody": ("młody", "young"), "sredni": ("w średnim wieku", "middle-aged"),
        "starszy": ("starszy", "elderly")}
BARWA = {"naturalna": ("naturalna", ""), "ciepla": ("ciepła, głęboka", "deep weathered warm voice"),
         "niska": ("niska, mocna", "low powerful voice"), "chrapliwa": ("chrapliwa", "hoarse raspy voice"),
         "delikatna": ("delikatna", "soft gentle voice"), "szept": ("szept", "whispering voice")}
EMOCJA = {"neutralna": ("neutralna", ""), "przejeta": ("przejęta, smutna", "deeply moved, emotional, sorrowful"),
          "podniosla": ("podniosła", "solemn"), "smutna": ("smutna", "sad"), "czula": ("czuła", "tender, loving"),
          "radosna": ("radosna", "cheerful, joyful"), "gniewna": ("gniewna", "angry"),
          "tajemnicza": ("tajemnicza", "mysterious"), "grozna": ("groźna", "menacing")}
TEMPO_STYL = {"domyslne": ("domyślne", ""), "bwolno": ("bardzo wolno", "very slow pace"),
              "wolno": ("wolno", "slow pace"), "szybko": ("szybko", "fast pace")}

LICZBY = {
    "tempo":       [(v, f"{v:.2f}× {o}".strip()) for v, o in
                    [(0.6, "— najwolniej"), (0.65, ""), (0.7, ""), (0.75, ""), (0.8, "— wolno"), (0.85, ""), (0.9, ""),
                     (0.95, ""), (1.0, "— bez zmian"), (1.1, ""), (1.2, "— szybciej")]],
    "tempo_probki": [(0.7, "0.70× — wolniejsza"), (0.8, "0.80×"), (0.9, "0.90×"), (1.0, "1.00× — oryginalna")],
    "pauza_ms":    [(0, "brak"), (150, "0.15 s"), (250, "0.25 s"), (400, "0.4 s"), (600, "0.6 s"), (900, "0.9 s")],
    "pauza_akapit_ms": [(0, "brak"), (250, "0.25 s"), (400, "0.4 s"), (600, "0.6 s"), (900, "0.9 s"),
                        (1200, "1.2 s"), (2000, "2 s")],
    "kawalek":     [(100, "100 znaków"), (200, "200 znaków"), (300, "300 znaków"), (400, "400 znaków — najpłynniej")],
    "cfg":         [(1.5, "1.5 — swobodniej"), (2.0, "2.0 — standard"), (2.5, "2.5"), (3.0, "3.0 — ściśle")],
    "kroki":       [(5, "5 — szybko"), (10, "10 — standard"), (20, "20"), (30, "30 — dokładnie")],
    "seed":        [(-1, "losowy"), (42, "42"), (1, "1"), (2, "2"), (3, "3"), (7, "7"), (123, "123"), (777, "777"),
                    (1000, "1000"), (2024, "2024"), (42069, "42069")],
}
DEVICE = [(f"cuda:{k}", v) for k, v in etykiety().items()]

# glos "" = pierwsza probka z ./voices (najpierw te z transkrypcja); bez zadnej probki tryb przechodzi na "opis"
DOMYSLNE = {"tryb": "transkrypcja", "glos": "", "plec": "kobieta", "wiek": "starszy", "barwa": "ciepla",
            "emocja": "przejeta", "tempo_styl": "bwolno", "tempo": 0.85, "tempo_probki": 0.8, "pauza_ms": 250,
            "pauza_akapit_ms": 600, "kawalek": 400, "cfg": 2.0, "kroki": 10, "seed": 42, "device": f"cuda:{TTS_GPU}", "opis_glosu": ""}

# Opis glosu w pliku JSON: dowolny z tych kluczy
KLUCZE_OPISU = ("opis_glosu", "opis_głosu", "voice_description")
# Pola, ktore mowia JAKI to glos: w batchu z JSON nigdy nie pochodza z menu UI (plik albo domyslne)
POLA_GLOSU = ("tryb", "glos", "plec", "wiek", "barwa", "emocja", "tempo_styl", "opis_glosu")


def glosy(katalog: Path) -> list[dict]:
    if not katalog.is_dir():
        return []
    return [{"nazwa": p.stem, "plik": str(p), "transkrypcja": p.with_suffix(".txt").is_file()}
            for p in sorted(katalog.iterdir()) if p.suffix.lower() in ROZSZERZENIA]


def domyslny_glos(lista: list[dict]) -> tuple[str, str]:
    """(tryb, glos) na start: klon z transkrypcja, klon bez transkrypcji albo - bez probek - glos z opisu."""
    if not lista:
        return "opis", ""
    g = next((x for x in lista if x["transkrypcja"]), lista[0])
    return ("transkrypcja" if g["transkrypcja"] else "styl"), g["nazwa"]


def _opis_z(o) -> str:
    """Opis glosu z wpisu JSON (bezposrednio albo w jego "vox"); brak = ''."""
    if not isinstance(o, dict):
        return ""
    for k in KLUCZE_OPISU:
        if isinstance(o.get(k), str) and o[k].strip():
            return o[k].strip()
    return _opis_z(o.get("vox"))


def vox_z_json(menu: dict, item: dict, settings: dict, nazwy_glosow: set[str]) -> dict:
    """Ustawienia VoxCPM2 dla wpisu z JSON. Glos: opis z pliku (wpis > voices[postac] > voice/settings), inaczej domyslny.
    Wpis z wlasnym glosem (voice_wav, vox.tryb/glos, nazwa probki z ./voices) nie bierze ogolnego opisu z settings."""
    v_item, v_set = ((d.get("vox") if isinstance(d.get("vox"), dict) else {}) for d in (item, settings))
    vox = {k: w for k, w in {**menu}.items() if k not in POLA_GLOSU}
    vox.update({k: w for k, w in {**v_set, **v_item}.items() if k not in KLUCZE_OPISU})
    postac = item.get("voice") if isinstance(item.get("voice"), str) else ""
    voices = settings.get("voices") if isinstance(settings.get("voices"), dict) else {}
    wlasny = bool(item.get("voice_wav") or v_item.get("tryb") or v_item.get("glos"))
    opis = _opis_z(item)
    if not opis and not wlasny:
        opis = _opis_z(voices.get(postac))
        if not opis and Path(postac).stem not in nazwy_glosow:
            opis = _opis_z(settings.get("voice")) or _opis_z(settings)
    if opis:
        vox["opis_glosu"] = opis
    return vox


def opis_stylu(p: dict, z_glosem: bool) -> str:
    """Opis w nawiasie, ktory model czyta jako instrukcje. z_glosem=True: pelny opis glosu (tryb 'opis')."""
    cz = []
    if z_glosem and p.get("opis_glosu"):
        cz.append(" ".join(p["opis_glosu"].replace("(", " ").replace(")", " ").split()))   # nawias konczylby opis
    elif z_glosem:
        wiek, plec = WIEK[p["wiek"]][1], PLEC[p["plec"]][1]
        if wiek == "child":
            cz.append("a little girl" if plec == "woman" else "a little boy")
        else:
            cz.append(f"{'an' if wiek[0] in 'aeiou' else 'a'} {wiek} {plec}")
        cz.append(BARWA[p["barwa"]][1])
    cz += [TEMPO_STYL[p["tempo_styl"]][1], EMOCJA[p["emocja"]][1]]
    cz = [c for c in cz if c]
    return f"({', '.join(cz)})" if cz else ""


def dla_ui(katalog: Path) -> dict:
    slow = lambda d: [[k, v[0]] for k, v in d.items()]
    g = glosy(katalog)
    d = dict(DOMYSLNE)
    d["tryb"], d["glos"] = domyslny_glos(g)
    return {"domyslne": d, "pickery": {
        "tryb": TRYB, "glos": [[x["nazwa"], x["nazwa"].replace("_", " ") + ("" if x["transkrypcja"] else " (bez transkrypcji)")] for x in g],
        "plec": slow(PLEC), "wiek": slow(WIEK), "barwa": slow(BARWA), "emocja": slow(EMOCJA),
        "tempo_styl": slow(TEMPO_STYL), "device": DEVICE, **LICZBY}}
