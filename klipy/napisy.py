"""
klipy/napisy.py - napisy klipu (ASS dla libass): pozycja, wielkosc, kolor, podswietlanie slowo po slowie.

Ustawienia projektu: output/klipy/<nazwa>/napisy.json (karta Montaz). Czasy linii i slow: <utwor>_slowa.json (Timestampy).
"""
import json
import re
from pathlib import Path

from klipy.wspolne import katalog

DOMYSLNE = {
    "wlaczone": False,
    "pion": "dol",            # gora | srodek | dol
    "poziom": "srodek",       # lewo | srodek | prawo
    "odstep": 6.0,            # % wysokosci od krawedzi (gora / dol)
    "wielkosc": 6.0,          # % wysokosci obrazu
    "kolor": "#ffffff",
    "podswietlanie": False,   # aktualnie spiewane slowo w kolorze ponizej
    "kolor_slowa": "#ffd400",
}
ZAKRESY = {"odstep": (0.0, 45.0), "wielkosc": (2.0, 20.0)}
WYBOR = {"pion": ("gora", "srodek", "dol"), "poziom": ("lewo", "srodek", "prawo")}


def sprawdz(zmiany: dict) -> dict:
    """Poprawne ustawienia (domyslne + zmiany); zla wartosc = ValueError."""
    d = dict(DOMYSLNE)
    for k, v in zmiany.items():
        if k not in d:
            continue
        if k in ZAKRESY:
            v = float(v)
            if not ZAKRESY[k][0] <= v <= ZAKRESY[k][1]:
                raise ValueError(f"{k}: zakres {ZAKRESY[k][0]}-{ZAKRESY[k][1]}")
        elif k in WYBOR:
            if v not in WYBOR[k]:
                raise ValueError(f"{k}: {', '.join(WYBOR[k])}")
        elif k.startswith("kolor"):
            if not re.fullmatch(r"#[0-9a-fA-F]{6}", str(v)):
                raise ValueError(f"{k}: kolor w postaci #rrggbb")
        else:
            v = bool(v)
        d[k] = v
    return d


def plik(nazwa: str) -> Path:
    return katalog(nazwa) / "napisy.json"


def wczytaj(nazwa: str) -> dict:
    try:
        return sprawdz(json.loads(plik(nazwa).read_text(encoding="utf-8")))
    except Exception:
        return dict(DOMYSLNE)


def zapisz(nazwa: str, zmiany: dict) -> dict:
    d = sprawdz({**wczytaj(nazwa), **zmiany})
    plik(nazwa).parent.mkdir(parents=True, exist_ok=True)
    plik(nazwa).write_text(json.dumps(d, ensure_ascii=False, indent=1), encoding="utf-8")
    return d


def _kolor(h: str) -> str:                     # #rrggbb -> ASS BBGGRR
    return f"{h[5:7]}{h[3:5]}{h[1:3]}".upper()


def _czas(t: float) -> str:
    cs = max(0, round(t * 100))
    return f"{cs // 360000}:{cs // 6000 % 60:02d}:{cs // 100 % 60:02d}.{cs % 100:02d}"


def _tekst(t: str) -> str:
    return t.replace("\\", "/").replace("{", "(").replace("}", ")").replace("\n", " ")


def zbuduj_ass(slowa: dict, u: dict, sw: int, sh: int, dlugosc: float) -> str:
    wyr = {"lewo": 1, "srodek": 2, "prawo": 3}[u["poziom"]] + {"dol": 0, "srodek": 3, "gora": 6}[u["pion"]]
    rozm, obrys = sh * u["wielkosc"] / 100, max(1.0, sh * u["wielkosc"] / 100 * 0.06)
    mv, mh = round(sh * u["odstep"] / 100), round(sw * 0.05)
    baza, akt = _kolor(u["kolor"]), _kolor(u["kolor_slowa"])
    out = ["[Script Info]", "ScriptType: v4.00+", f"PlayResX: {sw}", f"PlayResY: {sh}", "WrapStyle: 0",
           "ScaledBorderAndShadow: yes", "", "[V4+ Styles]",
           "Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, BackColour, Bold, Italic, "
           "Underline, StrikeOut, ScaleX, ScaleY, Spacing, Angle, BorderStyle, Outline, Shadow, Alignment, MarginL, "
           "MarginR, MarginV, Encoding",
           f"Style: N,DejaVu Sans,{rozm:.1f},&H00{baza},&H00{baza},&H00000000,&H80000000,-1,0,0,0,100,100,0,0,1,"
           f"{obrys:.1f},{obrys / 2:.1f},{wyr},{mh},{mh},{mv},1", "", "[Events]",
           "Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text"]

    def wpis(a, b, t):
        if b - a >= 0.01:
            out.append(f"Dialogue: 0,{_czas(a)},{_czas(b)},N,,0,0,0,,{t}")

    linie = sorted(slowa["linie"], key=lambda l: l["start"])
    for i, l in enumerate(linie):
        a, b = l["start"], min(l["koniec"], dlugosc, linie[i + 1]["start"] if i + 1 < len(linie) else dlugosc)
        sl = [w for w in slowa["slowa"] if w["linia"] == l["linia"]]
        if not u["podswietlanie"] or not sl:
            wpis(a, b, _tekst(l["tekst"]))
            continue
        cz = [_tekst(w["slowo"]) for w in sl]
        for k, w in enumerate(sl):               # slowo swieci do poczatku nastepnego
            p = a if k == 0 else min(max(a, w["start"]), b)
            q = min(max(p, sl[k + 1]["start"]), b) if k + 1 < len(sl) else b
            wpis(p, q, " ".join(f"{{\\1c&H{akt}&}}{c}{{\\1c&H{baza}&}}" if j == k else c for j, c in enumerate(cz)))
    return "\n".join(out) + "\n"
