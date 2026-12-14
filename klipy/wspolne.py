"""
klipy/wspolne.py - wspolne rzeczy zakladek klipu video (Sceny, Keyframe'y, Ruch, Klipy, Montaz).

Projekt klipu = jeden utwor z output/, ktory przeszedl zakladke Timestampy (<nazwa>_slowa.json):
    output/klipy/<nazwa>/
        sceny.json        - lista scen (czas, tekst, kto spiewa, typ, prompty, pliki)
        keyframes/<id>.png
        audio/<id>.wav    - wycinek wokalu sceny (dla S2V)
        klipy/<id>.mp4
        <nazwa>_klip.mp4  - gotowy montaz
Ustawienia (provider keyframe'ow, klucz API, modele) w klipy_ustawienia.json - klucz nigdy nie wraca do UI.
"""
import base64
import json
import os
import random
import subprocess
import time
import urllib.parse
from pathlib import Path

import requests

SZEPTUN = Path(__file__).resolve().parent.parent
from config import (COMFY_DIR, COMFY_OUTPUT, COMFY_URL, OLLAMA_URL as OLLAMA, OUTPUT_DIR as OUTPUT,  # noqa: E402
                    QWEN_PORT, STRATA_CONFIG, STRATA_DIR, STRATA_GPU)
from core import okno  # noqa: E402
KLIPY = OUTPUT / "klipy"
USTAWIENIA = SZEPTUN / "klipy_ustawienia.json"

# Wan 2.2: 832x480 @16 fps, max 81 klatek (~5 s) na fragment; S2V max ~14,4 s
SZER, WYS, FPS = 832, 480, 16
MAX_I2V = 5.0
MAX_S2V = 14.0

DOMYSLNE = {
    "provider": "gemini",                       # "gemini" albo "lokalnie" (Qwen-Image 2.1)
    "gemini_klucz": "",
    "gemini_model": "gemini-2.5-flash-image",
    "llm_silnik": "ollama",                     # "ollama" albo "strata" (Qwen3.8 Flash Next, opcjonalnie)
    "llm_model": "qwen3:30b-a3b-instruct-2507-q8_0",
    "vlm_silnik": "ollama",
    "vlm_model": "qwen3-vl:32b",
    "styl": "photorealistic, 35mm film, anamorphic, cinematic color grading, film grain",
}


def log(s: str) -> None:
    print(f"[klipy {time.strftime('%H:%M:%S')}] {s}", flush=True)


# ---------------------------------------------------------------- ustawienia
def wczytaj_ustawienia() -> dict:
    d = dict(DOMYSLNE)
    try:
        d.update(json.loads(USTAWIENIA.read_text(encoding="utf-8")))
    except Exception:
        pass
    return d


def zapisz_ustawienia(zmiany: dict) -> dict:
    d = wczytaj_ustawienia()
    for k, v in zmiany.items():
        if k not in DOMYSLNE or v is None:
            continue
        if k == "gemini_klucz" and not str(v).strip():
            continue                            # puste pole w UI = zostaw zapisany klucz
        d[k] = str(v).strip()
    USTAWIENIA.write_text(json.dumps(d, ensure_ascii=False, indent=2), encoding="utf-8")
    os.chmod(USTAWIENIA, 0o600)
    return d


def ustawienia_dla_ui() -> dict:
    d = wczytaj_ustawienia()
    k = d.pop("gemini_klucz", "")
    d["gemini_klucz_ustawiony"] = bool(k)
    d["gemini_klucz_koncowka"] = ("…" + k[-4:]) if k else ""
    return d


# ---------------------------------------------------------------- projekt
def katalog(nazwa: str) -> Path:
    return KLIPY / nazwa


def plik_scen(nazwa: str) -> Path:
    return katalog(nazwa) / "sceny.json"


def wczytaj_sceny(nazwa: str) -> dict:
    p = plik_scen(nazwa)
    if not p.is_file():
        raise FileNotFoundError(f"Brak {p} - najpierw zakladka Sceny")
    return json.loads(p.read_text(encoding="utf-8"))


def zapisz_sceny(nazwa: str, dane: dict) -> None:
    p = plik_scen(nazwa)
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_suffix(".tmp")
    tmp.write_text(json.dumps(dane, ensure_ascii=False, indent=1), encoding="utf-8")
    tmp.replace(p)


def czas_audio(p: Path) -> float:
    out = subprocess.run(["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of",
                          "default=noprint_wrappers=1:nokey=1", str(p)], capture_output=True, text=True)
    return float(out.stdout.strip())


def mmss(t: float) -> str:
    return f"{int(t // 60)}:{t % 60:04.1f}"


# ---------------------------------------------------------------- Ollama
def ollama_zyje() -> bool:
    try:
        return requests.get(f"{OLLAMA}/api/tags", timeout=5).ok
    except Exception:
        return False


def ollama_json(model: str, system: str, user: str, schemat: dict, obraz: Path | None = None,
                proby: int = 3, temperatura: float = 0.7) -> dict:
    """Czat z Ollama, odpowiedz wymuszona schematem JSON; opcjonalnie z obrazem (VLM)."""
    if not ollama_zyje():
        raise RuntimeError("Ollama nie dziala - uruchom ja (ollama serve)")
    msg = {"role": "user", "content": user}
    if obraz is not None:
        msg["images"] = [base64.b64encode(Path(obraz).read_bytes()).decode()]
    payload = {"model": model, "stream": False, "format": schemat,
               "messages": [{"role": "system", "content": system}, msg],
               "options": {"temperature": temperatura, "num_ctx": 16384, "seed": random.randint(1, 2**31 - 1)}}
    ostatni = None
    for _ in range(proby):
        try:
            r = requests.post(f"{OLLAMA}/api/chat", json=payload, timeout=900)
            r.raise_for_status()
            return json.loads(r.json()["message"]["content"])
        except Exception as e:
            ostatni = e
            log(f"   Ollama: ponawiam ({e})")
            time.sleep(3)
    raise RuntimeError(f"Ollama ({model}) nie odpowiedziala poprawnie: {ostatni}")


def zwolnij_ollame() -> None:
    """Wyladowuje modele Ollamy z kart (keep_alive 0) - przed Wan/Qwen."""
    try:
        for m in requests.get(f"{OLLAMA}/api/ps", timeout=5).json().get("models", []):
            requests.post(f"{OLLAMA}/api/generate", json={"model": m["name"], "keep_alive": 0}, timeout=60)
            log(f"   Ollama: wyladowano {m['name']}")
    except Exception:
        pass


# ---------------------------------------------------------------- karty
def ace_dziala() -> bool:
    r = subprocess.run(["pgrep", "-f", r"^[^ ]*python[^ ]* -u [^ ]*acestep/api_server\.py"], capture_output=True)
    return r.returncode == 0


def zwolnij_qwen(co: str) -> None:
    """Usluga Qwen-Image trzyma karty do 10 min po ostatnim obrazie - zamykana przed Strata/Wan."""
    r = subprocess.run(["fuser", "-n", "tcp", str(QWEN_PORT)], capture_output=True, text=True)
    pidy = [p for p in r.stdout.split() if p.isdigit()]
    if not pidy:
        return
    log(f"{co}: zamykam usluge Qwen-Image (port {QWEN_PORT}, pid {', '.join(pidy)})")
    for pid in pidy:
        try:
            os.kill(int(pid), 15)
        except ProcessLookupError:
            pass
    for _ in range(30):
        if not subprocess.run(["fuser", "-n", "tcp", str(QWEN_PORT)], capture_output=True, text=True).stdout.split():
            break
        time.sleep(1)
    time.sleep(3)


def wymagaj_wolnych_kart(co: str) -> None:
    """Zamyka dzialajacy ACE-Step (wstanie sam przy nastepnym generowaniu piosenki)."""
    r = subprocess.run(["pgrep", "-f", r"^[^ ]*python[^ ]* -u [^ ]*acestep/api_server\.py"], capture_output=True, text=True)
    pidy = r.stdout.split()
    if not pidy:
        return
    log(f"{co} potrzebuje wolnych kart - zamykam ACE-Step (pid {', '.join(pidy)}); wstanie sam przy generowaniu piosenki")
    for pid in pidy:
        try:
            os.kill(int(pid), 15)
        except ProcessLookupError:
            pass
    for _ in range(60):
        if not ace_dziala():
            log("   ACE-Step zamkniety, karty wolne")
            time.sleep(3)                         # sterownik oddaje pamiec kart
            return
        time.sleep(1)
    raise RuntimeError("ACE-Step nie zamknal sie w 60 s - zamknij jego okno recznie")


# ---------------------------------------------------------------- ComfyUI (S2V)
COMFY_START_LIMIT = 300      # s


def comfy_zyje() -> bool:
    try:
        return requests.get(f"{COMFY_URL}/system_stats", timeout=3).ok
    except Exception:
        return False


def uruchom_comfyui(czekaj: bool = True) -> bool:
    """Gdy ComfyUI nie dziala: start w osobnym oknie (core/okno.py) i - jesli czekaj - czekanie, az odpowie."""
    if comfy_zyje():
        return True
    py = next((p for v in ("venv", ".venv") if (p := COMFY_DIR / v / "bin" / "python").is_file()), None)
    if py is None:
        raise RuntimeError(f"Brak ComfyUI w {COMFY_DIR} (venv/bin/python) - zainstaluj albo ustaw COMFY_DIR w .env")
    COMFY_OUTPUT.mkdir(parents=True, exist_ok=True)
    u = urllib.parse.urlparse(COMFY_URL)
    log("ComfyUI nie dziala - uruchamiam...")
    okno.uruchom("ComfyUI (Szeptun)", [py, "main.py", "--listen", u.hostname or "127.0.0.1", "--port", u.port or 8188,
                                       "--output-directory", COMFY_OUTPUT], COMFY_DIR, SZEPTUN / "logi" / "comfyui.log")
    if not czekaj:
        return False
    koniec = time.time() + COMFY_START_LIMIT
    while time.time() < koniec:
        time.sleep(5)
        if comfy_zyje():
            log("ComfyUI gotowy")
            return True
        log(f"   czekam na ComfyUI... ({int(koniec - time.time())} s do limitu)")
    raise RuntimeError("ComfyUI nie wstal w 5 minut - sprawdz jego okno")


# ---------------------------------------------------------------- Strata (Qwen3.8 Flash Next) - opcjonalnie
STRATA_URL = "http://127.0.0.1:8080"
STRATA_START_LIMIT = 1200    # s - model laduje sie kilka minut
_STRATA_WZOR = r"^[^ ]*python[^ ]* serve/server\.py --engine strata"   # sam serwer, nie okno terminala


def strata_zyje() -> bool:
    try:
        r = requests.get(f"{STRATA_URL}/health", timeout=5)
        return r.ok and r.json().get("service") == "strata" and bool(r.json().get("loaded"))
    except Exception:
        return False


def strata_jest() -> bool:
    return (STRATA_DIR / "serve" / "server.py").is_file()


def strata_proces() -> list[str]:
    r = subprocess.run(["pgrep", "-f", _STRATA_WZOR], capture_output=True, text=True)
    return [x for x in r.stdout.split() if x != str(os.getpid())]


def uruchom_strate() -> None:
    """Gdy Strata nie dziala: start w osobnym oknie i czekanie, az model sie zaladuje."""
    if strata_zyje():
        return
    if not strata_proces():
        if not strata_jest():
            raise RuntimeError(f"Brak Straty w {STRATA_DIR} - ustaw STRATA_DIR w .env albo wybierz Ollame")
        wymagaj_wolnych_kart("Strata")
        zwolnij_qwen("Strata")
        zwolnij_ollame()
        log(f"Strata nie dziala - uruchamiam (karty {STRATA_GPU})...")
        okno.uruchom("Strata (Szeptun)", ["nice", "-n", "10", STRATA_DIR / ".venv/bin/python", "serve/server.py", "--engine",
                                          "strata", "--config", STRATA_CONFIG, "--port", "8080", "--gpu", STRATA_GPU],
                     STRATA_DIR, SZEPTUN / "logi" / "strata.log")
    koniec = time.time() + STRATA_START_LIMIT
    while time.time() < koniec:
        time.sleep(10)
        if strata_zyje():
            log("Strata gotowa")
            return
        if not strata_proces():
            raise RuntimeError("Strata sie zamknela przy starcie - sprawdz jej okno")
        log(f"   czekam na Strate (ladowanie modelu)... ({int(koniec - time.time())} s do limitu)")
    raise RuntimeError("Strata nie zaladowala modelu w 20 minut - sprawdz jej okno")


def zatrzymaj_strate() -> bool:
    """Zamyka Strate (zwalnia karty i RAM) - przed Wan / Qwen-Image."""
    pidy = strata_proces()
    for pid in pidy:
        try:
            os.kill(int(pid), 15)
        except ProcessLookupError:
            pass
    if pidy:
        for _ in range(60):
            if not strata_proces():
                break
            time.sleep(1)
        log("Strata zamknieta (karty i RAM wolne)")
    return bool(pidy)


def strata_json(system: str, user: str, schemat: dict, obraz: Path | None = None, temperatura: float = 0.7) -> dict:
    tresc = [{"type": "text", "text": user}]
    if obraz is not None:
        tresc.insert(0, {"type": "image_url", "image_url": {
            "url": "data:image/png;base64," + base64.b64encode(Path(obraz).read_bytes()).decode()}})
    payload = {"model": "strata", "temperature": temperatura, "max_tokens": 16384, "seed": random.randint(1, 2**31 - 1),
               "messages": [{"role": "system", "content": system}, {"role": "user", "content": tresc}],
               "response_format": {"type": "json_schema", "json_schema": {"name": "wynik", "schema": schemat}}}
    ostatni = None
    for _ in range(3):
        try:
            r = requests.post(f"{STRATA_URL}/v1/chat/completions", json=payload, timeout=1800)
            r.raise_for_status()
            txt = r.json()["choices"][0]["message"]["content"].strip()
            if txt.startswith("```"):
                txt = txt.strip("`").split("\n", 1)[1].rsplit("```", 1)[0]
            return json.loads(txt)
        except Exception as e:
            ostatni = e
            log(f"   Strata: ponawiam ({e})")
            time.sleep(3)
    raise RuntimeError(f"Strata nie odpowiedziala poprawnie: {ostatni}")


def model_json(rola: str, system: str, user: str, schemat: dict, obraz: Path | None = None,
               temperatura: float = 0.7) -> dict:
    """rola 'llm' (scenariusz, kadry) albo 'vlm' (ruch z obrazu) - silnik i model z ustawien."""
    ust = wczytaj_ustawienia()
    if ust.get(f"{rola}_silnik") == "strata":
        uruchom_strate()
        return strata_json(system, user, schemat, obraz, temperatura)
    return ollama_json(ust[f"{rola}_model"], system, user, schemat, obraz=obraz, temperatura=temperatura)


# ---------------------------------------------------------------- akceptacja krokow
# Kazdy krok (karta) robi swoje tylko dla scen ZAAKCEPTOWANYCH w kroku poprzednim. Akceptacja: s["ok_<krok>"].
KROKI = ["kadr", "keyframe", "ruch", "klip"]
POLE = {"kadr": "prompt", "keyframe": "keyframe", "ruch": "prompt_ruch", "klip": "klip"}


def nowy_wynik(s: dict, krok: str) -> None:
    """Nowy wynik w kroku `krok` NIE zmienia zadnej akceptacji i NIE kasuje niczego w innych krokach.
    Status akceptacji zmienia wylacznie klikniecie w jego wlasnej karcie."""
    return None


# Opis poprawiony recznie (kadr albo ruch) - model go nie nadpisuje; poprzednie wersje tekstu zostaja w historii.
HISTORIA_MAX = 20


def reczny(s: dict, pole: str) -> bool:
    return bool(s.get(f"reczny_{pole}") and s.get(pole))


def ustaw_tekst(s: dict, pole: str, tekst: str, recznie: bool) -> None:
    """Nowy tekst pola 'prompt' / 'prompt_ruch': stary do historii, znacznik reczny wg zrodla."""
    tekst = tekst.strip()
    if tekst == (s.get(pole) or ""):
        return
    if s.get(pole):
        h = s.setdefault(f"historia_{pole}", [])
        h.append(s[pole])
        del h[:-HISTORIA_MAX]
    s[pole] = tekst
    if recznie and tekst:
        s[f"reczny_{pole}"] = True
    else:
        s.pop(f"reczny_{pole}", None)


def do_zrobienia(sceny: list, krok: str, tylko: set, niezaakceptowane: bool, wszystkie: bool = False) -> list:
    """Sceny do zrobienia w tym kroku. Bez akceptacji poprzedniego kroku scena jest pomijana (log)."""
    i = KROKI.index(krok)
    pop = KROKI[i - 1] if i else None
    wynik, czeka = [], []
    for s in sceny:
        if krok != "kadr" and s["dlugosc"] < 0.1:
            continue
        if tylko:
            chce = s["id"] in tylko
        elif niezaakceptowane:
            chce = not s.get(f"ok_{krok}")
        else:
            chce = wszystkie or not s.get(POLE[krok])
        if not chce:
            continue
        if pop and not s.get(f"ok_{pop}"):
            czeka.append(s["id"])
            continue
        wynik.append(s)
    if czeka:
        log(f"pomijam {len(czeka)} scen bez akceptacji kroku '{pop}': {', '.join(czeka[:20])}{' …' if len(czeka) > 20 else ''}")
    return wynik
