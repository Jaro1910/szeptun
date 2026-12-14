"""
api/klipy.py - zakladki klipu video: Sceny, Keyframe'y, Ruch, Klipy, Montaz (moduly w klipy/).

Etap = osobny proces (venv/bin/python -u -m klipy.<etap> ...), jeden naraz; log na zywo w oknie Szeptuna
i w UI (GET /klipy/zadanie). Klucz API nigdy nie wraca do przegladarki.
"""
import collections
import json
import os
import re
import signal
import subprocess
import sys
import threading
import time

import requests
from fastapi import APIRouter, HTTPException
from fastapi.responses import FileResponse
from pydantic import BaseModel

from config import OLLAMA_MODELE, QWEN_PORT
from klipy import napisy as NAP
from klipy import wspolne as W

router = APIRouter(prefix="/api/v1/klipy", tags=["klipy"])
ETAPY = {"sceny": "klipy.sceny", "keyframes": "klipy.keyframes", "ruch": "klipy.ruch",
         "klipy": "klipy.generuj", "montaz": "klipy.montaz"}
_zad = {"proc": None, "etap": None, "nazwa": None, "start": 0.0, "kod": None,
        "log": collections.deque(maxlen=600)}
_lock = threading.Lock()


def _czytaj(proc):
    for linia in proc.stdout:
        print(linia, end="", flush=True)
        _zad["log"].append(linia.rstrip("\n"))
    _zad["kod"] = proc.wait()
    _zad["log"].append(f"[koniec etapu {_zad['etap']}: kod {_zad['kod']}]")


def _dziala() -> bool:
    return _zad["proc"] is not None and _zad["proc"].poll() is None


def _nazwa_ok(n: str) -> str:
    if not re.fullmatch(r"[\w.\-]+", n or ""):
        raise HTTPException(400, "zla nazwa projektu")
    return n


class Ustawienia(BaseModel):
    provider: str | None = None
    gemini_klucz: str | None = None
    gemini_model: str | None = None
    llm_silnik: str | None = None
    llm_model: str | None = None
    vlm_silnik: str | None = None
    vlm_model: str | None = None
    styl: str | None = None


class Etap(BaseModel):
    nazwa: str
    tylko: str = ""
    wszystkie: bool = False
    temat: str = ""
    styl: str = ""
    napisy: bool = False
    rozdzielczosc: str = "1280x720"
    bez_llm: bool = False
    od_nowa: bool = False
    niezaakceptowane: bool = False
    nadpisz: bool = False          # "napisz od nowa": takze opis poprawiony recznie (tylko z "tylko")


class EdycjaSceny(BaseModel):
    typ: str | None = None
    prompt: str | None = None
    prompt_ruch: str | None = None


@router.get("/ustawienia")
def ustawienia():
    return W.ustawienia_dla_ui()


@router.post("/ustawienia")
def ustawienia_zapisz(u: Ustawienia):
    if u.provider and u.provider not in ("gemini", "lokalnie"):
        raise HTTPException(400, "provider: gemini albo lokalnie")
    for sil in (u.llm_silnik, u.vlm_silnik):
        if sil and sil not in ("ollama", "strata"):
            raise HTTPException(400, "silnik: ollama albo strata")
    W.zapisz_ustawienia(u.model_dump())
    return W.ustawienia_dla_ui()


@router.get("/modele_ollama")
def modele_ollama():
    """Modele Ollamy do wyboru: z dzialajacej Ollamy, a gdy wylaczona - z jej katalogu manifestow."""
    try:
        r = requests.get(f"{W.OLLAMA}/api/tags", timeout=5)
        if r.ok:
            return {"modele": sorted(m["name"] for m in r.json().get("models", [])), "zrodlo": "ollama"}
    except Exception:
        pass
    baza = OLLAMA_MODELE / "manifests" / "registry.ollama.ai" / "library"
    modele = sorted(f"{d.name}:{t.name}" for d in baza.glob("*") if d.is_dir() for t in d.iterdir() if t.is_file())
    return {"modele": modele, "zrodlo": "katalog (Ollama wylaczona)"}


# modele obrazow Gemini od najslabszego do najlepszego (nowe, nieznane - na koncu)
GEMINI_KOLEJNOSC = ["gemini-2.5-flash-image", "gemini-3.1-flash-lite-image", "gemini-3.1-flash-image-preview",
                    "gemini-3.1-flash-image", "gemini-3-pro-image-preview", "gemini-3-pro-image"]
GEMINI_NAZWY = {"gemini-2.5-flash-image": "Nano Banana", "gemini-3.1-flash-lite-image": "Nano Banana 2 Lite",
                "gemini-3.1-flash-image-preview": "Nano Banana 2 (preview)", "gemini-3.1-flash-image": "Nano Banana 2",
                "gemini-3-pro-image-preview": "Nano Banana Pro (preview)", "gemini-3-pro-image": "Nano Banana Pro"}


@router.get("/modele_gemini")
def modele_gemini():
    """Modele obrazow Gemini (generateContent) z API Google dla zapisanego klucza; bez klucza - lista stala."""
    klucz = W.wczytaj_ustawienia().get("gemini_klucz", "")
    znalezione, zrodlo = {}, "lista stala"
    if klucz:
        try:
            tok = None
            while True:
                r = requests.get("https://generativelanguage.googleapis.com/v1beta/models", headers={"x-goog-api-key": klucz},
                                 params={"pageSize": 1000, **({"pageToken": tok} if tok else {})}, timeout=20)
                r.raise_for_status()
                d = r.json()
                for m in d.get("models", []):
                    n = m["name"].split("/")[-1]
                    if "image" in n.lower() and "generateContent" in m.get("supportedGenerationMethods", []):
                        znalezione[n] = m.get("displayName") or n
                tok = d.get("nextPageToken")
                if not tok:
                    break
            zrodlo = "API Google"
        except Exception:
            znalezione = {}
    if not znalezione:
        znalezione = dict(GEMINI_NAZWY)
    poz = {n: i for i, n in enumerate(GEMINI_KOLEJNOSC)}
    kolej = sorted(znalezione, key=lambda n: (poz.get(n, len(poz)), n))
    return {"modele": [{"id": n, "nazwa": GEMINI_NAZWY.get(n, znalezione[n])} for n in kolej], "zrodlo": zrodlo}


@router.get("/projekty")
def projekty():
    out = []
    for p in sorted(W.OUTPUT.glob("*_slowa.json"), key=lambda x: x.stat().st_mtime, reverse=True):
        n = p.name[:-len("_slowa.json")]
        sc = W.plik_scen(n)
        d = json.loads(sc.read_text(encoding="utf-8")) if sc.is_file() else None
        out.append({"nazwa": n, "sceny": len(d["sceny"]) if d else 0, "temat": (d or {}).get("temat", ""),
                    "montaz": (d or {}).get("montaz")})
    return {"projekty": out}


@router.get("/projekt/{nazwa}")
def projekt(nazwa: str):
    try:
        return W.wczytaj_sceny(_nazwa_ok(nazwa))
    except FileNotFoundError:
        raise HTTPException(404, "brak scen - zakladka Sceny")


@router.post("/projekt/{nazwa}/scena/{sid}")
def scena_edytuj(nazwa: str, sid: str, e: EdycjaSceny):
    if _dziala() and _zad["nazwa"] == nazwa:
        raise HTTPException(409, "trwa etap na tym projekcie - poczekaj albo zatrzymaj")
    d = W.wczytaj_sceny(_nazwa_ok(nazwa))
    s = next((x for x in d["sceny"] if x["id"] == sid), None)
    if s is None:
        raise HTTPException(404, "brak sceny")
    if e.typ is not None:
        if e.typ not in ("scena", "spiewak"):
            raise HTTPException(400, "typ: scena albo spiewak")
        s["typ"] = e.typ
    # edycja pola zmienia TYLKO tekst: zadnych akceptacji ani plikow (nowy prompt dziala od nastepnego generowania)
    if e.prompt is not None:
        W.ustaw_tekst(s, "prompt", e.prompt, recznie=True)
    if e.prompt_ruch is not None:
        W.ustaw_tekst(s, "prompt_ruch", e.prompt_ruch, recznie=True)
    W.zapisz_sceny(nazwa, d)
    return s


@router.get("/projekt/{nazwa}/napisy")
def napisy(nazwa: str):
    return NAP.wczytaj(_nazwa_ok(nazwa))


@router.post("/projekt/{nazwa}/napisy")
def napisy_zapisz(nazwa: str, u: dict):
    try:
        return NAP.zapisz(_nazwa_ok(nazwa), u)
    except (ValueError, TypeError) as e:
        raise HTTPException(400, str(e))


class Przywroc(BaseModel):
    pole: str                  # prompt | prompt_ruch


@router.post("/projekt/{nazwa}/scena/{sid}/przywroc")
def przywroc(nazwa: str, sid: str, p: Przywroc):
    """Poprzednia wersja opisu (kolejne klikniecia przechodza po calej historii i wracaja). Zmienia tylko tekst."""
    if p.pole not in ("prompt", "prompt_ruch"):
        raise HTTPException(400, "pole: prompt albo prompt_ruch")
    if _dziala() and _zad["nazwa"] == nazwa:
        raise HTTPException(409, "trwa etap na tym projekcie - poczekaj albo zatrzymaj")
    d = W.wczytaj_sceny(_nazwa_ok(nazwa))
    s = next((x for x in d["sceny"] if x["id"] == sid), None)
    if s is None:
        raise HTTPException(404, "brak sceny")
    h = s.get(f"historia_{p.pole}") or []
    if not h:
        raise HTTPException(404, "brak poprzedniej wersji")
    nowy = h.pop()
    if s.get(p.pole):
        h.insert(0, s[p.pole])
    s[p.pole] = nowy
    s[f"reczny_{p.pole}"] = True       # wybrana przez uzytkownika = nie nadpisywac
    W.zapisz_sceny(nazwa, d)
    return s


class Akceptacja(BaseModel):
    krok: str                  # kadr | keyframe | ruch | klip
    ok: bool = True
    sceny: list[str]


@router.post("/projekt/{nazwa}/akceptuj")
def akceptuj(nazwa: str, a: Akceptacja):
    """Akceptacja (albo cofniecie) kroku dla scen. Tylko sceny, ktore maja wynik tego kroku."""
    if a.krok not in W.KROKI:
        raise HTTPException(400, "krok: kadr, keyframe, ruch albo klip")
    if _dziala() and _zad["nazwa"] == nazwa:
        raise HTTPException(409, "trwa etap na tym projekcie - poczekaj albo zatrzymaj")
    d = W.wczytaj_sceny(_nazwa_ok(nazwa))
    zmienione, bez_wyniku = [], []
    for s in d["sceny"]:
        if s["id"] not in a.sceny:
            continue
        if a.ok and not s.get(W.POLE[a.krok]):
            bez_wyniku.append(s["id"])
            continue
        if a.ok:
            s[f"ok_{a.krok}"] = True
        else:
            s.pop(f"ok_{a.krok}", None)
        zmienione.append(s["id"])
    W.zapisz_sceny(nazwa, d)
    return {"zmienione": zmienione, "bez_wyniku": bez_wyniku}


@router.get("/plik/{nazwa}/{sciezka:path}")
def plik(nazwa: str, sciezka: str):
    baza = W.katalog(_nazwa_ok(nazwa)).resolve()
    p = (baza / sciezka).resolve()
    if baza not in p.parents or not p.is_file():
        raise HTTPException(404, "brak pliku")
    return FileResponse(str(p))


@router.post("/etap/{etap}")
def etap_start(etap: str, e: Etap):
    if etap not in ETAPY:
        raise HTTPException(404, "nieznany etap")
    _nazwa_ok(e.nazwa)
    with _lock:
        if _dziala():
            raise HTTPException(409, f"trwa etap {_zad['etap']} ({_zad['nazwa']}) - poczekaj albo zatrzymaj")
        arg = [sys.executable, "-u", "-m", ETAPY[etap], e.nazwa]
        if e.tylko.strip():
            arg += ["--tylko", e.tylko.strip()]
        if e.wszystkie and etap in ("keyframes", "ruch", "klipy"):
            arg += ["--wszystkie"]
        if etap == "sceny":
            if e.temat.strip():
                arg += ["--temat", e.temat.strip()]
            if e.styl.strip():
                arg += ["--styl", e.styl.strip()]
            if e.bez_llm:
                arg += ["--bez-llm"]
            if e.od_nowa:
                arg += ["--od-nowa"]
        if e.nadpisz and e.tylko.strip() and etap in ("sceny", "ruch"):
            arg += ["--nadpisz"]
        if e.niezaakceptowane and etap != "montaz":
            arg += ["--niezaakceptowane"]
        if etap == "montaz":
            arg += ["--rozdzielczosc", e.rozdzielczosc] + (["--napisy"] if e.napisy else [])
        _zad["log"].clear()
        _zad["log"].append(f"[start {etap}: {' '.join(arg[3:])}]")
        print(f"[klipy] start etapu {etap}: {e.nazwa}", flush=True)
        p = subprocess.Popen(arg, cwd=str(W.SZEPTUN), stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
                             bufsize=1, start_new_session=True,
                             env={**os.environ, "PYTHONUNBUFFERED": "1"})
        _zad.update(proc=p, etap=etap, nazwa=e.nazwa, start=time.time(), kod=None)
        threading.Thread(target=_czytaj, args=(p,), daemon=True).start()
    return {"ok": True}


@router.get("/zadanie")
def zadanie():
    return {"etap": _zad["etap"], "nazwa": _zad["nazwa"], "dziala": _dziala(), "kod": _zad["kod"],
            "sekundy": int(time.time() - _zad["start"]) if _zad["start"] else 0, "log": list(_zad["log"])[-200:]}


@router.post("/stop")
def stop():
    if _dziala():
        os.killpg(_zad["proc"].pid, signal.SIGTERM)       # z procesami potomnymi (Wan, embed)
        _zad["log"].append("[zatrzymano przez uzytkownika]")
    return {"ok": True}


def _comfy_zyje() -> bool:
    return W.comfy_zyje()


@router.get("/stan")
def stan():
    return {"ace": W.ace_dziala(), "ollama": W.ollama_zyje(), "comfyui": _comfy_zyje(),
            "strata_jest": W.strata_jest(), "strata": W.strata_zyje(), "strata_startuje": bool(W.strata_proces()) and not W.strata_zyje(), "zadanie": _dziala()}


@router.post("/zwolnij_karty")
def zwolnij_karty():
    """ACE-Step (zamkniecie), modele Ollamy (wyladowanie), usluga Qwen-Image, modele ComfyUI (/free)."""
    zrobione = []
    r = subprocess.run(["pgrep", "-f", r"^[^ ]*python[^ ]* -u [^ ]*acestep/api_server\.py"], capture_output=True, text=True)
    for pid in r.stdout.split():
        os.kill(int(pid), signal.SIGTERM)
        zrobione.append(f"ACE-Step zamkniety (pid {pid})")
    W.zwolnij_ollame()
    zrobione.append("Ollama: modele wyladowane")
    if W.zatrzymaj_strate():
        zrobione.append("Strata zamknieta")
    q = subprocess.run(["fuser", "-n", "tcp", str(QWEN_PORT)], capture_output=True, text=True)
    for pid in q.stdout.split():
        os.kill(int(pid), signal.SIGTERM)
        zrobione.append(f"Qwen-Image zamkniety (pid {pid})")
    if _comfy_zyje():
        requests.post(f"{W.COMFY_URL}/free", json={"unload_models": True, "free_memory": True}, timeout=30)
        zrobione.append("ComfyUI: modele zwolnione")
    print("[klipy] zwolnij karty: " + "; ".join(zrobione), flush=True)
    return {"zrobione": zrobione}


@router.post("/comfyui_start")
def comfyui_start():
    if W.comfy_zyje():
        return {"ok": True, "info": "ComfyUI juz dziala"}
    try:
        W.uruchom_comfyui(czekaj=False)
    except RuntimeError as e:
        raise HTTPException(400, str(e))
    return {"ok": True, "info": "ComfyUI startuje (ok. 30 s)"}
