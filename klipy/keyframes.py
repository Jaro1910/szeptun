"""
klipy/keyframes.py - zakladka Keyframe'y: obraz startowy kazdej sceny.

    venv/bin/python -m klipy.keyframes <nazwa> [--tylko s001,s005] [--wszystkie] [--provider gemini|lokalnie]

Provider (ustawienia w UI, klucz zapisany w klipy_ustawienia.json):
  gemini   - Google Gemini generateContent (obraz 16:9), klucz uzytkownika
  lokalnie - Qwen-Image 2.1 (usluga klipy/qwen_usluga.py startuje sama; licencja modelu: Qwen Research License)
Wynik: keyframes/<id>.png, docinany do 832x480 (kadr Wan 2.2), oryginal obok jako <id>_oryg.png.
Bez --wszystkie generuje tylko sceny bez keyframe'a (wznawianie); --tylko = ponownie wskazane (nowy seed).
"""
import argparse
import base64
import json
import random
import shutil
import sys
import time
from pathlib import Path

import requests

from klipy.wspolne import (do_zrobienia, nowy_wynik, SZER, WYS, katalog, log, wczytaj_sceny, wczytaj_ustawienia,
                           wymagaj_wolnych_kart, zapisz_sceny, zatrzymaj_strate, zwolnij_ollame)

GEMINI_URL = "https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent"


class StopBlad(RuntimeError):
    pass


def gemini(prompt: str, klucz: str, model: str) -> bytes:
    body = {"contents": [{"parts": [{"text": prompt}]}],
            "generationConfig": {"responseModalities": ["TEXT", "IMAGE"], "imageConfig": {"aspectRatio": "16:9"}}}
    naglowki = {"x-goog-api-key": klucz, "Content-Type": "application/json"}
    ostatni = ""
    for proba in range(1, 6):
        try:
            r = requests.post(GEMINI_URL.format(model=model), json=body, headers=naglowki, timeout=300)
        except requests.RequestException as e:
            ostatni = f"polaczenie: {e}"
            time.sleep(15)
            continue
        if r.status_code in (429, 500, 502, 503):
            ostatni = f"HTTP {r.status_code}: {r.text[:300]}"
            log(f"   Gemini proba {proba}/5: {ostatni} - czekam 20 s")
            time.sleep(20)
            continue
        if r.status_code in (400, 401, 403, 404):
            raise StopBlad(f"Gemini odrzucil zadanie (klucz/model/limity?): HTTP {r.status_code} {r.text[:500]}")
        if r.status_code != 200:
            ostatni = f"HTTP {r.status_code}: {r.text[:300]}"
            time.sleep(15)
            continue
        d = r.json()
        for c in d.get("candidates", []):
            for part in (c.get("content") or {}).get("parts", []):
                blob = part.get("inlineData") or part.get("inline_data")
                if blob and blob.get("data"):
                    return base64.b64decode(blob["data"])
        powod = json.dumps(d.get("promptFeedback") or d.get("candidates", [{}])[0].get("finishReason", d),
                           ensure_ascii=False)[:400]
        raise RuntimeError(f"Gemini oddal odpowiedz bez obrazu (filtr tresci?): {powod}")
    raise RuntimeError(f"Gemini: brak obrazu po 5 probach ({ostatni})")


_qwen = None


def lokalnie(prompt: str, seed: int) -> Path:
    global _qwen
    if _qwen is None:
        from klipy import qwen_klient as q                # sam uruchamia usluge
        _qwen = q
        log("   Qwen-Image 2.1: start uslugi (pierwszy raz laduje model)...")
        _qwen.ensure_running()
    w = _qwen.generate(prompt, width=1344, height=768, seed=seed, negative_prompt=" ")
    return Path(w["path"])


def docnij(src: Path, dst: Path) -> None:
    """Kadr Wan: 832x480 (wypelnienie + przyciecie srodka)."""
    from PIL import Image
    im = Image.open(src).convert("RGB")
    skala = max(SZER / im.width, WYS / im.height)
    im = im.resize((round(im.width * skala), round(im.height * skala)), Image.LANCZOS)
    l, g = (im.width - SZER) // 2, (im.height - WYS) // 2
    im.crop((l, g, l + SZER, g + WYS)).save(dst)


def main() -> int:
    a = argparse.ArgumentParser()
    a.add_argument("nazwa")
    a.add_argument("--tylko", default="")
    a.add_argument("--wszystkie", action="store_true")
    a.add_argument("--niezaakceptowane", action="store_true", help="ponownie wszystkie niezaakceptowane")
    a.add_argument("--provider", default=None)
    A = a.parse_args()
    ust = wczytaj_ustawienia()
    provider = A.provider or ust["provider"]
    dane = wczytaj_sceny(A.nazwa)
    kat = katalog(A.nazwa) / "keyframes"
    kat.mkdir(parents=True, exist_ok=True)
    tylko = {x.strip() for x in A.tylko.split(",") if x.strip()}
    sceny = do_zrobienia(dane["sceny"], "keyframe", tylko, A.niezaakceptowane, A.wszystkie)
    log(f"keyframe'y: {len(sceny)} scen, provider: {provider}"
        + (f" ({ust['gemini_model']})" if provider == "gemini" else " (Qwen-Image 2.1)"))
    if provider == "gemini" and not ust.get("gemini_klucz"):
        log("BLAD: brak klucza Gemini - wpisz go w zakladce Keyframe'y i zapisz")
        return 1
    if provider == "lokalnie" and sceny:
        wymagaj_wolnych_kart("Lokalny Qwen-Image")
        zwolnij_ollame()
        zatrzymaj_strate()
    zrobione = 0
    for n, s in enumerate(sceny, 1):
        seed = random.randint(1, 2**31 - 1)
        log(f"[{n}/{len(sceny)}] {s['id']} ({s['typ']}) {s['prompt'][:90]}…")
        t0 = time.time()
        try:
            orig = kat / f"{s['id']}_oryg.png"
            if provider == "gemini":
                orig.write_bytes(gemini(s["prompt"], ust["gemini_klucz"], ust["gemini_model"]))
                time.sleep(4)                              # limity API
            else:
                shutil.copy2(lokalnie(s["prompt"], seed), orig)
            docnij(orig, kat / f"{s['id']}.png")
        except StopBlad as e:
            log(f"BLAD: {e}")
            return 1
        except Exception as e:
            log(f"   {s['id']}: nie wyszlo ({e}) - pomijam, mozna ponowic")
            continue
        s["keyframe"] = f"keyframes/{s['id']}.png"
        s["keyframe_seed"], s["keyframe_provider"] = seed, provider
        s["keyframe_wersja"] = int(time.time())
        nowy_wynik(s, "keyframe")                          # do akceptacji; ruch i klip od nowa
        zapisz_sceny(A.nazwa, dane)
        zrobione += 1
        log(f"   ok ({time.time() - t0:.0f} s)")
    log(f"gotowe: {zrobione}/{len(sceny)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
