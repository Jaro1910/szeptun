"""
klipy/generuj.py - zakladka Klipy: klipy video wszystkich scen.

    venv/bin/python -m klipy.generuj <nazwa> [--tylko s001,s005] [--wszystkie] [--bez-i2v] [--bez-s2v]

1. "scena"   -> Wan 2.2 i2v, wlasny silnik (pm_i2v.py + wan_silnik.py, srodowisko venv_wan)
2. "spiewak" -> wycinek WOKALU sceny (z Timestampow: <nazwa>_wokal.wav) -> Wan 2.2 S2V przez ComfyUI (pm_s2v.py)
Przed startem zwalnia karty (ACE-Step, Ollama, Strata, Qwen-Image); ComfyUI do S2V startuje sam.
"""
import argparse
import json
import random
import subprocess
import sys
import tempfile
from pathlib import Path

from klipy.wspolne import do_zrobienia as wybierz
from config import WAN_HIGH, WAN_LOW, WAN_PYTHON, WAN_UMT5, WAN_VAE
from klipy.wspolne import (OUTPUT, SZEPTUN, katalog, log, uruchom_comfyui, wczytaj_sceny,
                           wymagaj_wolnych_kart, zapisz_sceny, zatrzymaj_strate, zwolnij_ollame, zwolnij_qwen)


def uruchom(py: Path, modul: str, zadania: list, nazwa: str) -> int:
    """Worker z logiem na zywo; po kazdym '@@GOTOWE <id>' scena dostaje plik w sceny.json."""
    with tempfile.NamedTemporaryFile("w", suffix=".json", delete=False, encoding="utf-8") as f:
        json.dump(zadania, f, ensure_ascii=False)
    try:
        p = subprocess.Popen([str(py), "-u", "-m", modul, f.name], cwd=str(SZEPTUN), stdout=subprocess.PIPE,
                             stderr=subprocess.STDOUT, text=True, bufsize=1)
        po_id = {z["id"]: z for z in zadania}
        for linia in p.stdout:
            print(linia, end="", flush=True)
            if linia.startswith("@@GOTOWE "):
                sid = linia.split()[1]
                dane = wczytaj_sceny(nazwa)
                for s in dane["sceny"]:
                    if s["id"] == sid:
                        s["klip"] = str(Path(po_id[sid]["wyjscie"]).relative_to(katalog(nazwa)))
                zapisz_sceny(nazwa, dane)
        return p.wait()
    finally:
        Path(f.name).unlink(missing_ok=True)


def main() -> int:
    a = argparse.ArgumentParser()
    a.add_argument("nazwa")
    a.add_argument("--tylko", default="")
    a.add_argument("--wszystkie", action="store_true")
    a.add_argument("--niezaakceptowane", action="store_true")
    a.add_argument("--bez-i2v", action="store_true")
    a.add_argument("--bez-s2v", action="store_true")
    A = a.parse_args()
    dane = wczytaj_sceny(A.nazwa)
    kat = katalog(A.nazwa)
    tylko = {x.strip() for x in A.tylko.split(",") if x.strip()}
    do_zrobienia = wybierz(dane["sceny"], "klip", tylko, A.niezaakceptowane, A.wszystkie)
    i2v = [s for s in do_zrobienia if s.get("typ") != "spiewak" and not A.bez_i2v]
    s2v = [s for s in do_zrobienia if s.get("typ") == "spiewak" and not A.bez_s2v]
    log(f"klipy: Wan i2v {len(i2v)} scen, S2V {len(s2v)} scen")
    if not (i2v or s2v):
        return 0
    brak = [str(p) for p in (WAN_PYTHON, WAN_HIGH, WAN_LOW, WAN_VAE, WAN_UMT5) if not p.is_file()] if i2v else []
    if brak:
        log("BLAD: brakuje plikow Wan 2.2 - patrz README, sekcja Modele: " + ", ".join(brak))
        return 1
    wymagaj_wolnych_kart("Wan 2.2")
    zwolnij_ollame()
    zatrzymaj_strate()
    zwolnij_qwen("Wan 2.2")
    kod = 0

    if i2v:
        zad = [{"id": s["id"], "keyframe": str(kat / s["keyframe"]), "prompt": s["prompt_ruch"],
                "dlugosc": s["dlugosc"], "seed": s.get("klip_seed") or random.randint(1, 2**31 - 1),
                "wyjscie": str(kat / "klipy" / f"{s['id']}.mp4")} for s in i2v]
        kod |= uruchom(WAN_PYTHON, "klipy.pm_i2v", zad, A.nazwa)

    if s2v:
        wokal = OUTPUT / f"{Path(dane['utwor']).stem}_wokal.wav"
        if not wokal.is_file():
            log(f"BLAD: brak {wokal.name} - zrob Timestampy z wydzieleniem wokalu")
            return 1
        (kat / "audio").mkdir(parents=True, exist_ok=True)
        zad = []
        for s in s2v:
            wav = kat / "audio" / f"{s['id']}.wav"
            subprocess.run(["ffmpeg", "-v", "error", "-y", "-ss", f"{s['start']:.3f}", "-t", f"{s['dlugosc']:.3f}",
                            "-i", str(wokal), "-ac", "1", "-ar", "16000", "-c:a", "pcm_s16le", str(wav)], check=True)
            zad.append({"id": s["id"], "keyframe": str(kat / s["keyframe"]), "audio": str(wav),
                        "prompt": s["prompt_ruch"], "seed": random.randint(1, 2**31 - 100),
                        "wyjscie": str(kat / "klipy" / f"{s['id']}.mp4")})
        uruchom_comfyui()                                   # sam startuje ComfyUI i czeka na gotowosc
        log(f"S2V (ComfyUI): {len(zad)} scen ze spiewakiem...")
        kod |= uruchom(Path(sys.executable), "klipy.pm_s2v", zad, A.nazwa)

    dane = wczytaj_sceny(A.nazwa)
    gotowe = sum(1 for s in dane["sceny"] if s.get("klip"))
    log(f"gotowe: klipy {gotowe}/{len(dane['sceny'])} scen")
    return kod


if __name__ == "__main__":
    sys.exit(main())
