"""
klipy/montaz.py - zakladka Montaz: klipy scen na osi czasu utworu + audio utworu (+ napisy).

    venv/bin/python -m klipy.montaz <nazwa> [--napisy] [--rozdzielczosc 1280x720]

Kazda scena dokladnie na swoim miejscu: klip przyciety do dlugosci sceny (za krotki = ostatnia klatka
przytrzymana), brak klipu = keyframe jako stopklatka, brak keyframe'a = czern. Ciecia wypadaja na startach
linii tekstu (z Timestampow). Audio: caly utwor. Napisy: czasy z Timestampow, wyglad z karty Montaz (klipy/napisy.py), wypalone (libass).
Wynik: output/klipy/<nazwa>/<nazwa>_klip.mp4
"""
import argparse
import json
import subprocess
import sys
import tempfile
from pathlib import Path

from klipy.napisy import wczytaj as wczytaj_napisy, zbuduj_ass
from klipy.wspolne import FPS, OUTPUT, katalog, log, wczytaj_sceny, zapisz_sceny


def ff(*args) -> None:
    subprocess.run(["ffmpeg", "-v", "error", "-y", *args], check=True)


def main() -> int:
    a = argparse.ArgumentParser()
    a.add_argument("nazwa")
    a.add_argument("--napisy", action="store_true")
    a.add_argument("--rozdzielczosc", default="1280x720")
    A = a.parse_args()
    dane = wczytaj_sceny(A.nazwa)
    kat = katalog(A.nazwa)
    brak = [s["id"] for s in dane["sceny"] if s["dlugosc"] >= 1.0 / FPS and not s.get("ok_klip")]
    if brak:
        log(f"BLAD: montaz dopiero po akceptacji wszystkich klipow - brak akceptacji {len(brak)} scen: "
            f"{', '.join(brak[:20])}{' …' if len(brak) > 20 else ''}")
        return 1
    sw, sh = (int(x) for x in A.rozdzielczosc.lower().split("x"))
    audio = OUTPUT / dane["utwor"]
    norm = f"scale={sw}:{sh}:force_original_aspect_ratio=increase:flags=lanczos,crop={sw}:{sh},fps={FPS},format=yuv420p"
    ile = {"klip": 0, "stopklatka": 0, "czern": 0}
    with tempfile.TemporaryDirectory(prefix="montaz_") as tmp:
        segmenty = []
        for n, s in enumerate(dane["sceny"], 1):
            if s["dlugosc"] < 1.0 / FPS:          # scena 0 s (linia niedopasowana na koncu) - nic do pokazania
                continue
            seg = Path(tmp) / f"{n:04d}.mp4"
            dl = f"{s['dlugosc']:.3f}"
            klip = kat / s["klip"] if s.get("klip") else None
            kf = kat / s["keyframe"] if s.get("keyframe") else None
            if klip and klip.is_file():
                ff("-i", str(klip), "-an", "-vf", f"{norm},tpad=stop_mode=clone:stop_duration={dl}", "-t", dl,
                   "-c:v", "libx264", "-crf", "16", str(seg))
                ile["klip"] += 1
            elif kf and kf.is_file():
                ff("-loop", "1", "-i", str(kf), "-vf", norm, "-t", dl, "-c:v", "libx264", "-crf", "16", str(seg))
                ile["stopklatka"] += 1
            else:
                ff("-f", "lavfi", "-i", f"color=black:s={sw}x{sh}:r={FPS}", "-vf", "format=yuv420p", "-t", dl,
                   "-c:v", "libx264", "-crf", "16", str(seg))
                ile["czern"] += 1
            segmenty.append(seg)
            if n % 10 == 0:
                log(f"   segmenty {n}/{len(dane['sceny'])}")
        lista = Path(tmp) / "lista.txt"
        lista.write_text("".join(f"file '{p}'\n" for p in segmenty))
        obraz = Path(tmp) / "obraz.mp4"
        ff("-f", "concat", "-safe", "0", "-i", str(lista), "-c", "copy", str(obraz))
        wyj = kat / f"{A.nazwa}_klip.mp4"
        vf = []
        czasy = OUTPUT / f"{Path(dane['utwor']).stem}_slowa.json"
        if A.napisy:
            if czasy.is_file():
                ass = Path(tmp) / "napisy.ass"
                ass.write_text(zbuduj_ass(json.loads(czasy.read_text(encoding="utf-8")), wczytaj_napisy(A.nazwa),
                                          sw, sh, dane["dlugosc"]), encoding="utf-8")
                vf = ["-vf", f"ass={ass}"]
            else:
                log(f"   brak {czasy.name} - montaz bez napisow")
        ff("-i", str(obraz), "-i", str(audio), *vf, "-map", "0:v", "-map", "1:a", "-c:v", "libx264", "-crf", "18",
           "-preset", "medium", "-c:a", "aac", "-b:a", "256k", "-t", f"{dane['dlugosc']:.3f}", "-movflags", "+faststart",
           str(wyj))
    dane["montaz"] = wyj.name
    zapisz_sceny(A.nazwa, dane)
    log(f"gotowe: {wyj} | klipy {ile['klip']}, stopklatki {ile['stopklatka']}, czern {ile['czern']}"
        f" | {sw}x{sh}@{FPS}{' + napisy' if vf else ''}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
