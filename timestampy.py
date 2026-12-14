#!/usr/bin/env python3
"""
timestampy.py - czasy linii i slow tekstu piosenki w gotowym pliku audio (do klipow video).

Uruchamiany przez zakladke "Timestampy" Szeptuna (api/timestamps.py), w osobnym srodowisku venv_timestampy:
    venv_timestampy/bin/python timestampy.py --audio output/song_x.mp3 --tekst tekst.txt [--jezyk pl] [--gpu 0]

Kroki:
  1. Demucs (htdemucs) wydziela wokal - gitary/perkusja myla dopasowanie, zwlaszcza w metalu.
  2. stable-ts (Whisper large-v3) DOPASOWUJE podany tekst do wokalu (forced alignment - nie zgaduje slow,
     tylko szuka, kiedy padaja te, ktore podales). Kazda linia tekstu = osobny segment.
  3. Zapis obok pliku audio:
       <nazwa>.lrc         - linie z czasem startu (odtwarzacze, renderery klipow, np. acestep-simplemv)
       <nazwa>.srt         - linie z poczatkiem i koncem (edytory video)
       <nazwa>_slowa.json  - kazde slowo z poczatkiem i koncem + linia, do ktorej nalezy (napisy karaoke)
                             + KTO SPIEWA: glos M/K kazdego slowa i linii (M, K, duet, ?)
       <nazwa>_wokal.wav   - wydzielony wokal (do klipow ze spiewakiem, S2V)
  4. Glos M/K: dla kazdego slowa wycinek wydzielonego wokalu -> wav2vec2 gender (alefiury/...-librispeech,
     Apache-2.0). Linia: udzial slow M i K wazony pewnoscia; oba >= 30% = duet. Decyduje nagranie, nie tagi w tekscie.

Tekst: linie z samymi tagami ([verse], [chorus - raspy] ...) i puste sa pomijane; myslniki wewnatrz slow
("zara-za", "po-piolach") sa usuwane, bo to wskazowki dla spiewu, nie czesc slowa.
"""
import argparse
import json
import os
import re
import subprocess
import sys
import tempfile
import time
from pathlib import Path

KATALOG = Path(__file__).resolve().parent
sys.path.insert(0, str(KATALOG))
from config import TIMESTAMPY_GPU, TIMESTAMPY_MODELE as MODELE  # noqa: E402


def log(s: str) -> None:
    print(f"[timestampy {time.strftime('%H:%M:%S')}] {s}", flush=True)


def przygotuj_linie(tekst: str) -> list[str]:
    linie = []
    for l in tekst.splitlines():
        l = re.sub(r"\[[^\]]*\]", "", l).strip()            # tagi struktury w nawiasach kwadratowych
        l = re.sub(r"(?<=\w)-(?=\w)", "", l)                # zara-za -> zaraza
        l = re.sub(r"\s+", " ", l).strip()
        if re.search(r"\w", l):
            linie.append(l)
    return linie


def czas_lrc(s: float) -> str:
    m, s = divmod(max(0.0, s), 60)
    return f"{int(m):02d}:{s:05.2f}"


def czas_srt(s: float) -> str:
    s = max(0.0, s)
    h, r = divmod(s, 3600)
    m, r = divmod(r, 60)
    return f"{int(h):02d}:{int(m):02d}:{int(r):02d},{int(round((r - int(r)) * 1000)) % 1000:03d}"


MODEL_GLOSU = "alefiury/wav2vec2-large-xlsr-53-gender-recognition-librispeech"   # Apache-2.0
OKNO_MIN = 0.6        # s - krotsze slowa dostaja wycinek rozszerzony wokol srodka (model potrzebuje kontekstu)
CISZA_RMS = 0.01      # wycinek ciszej = "?" (np. slowo zgubione przez dopasowanie)
PROG_DUETU = 0.30     # linia: oba glosy >= 30% = duet


def rozpoznaj_glosy(wokal: Path, segmenty) -> dict:
    """Glos M/K kazdego slowa z wydzielonego wokalu + podsumowanie linii (wazone pewnoscia)."""
    import numpy as np
    import torch
    import torchaudio
    os.environ.setdefault("HF_HOME", str(MODELE / "hf"))
    from transformers import pipeline
    log("4/4 glos M/K kazdego slowa (wav2vec2 gender)...")
    klas = pipeline("audio-classification", model=MODEL_GLOSU, device=0)
    fala, sr = torchaudio.load(str(wokal))
    fala = torchaudio.functional.resample(fala.mean(0), sr, 16000).numpy()
    sr = 16000
    do_klas = []
    for s in segmenty:
        for w in s.words:
            srodek, pol = (w.start + w.end) / 2, max(OKNO_MIN, w.end - w.start) / 2
            x = fala[int(max(0.0, srodek - pol) * sr):int((srodek + pol) * sr)]
            if len(x) > 1600 and float(np.sqrt(np.mean(x ** 2))) >= CISZA_RMS:
                do_klas.append((w, x))
    wynik_slow = {}
    for k in range(0, len(do_klas), 32):
        partia = do_klas[k:k + 32]
        odp = klas([x for _, x in partia], batch_size=len(partia), top_k=2)
        for (w, _), o in zip(partia, odp):
            naj = max(o, key=lambda r: r["score"])
            wynik_slow[id(w)] = ("K" if naj["label"].lower().startswith("f") else "M", round(float(naj["score"]), 3))
    linie = []
    for i, s in enumerate(segmenty, 1):
        oceny = [wynik_slow[id(w)] for w in s.words if id(w) in wynik_slow]
        m = sum(p for g, p in oceny if g == "M"); f = sum(p for g, p in oceny if g == "K")
        if m + f < 0.5:
            g, um, uk = "?", 0.0, 0.0
        else:
            um, uk = m / (m + f), f / (m + f)
            g = "duet" if min(um, uk) >= PROG_DUETU else ("M" if um > uk else "K")
        linie.append({"glos": g, "M": round(um, 2), "K": round(uk, 2)})
        log(f"   linia {i:3d} [{g:>4}] M {um:.0%} K {uk:.0%}  {s.text.strip()[:60]}")
    del klas
    torch.cuda.empty_cache()
    return {"slowa": wynik_slow, "linie": linie}


def main() -> int:
    a = argparse.ArgumentParser()
    a.add_argument("--audio", required=True)
    a.add_argument("--tekst", required=True, help="plik .txt z tekstem piosenki")
    a.add_argument("--jezyk", default="pl")
    a.add_argument("--gpu", default=TIMESTAMPY_GPU, help="numer karty z nvidia-smi")
    a.add_argument("--bez-separacji", action="store_true", help="pomin Demucs (np. sam wokal / spokojny utwor)")
    A = a.parse_args()

    os.environ["CUDA_VISIBLE_DEVICES"] = A.gpu
    os.environ["TORCH_HOME"] = str(MODELE)
    audio = Path(A.audio).resolve()
    linie = przygotuj_linie(Path(A.tekst).read_text(encoding="utf-8"))
    if not linie:
        log("BLAD: tekst nie zawiera zadnej linii do dopasowania")
        return 1
    log(f"plik: {audio.name}, linii tekstu: {len(linie)}, jezyk: {A.jezyk}, karta: cuda:{A.gpu}")
    t0 = time.time()

    with tempfile.TemporaryDirectory(prefix="timestampy_") as tmp:
        zrodlo = audio
        if not A.bez_separacji:
            log("1/4 Demucs: wydzielam wokal (htdemucs)...")
            subprocess.run([sys.executable, "-u", "-m", "demucs", "--two-stems", "vocals", "-n", "htdemucs",
                            "-d", "cuda", "-o", tmp, str(audio)], check=True)
            import shutil
            wokal = audio.with_name(audio.stem + "_wokal.wav")
            shutil.copy2(Path(tmp) / "htdemucs" / audio.stem / "vocals.wav", wokal)
            zrodlo = wokal
            log(f"   wokal: {wokal.name} ({time.time() - t0:.0f} s)")
        else:
            log("1/4 Demucs pominiety")

        log("2/4 Whisper large-v3: dopasowanie tekstu do wokalu...")
        import stable_whisper
        model = stable_whisper.load_model("large-v3", device="cuda", download_root=str(MODELE))
        wynik = model.align(str(zrodlo), "\n".join(linie), language=A.jezyk, original_split=True, verbose=True)
        del model
        import torch
        torch.cuda.empty_cache()
        segmenty = [s for s in wynik.segments if s.words]
        glosy = rozpoznaj_glosy(zrodlo, segmenty)       # przed koncem bloku: bez Demucsa zrodlo = plik audio

    log(f"3/4 zapis: segmentow {len(segmenty)} (linii tekstu {len(linie)})")
    if len(segmenty) != len(linie):
        log("   UWAGA: liczba segmentow rozni sie od liczby linii - sprawdz wynik")

    lrc, srt, slowa = [], [], []
    for i, s in enumerate(segmenty, 1):
        tekst_linii = s.text.strip()
        lrc.append(f"[{czas_lrc(s.start)}]{tekst_linii}")
        srt.append(f"{i}\n{czas_srt(s.start)} --> {czas_srt(s.end)}\n{tekst_linii}\n")
        for w in s.words:
            g, gp = glosy["slowa"].get(id(w), ("?", 0.0))
            slowa.append({"linia": i, "slowo": w.word.strip(), "start": round(w.start, 3), "koniec": round(w.end, 3),
                          "pewnosc": round(float(getattr(w, "probability", 0) or 0), 3),
                          "glos": g, "glos_pewnosc": gp})

    baza = audio.with_suffix("")
    Path(f"{baza}.lrc").write_text("\n".join(lrc) + "\n", encoding="utf-8")
    Path(f"{baza}.srt").write_text("\n".join(srt), encoding="utf-8")
    Path(f"{baza}_slowa.json").write_text(json.dumps(
        {"audio": audio.name, "jezyk": A.jezyk,
         "linie": [{"linia": i, "start": round(s.start, 3), "koniec": round(s.end, 3), "tekst": s.text.strip(),
                    "glos": glosy["linie"][i - 1]["glos"], "udzial_M": glosy["linie"][i - 1]["M"],
                    "udzial_K": glosy["linie"][i - 1]["K"]}
                   for i, s in enumerate(segmenty, 1)],
         "slowa": slowa}, ensure_ascii=False, indent=1), encoding="utf-8")
    slabe = [w for w in slowa if w["pewnosc"] < 0.3]
    log(f"gotowe w {time.time() - t0:.0f} s: {baza.name}.lrc, {baza.name}.srt, {baza.name}_slowa.json"
        f" | slow: {len(slowa)}, niepewnych (<0.3): {len(slabe)}")
    print("@@WYNIK " + json.dumps({"lrc": f"{baza}.lrc", "srt": f"{baza}.srt", "json": f"{baza}_slowa.json",
                                   "linie": [f"[{glosy['linie'][k]['glos']:>4}] {l}" for k, l in enumerate(lrc)],
                                   "slow": len(slowa), "niepewnych": len(slabe)}, ensure_ascii=False),
          flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
