"""
modes/voxcpm.py — VoxCPM2 (tryb ksiazki). Model dziala w osobnym procesie (voxcpm_worker.py, wlasny venv),
zostaje w VRAM miedzy zadaniami i zwalnia karte po VOXCPM_BEZCZYNNOSC_S sekundach bez pracy.
"""
import random
import re
import subprocess
import tempfile
import time
import uuid
from pathlib import Path

import numpy as np

from config import OUTPUT_DIR, RVC_VOICES_DIR, VOXCPM_PYTHON, VOXCPM_MODEL, VOXCPM_BEZCZYNNOSC_S
from core.voxcpm_opcje import DOMYSLNE, domyslny_glos, glosy, opis_stylu
from core.worker_gpu import WorkerGPU

_worker = WorkerGPU("VoxCPM2", VOXCPM_PYTHON, "voxcpm_worker.py", VOXCPM_MODEL, VOXCPM_BEZCZYNNOSC_S)


def _podziel(text: str, max_zn: int) -> list[tuple[str, bool]]:
    """Kawałki (tekst, czy_koniec_akapitu). Akapity krótsze niż 60 znaków łączone z następnym -
    bardzo krótkie kawałki model czyta niestabilnie."""
    akapity, buf = [], ""
    for l in text.splitlines():
        l = re.sub(r"^[-–—\s.…]+", "", l).strip()      # dialogowe myślniki z początku wiersza nie są czytane
        if not re.search(r"\w", l):
            continue
        buf = f"{buf} {l}".strip()
        if len(buf) >= 60:
            akapity.append(buf)
            buf = ""
    if buf:
        if akapity:
            akapity[-1] += " " + buf
        else:
            akapity.append(buf)
    out = []
    for a in akapity:
        zdania = []
        for s in re.split(r"(?<=[.!?…\"”])\s+", a):
            while len(s) > max_zn:                      # zdanie dłuższe niż kawałek: tnij po przecinku/spacji
                i = max(s.rfind(", ", 0, max_zn) + 1, 0) or s.rfind(" ", 0, max_zn)
                if i <= 0:
                    break
                zdania.append(s[:i].strip())
                s = s[i:].strip()
            zdania.append(s)
        c, kaw = "", []
        for s in zdania:
            if c and len(c) + 1 + len(s) > max_zn and len(c) >= 60:
                kaw.append(c)
                c = s
            else:
                c = f"{c} {s}".strip()
        if c:
            if kaw and len(c) < 60:
                kaw[-1] += " " + c
            else:
                kaw.append(c)
        out += [(k, i == len(kaw) - 1) for i, k in enumerate(kaw)]
    return out


def _wybierz_glos(p: dict, voice_wav: str, xtts_speaker: str) -> Path:
    if voice_wav:
        s = Path(voice_wav)
        s = s if s.is_absolute() else Path.cwd() / s
        if not s.is_file():
            raise FileNotFoundError(f"Nie znaleziono pliku głosu do klonowania: {s}")
        return s
    dostepne = {g["nazwa"]: Path(g["plik"]).resolve() for g in glosy(RVC_VOICES_DIR)}
    # xtts_speaker: stare pliki JSON / batch_tts podają tam nazwę próbki
    for nazwa in (Path(xtts_speaker).stem if xtts_speaker else "", p["glos"]):
        if nazwa in dostepne:
            return dostepne[nazwa]
    raise FileNotFoundError(f"Brak głosu '{p['glos']}' w katalogu {RVC_VOICES_DIR}/")


def _atempo(src: Path, dst: Path, tempo: float) -> Path:
    if abs(tempo - 1.0) < 0.001:
        return src
    subprocess.run(["ffmpeg", "-y", "-v", "error", "-i", str(src), "-af", f"atempo={tempo}", "-c:a", "pcm_f32le", str(dst)],
                   check=True)
    return dst


def generate_vox(text: str, vox: dict | None = None, output_format: str = "mp3", book_title: str = "",
                 book_author: str = "", voice_wav: str = "", xtts_speaker: str = "") -> dict:
    import soundfile as sf
    from modes.book import _save_mp3_with_tags

    p = {**DOMYSLNE, **(vox or {})}
    job_id = str(uuid.uuid4())[:8]
    t0 = time.time()
    seed = p["seed"] if p["seed"] >= 0 else random.randint(0, 99999)
    kawalki = _podziel(text, p["kawalek"])
    if not kawalki:
        raise ValueError("Brak tekstu do przeczytania")

    if p["tryb"] != "opis" and not p["glos"] and not voice_wav:
        lista = glosy(RVC_VOICES_DIR)
        tryb, p["glos"] = domyslny_glos(lista)
        if not (xtts_speaker and Path(xtts_speaker).stem in {g["nazwa"] for g in lista}):
            p["tryb"] = tryb if not (p["tryb"] == "styl" and tryb == "transkrypcja") else "styl"

    with _worker.lock, tempfile.TemporaryDirectory(prefix="voxcpm_") as tmp:
        tmp = Path(tmp)
        probka, styl = {}, ""
        if p["tryb"] != "opis":
            glos = _wybierz_glos(p, voice_wav, xtts_speaker)
            probka = {"reference_wav_path": str(glos)}
            if p["tryb"] == "transkrypcja":
                txt = glos.with_suffix(".txt")
                if not txt.is_file():
                    raise FileNotFoundError(f"Głos '{glos.stem}' nie ma transkrypcji ({txt.name}) — "
                                            f"dodaj ją albo wybierz tryb „Klon + styl”")
                zwolniona = _atempo(glos, tmp / "probka.wav", p["tempo_probki"])
                probka.update(prompt_wav_path=str(zwolniona), prompt_text=txt.read_text(encoding="utf-8").strip())
            else:
                styl = opis_stylu(p, z_glosem=False)
            nazwa = glos.stem
        else:
            styl = opis_stylu(p, z_glosem=True)
            nazwa = "z opisu"
        print(f"[voxcpm] Job {job_id} | {p['tryb']} | głos: {nazwa} | {len(kawalki)} kawałków | seed {seed} | {p['device']}", flush=True)

        try:
            _worker.zapewnij(p["device"])
            sr = _worker.sr
            czesci = []
            for i, (t, koniec) in enumerate(kawalki):
                out = tmp / f"{i:04d}.wav"
                _worker.generuj(text=styl + t, out=str(out), seed=seed, cfg=p["cfg"], kroki=p["kroki"], probka=probka)
                if p["tryb"] == "opis" and i == 0 and len(kawalki) > 1:
                    # stały głos: pierwszy kawałek staje się próbką (z tekstem) dla następnych
                    probka = {"reference_wav_path": str(out), "prompt_wav_path": str(out), "prompt_text": t}
                    styl = ""
                gotowy = _atempo(out, tmp / f"{i:04d}_t.wav", p["tempo"])
                w, _ = sf.read(str(gotowy), dtype="float32")
                czesci.append(w)
                if i < len(kawalki) - 1:
                    ms = p["pauza_akapit_ms"] if koniec else p["pauza_ms"]
                    czesci.append(np.zeros(int(sr * ms / 1000), dtype=np.float32))
                print(f"[voxcpm] {i+1}/{len(kawalki)} ✓ ({len(t)} znaków)", flush=True)
        finally:
            _worker.zaplanuj_zamkniecie()

    merged = np.concatenate(czesci).astype(np.float32)
    peak = np.max(np.abs(merged))
    if peak > 0:
        merged = merged * (0.89 / peak)
    out_base = OUTPUT_DIR / f"book_{job_id}"
    if output_format == "mp3":
        out_path = _save_mp3_with_tags(merged, sr, out_base, title=book_title, author=book_author)
    else:
        out_path = out_base.with_suffix(".wav")
        sf.write(str(out_path), merged, sr)
    elapsed = time.time() - t0
    duration_s = round(len(merged) / sr, 1)
    print(f"[voxcpm] Job {job_id} ✓ | {elapsed:.1f}s | audio: {duration_s}s | → {out_path}", flush=True)
    return {"job_id": job_id, "path": str(out_path), "duration_s": duration_s, "elapsed_s": round(elapsed, 1),
            "chunks_processed": len(kawalki)}
