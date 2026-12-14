"""
modes/postprocess.py — cover / repaint / lego / extract / complete przez ACEStep HTTP API.

Rozne od modes/song.py tym, ze nie generuje od zera - bierze JUZ ISTNIEJACY plik
audio (np. cos wygenerowanego wczesniej w /output) jako zrodlo i zleca na nim
edycje albo separacje.

WAZNE (M34): ten serwer ACEStep ODRZUCA absolutne sciezki w src_audio_path /
reference_audio_path - blad "absolute audio file paths are not allowed".
Dlatego plik jest WGRYWANY jako multipart/form-data (pole "src_audio" /
"reference_audio"), zgodnie z Method B z docs/en/API.md - nie przekazujemy
sciezki, tylko realne bajty pliku.

task_type:
  cover    - nowe wykonanie zrodlowego utworu (audio_cover_strength: nizej = blizej oryginalu)
  repaint  - punktowa edycja fragmentu (repainting_start/repainting_end)
  lego     - dokladanie/przekladanie warstw (parametry jak w text2music + zrodlo)
  extract  - separacja na stemy - MOZE zwrocic wiecej niz jeden plik naraz
  complete - dokonczenie niepelnego utworu
"""
import time
import uuid
import shutil
import mimetypes
from pathlib import Path

from core.acestep_client import release_task, wait_for_result, resolve_audio_path, get_all_audio_paths
from config import OUTPUT_DIR

POSTPROCESS_TIMEOUT = 1800.0
RELEASE_PROBY = 2

VALID_TASK_TYPES = {"cover", "repaint", "lego", "extract", "complete"}


def _mime_for(path: Path) -> str:
    guess, _ = mimetypes.guess_type(str(path))
    return guess or "application/octet-stream"


def _get_duration_s(path: Path) -> float | None:
    """Dlugosc pliku audio w sekundach przez ffprobe (juz uzywamy ffmpeg gdzie
    indziej w projekcie, wiec ffprobe jest dostepne). M35: bez tego pola
    (audio_duration) repaint moze zle mapowac zakres na dluzszych plikach -
    patrz issue #1116 w ACEStep."""
    import subprocess
    try:
        out = subprocess.run(
            ["ffprobe", "-v", "error", "-show_entries", "format=duration",
             "-of", "default=noprint_wrappers=1:nokey=1", str(path)],
            capture_output=True, text=True, timeout=15,
        )
        return float(out.stdout.strip())
    except Exception as e:
        print(f"[postprocess] nie udalo sie odczytac dlugosci pliku ({path.name}): {e}")
        return None


def generate_postprocess(
    src_path: str,
    task_type: str,
    lyrics: str = "",
    instruction: str = "",
    style_prompt: str = "",
    vocal_language: str = "pl",
    reference_audio_path: str = "",
    audio_cover_strength: float = 0.3,
    repainting_start: float = 0.0,
    repainting_end: float | None = None,
    output_format: str = "mp3",
    seed: int = -1,
    steps: int = 50,
    cfg_scale: float = 7.0,
) -> dict:
    if task_type not in VALID_TASK_TYPES:
        raise ValueError(f"Nieznany task_type: {task_type!r} (dozwolone: {', '.join(sorted(VALID_TASK_TYPES))})")

    src = Path(src_path)
    if not src.is_file():
        raise FileNotFoundError(f"Brak pliku zrodlowego: {src}")

    job_id = str(uuid.uuid4())[:8]
    print(f"[postprocess] Job {job_id} — {task_type} | zrodlo: {src.name}")
    t0 = time.time()

    seed_final = seed if seed >= 0 else int(time.time())
    duration_s = _get_duration_s(src)
    if duration_s:
        print(f"[postprocess] Job {job_id} — dlugosc zrodla: {duration_s:.1f}s")

    # multipart/form-data: wartosci musza byc stringami (formularz, nie JSON)
    payload = {
        "task_type": task_type,
        "use_random_seed": "false",
        "seed": str(seed_final),
        "audio_format": output_format,
        "vocal_language": vocal_language,
        # bez tych pol serwer bral domyslne 8 krokow (turbo) i batch 2 (2x VRAM) - XL-sft potrzebuje ~50 krokow, CFG ~7
        "inference_steps": str(steps),
        "guidance_scale": str(cfg_scale),
        "batch_size": "1",
    }
    if duration_s:
        payload["audio_duration"] = str(duration_s)
    if lyrics:
        payload["lyrics"] = lyrics
    if instruction:
        payload["instruction"] = instruction
    if style_prompt:
        payload["prompt"] = style_prompt
    if task_type == "cover":
        payload["audio_cover_strength"] = str(audio_cover_strength)
    if task_type == "repaint":
        payload["repainting_start"] = str(repainting_start)
        if repainting_end is not None:
            payload["repainting_end"] = str(repainting_end)

    ref_path = None
    if reference_audio_path:
        ref_path = Path(reference_audio_path)
        if not ref_path.is_file():
            raise FileNotFoundError(f"Brak pliku referencyjnego: {ref_path}")

    src_fh = open(src, "rb")
    ref_fh = open(ref_path, "rb") if ref_path else None
    try:
        files = {"src_audio": (src.name, src_fh, _mime_for(src))}
        if ref_fh:
            files["reference_audio"] = (ref_path.name, ref_fh, _mime_for(ref_path))

        # zlecenie - z ponowieniem, tak samo jak w song.py (pierwszy request po starcie
        # serwera moze zerwac polaczenie przy ladowaniu modeli)
        task_id = None
        ostatni_blad = None
        for proba in range(1, RELEASE_PROBY + 1):
            try:
                src_fh.seek(0)
                if ref_fh:
                    ref_fh.seek(0)
                task_id = release_task(payload, files=files)
                break
            except Exception as e:
                ostatni_blad = e
                print(f"[postprocess] Job {job_id} — release proba {proba}/{RELEASE_PROBY} nieudana: {e}")
                if proba < RELEASE_PROBY:
                    print(f"[postprocess] Job {job_id} — czekam 60 s i ponawiam...")
                    time.sleep(60)
    finally:
        src_fh.close()
        if ref_fh:
            ref_fh.close()

    if task_id is None:
        raise RuntimeError(f"ACEStep nie przyjal zadania: {ostatni_blad}")
    print(f"[postprocess] Job {job_id} — task_id: {task_id}")

    result = wait_for_result(task_id, timeout=POSTPROCESS_TIMEOUT)

    # UWAGA: nie mam potwierdzonego z dokumentacji dokladnego ksztaltu wyniku dla
    # "extract" (ile plikow, czy sa nazwane vocals/instrumental czy generycznie).
    # Dlatego biore WSZYSTKIE pliki jakie znajde w wyniku i loguje surowa liste -
    # przy pierwszym realnym tescie extract zobaczymy w logu co dokladnie przyszlo
    # i da sie doprecyzowac nazewnictwo plikow wyjsciowych.
    raw_paths = get_all_audio_paths(result)
    print(f"[postprocess] Job {job_id} — surowy wynik ({len(raw_paths)} plik(ow)): {raw_paths}")

    out_paths = []
    for i, raw in enumerate(raw_paths):
        resolved = resolve_audio_path(raw)
        if resolved and Path(resolved).exists():
            suffix = Path(resolved).suffix or f".{output_format}"
            znacznik = f"_{i}" if len(raw_paths) > 1 else ""
            dst = OUTPUT_DIR / f"postprocess_{task_type}_{job_id}{znacznik}{suffix}"
            shutil.copy2(resolved, dst)
            out_paths.append(str(dst))
            from core.tekst_utworu import wczytaj as wczytaj_tekst, zapisz as zapisz_tekst
            zrodlowy = wczytaj_tekst(src) or {}
            zapisz_tekst(dst, {**zrodlowy, "zrodlo": f"{task_type} z {src.name}",
                               "lyrics": lyrics or zrodlowy.get("lyrics", "")})
        else:
            print(f"[postprocess] Job {job_id} — nie znalazlem pliku na dysku: {resolved}")
            out_paths.append(resolved or "unknown")

    if not out_paths:
        raise RuntimeError(f"ACEStep nie zwrocil zadnego pliku dla task_type={task_type}")

    elapsed = time.time() - t0
    print(f"[postprocess] Job {job_id} ✓ | {elapsed:.1f}s | {task_type} | → {out_paths}")

    return {
        "job_id": job_id,
        "task_type": task_type,
        "paths": out_paths,
        "path": out_paths[0],
        "elapsed_s": round(elapsed, 1),
        "seed_used": seed_final,
    }
