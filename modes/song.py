"""
modes/song.py — pipeline trybu PIOSENKA przez ACEStep HTTP API

M31 — poprawki odpornosciowe (nie zmieniaja sposobu generowania, tylko czekanie
i odczyt wyniku):
  1. WLASNY, DLUGI limit czasu przekazywany do wait_for_result - dziala nawet gdy
     w core/acestep_client.py siedzi jeszcze stara wersja z krotkim domyslnym timeoutem.
  2. Zadanie wysylane z retry: pierwszy request po starcie ACEStep lazy-laduje modele
     (DiT + LM 4B, ~50-90 s) i potrafi zerwac polaczenie - druga proba trafia juz
     na zaladowany serwer.
  3. ACEStep 1.5 zwraca w wyniku nie sciezke pliku, tylko ENDPOINT
     (/v1/audio?path=E%3A%5C...mp3). Rozkodowujemy go tutaj, zeby kopiowanie do
     OUTPUT_DIR dzialalo (dotad konczylo sie "Brak pliku zrodlowego").
  4. Log postepu co 15 s - widac, ze zadanie zyje, zamiast ciszy do timeoutu.
"""
import time
import uuid
import shutil
from pathlib import Path
from urllib.parse import urlparse, parse_qs, unquote

from core.acestep_client import release_task, wait_for_result, get_audio_path
from config import OUTPUT_DIR

# ile maksymalnie czekamy na jeden utwor (ACEStep na 24 GB VRAM: zwykle 40-120 s,
# ale przy pierwszym zadaniu dochodzi ladowanie modeli)
SONG_TIMEOUT = 1800.0
RELEASE_PROBY = 2


def _resolve(sciezka: str | None) -> str | None:
    """ENDPOINT ACEStep (/v1/audio?path=...) -> prawdziwa sciezka pliku."""
    if not sciezka:
        return None
    s = str(sciezka).strip().strip('"')
    if "path=" in s:
        q = parse_qs(urlparse(s.replace("\\", "/")).query)
        kandydat = (q.get("path") or [None])[0]
        return unquote(kandydat) if kandydat else unquote(s.split("path=", 1)[1].split("&")[0])
    return s


def generate_song(
    lyrics: str,
    style_prompt: str = "",
    duration: float = 180.0,
    bpm: int = 120,
    language: str = "pl",
    key_scale: str = "",
    thinking: bool = False,
    temperature: float = 0.85,
    top_p: float = 0.90,
    cfg_scale: float = 7.0,     # XL-sft: CFG 5-9 (turbo i tak ignoruje CFG)
    steps: int = 50,            # XL-sft: 50 krokow; turbo: 8
    output_format: str = "wav",
    seed: int = -1,
    gpu: str | None = None,     # karta ACE-Step (numer z nvidia-smi); None = bez zmiany
) -> dict:
    job_id = str(uuid.uuid4())[:8]
    print(f"[song] Job {job_id} — start | dur={duration}s bpm={bpm}")
    t0 = time.time()

    prompt = f"language: {language}"
    if style_prompt:
        prompt += f", {style_prompt}"
    if bpm > 0:
        prompt += f", {bpm} BPM"

    # M32 — FIX: nazwy pol musza sie zgadzac z API ACE-Step 1.5 (docs/en/API.md),
    # inaczej serwer po cichu je ignoruje i leci na swoich domyslnych wartosciach:
    #   cfg_scale  -> guidance_scale
    #   steps      -> inference_steps
    #   output_format -> audio_format
    #   temperature/top_p na poziomie glownym W OGOLE NIE ISTNIEJA w API - to byly
    #   parametry LM-a (lm_temperature/lm_top_p), ktore dzialaja tylko gdy thinking=true.
    #   Przy thinking=false (bo nigdy nie bylo ustawiane) DiT je ignorowal.
    #   seed - dziala TYLKO gdy use_random_seed=false. Bez tego pola serwer zawsze
    #   losuje seed niezaleznie od tego, co wyslemy - stad "zawsze random" mimo
    #   ustawionego seeda w UI.
    payload = {
        "task_type": "text2music",
        "prompt": prompt,
        "lyrics": lyrics,
        "audio_duration": duration,
        "vocal_language": language,
        "use_random_seed": False,
        "seed": seed if seed >= 0 else int(time.time()),
        "guidance_scale": cfg_scale,
        "inference_steps": steps,
        "audio_format": output_format,
        "thinking": thinking,
        "batch_size": 1,          # domyslnie serwer liczy 2 wersje (2x VRAM i czas), Szeptun bierze jedna
        # LM (CoT) przepisywal opis stylu na smieci, zgadywal tempo (40 zamiast 170 BPM) i jezyk ("unknown").
        # Opis i jezyk ida do DiT tak, jak je podano; BPM w osobnym polu - ACE-Step nie nadpisuje podanych metadanych.
        "use_cot_caption": False,
        "use_cot_language": False,
    }
    if bpm > 0:
        payload["bpm"] = int(bpm)
    if key_scale:
        payload["key_scale"] = key_scale
    if thinking:
        # maja sens tylko gdy LM faktycznie planuje/generuje audio_code_string
        payload["lm_temperature"] = temperature
        payload["lm_top_p"] = top_p

    # 1) zlecenie zadania - z ponowieniem, bo pierwszy request po starcie serwera
    #    czeka na zaladowanie modeli i potrafi zerwac polaczenie
    task_id = None
    ostatni_blad = None
    for proba in range(1, RELEASE_PROBY + 1):
        try:
            task_id = release_task(payload, karta=gpu)
            break
        except Exception as e:
            ostatni_blad = e
            print(f"[song] Job {job_id} — release proba {proba}/{RELEASE_PROBY} nieudana: {e}")
            if proba < RELEASE_PROBY:
                print(f"[song] Job {job_id} — ACEStep prawdopodobnie laduje modele, czekam 60 s...")
                time.sleep(60)
    if task_id is None:
        raise RuntimeError(f"ACEStep nie przyjal zadania: {ostatni_blad}")
    print(f"[song] Job {job_id} — task_id: {task_id}")

    # 2) czekanie z WLASNYM, dlugim limitem (niezaleznie od domyslnego w kliencie)
    try:
        result = wait_for_result(task_id, timeout=SONG_TIMEOUT)
    except TypeError:
        # starsza wersja klienta bez parametru timeout - lecimy na jej domyslnym
        print(f"[song] Job {job_id} — UWAGA: core/acestep_client.py bez parametru timeout "
              f"(stara wersja). Podmien plik, zeby dzialal limit {int(SONG_TIMEOUT)} s.")
        result = wait_for_result(task_id)

    # 3) odczyt sciezki: moze przyjsc jako endpoint /v1/audio?path=...
    src_path = _resolve(get_audio_path(result))

    if src_path and Path(src_path).exists():
        dst = OUTPUT_DIR / f"song_{job_id}{Path(src_path).suffix}"
        shutil.copy2(src_path, dst)
        out_path = str(dst)
        from core.tekst_utworu import zapisz as zapisz_tekst      # tekst dla karty Timestampy
        zapisz_tekst(dst, {"zrodlo": "piosenka", "lyrics": lyrics, "style_prompt": style_prompt, "bpm": bpm,
                           "language": language, "duration": duration, "seed": payload["seed"]})
    else:
        print(f"[song] Job {job_id} — nie znalazlem pliku na dysku: {src_path}")
        out_path = src_path or "unknown"

    elapsed = time.time() - t0
    print(f"[song] Job {job_id} ✓ | {elapsed:.1f}s | → {out_path}")

    return {
        "job_id": job_id,
        "path": out_path,
        "duration_s": duration,
        "elapsed_s": round(elapsed, 1),
        "seed_used": payload["seed"],
    }
