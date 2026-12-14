"""modes/fx.py — efekty dźwiękowe: Stable Audio 3 (stableaudio_worker.py) i MOSS (moss_worker.py), każdy w osobnym procesie."""
import random
import subprocess
import tempfile
import time
import uuid
from pathlib import Path

from config import (MOSS_BEZCZYNNOSC_S, MOSS_MODEL, MOSS_PYTHON, OUTPUT_DIR, SA3_BEZCZYNNOSC_S, SA3_MODELE,
                    SA3_PYTHON)
from core.fx_opcje import MODELE
from core.worker_gpu import WorkerGPU

_workery = {
    "moss": WorkerGPU("MOSS", MOSS_PYTHON, "moss_worker.py", MOSS_MODEL, MOSS_BEZCZYNNOSC_S, {"TORCHDYNAMO_DISABLE": "1"}),
    "sa3-medium": WorkerGPU("SA3-Medium", SA3_PYTHON, "stableaudio_worker.py", SA3_MODELE / "medium", SA3_BEZCZYNNOSC_S),
    "sa3-small-sfx": WorkerGPU("SA3-Small-SFX", SA3_PYTHON, "stableaudio_worker.py", SA3_MODELE / "small-sfx", SA3_BEZCZYNNOSC_S),
}

KODEK = {"wav": ["-c:a", "pcm_s16le"], "flac": ["-c:a", "flac"], "ogg": ["-c:a", "libvorbis", "-q:a", "6"],
         "mp3": ["-c:a", "libmp3lame", "-q:a", "2"]}


def generate_fx(model: str, prompt: str, negative: str, sekundy: float, kroki: int, cfg: float, sigma_shift: float,
                seed: int, format: str, device: str) -> dict:
    _worker = _workery[model]
    job_id = str(uuid.uuid4())[:8]
    t0 = time.time()
    seed = seed if seed >= 0 else random.randint(0, 99999)
    out_path = OUTPUT_DIR / f"fx_{job_id}.{format}"
    with _worker.lock, tempfile.TemporaryDirectory(prefix="fx_") as tmp:
        wav = Path(tmp) / "fx.wav"
        print(f"[fx] Job {job_id} | {model} | {sekundy} s | kroki {kroki} | seed {seed} | {device} | {prompt[:70]}", flush=True)
        try:
            _worker.zapewnij(device)
            z = {"prompt": prompt, "sekundy": sekundy, "kroki": kroki, "seed": seed, "out": str(wav)}
            dodatkowe = {"cfg": cfg, "sigma_shift": sigma_shift, "negative": negative}
            _worker.generuj(**z, **{k: dodatkowe[k] for k in MODELE[model]["parametry"]})
        finally:
            _worker.zaplanuj_zamkniecie()
        subprocess.run(["ffmpeg", "-y", "-v", "error", "-i", str(wav), *KODEK[format], str(out_path)], check=True)
    elapsed = round(time.time() - t0, 1)
    print(f"[fx] Job {job_id} ✓ | {elapsed}s | → {out_path}", flush=True)
    return {"job_id": job_id, "path": str(out_path), "duration_s": round(sekundy, 1), "elapsed_s": elapsed, "seed_used": seed}
