"""
api/timestamps.py - zakladka "Timestampy": czasy linii/slow tekstu w gotowym pliku z output/.

POST /api/v1/timestamps  {src_path, lyrics, language, separacja}
  -> uruchamia timestampy.py w srodowisku venv_timestampy (Demucs + Whisper large-v3),
     log idzie na zywo do okna Szeptuna; zwraca sciezki .lrc/.srt/_slowa.json i podglad linii.
Pliki wynikowe laduja obok audio w output/, wiec /api/v1/download/<nazwa> je podaje.
"""
import json
import subprocess
import tempfile
import threading
from pathlib import Path

from fastapi import APIRouter, HTTPException
from fastapi.concurrency import run_in_threadpool
from pydantic import BaseModel

from config import TIMESTAMPY_GPU as GPU, TIMESTAMPY_PYTHON as PYTHON

KATALOG = Path(__file__).resolve().parent.parent
SKRYPT = KATALOG / "timestampy.py"

router = APIRouter(prefix="/api/v1", tags=["timestampy"])
_lock = threading.Lock()       # jedno dopasowanie naraz


class TimestampRequest(BaseModel):
    src_path: str
    lyrics: str
    language: str = "pl"
    separacja: bool = True     # Demucs: wydzielenie wokalu przed dopasowaniem


def _uruchom(req: TimestampRequest) -> dict:
    src = Path(req.src_path)
    if not src.is_file():
        raise FileNotFoundError(f"Brak pliku: {src}")
    if not PYTHON.is_file():
        raise RuntimeError("Brak srodowiska venv_timestampy - uruchom ./instaluj.sh timestampy")
    with tempfile.NamedTemporaryFile("w", suffix=".txt", encoding="utf-8", delete=False) as f:
        f.write(req.lyrics)
        plik_tekstu = f.name
    try:
        with _lock:
            cmd = [str(PYTHON), "-u", str(SKRYPT), "--audio", str(src), "--tekst", plik_tekstu,
                   "--jezyk", req.language, "--gpu", GPU] + ([] if req.separacja else ["--bez-separacji"])
            print(f"[timestampy] start: {src.name}", flush=True)
            proc = subprocess.Popen(cmd, cwd=str(KATALOG), stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                    text=True, bufsize=1)
            wynik = None
            for linia in proc.stdout:            # log na zywo w oknie Szeptuna
                print(linia, end="", flush=True)
                if linia.startswith("@@WYNIK "):
                    wynik = json.loads(linia[len("@@WYNIK "):])
            kod = proc.wait()
    finally:
        Path(plik_tekstu).unlink(missing_ok=True)
    if kod != 0 or wynik is None:
        raise RuntimeError(f"timestampy.py zakonczony kodem {kod} - szczegoly w oknie Szeptuna")
    return wynik


_dlugosci: dict = {}      # (sciezka, mtime) -> sekundy (ffprobe raz na plik)


def _dlugosc(p: Path) -> float:
    klucz = (str(p), p.stat().st_mtime)
    if klucz not in _dlugosci:
        try:
            out = subprocess.run(["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of",
                                  "default=noprint_wrappers=1:nokey=1", str(p)], capture_output=True, text=True, timeout=20)
            _dlugosci[klucz] = round(float(out.stdout.strip()), 1)
        except Exception:
            _dlugosci[klucz] = 0.0
    return _dlugosci[klucz]


@router.get("/timestamps/pliki")
async def timestamps_pliki():
    """Pliki audio z output/ dla karty Timestampy: najnowsze pierwsze, z dlugoscia i czasem powstania."""
    from config import OUTPUT_DIR
    pliki = [f for f in Path(OUTPUT_DIR).iterdir()
             if f.suffix.lower() in {".wav", ".mp3", ".flac"} and not f.stem.endswith("_wokal")]
    pliki.sort(key=lambda f: f.stat().st_mtime, reverse=True)
    return {"pliki": [{"name": f.name, "path": str(f.resolve()), "mtime": f.stat().st_mtime,
                       "dlugosc": await run_in_threadpool(_dlugosc, f)} for f in pliki]}


@router.get("/tekst/{nazwa}")
async def tekst_utworu(nazwa: str):
    """Tekst, z ktorym powstal plik z output/ (do automatycznego wklejenia w karcie Timestampy)."""
    from config import OUTPUT_DIR
    from core.tekst_utworu import wczytaj
    if "/" in nazwa or "\\" in nazwa:
        raise HTTPException(status_code=400, detail="zla nazwa")
    d = wczytaj(OUTPUT_DIR / nazwa)
    if not d or not d.get("lyrics", "").strip():
        raise HTTPException(status_code=404, detail="brak zapisanego tekstu dla tego pliku")
    return d


@router.post("/timestamps")
async def timestamps(req: TimestampRequest):
    if not req.lyrics.strip():
        raise HTTPException(status_code=400, detail="Brak tekstu piosenki")
    try:
        return await run_in_threadpool(_uruchom, req)
    except FileNotFoundError as e:
        raise HTTPException(status_code=400, detail=str(e))
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))
