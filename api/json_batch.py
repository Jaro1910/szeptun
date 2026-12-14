"""
api/json_batch.py — pomocnicze endpointy dla zakładki JSON.
Generacją zajmuje się FRONTEND, używając 1:1 tej samej ścieżki co zakładki
KSIĄŻKA/PIOSENKA. Backend tylko zapisuje gotowy plik pod docelową nazwą.
"""
import io
import shutil
import zipfile
from pathlib import Path

from fastapi import APIRouter, HTTPException
from fastapi.responses import FileResponse, StreamingResponse
from pydantic import BaseModel

from config import OUTPUT_DIR

router = APIRouter(prefix="/api/v1/json", tags=["json-batch"])
BATCH_ROOT = OUTPUT_DIR / "json_batch"
BATCH_ROOT.mkdir(parents=True, exist_ok=True)


def _safe(name: str) -> str:
    return "".join(c for c in name if c.isalnum() or c in "._-") or "plik"


class SaveAs(BaseModel):
    src_path: str          # ścieżka zwrócona przez /synthesize/* (result.path)
    target_name: str       # docelowa nazwa z manifestu, np. narracja_01.ogg
    batch: str             # nazwa batcha (folder)
    trim_seconds: float | None = None  # opcjonalne przycięcie
    przenies: bool = False             # True: po zapisie usuń plik źródłowy (tylko z OUTPUT_DIR)


@router.post("/save_as")
async def save_as(req: SaveAs):
    src = Path(req.src_path)
    if not src.is_file():
        raise HTTPException(404, f"Brak pliku źródłowego: {src}")
    batch_dir = BATCH_ROOT / _safe(req.batch)
    batch_dir.mkdir(parents=True, exist_ok=True)
    dst = batch_dir / _safe(req.target_name)

    same_format = src.suffix.lower() == dst.suffix.lower()
    if same_format and not req.trim_seconds:
        shutil.copy2(src, dst)
        if req.przenies and src.resolve().parent == OUTPUT_DIR.resolve():
            src.unlink()
        return {"saved": dst.name, "batch": req.batch}

    try:
        import soundfile as sf
        data, sr = sf.read(str(src))
        if req.trim_seconds:
            n = int(sr * req.trim_seconds)
            if len(data) > n:
                data = data[:n]
        sf.write(str(dst), data, sr)
        return {"saved": dst.name, "batch": req.batch}
    except Exception as e:
        fallback = dst.with_suffix(src.suffix.lower())
        shutil.copy2(src, fallback)
        raise HTTPException(500, f"Konwersja nieudana ({e}); zapisano {fallback.name}")


@router.get("/file/{batch}/{name}")
async def get_file(batch: str, name: str):
    p = BATCH_ROOT / _safe(batch) / _safe(name)
    if not p.is_file():
        raise HTTPException(404, "Nie znaleziono pliku.")
    return FileResponse(str(p), filename=p.name)


@router.get("/zip/{batch}")
async def get_zip(batch: str):
    d = BATCH_ROOT / _safe(batch)
    if not d.is_dir():
        raise HTTPException(404, "Nie znaleziono batcha.")
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as z:
        for f in sorted(d.iterdir()):
            if f.is_file():
                z.write(f, f.name)
    buf.seek(0)
    return StreamingResponse(buf, media_type="application/zip",
        headers={"Content-Disposition": f"attachment; filename={batch}.zip"})
