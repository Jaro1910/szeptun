import asyncio

from fastapi import APIRouter, HTTPException
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import FileResponse

from api.schemas import BookRequest, SongRequest, SynthesisResult, PostprocessRequest, PostprocessResult, FxRequest, FxResult

router = APIRouter(prefix="/api/v1")

# M31: generowanie to praca BLOKUJACA (minuty). Dotad leciala wprost w "async def",
# czyli w petli zdarzen - serwer na caly ten czas przestawal odpowiadac na cokolwiek
# (widac w logu: zero GET /status przez 108 s, potem lawina zaleglych). Przegladarka
# uznawala polaczenie za martwe i pokazywala "Failed to fetch", mimo ze plik powstawal.
# Teraz: praca idzie do puli watkow (serwer dalej odpowiada), a semafor pilnuje, zeby
# ciezkie zadania szly PO KOLEI - dwa naraz nie zmieszcza sie w VRAM.
_gpu_lock = asyncio.Semaphore(1)


@router.get("/status")
async def get_status():
    from core.acestep_client import check_health
    from config import OUTPUT_DIR, RVC_VOICES_DIR
    acestep_ok = check_health()
    files = list(OUTPUT_DIR.glob("*.wav")) + list(OUTPUT_DIR.glob("*.mp3"))
    voices = list(RVC_VOICES_DIR.glob("*.wav")) + list(RVC_VOICES_DIR.glob("*.mp3")) if RVC_VOICES_DIR.exists() else []
    return {
        "status": "ok",
        "acestep_server": "online" if acestep_ok else "offline",
        "output_files": len(files),
        "voice_samples": len(voices),
        "voice_names": [v.name for v in voices],
    }


@router.get("/karty")
def lista_kart():
    """Karty graficzne dla list wyboru w interfejsie i domyslna karta muzyki; katalog wynikow."""
    from config import ACESTEP_GPU, OUTPUT_DIR, TTS_GPU
    from core.karty import etykiety
    return {"karty": [{"id": k, "opis": v} for k, v in etykiety().items()], "muzyka": ACESTEP_GPU, "lektor": TTS_GPU,
            "wyniki": str(OUTPUT_DIR)}


@router.get("/wymagania")
def wymagania():
    """Ktore modele i srodowiska sa na miejscu, a czego brakuje (core/wymagania.py)."""
    from core.wymagania import sprawdz
    return sprawdz()


@router.get("/tts/opcje")
async def tts_opcje():
    """Pickery VoxCPM2 dla UI (wartosci, etykiety, domyslne, glosy z ./voices/)."""
    from config import RVC_VOICES_DIR
    from core.voxcpm_opcje import dla_ui
    return dla_ui(RVC_VOICES_DIR)


@router.post("/synthesize/book", response_model=SynthesisResult)
async def synthesize_book(req: BookRequest):
    try:
        from modes.book import generate_book
        async with _gpu_lock:
            result = await run_in_threadpool(
                generate_book,
                vox=req.vox.model_dump(),
                text=req.text,
                tone=req.tone.value,
                speed=req.speed,
                pause_between_paragraphs_ms=req.pause_between_paragraphs_ms,
                chunk_size=req.chunk_size,
                output_format=req.output_format,
                seed=req.seed,
                tts_engine=req.tts_engine.value,
                language=req.language.value,
                book_title=req.book_title,
                book_author=req.book_author,
                cover_path=req.cover_path,
                xtts_speaker=req.xtts_speaker,
                inf_temperature=req.inf_temperature,
                inf_repetition_penalty=req.inf_repetition_penalty,
                inf_top_k=req.inf_top_k,
                device=req.device,
                voice_wav=req.voice_wav,
            )
        return SynthesisResult(mode="book", **result)
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@router.post("/synthesize/song", response_model=SynthesisResult)
async def synthesize_song(req: SongRequest):
    try:
        from modes.song import generate_song
        async with _gpu_lock:
            result = await run_in_threadpool(
                generate_song,
                lyrics=req.lyrics,
                style_prompt=req.style_prompt,
                duration=req.duration,
                bpm=req.bpm,
                language=req.language,
                key_scale=req.key_scale,
                thinking=req.thinking,
                temperature=req.temperature,
                top_p=req.top_p,
                cfg_scale=req.cfg_scale,
                steps=req.steps,
                output_format=req.output_format,
                seed=req.seed,
                gpu=req.gpu,
            )
        return SynthesisResult(mode="song", **result)
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@router.post("/synthesize/postprocess", response_model=PostprocessResult)
async def synthesize_postprocess(req: PostprocessRequest):
    try:
        from modes.postprocess import generate_postprocess
        async with _gpu_lock:
            result = await run_in_threadpool(
                generate_postprocess,
                src_path=req.src_path,
                task_type=req.task_type.value,
                lyrics=req.lyrics,
                instruction=req.instruction,
                style_prompt=req.style_prompt,
                vocal_language=req.vocal_language,
                reference_audio_path=req.reference_audio_path,
                audio_cover_strength=req.audio_cover_strength,
                repainting_start=req.repainting_start,
                repainting_end=req.repainting_end,
                output_format=req.output_format,
                seed=req.seed,
                steps=req.steps,
                cfg_scale=req.cfg_scale,
            )
        return PostprocessResult(**result)
    except (FileNotFoundError, ValueError) as e:
        raise HTTPException(status_code=400, detail=str(e))
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@router.get("/fx/opcje")
async def fx_opcje():
    """Pickery efektow dzwiekowych dla UI."""
    from core.fx_opcje import dla_ui
    return dla_ui()


@router.post("/fx/plan")
async def fx_plan(manifest: dict):
    """Ustawienia kazdego efektu z pliku JSON wg id (bez generowania)."""
    from core.fx_opcje import rozwiaz
    try:
        return {"plan": rozwiaz(manifest)}
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))


@router.post("/synthesize/fx", response_model=FxResult)
async def synthesize_fx(req: FxRequest):
    from core.fx_opcje import MODELE, sprawdz_model
    p = req.model_dump()
    if p["kroki"] is None:
        p["kroki"] = MODELE[p["model"]]["domyslne"]["kroki"]
    try:
        sprawdz_model(p)
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    try:
        from modes.fx import generate_fx
        async with _gpu_lock:
            result = await run_in_threadpool(generate_fx, **p)
        return FxResult(mode="fx", **result)
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@router.get("/download/{filename}")
async def download_file(filename: str):
    from config import OUTPUT_DIR
    path = OUTPUT_DIR / filename
    if not path.exists():
        raise HTTPException(status_code=404, detail="Plik nie istnieje")
    return FileResponse(str(path), filename=filename)


@router.get("/outputs")
async def list_outputs():
    from config import OUTPUT_DIR
    files = []
    for f in sorted(OUTPUT_DIR.iterdir(), reverse=True):
        if f.suffix in {".wav", ".mp3", ".flac", ".m4b", ".ogg"}:
            files.append({
                "name": f.name,
                "path": str(f.resolve()),
                "size_mb": round(f.stat().st_size / 1e6, 2),
                "mode": "book" if "book_" in f.name else "fx" if f.name.startswith("fx_") else ("postprocess" if "postprocess_" in f.name else "song"),
            })
    return {"files": files}