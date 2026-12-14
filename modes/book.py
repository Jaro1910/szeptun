"""
modes/book.py — VoxCPM2 (modes/voxcpm.py), Chatterbox, XTTS v2
"""
import os
import time
import uuid
import numpy as np
from pathlib import Path

os.environ["COQUI_TOS_AGREED"] = "1"

from config import OUTPUT_DIR, RVC_VOICES_DIR

TONE_PARAMS = {
    "spokojny":      {"temperature": 0.70, "length_penalty": 1.0,  "repetition_penalty": 10.0, "top_k": 50, "top_p": 0.85, "speed": 1.00},
    "ciepły":        {"temperature": 0.75, "length_penalty": 1.0,  "repetition_penalty": 8.0,  "top_k": 60, "top_p": 0.88, "speed": 0.95},
    "dramatyczny":   {"temperature": 0.85, "length_penalty": 0.9,  "repetition_penalty": 7.0,  "top_k": 70, "top_p": 0.90, "speed": 0.88},
    "szeptany":      {"temperature": 0.60, "length_penalty": 1.1,  "repetition_penalty": 12.0, "top_k": 40, "top_p": 0.80, "speed": 0.82},
    "autorytatywny": {"temperature": 0.65, "length_penalty": 1.0,  "repetition_penalty": 11.0, "top_k": 45, "top_p": 0.82, "speed": 1.00},
    "energiczny":    {"temperature": 0.90, "length_penalty": 0.85, "repetition_penalty": 6.0,  "top_k": 80, "top_p": 0.92, "speed": 1.12},
}

_xtts_instance = None
_xtts_device = None
_chatterbox_instance = None
_chatterbox_device = None


def _resolve_device(device: str) -> str:
    """cuda:0 / cuda:1 / cuda / cpu -> pada na cpu jeśli CUDA niedostępna."""
    import torch
    if device.startswith("cuda") and not torch.cuda.is_available():
        print(f"[book] Żądano {device}, ale CUDA niedostępna — fallback na cpu")
        return "cpu"
    return device


def _get_xtts(device: str = "cuda:0"):
    global _xtts_instance, _xtts_device
    device = _resolve_device(device)
    if _xtts_instance is not None and _xtts_device != device:
        print(f"[book] Przełączanie XTTS v2: {_xtts_device} → {device} (przeładowuję model)")
        del _xtts_instance
        _xtts_instance = None
        import torch
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    if _xtts_instance is None:
        from TTS.api import TTS
        print(f"[book] Ładowanie XTTS v2 na {device}...")
        _xtts_instance = TTS("tts_models/multilingual/multi-dataset/xtts_v2").to(device)
        _xtts_device = device
        print(f"[book] XTTS v2 załadowany ✓ ({device})")
    return _xtts_instance


def _get_chatterbox(device: str = "cuda:0"):
    global _chatterbox_instance, _chatterbox_device
    device = _resolve_device(device)
    if _chatterbox_instance is not None and _chatterbox_device != device:
        print(f"[book] Przełączanie Chatterbox: {_chatterbox_device} → {device} (przeładowuję model)")
        del _chatterbox_instance
        _chatterbox_instance = None
        import torch
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    if _chatterbox_instance is None:
        from chatterbox.tts import ChatterboxTTS
        print(f"[book] Ładowanie Chatterbox na {device}...")
        _chatterbox_instance = ChatterboxTTS.from_pretrained(device=device)
        _chatterbox_device = device
        print(f"[book] Chatterbox załadowany ✓ ({device})")
    return _chatterbox_instance


def _find_voice_sample(voice_wav: str = "") -> str | None:
    if voice_wav:
        p = Path(voice_wav)
        if not p.is_absolute():
            p = Path.cwd() / p
        if p.is_file():
            return str(p)
        raise FileNotFoundError(f"Nie znaleziono pliku głosu do klonowania: {p}")
    if RVC_VOICES_DIR.exists():
        for ext in ("*.wav", "*.mp3", "*.flac", "*.m4a"):
            files = list(RVC_VOICES_DIR.glob(ext))
            if files:
                return str(files[0])
    return None


def _chunk_text(text: str, max_chars: int, min_chars: int = 150) -> list[str]:
    """
    Podział tekstu na chunki:
    1. Tnie po zdaniach (.!?)
    2. Scala krótkie zdania aż do min_chars
    3. Nigdy nie przekracza max_chars
    """
    import re

    # Najpierw spłaszcz akapity do jednego strumienia zdań
    text = re.sub(r'\n\s*\n', ' ', text.strip())
    text = re.sub(r'\n', ' ', text)

    # Podziel po zdaniach — nie tnie po wielokropku ...
    sentences = re.split(r'(?<=[.!?])(?<!\.\.\.)\ +', text)
    sentences = [s.strip() for s in sentences if s.strip()]

    chunks = []
    current = ""

    for s in sentences:
        if not current:
            current = s
        elif len(current) + 1 + len(s) <= max_chars:
            current += " " + s
            # Jeśli osiągnęliśmy minimum i następne zdanie by przekroczyło limit — zakończ chunk
        else:
            if len(current) >= min_chars:
                chunks.append(current.strip())
                current = s
            else:
                # Za krótki — dołącz mimo wszystko jeśli mieści się
                if len(current) + 1 + len(s) <= max_chars * 1.2:
                    current += " " + s
                else:
                    chunks.append(current.strip())
                    current = s

    if current.strip():
        chunks.append(current.strip())

    # Ostateczne scalanie — jeśli chunk nadal za krótki, dołącz do poprzedniego
    result = []
    for chunk in chunks:
        if result and len(chunk) < min_chars and len(result[-1]) + 1 + len(chunk) <= max_chars:
            result[-1] = result[-1] + " " + chunk
        else:
            result.append(chunk)

    return [c for c in result if c.strip()]


def _get_speaker_embedding(model, speaker_name=None, speaker_wav=None):
    """Pobierz embedding speakera."""
    import torch
    tts_model = model.synthesizer.tts_model

    if speaker_wav:
        gpt_cond_latent, speaker_embedding = tts_model.get_conditioning_latents(
            audio_path=[speaker_wav],
            gpt_cond_len=30,
            max_ref_length=60,
        )
        return gpt_cond_latent, speaker_embedding

    # Wbudowany speaker — pobierz przez get_conditioning_latents z wbudowanego pliku
    # Szukamy ścieżki do pliku audio speakera w modelu
    speaker_manager = tts_model.speaker_manager
    
    # Sprawdź strukturę
    if hasattr(speaker_manager, 'speakers') and speaker_name in speaker_manager.speakers:
        speaker_data = speaker_manager.speakers[speaker_name]
        if isinstance(speaker_data, dict) and "gpt_cond_latent" in speaker_data:
            gpt_cond_latent = torch.tensor(speaker_data["gpt_cond_latent"]).to(tts_model.device)
            speaker_embedding = torch.tensor(speaker_data["speaker_embedding"]).to(tts_model.device)
            # Upewnij się że mają właściwy kształt
            if gpt_cond_latent.dim() == 2:
                gpt_cond_latent = gpt_cond_latent.unsqueeze(0)
            if speaker_embedding.dim() == 1:
                speaker_embedding = speaker_embedding.unsqueeze(0).unsqueeze(-1)
            return gpt_cond_latent, speaker_embedding

    raise ValueError(f"Nie można załadować embeddingu dla speakera: {speaker_name}")


def _xtts_inference(model, text, language, gpt_cond_latent, speaker_embedding, tone_params):
    """Inference na niskim poziomie."""
    import torch
    tts_model = model.synthesizer.tts_model
    with torch.no_grad():
        out = tts_model.inference(
            text=text,
            language=language,
            gpt_cond_latent=gpt_cond_latent,
            speaker_embedding=speaker_embedding,
            temperature=tone_params["temperature"],
            length_penalty=tone_params["length_penalty"],
            repetition_penalty=tone_params["repetition_penalty"],
            top_k=tone_params["top_k"],
            top_p=tone_params["top_p"],
            speed=tone_params["speed"],
            enable_text_splitting=False,
        )
    wav = out["wav"]
    if hasattr(wav, "cpu"):
        wav = wav.cpu().numpy()
    return np.array(wav, dtype=np.float32)


def _save_mp3_with_tags(audio, sample_rate, out_path, title="", author=""):
    import soundfile as sf
    import subprocess
    tmp_wav = out_path.with_suffix(".tmp.wav")
    sf.write(str(tmp_wav), audio, sample_rate)
    mp3_path = out_path.with_suffix(".mp3")
    subprocess.run(
        ["ffmpeg", "-y", "-i", str(tmp_wav), "-codec:a", "libmp3lame", "-qscale:a", "2", str(mp3_path)],
        capture_output=True, check=True
    )
    tmp_wav.unlink(missing_ok=True)
    if title or author:
        try:
            from mutagen.mp3 import MP3
            from mutagen.id3 import ID3, TIT2, TPE1
            import mutagen.id3
            af = MP3(str(mp3_path), ID3=ID3)
            try:
                af.add_tags()
            except mutagen.id3.error:
                pass
            if title:
                af.tags.add(TIT2(encoding=3, text=title))
            if author:
                af.tags.add(TPE1(encoding=3, text=author))
            af.save()
        except ImportError:
            pass
    return mp3_path


def generate_book(
    text: str,
    tone: str = "spokojny",
    speed: float = 1.0,
    pause_between_paragraphs_ms: int = 600,
    chunk_size: int = 200,
    output_format: str = "mp3",
    seed: int = 42,
    tts_engine: str = "voxcpm2",
    language: str = "pl",
    book_title: str = "",
    book_author: str = "",
    cover_path: str = "",
    xtts_speaker: str = "Damien Black",
    inf_temperature: float = 0.70,
    inf_repetition_penalty: float = 10.0,
    inf_top_k: int = 50,
    device: str = "cuda:0",
    voice_wav: str = "",
    **kwargs,
) -> dict:

    if tts_engine == "voxcpm2":
        from modes.voxcpm import generate_vox
        return generate_vox(text, vox=kwargs.get("vox"), output_format=output_format, book_title=book_title,
                            book_author=book_author, voice_wav=voice_wav, xtts_speaker=xtts_speaker)

    job_id = str(uuid.uuid4())[:8]
    t0 = time.time()

    voice_sample = _find_voice_sample(voice_wav)

    if voice_sample:
        print(f"[book] Job {job_id} | {tts_engine.upper()} | klonowanie: {Path(voice_sample).name} | ton: {tone} | device: {device}")
    else:
        print(f"[book] Job {job_id} | {tts_engine.upper()} | speaker: {xtts_speaker} | ton: {tone} | device: {device}")

    effective_chunk = min(max(chunk_size, 50), 220)  # XTTS limit dla pl: 224 znaków
    chunks = _chunk_text(text, max_chars=effective_chunk)
    if not chunks:
        chunks = [text[:effective_chunk]]
    print(f"[book] {len(chunks)} chunków (max {effective_chunk} znaków)")

    tone_params = dict(TONE_PARAMS.get(tone, TONE_PARAMS["spokojny"]))
    tone_params["speed"] = tone_params["speed"] * speed
    # Nadpisz parametry inference wartosciami z UI sliderow
    tone_params["temperature"] = inf_temperature
    tone_params["repetition_penalty"] = inf_repetition_penalty
    tone_params["top_k"] = inf_top_k

    sample_rate = 24000
    audio_arrays = []

    if tts_engine == "chatterbox":
        model = _get_chatterbox(device)
        for i, chunk in enumerate(chunks):
            print(f"[book] Chunk {i+1}/{len(chunks)}: {len(chunk)} znaków")
            try:
                wav = model.generate(chunk, audio_prompt_path=voice_sample) if voice_sample else model.generate(chunk)
                audio_arr = wav.squeeze().cpu().numpy() if hasattr(wav, 'cpu') else np.array(wav).squeeze()
                sr = model.sr
                if sr != sample_rate:
                    import librosa
                    audio_arr = librosa.resample(audio_arr.astype(np.float32), orig_sr=sr, target_sr=sample_rate)
                audio_arrays.append(audio_arr)
                if i < len(chunks) - 1:
                    audio_arrays.append(np.zeros(int(sample_rate * pause_between_paragraphs_ms / 2000), dtype=np.float32))
            except Exception as e:
                print(f"[book] Chunk {i+1} błąd: {e}")
                import traceback; traceback.print_exc()
    else:
        model = _get_xtts(device)

        # Spróbuj załadować embedding raz
        gpt_cond_latent = None
        speaker_embedding = None
        try:
            gpt_cond_latent, speaker_embedding = _get_speaker_embedding(
                model,
                speaker_name=None if voice_sample else xtts_speaker,
                speaker_wav=voice_sample,
            )
            print("[book] Embedding ✓ — używam niskiego API z parametrami tonu")
        except Exception as e:
            print(f"[book] Embedding niedostępny ({e}) — fallback na model.tts()")

        for i, chunk in enumerate(chunks):
            print(f"[book] Chunk {i+1}/{len(chunks)}: {len(chunk)} znaków")
            try:
                if gpt_cond_latent is not None:
                    audio_arr = _xtts_inference(
                        model, chunk, language,
                        gpt_cond_latent, speaker_embedding,
                        tone_params
                    )
                else:
                    # Fallback — prosty model.tts()
                    if voice_sample:
                        audio_arr = model.tts(text=chunk, speaker_wav=voice_sample, language=language, speed=tone_params["speed"])
                    else:
                        audio_arr = model.tts(text=chunk, speaker=xtts_speaker, language=language, speed=tone_params["speed"])
                    audio_arr = np.array(audio_arr, dtype=np.float32)

                audio_arrays.append(audio_arr)
                if i < len(chunks) - 1:
                    audio_arrays.append(np.zeros(int(sample_rate * pause_between_paragraphs_ms / 2000), dtype=np.float32))

            except Exception as e:
                print(f"[book] Chunk {i+1} błąd: {e}")
                import traceback; traceback.print_exc()

    if not audio_arrays:
        raise RuntimeError("Żaden chunk nie został wygenerowany")

    merged = np.concatenate(audio_arrays).astype(np.float32)
    peak = np.max(np.abs(merged))
    if peak > 0:
        merged = merged * (0.89 / peak)

    out_base = OUTPUT_DIR / f"book_{job_id}"
    if output_format == "mp3":
        out_path = _save_mp3_with_tags(merged, sample_rate, out_base, title=book_title, author=book_author)
    else:
        import soundfile as sf
        out_path = out_base.with_suffix(".wav")
        sf.write(str(out_path), merged, sample_rate)

    elapsed = time.time() - t0
    duration_s = round(len(merged) / sample_rate, 1)
    print(f"[book] Job {job_id} ✓ | {elapsed:.1f}s | audio: {duration_s}s | → {out_path}")

    return {
        "job_id": job_id,
        "path": str(out_path),
        "duration_s": duration_s,
        "elapsed_s": round(elapsed, 1),
        "chunks_processed": len(chunks),
    }