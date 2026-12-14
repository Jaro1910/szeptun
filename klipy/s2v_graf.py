"""klipy/s2v_graf.py - graf ComfyUI dla Wan 2.2 S2V (spiewajaca postac sterowana wokalem) i klient /prompt."""
from __future__ import annotations

import math
import shutil
import time
import wave
import zlib
from pathlib import Path
from typing import Any

import requests

FPS = 16
CHUNK_FRAMES = 77
MAX_CHUNKS = 3               # ~14,4 s przy 16 kl./s


def get_audio_duration_seconds(path: Path) -> float:
    with wave.open(str(path), "rb") as f:
        return f.getnframes() / float(f.getframerate())


def _stage_file_for_comfy(comfy_input_dir: Path, src: Path, tag: str) -> Path:
    """Kopiuje plik do ComfyUI/input/ (jedyny sposob, zeby LoadImage/LoadAudio
    go zaakceptowaly — walidacja ComfyUI dziala tylko na jego wlasnym
    folderze). SAMOCZYSZCZACE: wywolujacy MUSI skasowac zwrocona sciezke
    zaraz po zakonczeniu generacji tej sceny —
    dzieki temu na dysku nigdy nie lezy wiecej niz jeden obraz + jedno
    audio naraz, niezaleznie od tego czy generujesz 10 czy 10000 scen."""
    comfy_input_dir.mkdir(parents=True, exist_ok=True)
    dest_name = f"szeptun_{tag}{src.suffix}"
    dest = comfy_input_dir / dest_name
    dest.write_bytes(src.read_bytes())
    return dest


# ---------------------------------------------------------------- graf

def _scene_epsilon(tag: str, chunk_idx: int) -> float:
    """Deterministyczna, mikroskopijna (rzedu 1e-9) roznica unikalna dla
    pary (scena, chunk). Sluzy WYLACZNIE do zlamania cache'a wykonania
    ComfyUI na wezle EasyCache — patrz komentarz w _model_ref_for_chunk.
    Deterministyczna, wiec ten sam odcinek zawsze daje ten sam graf
    (powtarzalnosc wynikow zachowana)."""
    h = zlib.crc32(f"{tag}#{chunk_idx}".encode("utf-8"))
    return (h % 1000) * 1e-9


def build_s2v_prompt(image_filename: str, audio_filename: str,
                     audio_duration_s: float, prompt: str,
                     s2v: dict, tag: str = "") -> tuple[dict[str, Any], int]:
    required_frames = math.ceil(audio_duration_s * FPS)
    chunks_needed = max(1, math.ceil(required_frames / CHUNK_FRAMES))
    if chunks_needed > MAX_CHUNKS:
        raise ValueError(f"{tag}: scena trwa {audio_duration_s:.1f} s, S2V robi najwyzej "
                         f"{MAX_CHUNKS * CHUNK_FRAMES / FPS:.1f} s")
    required_frames = min(required_frames, MAX_CHUNKS * CHUNK_FRAMES)

    p: dict[str, Any] = {}
    p["38"] = {"class_type": "CLIPLoader", "inputs": {
        "clip_name": s2v["clip_model"], "type": "wan", "device": s2v["clip_device"]}}
    p["39"] = {"class_type": "VAELoader", "inputs": {"vae_name": s2v["vae_model"]}}
    p["52"] = {"class_type": "LoadImage", "inputs": {"image": image_filename}}
    p["57"] = {"class_type": "AudioEncoderLoader", "inputs": {
        "audio_encoder_name": s2v["audio_encoder"]}}
    p["58"] = {"class_type": "LoadAudio", "inputs": {"audio": audio_filename}}
    p["56"] = {"class_type": "AudioEncoderEncode", "inputs": {
        "audio_encoder": ["57", 0], "audio": ["58", 0]}}
    p["6"] = {"class_type": "CLIPTextEncode", "inputs": {
        "text": prompt + s2v.get("prompt_suffix", ""), "clip": ["38", 0]}}
    p["7"] = {"class_type": "CLIPTextEncode", "inputs": {
        "text": s2v["negative_prompt"], "clip": ["38", 0]}}

    def _model_ref_for_chunk(chunk_idx: int) -> list:
        """CALKOWITA IZOLACJA OBIEKTOW: kazdy chunk dostaje WLASNY UNETLoader
        (osobne wczytanie tego samego pliku z dysku = osobny obiekt Pythona),
        nie wspoldzieli node'a "54" z innymi chunkami. Powod: EasyCache
        najwyrazniej modyfikuje obiekt modelu W MIEJSCU (log: "was marked
        to skip this step by <uuid>, present uuids: [<inny uuid>]") — wiec
        nawet gdy inny chunk formalnie odwoluje sie do "surowego" modelu
        (bez wlasnego wezla EasyCache), to i tak ten sam obiekt, ktory
        EasyCache juz dotknal przy poprzednim chunku. Osobny UNETLoader per
        chunk = osobny obiekt od zera, EasyCache na chunku 0 nie ma jak
        wyciec do chunku 1, bo chunk 1 nigdy nie widzial tamtego obiektu."""
        unet_id = f"unet{chunk_idx}"
        p[unet_id] = {"class_type": "UNETLoader", "inputs": {
            "unet_name": s2v["diffusion_model"], "weight_dtype": "default"}}
        unet_ref = [unet_id, 0]

        sampling_id = f"sampling{chunk_idx}"
        p[sampling_id] = {"class_type": "ModelSamplingSD3", "inputs": {
            "shift": 8, "model": unet_ref}}
        model_ref = [sampling_id, 0]

        if s2v["easycache_threshold"] > 0:
            easycache_id = f"easycache{chunk_idx}"
            p[easycache_id] = {"class_type": "EasyCache", "inputs": {
                "model": model_ref,
                # EPSILON PER SCENA — to nie jest kosmetyka, tylko naprawa
                # realnego wycieku stanu MIEDZY SCENAMI.
                #
                # ComfyUI cache'uje wyjscia wezlow miedzy osobnymi
                # wywolaniami /prompt, gdy ich wejscia sa IDENTYCZNE
                # (w logu: "execution_cached: ['unet', 'vae']"). Wezel
                # EasyCache mial dokladnie te same wejscia w kazdej scenie,
                # wiec ComfyUI oddawal zbuforowany obiekt modelu RAZEM ZE
                # STANEM CACHE Z POPRZEDNIEJ SCENY. Objaw: ostatnia klatka
                # sceny N wygladala jak pierwsza klatka sceny N+1, plus
                # losowe artefakty (raz w pierwszym chunku, raz w drugim —
                # zaleznie ktory akurat dostal brudny stan).
                #
                # Widac to bylo tez w logu samego node'a: "was marked to
                # skip this step by <uuid>, present uuids: [<inny uuid>]".
                #
                # Doklejenie mikroskopijnej, unikalnej dla sceny roznicy do
                # progu sprawia, ze ComfyUI widzi INNE wejscia i buduje
                # wezel od nowa. Roznica rzedu 1e-9 nie ma zadnego wplywu
                # na dzialanie cache'a (prog to 0.025), a lamie bledne
                # wspoldzielenie stanu.
                "reuse_threshold": s2v["easycache_threshold"] + _scene_epsilon(tag, chunk_idx),
                "start_percent": s2v["easycache_start_percent"],
                "end_percent": s2v["easycache_end_percent"],
                "verbose": True,
            }}
            return [easycache_id, 0]
        return model_ref

    p["103"] = {"class_type": "PrimitiveInt", "inputs": {"value": int(s2v["steps"])}}
    p["105"] = {"class_type": "PrimitiveFloat", "inputs": {"value": float(s2v["cfg"])}}
    p["104"] = {"class_type": "PrimitiveInt", "inputs": {"value": CHUNK_FRAMES}}

    p["93"] = {"class_type": "WanSoundImageToVideo", "inputs": {
        "width": s2v["width"], "height": s2v["height"], "length": ["104", 0],
        "batch_size": 1, "positive": ["6", 0], "negative": ["7", 0],
        "vae": ["39", 0], "audio_encoder_output": ["56", 0], "ref_image": ["52", 0]}}
    p["3"] = {"class_type": "KSampler", "inputs": {
        "seed": 20, "steps": ["103", 0], "cfg": ["105", 0],
        "sampler_name": s2v["sampler_name"], "scheduler": s2v["scheduler"], "denoise": 1,
        "model": _model_ref_for_chunk(0), "positive": ["93", 0], "negative": ["93", 1],
        "latent_image": ["93", 2]}}

    last_latent_ref = ["3", 0]
    for i in range(1, chunks_needed):
        ext_id, ksamp_id, concat_id = f"ext{i}", f"ks{i}", f"cat{i}"
        seed = 1 if i == 1 else 250 if i == 2 else 1000 + i
        p[ext_id] = {"class_type": "WanSoundImageToVideoExtend", "inputs": {
            "length": ["104", 0], "positive": ["6", 0], "negative": ["7", 0],
            "vae": ["39", 0], "video_latent": last_latent_ref,
            "audio_encoder_output": ["56", 0], "ref_image": ["52", 0]}}
        p[ksamp_id] = {"class_type": "KSampler", "inputs": {
            "seed": seed, "steps": ["103", 0], "cfg": ["105", 0],
            "sampler_name": s2v["sampler_name"], "scheduler": s2v["scheduler"], "denoise": 1,
            "model": _model_ref_for_chunk(i), "positive": [ext_id, 0], "negative": [ext_id, 1],
            "latent_image": [ext_id, 2]}}
        p[concat_id] = {"class_type": "LatentConcat", "inputs": {
            "dim": "t", "samples1": last_latent_ref, "samples2": [ksamp_id, 0]}}
        last_latent_ref = [concat_id, 0]

    p["94"] = {"class_type": "LatentCut", "inputs": {
        "dim": "t", "index": 0, "amount": 1, "samples": last_latent_ref}}
    p["95"] = {"class_type": "LatentConcat", "inputs": {
        "dim": "t", "samples1": ["94", 0], "samples2": last_latent_ref}}
    p["80"] = {"class_type": "VAEDecode", "inputs": {"samples": ["95", 0], "vae": ["39", 0]}}
    p["100"] = {"class_type": "PrimitiveInt", "inputs": {"value": chunks_needed}}
    p["96"] = {"class_type": "ImageFromBatch", "inputs": {
        "batch_index": ["100", 0], "length": required_frames, "image": ["80", 0]}}
    p["82"] = {"class_type": "CreateVideo", "inputs": {
        "fps": FPS, "bit_depth": 8, "images": ["96", 0], "audio": ["58", 0]}}
    p["113"] = {"class_type": "SaveVideo", "inputs": {
        "filename_prefix": f"szeptun/{tag}", "format": "auto", "codec": "auto",
        "video": ["82", 0]}}
    return p, chunks_needed


# ---------------------------------------------------------------------------
# Klient ComfyUI /prompt
# ---------------------------------------------------------------------------

def _queue_prompt(comfy_url: str, prompt: dict[str, Any]) -> str:
    resp = requests.post(f"{comfy_url}/prompt", json={"prompt": prompt}, timeout=30)
    if resp.status_code != 200:
        try:
            err = resp.json()
            lines = [f"ComfyUI /prompt zwrocilo blad {resp.status_code}:"]
            for node_id, info in err.get("node_errors", {}).items():
                for e in info.get("errors", []):
                    lines.append(f"  node {node_id} ({info.get('class_type')}): "
                                f"{e.get('message')} -> {e.get('details', '')}")
            raise RuntimeError("\n".join(lines))
        except (ValueError, KeyError):
            raise RuntimeError(f"ComfyUI /prompt zwrocilo blad {resp.status_code}: {resp.text}")
    return resp.json()["prompt_id"]


def _wait_for_result(comfy_url: str, prompt_id: str, tag: str,
                     timeout_s: float | None = None) -> dict[str, Any]:
    """timeout_s=None (domyslne) = CZEKA BEZ KONCA. Przy 3 chunkach w
    natywnej rozdzielczosci pojedyncza scena moze legalnie trwac ponad
    2h — twardy limit czasowy zabijalby prawidlowo dzialajaca generacje,
    nie zawieszony proces. Jedyne co konczy to czekanie: ComfyUI zglasza
    completed albo error (sprawdzane co 3s ponizej)."""
    start = time.time()
    last_heartbeat = 0.0
    while timeout_s is None or time.time() - start < timeout_s:
        elapsed = time.time() - start
        if elapsed - last_heartbeat >= 120:
            last_heartbeat = elapsed
            print(f"{tag} ...generuje ({elapsed / 60:.1f} min)", flush=True)
        resp = requests.get(f"{comfy_url}/history/{prompt_id}", timeout=30)
        history = resp.json()
        if prompt_id in history:
            status = history[prompt_id].get("status", {})
            if status.get("completed"):
                return history[prompt_id]["outputs"]
            if status.get("status_str") == "error":
                raise RuntimeError(f"ComfyUI zglosilo blad: {status}")
        time.sleep(3)
    raise TimeoutError(f"Timeout po {timeout_s}s")


def _move_comfy_output(comfy_output_dir: Path, outputs: dict, dst: Path) -> None:
    video_info = outputs["113"]["images"][0]
    src = comfy_output_dir / video_info.get("subfolder", "") / video_info["filename"]
    if not src.is_file():
        raise RuntimeError(f"ComfyUI zglosilo sukces, ale brak pliku {src} - COMFY_OUTPUT w .env musi wskazywac "
                           "katalog wynikow ComfyUI")
    dst.parent.mkdir(parents=True, exist_ok=True)
    shutil.move(str(src), str(dst))
