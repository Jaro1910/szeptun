"""Co jest potrzebne do kazdej funkcji i czego brakuje. Uzywaja: GET /api/v1/wymagania (interfejs), start serwera
i `python -m core.wymagania` w terminalu."""
import shutil
from pathlib import Path

import config as C

UWAGA = ("Działanie jest sprawdzone i gwarantowane tylko na modelach sugerowanych. Inne modele można wskazać w pliku "
         ".env, ale mogą działać gorzej albo wcale.")
HF = "https://huggingface.co/"


def _ace_python() -> Path:
    return next((p for v in (".venv", "venv_acestep", "venv") if (p := C.ACESTEP_DIR / v / "bin" / "python").is_file()),
                C.ACESTEP_DIR / ".venv" / "bin" / "python")


def _w_comfy(nazwa: str) -> Path:
    """Plik modelu w katalogu ComfyUI albo w modele/wan2.2 (dopisanym w extra_model_paths.yaml)."""
    for baza in (C.COMFY_DIR / "models", C.MODELE_DIR / "wan2.2" / "split_files"):
        if baza.is_dir():
            p = next(baza.rglob(nazwa), None)
            if p:
                return p
    return C.MODELE_DIR / "wan2.2" / "split_files" / nazwa


def lista() -> list[dict]:
    """Pozycje: funkcja, model (sugerowany), zrodlo, licencja, wymagane pliki, opcjonalne."""
    return [
        {"funkcja": "Piosenki", "model": "ACE-Step 1.5 XL-sft", "zrodlo": "https://github.com/ace-step/ACE-Step-1.5",
         "licencja": "MIT", "opcja": False, "pliki": [_ace_python(), C.ACESTEP_DIR / "acestep" / "api_server.py"]},
        {"funkcja": "Lektor", "model": "VoxCPM2", "zrodlo": HF + "openbmb/VoxCPM2", "licencja": "Apache 2.0", "opcja": False,
         "pliki": [C.VOXCPM_PYTHON, C.VOXCPM_MODEL / "config.json"]},
        {"funkcja": "Efekty dźwiękowe", "model": "Stable Audio 3 Medium", "zrodlo": HF + "stabilityai/stable-audio-3-medium",
         "licencja": "Stability AI Community", "opcja": False, "pliki": [C.SA3_PYTHON, C.SA3_MODELE / "medium" / "model.safetensors"]},
        {"funkcja": "Efekty dźwiękowe", "model": "Stable Audio 3 Small SFX", "zrodlo": HF + "stabilityai/stable-audio-3-small-sfx",
         "licencja": "Stability AI Community", "opcja": True, "pliki": [C.SA3_PYTHON, C.SA3_MODELE / "small-sfx" / "model.safetensors"]},
        {"funkcja": "Efekty dźwiękowe", "model": "MOSS-SoundEffect v2", "zrodlo": HF + "OpenMOSS-Team/MOSS-SoundEffect-v2.0",
         "licencja": "Apache 2.0", "opcja": True, "pliki": [C.MOSS_PYTHON, C.MOSS_MODEL / "model_index.json"]},
        {"funkcja": "Timestampy", "model": "Whisper large-v3 + Demucs", "zrodlo": "./instaluj.sh timestampy",
         "licencja": "MIT", "opcja": False, "pliki": [C.TIMESTAMPY_PYTHON, C.TIMESTAMPY_MODELE / "large-v3.pt"]},
        {"funkcja": "Klipy: sceny", "model": "Wan 2.2 i2v 14B fp8", "zrodlo": HF + "Comfy-Org/Wan_2.2_ComfyUI_Repackaged",
         "licencja": "Apache 2.0", "opcja": False, "pliki": [C.WAN_PYTHON, C.WAN_HIGH, C.WAN_LOW, C.WAN_VAE, C.WAN_UMT5]},
        {"funkcja": "Klipy: śpiewak", "model": "Wan 2.2 S2V 14B fp8 (ComfyUI)", "zrodlo": HF + "Comfy-Org/Wan_2.2_ComfyUI_Repackaged",
         "licencja": "Apache 2.0", "opcja": True,
         "pliki": [C.COMFY_DIR / "main.py", _w_comfy("wan2.2_s2v_14B_fp8_scaled.safetensors"),
                   _w_comfy("wav2vec2_large_english_fp16.safetensors")]},
        {"funkcja": "Klipy: kadry lokalnie (zamiast API Gemini)", "model": "Qwen-Image 2.1", "zrodlo": HF + "Qwen/Qwen-Image-2.1",
         "licencja": "Qwen Research License (szczegóły w README)", "opcja": True,
         "pliki": [C.QWEN_PYTHON, C.QWEN_MODEL / "model_index.json"]},
    ]


def _ollama() -> dict:
    from klipy.wspolne import DOMYSLNE, OLLAMA, wczytaj_ustawienia
    import requests
    u = wczytaj_ustawienia()
    chce = [u[f"{r}_model"] for r in ("llm", "vlm") if u[f"{r}_silnik"] == "ollama"]
    try:
        mam = {m["name"] for m in requests.get(f"{OLLAMA}/api/tags", timeout=3).json().get("models", [])}
        brak = [f"ollama pull {m}" for m in chce if m not in mam]
    except Exception:
        brak = [f"Ollama nie odpowiada ({OLLAMA})"] if chce else []
    return {"funkcja": "Klipy: scenariusz i ruch", "model": f"Ollama: {DOMYSLNE['llm_model']} + {DOMYSLNE['vlm_model']}",
            "zrodlo": "https://ollama.com", "licencja": "Apache 2.0", "opcja": False, "brak": brak}


def sprawdz() -> dict:
    poz = []
    for p in lista():
        poz.append({**{k: v for k, v in p.items() if k != "pliki"}, "brak": [str(x) for x in p["pliki"] if not x.exists()]})
    poz.append(_ollama())
    for prog in ("ffmpeg", "ffprobe"):
        if not shutil.which(prog):
            poz.insert(0, {"funkcja": "Wszystko", "model": prog, "zrodlo": "menedżer pakietów systemu", "licencja": "—",
                           "opcja": False, "brak": [f"{prog} w PATH"]})
    for p in poz:
        p["ok"] = not p["brak"]
    return {"uwaga": UWAGA, "pozycje": poz, "gotowe": sum(p["ok"] for p in poz), "wszystkie": len(poz)}


def wypisz() -> None:
    d = sprawdz()
    for p in d["pozycje"]:
        print(f"{'✓' if p['ok'] else ('○' if p['opcja'] else '✗')} {p['funkcja']}: {p['model']}"
              + ("" if p["ok"] else f"{' (opcjonalne)' if p['opcja'] else ''} — {p['zrodlo']}"))
        for b in p["brak"]:
            print(f"     brak: {b}")
    print(f"\n{d['uwaga']}")


if __name__ == "__main__":
    wypisz()
