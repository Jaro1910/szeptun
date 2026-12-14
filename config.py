"""Ustawienia Szeptuna. Nic nie trzeba tu zmieniac - wlasne sciezki i karty wpisuje sie w pliku .env
(wzor: .env.przyklad). Kolejnosc: zmienna srodowiskowa > .env > wartosc domyslna."""
import os
from pathlib import Path

BAZA = Path(__file__).resolve().parent


def _wczytaj_env(plik: Path) -> None:
    if not plik.is_file():
        return
    for linia in plik.read_text(encoding="utf-8").splitlines():
        linia = linia.strip()
        if not linia or linia.startswith("#") or "=" not in linia:
            continue
        k, w = linia.split("=", 1)
        w = w.strip().strip('"').strip("'")
        if w:
            os.environ.setdefault(k.strip(), w)


_wczytaj_env(BAZA / ".env")
os.environ.setdefault("CUDA_DEVICE_ORDER", "PCI_BUS_ID")      # numery kart jak w nvidia-smi


def _s(nazwa: str, domyslna) -> Path:
    """Sciezka z ustawien; ~ i sciezki wzgledne (wzgledem katalogu programu) sa dozwolone."""
    p = Path(os.environ.get(nazwa) or domyslna).expanduser()
    return p if p.is_absolute() else BAZA / p


# === Katalogi ===
OUTPUT_DIR = _s("SZEPTUN_OUTPUT", "output")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
MODELE_DIR = _s("SZEPTUN_MODELE", "modele")               # wagi modeli
ZEWNETRZNE = _s("SZEPTUN_ZEWNETRZNE", "zewnetrzne")       # programy obok: ACE-Step, ComfyUI, Strata
RVC_VOICES_DIR = _s("SZEPTUN_GLOSY", "voices")            # probki glosu uzytkownika

# === Serwer Szeptuna ===
# 127.0.0.1 = tylko ten komputer. Program nie ma logowania - nie wystawiaj go na siec bez potrzeby.
HOST = os.environ.get("SZEPTUN_HOST") or "127.0.0.1"
PORT = int(os.environ.get("SZEPTUN_PORT") or 8765)

# === Karty graficzne (numery jak w nvidia-smi; puste = wykryj) ===
from core.karty import najwieksza, pomocnicza  # noqa: E402
TTS_GPU = os.environ.get("TTS_GPU") or najwieksza()
FX_GPU = os.environ.get("FX_GPU") or najwieksza()
TIMESTAMPY_GPU = os.environ.get("TIMESTAMPY_GPU") or najwieksza()
WAN_GPU = os.environ.get("WAN_GPU") or najwieksza()                      # eksperci Wan + umT5
WAN_VAE_GPU = os.environ.get("WAN_VAE_GPU") or pomocnicza(WAN_GPU)       # VAE; jedna karta = ta sama

# === ACE-Step (piosenki) - osobny program, serwer uruchamia Szeptun ===
ACESTEP_API_URL = os.environ.get("ACESTEP_API_URL") or "http://127.0.0.1:8001"
ACESTEP_AUTOSTART = os.environ.get("ACESTEP_AUTOSTART", "1") not in ("0", "false", "False")
ACESTEP_DIR = _s("ACESTEP_DIR", ZEWNETRZNE / "ACE-Step-1.5")
ACESTEP_START_TIMEOUT = 900        # s - pierwszy start laduje modele kilka minut
ACESTEP_GPU = os.environ.get("ACESTEP_GPU") or najwieksza()
# model DiT: XL-sft = najwyzsza jakosc (50 krokow, CFG ~7); turbo: acestep-v15-turbo
os.environ.setdefault("ACESTEP_CONFIG_PATH", "acestep-v15-xl-sft")
# LM 5Hz wylaczony: Szeptun go nie uzywa, a obok XL-sft nie miesci sie na 12 GB
os.environ.setdefault("ACESTEP_INIT_LLM", "false")

# === VoxCPM2 (lektor) ===
VOXCPM_PYTHON = _s("VOXCPM_PYTHON", "venv_voxcpm/bin/python")
VOXCPM_MODEL = _s("VOXCPM_MODEL", MODELE_DIR / "VoxCPM2")
VOXCPM_BEZCZYNNOSC_S = 60          # po tylu sekundach bez zadan model zwalnia karte

# === MOSS-SoundEffect v2 (efekty) ===
MOSS_PYTHON = _s("MOSS_PYTHON", "venv_moss/bin/python")
MOSS_MODEL = _s("MOSS_MODEL", MODELE_DIR / "MOSS-SoundEffect-v2.0")
MOSS_BEZCZYNNOSC_S = 60

# === Stable Audio 3 (efekty) - podkatalogi: medium, small-sfx ===
SA3_PYTHON = _s("SA3_PYTHON", "venv_sa3/bin/python")
SA3_MODELE = _s("SA3_MODELE", MODELE_DIR / "stable-audio-3")
SA3_BEZCZYNNOSC_S = 60

# === Timestampy (Whisper large-v3 + Demucs) ===
TIMESTAMPY_PYTHON = _s("TIMESTAMPY_PYTHON", "venv_timestampy/bin/python")
TIMESTAMPY_MODELE = _s("TIMESTAMPY_MODELE", MODELE_DIR / "timestampy")

# === Klipy: Wan 2.2 i2v (wlasny silnik, klipy/wan_silnik.py) ===
WAN_PYTHON = _s("WAN_PYTHON", "venv_wan/bin/python")
_WAN = MODELE_DIR / "wan2.2" / "split_files"           # uklad katalogow jak w repozytorium Comfy-Org/Wan_2.2_ComfyUI_Repackaged
WAN_HIGH = _s("WAN_HIGH", _WAN / "diffusion_models" / "wan2.2_i2v_high_noise_14B_fp8_scaled.safetensors")
WAN_LOW = _s("WAN_LOW", _WAN / "diffusion_models" / "wan2.2_i2v_low_noise_14B_fp8_scaled.safetensors")
WAN_VAE = _s("WAN_VAE", _WAN / "vae" / "wan_2.1_vae.safetensors")
WAN_UMT5 = _s("WAN_UMT5", _WAN / "text_encoders" / "umt5_xxl_fp16.safetensors")

# === Klipy: Wan 2.2 S2V (spiewak) przez ComfyUI ===
COMFY_URL = os.environ.get("COMFY_URL") or "http://127.0.0.1:8188"
COMFY_DIR = _s("COMFY_DIR", ZEWNETRZNE / "ComfyUI")
COMFY_OUTPUT = _s("COMFY_OUTPUT", COMFY_DIR / "output")

# === Klipy: kadry lokalnie - Qwen-Image 2.1 (usluga klipy/qwen_usluga.py) ===
QWEN_PYTHON = _s("QWEN_PYTHON", "venv_qwen/bin/python")
QWEN_MODEL = _s("QWEN_MODEL", MODELE_DIR / "Qwen-Image-2.1")
QWEN_PORT = int(os.environ.get("QWEN_PORT") or 8010)

# === Klipy: modele jezykowe ===
OLLAMA_URL = os.environ.get("OLLAMA_URL") or "http://127.0.0.1:11434"
OLLAMA_MODELE = _s("OLLAMA_MODELS", "~/.ollama/models")
STRATA_DIR = _s("STRATA_DIR", ZEWNETRZNE / "Strata")      # opcjonalnie
STRATA_CONFIG = os.environ.get("STRATA_CONFIG") or "strata-unsloth-ud-q4_k_xl.json"
STRATA_GPU = os.environ.get("STRATA_GPU") or ",".join(dict.fromkeys([WAN_GPU, pomocnicza(WAN_GPU)]))
