#!/usr/bin/env bash
# Instalacja Szeptuna (Linux, karta NVIDIA). Wymaga: uv (https://docs.astral.sh/uv/), git, ffmpeg.
#   ./instaluj.sh                      sam program (wystarczy, zeby otworzyc interfejs)
#   ./instaluj.sh lektor piosenki ...  program + wybrane funkcje razem z sugerowanymi modelami
#   ./instaluj.sh wszystko             piosenki lektor efekty timestampy klipy spiewak
# Funkcje: piosenki lektor efekty efekty-moss timestampy klipy spiewak qwen
# Katalogi z .env (SZEPTUN_MODELE, SZEPTUN_ZEWNETRZNE) sa uwzgledniane. Skrypt mozna uruchamiac wielokrotnie.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")"
export PATH="$HOME/.local/bin:$PATH" UV_HTTP_TIMEOUT=300
for p in uv git ffmpeg; do command -v "$p" >/dev/null || { echo "[BLAD] brak programu: $p"; exit 1; }; done

TORCH=https://download.pytorch.org/whl
srod() { [[ -x "$1/bin/python" ]] || uv venv --python "$2" "$1"; }           # katalog, wersja Pythona
pip() { local v="$1"; shift; uv pip install --python "$v/bin/python" "$@"; }
hf() { uvx --from huggingface_hub hf "$@"; }
repo() { [[ -d "$2/.git" ]] || git clone "$1" "$2"; git -C "$2" checkout -q "$3"; }     # adres, katalog, sprawdzona wersja

echo "== program"
[[ -f .env ]] || cp .env.przyklad .env
srod venv 3.11
pip venv -r requirements.txt
MODELE="$(venv/bin/python -c 'import config; print(config.MODELE_DIR)')"
ZEWN="$(venv/bin/python -c 'import config; print(config.ZEWNETRZNE)')"
mkdir -p "$MODELE" "$ZEWN"

wan_pliki() {
    local w=(); for p in "$@"; do w+=(--include "$p"); done
    hf download Comfy-Org/Wan_2.2_ComfyUI_Repackaged --local-dir "$MODELE/wan2.2" "${w[@]}"
}

instaluj() {
    echo "== $1"
    case "$1" in
    piosenki)                      # ACE-Step sam pobiera model XL-sft przy pierwszym starcie
        repo https://github.com/ace-step/ACE-Step-1.5.git "$ZEWN/ACE-Step-1.5" ca1e85f
        (cd "$ZEWN/ACE-Step-1.5" && uv sync) ;;
    lektor)
        srod venv_voxcpm 3.11
        pip venv_voxcpm --index-url $TORCH/cu128 torch==2.11.0 torchaudio==2.11.0
        pip venv_voxcpm voxcpm==2.0.3 soundfile
        hf download openbmb/VoxCPM2 --local-dir "$MODELE/VoxCPM2" ;;
    efekty)                        # modele Stability wymagaja zaakceptowania licencji na ich stronie i: uvx --from huggingface_hub hf auth login
        repo https://github.com/Stability-AI/stable-audio-3.git "$ZEWN/stable-audio-3" 4007b6f
        srod venv_sa3 3.10
        pip venv_sa3 --index-url $TORCH/cu126 torch==2.7.1 torchaudio==2.7.1
        pip venv_sa3 -e "$ZEWN/stable-audio-3"
        hf download stabilityai/stable-audio-3-medium --local-dir "$MODELE/stable-audio-3/medium"
        hf download stabilityai/stable-audio-3-small-sfx --local-dir "$MODELE/stable-audio-3/small-sfx" ;;
    efekty-moss)
        repo https://github.com/OpenMOSS/MOSS-TTS.git "$ZEWN/MOSS-TTS" 6d24d68
        srod venv_moss 3.12
        pip venv_moss --index-url $TORCH/cu128 torch==2.9.0 torchaudio==2.9.0 torchvision==0.24.0
        pip venv_moss -e "$ZEWN/MOSS-TTS/moss_soundeffect_v2"
        hf download OpenMOSS-Team/MOSS-SoundEffect-v2.0 --local-dir "$MODELE/MOSS-SoundEffect-v2.0" ;;
    timestampy)
        srod venv_timestampy 3.11
        pip venv_timestampy --index-url $TORCH/cu124 torch==2.5.1 torchaudio==2.5.1
        pip venv_timestampy stable-ts==2.19.1 demucs==4.1.0 soundfile "transformers>=4.46,<5"
        mkdir -p "$MODELE/timestampy"
        TORCH_HOME="$MODELE/timestampy" HF_HOME="$MODELE/timestampy/hf" venv_timestampy/bin/python -u - "$MODELE/timestampy" <<'PY'
import sys
import stable_whisper
from demucs.pretrained import get_model
from transformers import pipeline
stable_whisper.load_model("large-v3", device="cpu", download_root=sys.argv[1])
get_model("htdemucs")
pipeline("audio-classification", model="alefiury/wav2vec2-large-xlsr-53-gender-recognition-librispeech")
PY
        ;;
    klipy)
        srod venv_wan 3.11
        pip venv_wan --index-url $TORCH/cu130 torch==2.12.0 torchvision==0.27.0
        pip venv_wan -r requirements-wan.txt
        wan_pliki "split_files/diffusion_models/wan2.2_i2v_*_noise_14B_fp8_scaled.safetensors" \
                  "split_files/vae/wan_2.1_vae.safetensors" "split_files/text_encoders/umt5_xxl_fp16.safetensors"
        if command -v ollama >/dev/null; then
            ollama pull qwen3:30b-a3b-instruct-2507-q8_0; ollama pull qwen3-vl:32b
        else echo "UWAGA: zainstaluj Ollame (https://ollama.com), potem: ollama pull qwen3:30b-a3b-instruct-2507-q8_0 i ollama pull qwen3-vl:32b"; fi ;;
    spiewak)
        repo https://github.com/Comfy-Org/ComfyUI.git "$ZEWN/ComfyUI" 5cc4b870
        srod "$ZEWN/ComfyUI/venv" 3.12
        pip "$ZEWN/ComfyUI/venv" --index-url $TORCH/cu130 torch torchvision torchaudio
        pip "$ZEWN/ComfyUI/venv" -r "$ZEWN/ComfyUI/requirements.txt"
        wan_pliki "split_files/diffusion_models/wan2.2_s2v_14B_fp8_scaled.safetensors" \
                  "split_files/audio_encoders/wav2vec2_large_english_fp16.safetensors" \
                  "split_files/vae/wan_2.1_vae.safetensors" "split_files/text_encoders/umt5_xxl_fp16.safetensors"
        if [[ ! -f "$ZEWN/ComfyUI/extra_model_paths.yaml" ]]; then      # te same pliki co silnik Wan, bez kopii
            printf 'szeptun:\n  base_path: "%s/wan2.2/split_files"\n  diffusion_models: diffusion_models\n  text_encoders: text_encoders\n  vae: vae\n  audio_encoders: audio_encoders\n' \
                "$MODELE" > "$ZEWN/ComfyUI/extra_model_paths.yaml"
        else echo "UWAGA: extra_model_paths.yaml juz istnieje - dopisz katalog $MODELE/wan2.2/split_files (README)"; fi ;;
    qwen)                          # licencja modelu: Qwen Research License (README)
        srod venv_qwen 3.12
        pip venv_qwen --index-url $TORCH/cu128 torch==2.11.0 torchvision==0.26.0
        pip venv_qwen -r requirements-qwen.txt
        hf download Qwen/Qwen-Image-2.1 --local-dir "$MODELE/Qwen-Image-2.1" ;;
    *) echo "[BLAD] nieznana funkcja: $1 (piosenki lektor efekty efekty-moss timestampy klipy spiewak qwen)"; exit 1 ;;
    esac
}

[[ "${1:-}" == wszystko ]] && set -- piosenki lektor efekty timestampy klipy spiewak
for f in "$@"; do instaluj "$f"; done
echo
venv/bin/python -m core.wymagania
echo; echo "Start: ./start.sh"
