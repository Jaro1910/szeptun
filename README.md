# Szeptun

Lokalne studio audio i wideo w przeglądarce: piosenki, lektor, efekty dźwiękowe, czasy słów oraz **całe teledyski z gotowej piosenki**. Modele działają na Twojej karcie graficznej. Jedynym opcjonalnym API w chmurze jest Gemini, które może rysować kadry do klipów.

| Zakładka | Co robi | Model |
|---|---|---|
| Piosenki | utwór z opisu stylu i tekstu | ACE-Step 1.5 XL-sft |
| Lektor | narracja i audiobooki, głos z opisu albo z własnej próbki | VoxCPM2 |
| Efekty | dźwięki i tła z opisu | Stable Audio 3, opcjonalnie MOSS-SoundEffect v2 |
| Timestampy | czasy linii i słów oraz kto śpiewa (LRC, SRT, JSON) | Whisper large-v3 + Demucs |
| Klipy | teledysk: scenariusz, kadry, ruch, montaż, napisy | Wan 2.2 + Ollama + Gemini albo Qwen-Image |

Interfejs jest po polsku.

## Wymagania

- Linux i karta NVIDIA z aktualnym sterownikiem. Windows, macOS i karty AMD nie są obsługiwane.
- [uv](https://docs.astral.sh/uv/), `git`, `ffmpeg` i `curl` w PATH.
- Do klipów: [Ollama](https://ollama.com).
- Karta z 24 GB pamięci do wszystkich funkcji. Na mniejszych kartach klipy nie były sprawdzane.
- Miejsce na dysku. Same pliki Wan do klipów to ok. 40 GB, śpiewak to kolejne 17 GB, a do tego dochodzą modele Ollamy i środowiska Pythona.

## Instalacja

```bash
git clone https://github.com/Jaro1910/szeptun.git
cd szeptun
./instaluj.sh                    # sam program
./instaluj.sh lektor klipy       # program i wybrane funkcje razem z modelami
./start.sh                       # http://127.0.0.1:8765
```

| Funkcja w `instaluj.sh` | Co instaluje |
|---|---|
| `piosenki` | ACE-Step 1.5; model pobiera się przy pierwszym uruchomieniu |
| `lektor` | VoxCPM2 |
| `efekty` | Stable Audio 3 Medium i Small SFX |
| `efekty-moss` | MOSS-SoundEffect v2 |
| `timestampy` | Whisper large-v3, Demucs, rozpoznawanie głosu M/K |
| `klipy` | Wan 2.2 i2v i modele Ollamy |
| `spiewak` | ComfyUI i Wan 2.2 S2V (postać śpiewająca do nagrania) |
| `qwen` | Qwen-Image 2.1 (kadry lokalnie) |
| `wszystko` | piosenki, lektor, efekty, timestampy, klipy, śpiewak |

Skrypt można uruchamiać wielokrotnie. Każda funkcja ma osobne środowisko, więc instalujesz tylko to, czego potrzebujesz.

**Stable Audio 3** wymaga konta Hugging Face. Zaakceptuj licencję na stronach [Medium](https://huggingface.co/stabilityai/stable-audio-3-medium) i [Small SFX](https://huggingface.co/stabilityai/stable-audio-3-small-sfx), a potem zaloguj się poleceniem `uvx --from huggingface_hub hf auth login`.

## Modele

> **Działanie jest sprawdzone i gwarantowane tylko na modelach sugerowanych.** Inne modele można wskazać w pliku `.env`, ale mogą działać gorzej albo wcale.

| Model | Do czego | Licencja modelu |
|---|---|---|
| [ACE-Step 1.5 XL-sft](https://github.com/ace-step/ACE-Step-1.5) | piosenki | MIT |
| [VoxCPM2](https://huggingface.co/openbmb/VoxCPM2) | lektor | Apache 2.0 |
| [Stable Audio 3 Medium](https://huggingface.co/stabilityai/stable-audio-3-medium) / [Small SFX](https://huggingface.co/stabilityai/stable-audio-3-small-sfx) | efekty | Stability AI Community: użycie komercyjne na warunkach Stability |
| [MOSS-SoundEffect v2](https://huggingface.co/OpenMOSS-Team/MOSS-SoundEffect-v2.0) | efekty | Apache 2.0 |
| [Wan 2.2 i2v i S2V 14B fp8](https://huggingface.co/Comfy-Org/Wan_2.2_ComfyUI_Repackaged) | klipy | Apache 2.0 |
| `qwen3:30b-a3b-instruct-2507-q8_0`, `qwen3-vl:32b` (Ollama) | scenariusz i opis ruchu | Apache 2.0 |
| [Qwen-Image 2.1](https://huggingface.co/Qwen/Qwen-Image-2.1) | kadry lokalnie | [Qwen Research License](https://huggingface.co/Qwen/Qwen-Image-2.1/blob/main/LICENSE): używanie modelu niekomercyjne, komercyjne za osobną zgodą Qwen; licencja nie rości praw do wygenerowanych obrazów |

Licencje modeli są niezależne od licencji programu. Przed użyciem komercyjnym sprawdź ich aktualną treść.

Czego brakuje, pokazuje przycisk **MODELE** w interfejsie albo polecenie `venv/bin/python -m core.wymagania`.

### Modele, które już masz

Nie trzeba ich pobierać drugi raz. Wpisz ścieżki w `.env`:

```ini
SZEPTUN_MODELE=/sciezka/do/modeli
WAN_HIGH=/sciezka/wan2.2_i2v_high_noise_14B_fp8_scaled.safetensors
WAN_LOW=/sciezka/wan2.2_i2v_low_noise_14B_fp8_scaled.safetensors
COMFY_DIR=/sciezka/do/ComfyUI
```

Wszystkie ustawienia opisuje `.env.przyklad`.

Jeśli używasz własnego ComfyUI do śpiewaka, dopisz w jego `extra_model_paths.yaml`:

```yaml
szeptun:
  base_path: /sciezka/do/modeli/wan2.2/split_files
  diffusion_models: diffusion_models
  text_encoders: text_encoders
  vae: vae
  audio_encoders: audio_encoders
```

## Karty graficzne

Program sam wykrywa karty i wybiera największą. Gdy są co najmniej dwie, VAE modelu Wan trafia na drugą. Przydział zmienisz w `.env` (`TTS_GPU`, `WAN_GPU`, `WAN_VAE_GPU` i inne), używając numerów z `nvidia-smi`.

## Klipy

1. Zrób piosenkę albo skopiuj własny plik audio do katalogu `output/`.
2. Policz jej czasy w zakładce Timestampy.
3. W części KLIPY przejdź kolejno zakładki Sceny, Keyframe'y, Ruch, Klipy i Montaż. Każdy kadr i każdą scenę można poprawić osobno.

Kadry rysuje Gemini (płatne API) albo lokalny Qwen-Image. Klucz Gemini wpisujesz w interfejsie. Zapisuje się tylko na Twoim komputerze, w pliku pomijanym przez git. Do Gemini trafiają tylko opisy kadrów.

## Głosy

Program nie zawiera próbek głosu. Bez nich lektor tworzy głos z opisu. Jak dodać własną próbkę, opisuje [voices/README.md](voices/README.md). Klonuj tylko swój głos albo głos osoby, która się na to zgodziła.

## Praca z plików

```bash
venv/bin/python batch_tts.py przyklady/narracja.json    # wiele narracji
venv/bin/python batch_sfx.py przyklady/efekty.json      # wiele efektów przez ACE-Step
./start_music_json.sh przyklady/muzyka.json             # wiele utworów
```

Dwa pierwsze polecenia wymagają działającego Szeptuna. Efekty przez Stable Audio i MOSS robi się z pliku w zakładce Efekty.

## Bezpieczeństwo

Serwer słucha tylko na `127.0.0.1` i nie ma logowania. Zmiana `SZEPTUN_HOST` na adres sieciowy daje dostęp do programu każdemu w tej sieci.

## Licencja

Kod: [MIT](LICENSE), także do użytku komercyjnego. Modele i programy instalowane obok mają własne licencje.
