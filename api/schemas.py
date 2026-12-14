from pydantic import BaseModel, Field, model_validator
from enum import Enum
from typing import Literal

from core.fx_opcje import DOMYSLNE as FX, FORMATY, KARTY, MODELE, ZAKRES
from config import RVC_VOICES_DIR
from core.karty import etykiety
from core.voxcpm_opcje import BARWA, DOMYSLNE, EMOCJA, PLEC, TEMPO_STYL, WIEK, glosy, vox_z_json


class BookTone(str, Enum):
    spokojny      = "spokojny"
    ciepły        = "ciepły"
    dramatyczny   = "dramatyczny"
    szeptany      = "szeptany"
    autorytatywny = "autorytatywny"
    energiczny    = "energiczny"


class TTSEngine(str, Enum):
    voxcpm2    = "voxcpm2"
    xtts       = "xtts"
    chatterbox = "chatterbox"


class BookLanguage(str, Enum):
    pl = "pl"
    en = "en"
    de = "de"
    fr = "fr"


class VoxParams(BaseModel):
    """Ustawienia VoxCPM2 - wartosci z pickerow (core/voxcpm_opcje.py). Pominiete = domyslne."""
    tryb: Literal["transkrypcja", "styl", "opis"] = DOMYSLNE["tryb"]
    glos: str = DOMYSLNE["glos"]
    plec: Literal[tuple(PLEC)] = DOMYSLNE["plec"]
    wiek: Literal[tuple(WIEK)] = DOMYSLNE["wiek"]
    barwa: Literal[tuple(BARWA)] = DOMYSLNE["barwa"]
    emocja: Literal[tuple(EMOCJA)] = DOMYSLNE["emocja"]
    tempo_styl: Literal[tuple(TEMPO_STYL)] = DOMYSLNE["tempo_styl"]
    tempo: float = Field(DOMYSLNE["tempo"], ge=0.5, le=2.0)
    tempo_probki: float = Field(DOMYSLNE["tempo_probki"], ge=0.5, le=2.0)
    pauza_ms: int = Field(DOMYSLNE["pauza_ms"], ge=0, le=5000)
    pauza_akapit_ms: int = Field(DOMYSLNE["pauza_akapit_ms"], ge=0, le=5000)
    kawalek: int = Field(DOMYSLNE["kawalek"], ge=60, le=600)
    cfg: float = Field(DOMYSLNE["cfg"], ge=1.0, le=5.0)
    kroki: int = Field(DOMYSLNE["kroki"], ge=1, le=100)
    seed: int = DOMYSLNE["seed"]
    device: Literal[tuple(KARTY)] = DOMYSLNE["device"]
    opis_glosu: str = DOMYSLNE["opis_glosu"]     # wlasny opis glosu; podany = tryb "opis"

    @model_validator(mode="after")
    def _wlasny_opis(self):
        if self.opis_glosu.strip():
            podane = set(self.model_fields_set)
            self.tryb = "opis"
            if "emocja" not in podane:           # domyslna emocja i tempo naleza do domyslnego glosu
                self.emocja = "neutralna"
            if "tempo_styl" not in podane:
                self.tempo_styl = "domyslne"
        return self


class ZJson(BaseModel):
    """Wpis i settings z pliku JSON - serwer wybiera z nich glos (core/voxcpm_opcje.vox_z_json)."""
    item: dict = Field(default_factory=dict)
    settings: dict = Field(default_factory=dict)


class BookRequest(BaseModel):
    vox: VoxParams = Field(default_factory=VoxParams)
    z_json: ZJson | None = None
    text: str
    tone: BookTone = BookTone.spokojny
    speed: float = Field(1.0, ge=0.5, le=2.0)
    pause_between_paragraphs_ms: int = Field(600, ge=0, le=2000)
    chunk_size: int = Field(500, ge=50, le=500)
    output_format: str = "mp3"
    seed: int = 42
    tts_engine: TTSEngine = TTSEngine.voxcpm2
    language: BookLanguage = BookLanguage.pl
    book_title: str = ""
    book_author: str = ""
    cover_path: str = ""
    xtts_speaker: str = "Damien Black"
    inf_temperature: float = Field(0.70, ge=0.1, le=1.0)
    inf_repetition_penalty: float = Field(10.0, ge=1.0, le=20.0)
    inf_top_k: int = Field(50, ge=10, le=100)
    device: str = DOMYSLNE["device"]
    voice_wav: str = ""

    @model_validator(mode="before")
    @classmethod
    def _glos_z_json(cls, d):
        if isinstance(d, dict) and isinstance(d.get("z_json"), dict):
            z = ZJson(**d["z_json"])
            menu = d.get("vox") if isinstance(d.get("vox"), dict) else {}
            d = {**d, "vox": vox_z_json(menu, z.item, z.settings, {g["nazwa"] for g in glosy(RVC_VOICES_DIR)})}
        return d


class SongRequest(BaseModel):
    lyrics: str
    style_prompt: str = ""
    duration: float = Field(180.0, ge=30.0, le=480.0)
    bpm: int = Field(120, ge=60, le=220)
    language: str = "pl"
    key_scale: str = ""
    thinking: bool = False  # gdy True, temperature/top_p ida do LM (lm_temperature/lm_top_p)
    temperature: float = Field(0.85, ge=0.1, le=1.5)
    top_p: float = Field(0.90, ge=0.0, le=1.0)
    cfg_scale: float = Field(7.0, ge=0.5, le=10.0)   # XL-sft ~7
    steps: int = Field(50, ge=4, le=100)             # XL-sft 50, turbo 8
    output_format: str = "mp3"
    seed: int = -1
    gpu: Literal[tuple(etykiety())] | None = None    # karta muzyki (numer z nvidia-smi); brak = bez zmiany


class SynthesisResult(BaseModel):
    job_id: str
    path: str
    duration_s: float
    elapsed_s: float
    mode: str


class PostprocessTaskType(str, Enum):
    cover    = "cover"
    repaint  = "repaint"
    lego     = "lego"
    extract  = "extract"
    complete = "complete"


class PostprocessRequest(BaseModel):
    src_path: str                      # plik zrodlowy, np. result.path z /synthesize/song
    task_type: PostprocessTaskType
    lyrics: str = ""                   # SLOWA - co ma byc zaspiewane (cover / repaint / complete)
    instruction: str = ""              # INSTRUKCJA - co zrobic z fragmentem (puste = ACEStep sam dobierze wg task_type)
    style_prompt: str = ""             # STYL - jak ma brzmiec muzycznie (pole "prompt" w ACEStep)
    vocal_language: str = "pl"         # jezyk wokalu - bez tego ACEStep leci na domyslne "en"
    reference_audio_path: str = ""     # opcjonalnie: audio do transferu stylu
    audio_cover_strength: float = Field(0.3, ge=0.0, le=1.0)   # tylko cover
    repainting_start: float = Field(0.0, ge=0.0)                # tylko repaint
    repainting_end: float | None = None                         # tylko repaint
    output_format: str = "mp3"
    seed: int = -1
    steps: int = Field(50, ge=4, le=100)                       # XL-sft: 50
    cfg_scale: float = Field(7.0, ge=0.5, le=10.0)


class PostprocessResult(BaseModel):
    job_id: str
    task_type: str
    paths: list[str]    # extract moze zwrocic wiecej niz 1 plik
    path: str            # pierwszy/glowny plik - wygoda dla UI
    elapsed_s: float
    seed_used: int


class FxRequest(BaseModel):
    """Efekt dzwiekowy (core/fx_opcje.py). Pominiete kroki/cfg/sigma = domyslne modelu."""
    model: Literal[tuple(MODELE)] = FX["model"]
    prompt: str = Field(min_length=1)
    negative: str = ""
    sekundy: float = Field(FX["sekundy"], ge=ZAKRES["sekundy"][0], le=ZAKRES["sekundy"][1])
    kroki: int | None = Field(None, ge=ZAKRES["kroki"][0], le=ZAKRES["kroki"][1])
    cfg: float = Field(FX["cfg"], ge=ZAKRES["cfg"][0], le=ZAKRES["cfg"][1])
    sigma_shift: float = Field(FX["sigma_shift"], ge=ZAKRES["sigma_shift"][0], le=ZAKRES["sigma_shift"][1])
    seed: int = Field(FX["seed"], ge=ZAKRES["seed"][0], le=ZAKRES["seed"][1])
    format: Literal[FORMATY] = FX["format"]
    device: Literal[tuple(KARTY)] = FX["device"]


class FxResult(SynthesisResult):
    seed_used: int
