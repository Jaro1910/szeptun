"""
klipy/wan_silnik.py - wlasny silnik Wan 2.2 i2v 14B (diffusers, wagi fp8 z jednego pliku). Dziala w venv_wan.

  - dwaj eksperci (HIGH / LOW noise) na zmiane zajmuja jedna karte, drugi czeka w RAM (SwapProxy);
  - wagi zostaja w fp8, dekwantyzacja w locie (Fp8Linear) - polowa pamieci karty;
  - bloki bez podbijania do fp32 i FirstBlockCache na obu ekspertach;
  - VAE na drugiej karcie, a gdy jest tylko jedna - na tej samej;
  - umT5 koduje opisy ruchu i negatyw przed zaladowaniem ekspertow, potem zwalnia karte.
Wszystko z plikow lokalnych, bez pobierania.
"""
from __future__ import annotations

import gc
import tempfile
from contextlib import contextmanager
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F
from accelerate import init_empty_weights
from diffusers import AutoencoderKLWan, WanTransformer3DModel
from diffusers.loaders.single_file_utils import convert_wan_transformer_to_diffusers, convert_wan_vae_to_diffusers
from safetensors import safe_open
from safetensors.torch import load_file
from transformers import T5Tokenizer, UMT5Config, UMT5EncoderModel

MAX_FRAMES_PER_SEGMENT = 81  # limit treningowy Wan (5 s przy 16 kl./s)
MAX_LEN = 512                # dlugosc sekwencji embeddingow

# Dopisek do kazdego opisu ruchu: to, czego opis nie wymienia, ma stac w miejscu
STATIC_DEFAULT_SUFFIX = (
    "Every element already described above holds its stated state; every "
    "other element of the scene stays completely motionless throughout "
    "the clip; the scene keeps exactly the elements visible in the first "
    "frame, locked composition."
)


def z_dopiskiem(opis: str) -> str:
    return f"{opis.strip().rstrip('.')}. {STATIC_DEFAULT_SUFFIX}"


def zwolnij_pamiec() -> None:
    gc.collect()
    for i in range(torch.cuda.device_count()):
        with torch.cuda.device(i):
            torch.cuda.empty_cache()
            torch.cuda.ipc_collect()


# ──────────────────────────────────────────────────────────────────────────────
# Fp8Linear: wagi siedzą w fp8 (jak w pliku), dekwantyzacja per-forward
# ──────────────────────────────────────────────────────────────────────────────
class Fp8Linear(nn.Module):
    """nn.Linear z wagą fp8_e4m3 + skalarna skala. y = x @ (W.bf16 * s)^T + b.

    Koszt dekwantyzacji (cast + mul) jest pomijalny wzgledem matmula,
    a oszczedzamy polowe VRAM wzgledem bf16.
    """

    def __init__(self, in_features: int, out_features: int, has_bias: bool):
        super().__init__()
        self.register_buffer("weight", torch.empty(out_features, in_features, dtype=torch.float8_e4m3fn))
        self.register_buffer("scale_weight", torch.empty((), dtype=torch.float32))
        self._dtype_anchor = nn.Parameter(torch.empty(0, dtype=torch.bfloat16), requires_grad=False)
        if has_bias:
            self.register_buffer("bias", torch.empty(out_features, dtype=torch.bfloat16))
        else:
            self.bias = None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        w = self.weight.to(x.dtype) * self.scale_weight.to(x.dtype)
        b = self.bias.to(x.dtype) if self.bias is not None else None
        return F.linear(x, w, b)


# ──────────────────────────────────────────────────────────────────────────────
# Ekspert WAN 2.2 (transformer)
# ──────────────────────────────────────────────────────────────────────────────
def build_wan_expert(path: str | Path, device: str,
                     convert_device: str | None = None) -> WanTransformer3DModel:
    """Bez cache. Wczytuje na GPU (~7s), przypisuje wagi bezposrednio
    do warstw (bez wolnego load_state_dict assign na 406 warstwach).

    convert_device: karta uzywana do szybkiej konwersji fp8, gdy model ma trafic do RAM."""
    path = Path(path)
    work = convert_device or ("cuda:0" if device == "cpu" else device)

    # backend="mmap" zmniejsza zapotrzebowanie RAM podczas ładowania — zamiast trzymać
    # pełną kopię modelu w RAM (~2x rozmiar pliku), używa memory-mapped access.
    sd = load_file(str(path), device=work, backend="mmap")
    sd.pop("scaled_fp8", None)

    for k in [k for k in sd if k.endswith(".scale_input")]:
        del sd[k]
    sd = convert_wan_transformer_to_diffusers(sd)
    for k, v in list(sd.items()):
        if v.dtype == torch.float16:
            sd[k] = v.to(torch.bfloat16)

    in_channels = sd["patch_embedding.weight"].shape[1]
    with init_empty_weights():
        model = WanTransformer3DModel(in_channels=in_channels)

    # Linear -> Fp8Linear tam, gdzie sa skale
    fp8_modules: dict[str, Fp8Linear] = {}
    for name, module in model.named_modules():
        for child_name, child in list(module.named_children()):
            full = f"{name}.{child_name}" if name else child_name
            if isinstance(child, nn.Linear) and f"{full}.scale_weight" in sd:
                new = Fp8Linear(child.in_features, child.out_features, child.bias is not None)
                setattr(module, child_name, new)
                fp8_modules[full] = new

    # nie-fp8 warstwy (norm, embed, modulation): materializuj punktowo
    fp8_prefixes = tuple(f + "." for f in fp8_modules)
    rest = {k: v for k, v in sd.items()
            if not k.startswith(fp8_prefixes) and not k.endswith(".scale_input")}
    missing, unexpected = model.load_state_dict(rest, strict=False, assign=True)

    # fp8 warstwy: bufory wkladane recznie
    for full, mod in fp8_modules.items():
        mod.weight = sd[f"{full}.weight"]
        mod.scale_weight = sd[f"{full}.scale_weight"]
        mod._dtype_anchor = nn.Parameter(
            torch.empty(0, dtype=torch.bfloat16, device=work), requires_grad=False)
        if mod.bias is not None:
            mod.bias = sd[f"{full}.bias"]

    leftover = [n for n, p in model.named_parameters() if p.is_meta]
    leftover += [n for n, b in model.named_buffers() if b.is_meta]
    if leftover:
        raise RuntimeError(f"Tensory nieprzypisane (meta): {leftover[:8]}")

    real_missing = [m for m in missing
                    if "_dtype_anchor" not in m and not m.startswith(fp8_prefixes)]
    if real_missing or unexpected:
        raise RuntimeError(
            f"Niedopasowanie kluczy!\n  missing ({len(real_missing)}): {real_missing[:8]}\n"
            f"  unexpected ({len(unexpected)}): {unexpected[:8]}")

    model.eval()
    # Przenies CALY model na docelowy device — w tym bufory spoza state_dict
    # (np. rope freqs), ktore inaczej zostaja na CPU i powoduja device mismatch.
    model.to(device)
    if device == "cpu":
        with torch.cuda.device(work):
            torch.cuda.empty_cache()
    del sd
    gc.collect()
    return model


# ──────────────────────────────────────────────────────────────────────────────
# VAE
# ──────────────────────────────────────────────────────────────────────────────
def build_wan_vae(path: str | Path, device: str) -> AutoencoderKLWan:
    print(f"  wczytywanie VAE {Path(path).name}...")
    # backend="mmap" zmniejsza zapotrzebowanie RAM podczas ładowania (~1GB model)
    sd = load_file(str(path), backend="mmap")
    sd = convert_wan_vae_to_diffusers(sd)
    sd = {k: v.to(torch.float32) for k, v in sd.items()}
    vae = AutoencoderKLWan()  # defaulty diffusers == Wan 2.1 VAE (zweryfikowane)
    vae.load_state_dict(sd, strict=True, assign=True)
    return vae.to(device).eval()


# ──────────────────────────────────────────────────────────────────────────────
# UMT5-XXL + tokenizer (do enkodowania negatywnego promptu )
# ──────────────────────────────────────────────────────────────────────────────
UMT5_XXL_CONFIG = dict(
    vocab_size=256384,
    d_model=4096,
    d_kv=64,
    num_heads=64,
    num_layers=24,
    d_ff=10240,
    feed_forward_proj="gated-gelu",
    relative_attention_num_buckets=32,
    relative_attention_max_distance=128,
    dropout_rate=0.0,
    layer_norm_epsilon=1e-6,
    tie_word_embeddings=False,
    is_encoder_decoder=False,
    use_cache=False,
    pad_token_id=0,
    eos_token_id=1,
)


def extract_tokenizer(safetensors_path: str | Path, work_dir: str | Path) -> T5Tokenizer:
    """Wyciaga tensor U8 'spiece_model' z pliku i buduje z niego tokenizer."""
    work_dir = Path(work_dir)
    work_dir.mkdir(parents=True, exist_ok=True)
    spiece_path = work_dir / "spiece.model"
    if not spiece_path.exists():
        with safe_open(str(safetensors_path), framework="pt", device="cpu") as f:
            data = f.get_tensor("spiece_model")
        spiece_path.write_bytes(bytes(data.numpy().tobytes()))
    return T5Tokenizer(vocab_file=str(spiece_path), extra_ids=0, legacy=True)


def build_umt5(path: str | Path, device: str) -> UMT5EncoderModel:
    print(f"  wczytywanie UMT5 {Path(path).name} (CPU preprocessing)...")
    # backend="mmap" zmniejsza zapotrzebowanie RAM podczas ładowania (~3GB model)
    sd = load_file(str(path), backend="mmap")
    sd.pop("spiece_model", None)
    sd = {k: v.to(torch.bfloat16) for k, v in sd.items()}
    if "encoder.embed_tokens.weight" not in sd:
        sd["encoder.embed_tokens.weight"] = sd["shared.weight"]

    with init_empty_weights():
        model = UMT5EncoderModel(UMT5Config(**UMT5_XXL_CONFIG))

    missing, unexpected = model.load_state_dict(sd, strict=False, assign=True)
    missing = [m for m in missing if "embed_tokens" not in m]
    if missing or unexpected:
        raise RuntimeError(
            f"Niedopasowanie kluczy UMT5!\n  missing: {missing[:8]}\n  unexpected: {unexpected[:8]}"
        )
    model.tie_weights()
    model.to(device).eval()
    del sd
    gc.collect()
    return model


# ──────────────────────────────────────────────────────────────────────────────
# Wymiana ekspertow na jednej karcie
# ──────────────────────────────────────────────────────────────────────────────
def _move(obj: Any, device: torch.device) -> Any:
    if torch.is_tensor(obj):
        return obj.to(device, non_blocking=True)
    if isinstance(obj, (list, tuple)):
        return type(obj)(_move(x, device) for x in obj)
    if isinstance(obj, dict):
        return {k: _move(v, device) for k, v in obj.items()}
    return obj


class GpuSlot:
    """Wspólne miejsce na GPU dla ekspertów działających naprzemiennie."""

    def __init__(self, device: str):
        self.device = torch.device(device)
        self.owner = None


class SwapProxy(torch.nn.Module):
    """Ekspert czeka w RAM; przed forward wprowadza się na wspólny slot GPU,
    eksmitując poprzedniego lokatora do RAM. Zamiana raz na fazę (HN->LN),
    nie per warstwa — koszt ~5-8s na segment, pomijalny wobec kroków."""

    def __init__(self, module: torch.nn.Module, slot: GpuSlot):
        super().__init__()
        object.__setattr__(self, "_wrapped", module)
        object.__setattr__(self, "_slot", slot)

    def _claim_slot(self) -> None:
        slot = self._slot
        if slot.owner is self:
            return
        if slot.owner is not None:
            slot.owner._wrapped.to("cpu")
            slot.owner = None
            gc.collect()
            with torch.cuda.device(slot.device):
                torch.cuda.empty_cache()
        self._wrapped.to(slot.device)
        slot.owner = self

    def forward(self, *args, **kwargs):
        self._claim_slot()
        args = _move(args, self._slot.device)
        kwargs = _move(kwargs, self._slot.device)
        return self._wrapped(*args, **kwargs)

    def __getattr__(self, name: str):
        try:
            return super().__getattr__(name)
        except AttributeError:
            return getattr(object.__getattribute__(self, "_wrapped"), name)

    @property
    def device(self) -> torch.device:
        return self._slot.device

    @property
    def dtype(self) -> torch.dtype:
        return self._wrapped.dtype

    def to(self, *args, **kwargs):
        return self


_DIFFUSERS_BACKEND = {
    "cudnn": "_native_cudnn",
    "efficient": "_native_efficient",
    "flash": "_native_flash",
    "math": "_native_math",
    # SageAttention (int8 QK / fp16 PV) — przyspieszenie ~bezstratne przy 33k tokenów.
    # Pakiet `sageattention` 1.0.6 (PyPI, pure-triton, Ampere sm86) eksportuje tylko
    # generyczne `sageattn`, więc używamy backendu "sage". Warianty _triton/_cuda
    # wymagają sageattention>=2.x (kompilacja CUDA) — aliasujemy je też na "sage".
    "sage": "sage",
    "sage_fp16_triton": "sage",
    "sage_fp16_cuda": "sage",
}


_SAGE_PATCHED = False


def _enable_sage_attention() -> bool:
    """Włącza SageAttention v1 (1.0.6) w dispatcherze diffusers, omijając bramkę
    wersji (diffusers wymaga >=2.1.1, lecz 1.0.6 ma kompatybilne `sageattn` z
    **kwargs — pochłania nieobsługiwane `return_lse`). Idempotentne."""
    global _SAGE_PATCHED
    if _SAGE_PATCHED:
        return True
    try:
        import sageattention
        from diffusers.models import attention_dispatch as ad
        ad.sageattn = sageattention.sageattn
        ad._CAN_USE_SAGE_ATTN = True
        _SAGE_PATCHED = True
        print("[wan] SageAttention włączone",
              flush=True)
        return True
    except Exception as exc:  # noqa: BLE001
        print(f"[wan] SageAttention niedostępne ({exc}) — fallback na cudnn.",
              flush=True)
        return False


# ──────────────────────────────────────────────────────────────────────────────
# Attention backend (diffusers ma własny dispatcher — ignoruje torch.sdpa_kernel)
# ──────────────────────────────────────────────────────────────────────────────
@contextmanager
def _attention_backend(backend_name: str):
    from diffusers.models.attention_dispatch import attention_backend
    be = _DIFFUSERS_BACKEND.get(backend_name, "_native_cudnn")
    if be == "sage" and not _enable_sage_attention():
        be = "_native_cudnn"  # sage niedostępne — bezpieczny fallback
    with attention_backend(be):
        yield


# ──────────────────────────────────────────────────────────────────────────────
# Bloki "lean" — bez upcastów rezydualnych do fp32
# ──────────────────────────────────────────────────────────────────────────────
def _lean_block_forward(self, hidden_states, encoder_hidden_states, temb, rotary_emb):
    dt = hidden_states.dtype
    if temb.ndim == 4:  # wan2.2 ti2v
        mods = (self.scale_shift_table.unsqueeze(0) + temb.float()).chunk(6, dim=2)
        (shift_msa, scale_msa, gate_msa,
         c_shift_msa, c_scale_msa, c_gate_msa) = [m.squeeze(2).to(dt) for m in mods]
    else:  # wan2.1 / wan2.2 14B
        mods = (self.scale_shift_table + temb.float()).chunk(6, dim=1)
        (shift_msa, scale_msa, gate_msa,
         c_shift_msa, c_scale_msa, c_gate_msa) = [m.to(dt) for m in mods]

    norm_h = self.norm1(hidden_states) * (1 + scale_msa) + shift_msa
    hidden_states = hidden_states + self.attn1(norm_h, None, None, rotary_emb) * gate_msa

    norm_h = self.norm2(hidden_states)
    hidden_states = hidden_states + self.attn2(norm_h, encoder_hidden_states, None, None)

    norm_h = self.norm3(hidden_states) * (1 + c_scale_msa) + c_shift_msa
    hidden_states = hidden_states + self.ffn(norm_h) * c_gate_msa
    return hidden_states


def _apply_lean_blocks() -> None:
    from diffusers.models.transformers.transformer_wan import WanTransformerBlock
    WanTransformerBlock.forward = _lean_block_forward


# ──────────────────────────────────────────────────────────────────────────────
# VAE moze stac na innej karcie niz pipeline
# ──────────────────────────────────────────────────────────────────────────────
class _VaeShim:
    """Przenosi wejście encode na kartę VAE i odsyła dystrybucję latentów na
    kartę pipeline'u. Dekodowanie omijamy (output_type='latent' + _decode_latents)."""

    def __init__(self, vae, home_device: str):
        object.__setattr__(self, "_vae", vae)
        object.__setattr__(self, "_home", torch.device(home_device))
        object.__setattr__(self, "_dev", next(vae.parameters()).device)

    def encode(self, x, return_dict: bool = True):
        from diffusers.models.autoencoders.vae import DiagonalGaussianDistribution
        from diffusers.models.modeling_outputs import AutoencoderKLOutput
        out = self._vae.encode(x.to(self._dev, self._vae.dtype), return_dict=True)
        params = out.latent_dist.parameters.to(self._home)
        dist = DiagonalGaussianDistribution(params)
        if return_dict:
            return AutoencoderKLOutput(latent_dist=dist)
        return (dist,)

    def __getattr__(self, name):
        return getattr(object.__getattribute__(self, "_vae"), name)



# ──────────────────────────────────────────────────────────────────────────────
# Kodowanie opisow (umT5) - jeden raz na wszystkie sceny
# ──────────────────────────────────────────────────────────────────────────────
def zakoduj(teksty: list[str], umt5_path: str, device: str) -> list[torch.Tensor]:
    """Kazdy tekst -> tensor [1, 512, 4096] na CPU (przyciety do tokenow, reszta zera). Model jest potem zwalniany."""
    with tempfile.TemporaryDirectory(prefix="umt5_") as tmp:
        tokenizer = extract_tokenizer(umt5_path, tmp)
    model = build_umt5(umt5_path, device)
    wynik = []
    for tekst in teksty:
        wej = tokenizer(tekst, padding="max_length", truncation=True, max_length=MAX_LEN, return_tensors="pt",
                        add_special_tokens=True, return_attention_mask=True)
        ids, maska = wej.input_ids.to(device), wej.attention_mask.to(device)
        with torch.no_grad():
            ukryte = model(ids, maska).last_hidden_state
        n = int(maska.sum())
        zera = torch.zeros(1, MAX_LEN - n, ukryte.shape[-1], dtype=ukryte.dtype, device=device)
        wynik.append(torch.cat([ukryte[:, :n], zera], dim=1).cpu())
    del model, tokenizer
    zwolnij_pamiec()
    return wynik


# ──────────────────────────────────────────────────────────────────────────────
# Pipeline
# ──────────────────────────────────────────────────────────────────────────────
def build_pipeline(vg: dict):
    from diffusers import FlowMatchEulerDiscreteScheduler, WanImageToVideoPipeline

    if vg["lean_blocks"]:
        _apply_lean_blocks()
    slot_dev, vae_dev = vg["expert_slot_device"], vg["vae_device"]

    # LOW najpierw (konwersja na karcie, potem RAM), HIGH zostaje na karcie - nigdy obaj naraz w VRAM
    print(f"[wan] ekspert LOW-NOISE -> RAM (konwersja na {slot_dev})", flush=True)
    t_low = build_wan_expert(vg["low_noise_path"], "cpu", convert_device=slot_dev)
    print(f"[wan] ekspert HIGH-NOISE -> {slot_dev}", flush=True)
    t_high = build_wan_expert(vg["high_noise_path"], slot_dev)
    vae = build_wan_vae(vg["vae_path"], vae_dev)
    vae.enable_tiling()

    prog = float(vg["cache_threshold"])
    if prog > 0.0:
        from diffusers import FirstBlockCacheConfig
        t_high.enable_cache(FirstBlockCacheConfig(threshold=prog))
        t_low.enable_cache(FirstBlockCacheConfig(threshold=prog))

    pipe = WanImageToVideoPipeline(
        tokenizer=None, text_encoder=None, vae=vae,
        scheduler=FlowMatchEulerDiscreteScheduler(shift=float(vg["flow_shift"])),
        transformer=t_high, transformer_2=t_low, boundary_ratio=float(vg["boundary_ratio"]),
    )
    slot = GpuSlot(slot_dev)
    high_proxy = SwapProxy(t_high, slot)
    pipe.transformer = high_proxy
    pipe.transformer_2 = SwapProxy(t_low, slot)
    slot.owner = high_proxy              # HIGH juz jest na karcie
    pipe.vae = _VaeShim(vae, slot_dev)
    return pipe


@torch.no_grad()
def _decode_latents(pipe, latents: torch.Tensor) -> list:
    vae = pipe.vae
    dev = next(vae.parameters()).device
    lat = latents.to(dev, vae.dtype)
    z = vae.config.z_dim
    mean = torch.tensor(vae.config.latents_mean, device=dev,
                        dtype=lat.dtype).view(1, z, 1, 1, 1)
    inv_std = 1.0 / torch.tensor(vae.config.latents_std, device=dev,
                                 dtype=lat.dtype).view(1, z, 1, 1, 1)
    lat = lat / inv_std + mean
    video = vae.decode(lat, return_dict=False)[0]
    frames = pipe.video_processor.postprocess_video(video, output_type="pil")[0]
    del lat, video
    torch.cuda.empty_cache()
    return frames


def snap_frames(n: int) -> int:
    """Przyciąga do siatki 4k+1 wymaganej przez VAE (17, 33, 49, 65, 81...)."""
    return max(5, round((n - 1) / 4) * 4 + 1)


def last_frame(mp4_path: str | Path):
    import imageio.v3 as iio
    from PIL import Image
    frames = iio.imread(str(mp4_path), plugin="pyav")
    return Image.fromarray(frames[-1])


def _write_video(frames, out_path: Path, fps: int) -> None:
    """Zapis klatek do mp4 pewny i GLOSNY.

    export_to_video (diffusers) potrafi wrocic bez wyjatku, a pliku na dysku
    NIE MA — folder powstaje, ale ffmpeg wewnatrz cicho zawodzi. Piszemy
    wiec bezposrednio przez imageio-ffmpeg (ten sam backend, ale z jawna
    kontrola bledow), sprawdzamy, ze plik faktycznie powstal i nie jest
    pusty, a przy braku rzucamy prawdziwy wyjatek zamiast logowac
    'zapisano' nad pustka. frames to lista obrazow PIL (output_type='pil').
    """
    import numpy as np
    import imageio.v2 as imageio

    arrays = [np.asarray(f) for f in frames]
    writer = imageio.get_writer(
        str(out_path), fps=int(fps), codec="libx264",
        format="ffmpeg", macro_block_size=1, pixelformat="yuv420p",
    )
    try:
        for arr in arrays:
            writer.append_data(arr)
    finally:
        writer.close()

    if not out_path.is_file() or out_path.stat().st_size == 0:
        raise RuntimeError(
            f"ZAPIS WIDEO NIEUDANY: po zapisie pliku nie ma albo jest pusty: "
            f"{out_path}. Najczestsza przyczyna to brak dzialajacego ffmpeg — "
            f"zainstaluj: pip install imageio-ffmpeg"
        )


@torch.no_grad()
def generate_fragment(pipe, init_image, embed: torch.Tensor, num_frames: int, neg: torch.Tensor | None, vg: dict,
                      seed: int, out_path: Path) -> Path:
    """Jeden fragment (do 81 klatek) -> mp4 bez dzwieku."""
    slot_dev = vg["expert_slot_device"]
    embeds = embed.to(slot_dev, torch.bfloat16)
    neg_dev = neg.to(slot_dev, torch.bfloat16) if neg is not None else None
    gen = torch.Generator(slot_dev).manual_seed(seed)
    torch.cuda.empty_cache()
    # fragmenty maja rozna liczbe klatek - zalegly stan cache o innym ksztalcie wywalilby krok 0
    if float(vg["cache_threshold"]) > 0.0:
        for tf in (pipe.transformer, pipe.transformer_2):
            if getattr(tf, "is_cache_enabled", False):
                tf._reset_stateful_cache()
    # triton (sage) uruchamia kernele na BIEZACEJ karcie - stad jawny kontekst
    with torch.cuda.device(slot_dev), _attention_backend(vg["attention_backend"]):
        wynik = pipe(image=init_image, prompt_embeds=embeds, negative_prompt_embeds=neg_dev,
                     width=int(vg["width"]), height=int(vg["height"]), num_frames=num_frames,
                     num_inference_steps=int(vg["steps"]), guidance_scale=float(vg["guidance"]),
                     generator=gen, output_type="latent")
    klatki = _decode_latents(pipe, wynik.frames)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    _write_video(klatki, out_path, int(vg["fps"]))
    return out_path
