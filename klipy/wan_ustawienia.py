"""Parametry Wan 2.2 (i2v i S2V) - sprawdzone na sugerowanych modelach. Pliki modeli i karty: config.py / .env."""
from config import COMFY_DIR, COMFY_OUTPUT, COMFY_URL, WAN_GPU, WAN_HIGH, WAN_LOW, WAN_UMT5, WAN_VAE, WAN_VAE_GPU

SZER, WYS, FPS = 832, 480, 16

NEGATYW_I2V = (
    "3d render, cgi, video game, unreal engine, octane render, blender, plastic skin, waxy skin, smooth "
    "plastic texture, rendered, videogame graphics, cartoon, anime, illustration, painting, artificial, "
    "fake looking, overprocessed, oversharpened, morphing, morphing object, warping, melting, "
    "transforming, shapeshifting, growing tentacles, sprouting limbs, object deformation, shape "
    "distortion, spontaneous fire, random flames, self-igniting, objects catching fire, surface bubbling, "
    "surface rippling, face morphing, feature drift, identity drift, oversaturated, overexposed, low "
    "quality, worst quality, blurry, distorted, deformed, disfigured, bad anatomy, extra limbs, jpeg "
    "artifacts, text, watermark, flickering, jittery motion, frame jumps, background jitter, horizon "
    "bend, sci-fi effects, futuristic glow, neon outline, neon glow, holographic, hologram, energy aura, "
    "glowing particles, light particles, lens flare, laser, plasma effect, digital glitch, scan lines, "
    "chromatic aberration, bloom effect, light trails, magic effect, supernatural glow, vfx overlay, "
    "force field, energy field, portal, teleportation, time warp, electric arcs, sparks, glowing runes, "
    "sci-fi hud, futuristic interface, cybernetic implants, glowing eyes, floating objects, levitation, "
    "particle effects, deformed hands, mutated hands, malformed hands, bad hands, distorted fingers, "
    "extra fingers, fused fingers, missing fingers, too many fingers, twisted fingers, long fingers, "
    "broken fingers, mangled hands, exaggerated hand gestures, wild hand gestures, flailing arms, erratic "
    "hand movement, waving hands, gesticulating wildly, hands clipping through body, hands clipping "
    "through face"
)

I2V = {
    "width": SZER, "height": WYS, "fps": FPS,
    "steps": 25, "guidance": 1.5, "flow_shift": 5.0, "boundary_ratio": 0.9,
    "cache_threshold": 0.15,            # FirstBlockCache; 0 = wylaczony (wolniej)
    "attention_backend": "sage",        # sage | cudnn | efficient | flash | math; brak sageattention = cudnn
    "lean_blocks": True,
    "negative_prompt": NEGATYW_I2V,     # dziala tylko przy guidance > 1
    "high_noise_path": str(WAN_HIGH), "low_noise_path": str(WAN_LOW),
    "vae_path": str(WAN_VAE), "umt5_path": str(WAN_UMT5),
}
# numery kart z nvidia-smi; proces Wan widzi tylko je (CUDA_VISIBLE_DEVICES), w tej kolejnosci
I2V_KARTY = list(dict.fromkeys([WAN_GPU, WAN_VAE_GPU]))

NEGATYW_S2V = (
    "色调艳丽，过曝，静态，细节模糊不清，字幕，风格，作品，画作，画面，静止，"
    "整体发灰，最差质量，低质量，JPEG压缩残留，丑陋的，残缺的，多余的手指，"
    "画得不好的手部，画得不好的脸部，畸形的，毁容的，形态畸形的肢体，手指融合，"
    "静止不动的画面，杂乱的背景，三条腿，背景人很多，倒着走"
    # Dopisane po realnym tescie: bez tego S2V przesadza z mimika —
    # zbyt szeroko otwierane usta, wytrzeszczone oczy, nienaturalne
    # mruganie. Terminy po angielsku dzialaja obok chinskich (umT5 jest
    # wielojezyczny), wiec nie tlumaczymy calej listy.
    "，exaggerated facial expression, over-articulated mouth, wide open mouth, "
    "gaping mouth, bulging eyes, wide staring eyes, excessive blinking, "
    "rapid eye movement, grimacing, contorted face, puffed cheeks, "
    "theatrical expression, overacting"
)

S2V = {
    "comfy_url": COMFY_URL, "comfy_input_dir": str(COMFY_DIR / "input"), "comfy_output_dir": str(COMFY_OUTPUT),
    "width": SZER, "height": WYS, "steps": 20, "cfg": 3.0, "sampler_name": "uni_pc", "scheduler": "simple",
    "easycache_threshold": 0.025, "easycache_start_percent": 0.2, "easycache_end_percent": 0.6,
    "clip_device": "cpu",
    # nazwy plikow; podkatalog, w ktorym widzi je ComfyUI, jest dopasowywany automatycznie
    "diffusion_model": "wan2.2_s2v_14B_fp8_scaled.safetensors", "clip_model": "umt5_xxl_fp16.safetensors",
    "vae_model": "wan_2.1_vae.safetensors", "audio_encoder": "wav2vec2_large_english_fp16.safetensors",
    "negative_prompt": NEGATYW_S2V,
    "prompt_suffix": " Restrained, understated performance with subtle natural facial expression and relaxed "
                     "features; calm and composed throughout.",
}
