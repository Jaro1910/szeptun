"""
klipy/pm_i2v.py - Wan 2.2 i2v: opisy ruchu (umT5) + klipy wszystkich podanych scen. Uruchamiane interpreterem venv_wan
z katalogu programu:
    venv_wan/bin/python -u -m klipy.pm_i2v <zadania.json>
zadania.json: [{"id", "keyframe", "prompt", "dlugosc", "seed", "wyjscie"}, ...]
Scena dluzsza niz ~5 s (81 klatek) = kilka fragmentow: pierwszy od keyframe'a, kolejne od ostatniej klatki
poprzedniego; fragmenty sklejane ffmpeg w jeden klip sceny.
"""
import json
import math
import os
import subprocess
import sys
import tempfile
from pathlib import Path

os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "max_split_size_mb:128")

from klipy.wan_ustawienia import FPS, I2V, I2V_KARTY, SZER, WYS  # noqa: E402

os.environ["CUDA_VISIBLE_DEVICES"] = ",".join(I2V_KARTY)      # przed importem torcha; dalej karty maja numery 0 (i 1)

import torch  # noqa: E402
from PIL import Image  # noqa: E402

from klipy.wan_silnik import (MAX_FRAMES_PER_SEGMENT, build_pipeline, generate_fragment, last_frame,  # noqa: E402
                              snap_frames, z_dopiskiem, zakoduj)


def main() -> int:
    zadania = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))
    if not zadania:
        return 0
    if not torch.cuda.is_available():
        print("[i2v] BLAD: torch nie widzi karty NVIDIA (sterownik / WAN_GPU w .env)", flush=True)
        return 1
    vg = {**I2V, "expert_slot_device": "cuda:0", "vae_device": f"cuda:{torch.cuda.device_count() - 1}"}
    karty = ", ".join(torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count()))
    print(f"[i2v] Wan 2.2 i2v {SZER}x{WYS}@{FPS}, kroki {vg['steps']}, guidance {vg['guidance']}, scen {len(zadania)}, "
          f"karty: {karty}", flush=True)

    print(f"[i2v] umT5: koduje {len(zadania)} opisow ruchu...", flush=True)
    z_negatywem = float(vg["guidance"]) > 1.0
    tensory = zakoduj([z_dopiskiem(z["prompt"]) for z in zadania] + ([vg["negative_prompt"]] if z_negatywem else []),
                      vg["umt5_path"], "cuda:0")
    neg = tensory.pop() if z_negatywem else None

    pipe = build_pipeline(vg)
    for n, (z, embed) in enumerate(zip(zadania, tensory), 1):
        klatki = max(17, math.ceil(z["dlugosc"] * FPS) + 1)
        czesci = max(1, math.ceil(klatki / MAX_FRAMES_PER_SEGMENT))
        na_czesc = min(MAX_FRAMES_PER_SEGMENT, snap_frames(math.ceil(klatki / czesci)))
        print(f"[i2v] [{n}/{len(zadania)}] {z['id']}: {z['dlugosc']:.1f} s -> {czesci} x {na_czesc} klatek", flush=True)
        obraz = Image.open(z["keyframe"]).convert("RGB").resize((SZER, WYS), Image.LANCZOS)
        wyj = Path(z["wyjscie"])
        wyj.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(prefix="i2v_") as tmp:
            frag = []
            for k in range(czesci):
                f = Path(tmp) / f"{k:02d}.mp4"
                generate_fragment(pipe, obraz, embed, na_czesc, neg, vg, int(z["seed"]) + k, f)
                frag.append(f)
                if k + 1 < czesci:
                    obraz = last_frame(f)
            if len(frag) == 1:
                wyj.write_bytes(frag[0].read_bytes())
            else:
                lista = Path(tmp) / "lista.txt"
                lista.write_text("".join(f"file '{f}'\n" for f in frag))
                subprocess.run(["ffmpeg", "-v", "error", "-y", "-f", "concat", "-safe", "0", "-i", str(lista),
                                "-vf", f"fps={FPS},setpts=N/({FPS}*TB)", "-c:v", "libx264", "-crf", "16",
                                "-pix_fmt", "yuv420p", str(wyj)], check=True)
        print(f"[i2v]   zapisano {wyj.name}", flush=True)
        print(f"@@GOTOWE {z['id']}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
