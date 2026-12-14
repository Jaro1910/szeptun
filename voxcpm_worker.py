#!/usr/bin/env python3
"""Proces VoxCPM2 (srodowisko z config.VOXCPM_PYTHON). Uruchamia go modes/voxcpm.py.
stdin: linia JSON = jedno zdanie do wygenerowania; stdout: linia JSON z wynikiem. Logi ida na stderr."""
import json
import os
import sys

proto = os.fdopen(os.dup(1), "w", buffering=1)
os.dup2(2, 1)                      # biblioteki pisza na stdout - nie moga zasmiecic protokolu


def main():
    import numpy as np
    import soundfile as sf
    import torch
    from voxcpm import VoxCPM
    model = VoxCPM.from_pretrained(sys.argv[1], load_denoiser=False)
    sr = model.tts_model.sample_rate
    proto.write(json.dumps({"gotowy": True, "sr": sr}) + "\n")
    for linia in sys.stdin:
        z = json.loads(linia)
        try:
            torch.manual_seed(z["seed"])
            w = model.generate(text=z["text"], cfg_value=z["cfg"], inference_timesteps=z["kroki"], **z["probka"])
            sf.write(z["out"], np.asarray(w, dtype=np.float32).squeeze(), sr, subtype="FLOAT")
            odp = {"ok": True}
        except Exception as e:
            odp = {"ok": False, "blad": f"{type(e).__name__}: {e}"}
        torch.cuda.empty_cache()
        proto.write(json.dumps(odp) + "\n")


main()
