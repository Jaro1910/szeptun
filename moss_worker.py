#!/usr/bin/env python3
"""Proces MOSS-SoundEffect (srodowisko z config.MOSS_PYTHON). Uruchamia go core/worker_gpu.py przez modes/fx.py.
stdin: linia JSON = jeden efekt; stdout: linia JSON z wynikiem. Logi ida na stderr."""
import json
import os
import sys

proto = os.fdopen(os.dup(1), "w", buffering=1)
os.dup2(2, 1)                      # biblioteki pisza na stdout - nie moga zasmiecic protokolu


def blad(e):
    if type(e).__name__ == "OutOfMemoryError":
        return ("Za mało wolnej pamięci na wybranej karcie (MOSS potrzebuje ok. 15 GB) — zwolnij ją "
                "(np. KLIPY → Zwolnij karty zamyka ACE-Step) albo wybierz inną kartę")
    return f"{type(e).__name__}: {e}"


def main():
    import soundfile as sf
    import torch
    from moss_soundeffect_v2 import MossSoundEffectPipeline
    try:
        p = MossSoundEffectPipeline.from_pretrained(sys.argv[1], torch_dtype=torch.bfloat16, device="cuda")
    except Exception as e:
        proto.write(json.dumps({"blad": blad(e)}) + "\n")
        return
    proto.write(json.dumps({"gotowy": True, "sr": p.sample_rate}) + "\n")
    for linia in sys.stdin:
        z = json.loads(linia)
        try:
            # pelny latent 30 s (bez max_inference_seconds) - skrocony daje wyraznie gorszy dzwiek
            a = p(prompt=z["prompt"], negative_prompt=z["negative"], seconds=z["sekundy"],
                  num_inference_steps=z["kroki"], cfg_scale=z["cfg"], sigma_shift=z["sigma_shift"], seed=z["seed"])
            sf.write(z["out"], a[0].float().cpu().numpy().T, p.sample_rate, subtype="FLOAT")
            odp = {"ok": True}
        except Exception as e:
            odp = {"ok": False, "blad": blad(e)}
        torch.cuda.empty_cache()
        proto.write(json.dumps(odp) + "\n")


main()
