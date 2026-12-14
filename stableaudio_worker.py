#!/usr/bin/env python3
"""Proces Stable Audio 3 (srodowisko z config.SA3_PYTHON). Uruchamia go core/worker_gpu.py przez modes/fx.py.
argv: katalog modelu (medium / small-sfx). stdin: linia JSON = jeden efekt; stdout: linia JSON z wynikiem."""
import json
import os
import sys
import tempfile

proto = os.fdopen(os.dup(1), "w", buffering=1)
os.dup2(2, 1)                      # biblioteki pisza na stdout - nie moga zasmiecic protokolu


def blad(e):
    if type(e).__name__ == "OutOfMemoryError":
        return "Za mało wolnej pamięci na wybranej karcie — zwolnij ją (np. KLIPY → Zwolnij karty) albo wybierz inną"
    return f"{type(e).__name__}: {e}"


def main():
    import soundfile as sf
    import stable_audio_3.model as M
    import torch
    katalog = sys.argv[1].rstrip("/")
    nazwa = os.path.basename(katalog)

    class Lokalny:                 # wagi i enkoder tekstu z katalogu, bez pobierania
        def resolve(self):
            c = json.load(open(f"{katalog}/model_config.json"))
            for k in c["model"]["conditioning"]["configs"]:
                if "repo_id" in k["config"]:
                    k["config"]["repo_id"] = katalog
            with tempfile.NamedTemporaryFile("w", suffix=".json", prefix="sa3_", delete=False) as f:
                json.dump(c, f)
            self.tmp = f.name
            return f.name, f"{katalog}/model.safetensors"
    try:
        M.all_models[nazwa] = lok = Lokalny()
        # polowkowa precyzja jeszcze na CPU: pelne wagi (Medium 9,2 GB) na karcie nie mieszcza sie na 12 GB
        m = M.StableAudioModel.from_pretrained(nazwa, device="cpu")
        m.model.to("cuda")
        m.device = "cuda"
        torch.cuda.empty_cache()
        os.unlink(lok.tmp)
    except Exception as e:
        proto.write(json.dumps({"blad": blad(e)}) + "\n")
        return
    sr = m.model_config["sample_rate"]
    proto.write(json.dumps({"gotowy": True, "sr": sr}) + "\n")
    for linia in sys.stdin:
        z = json.loads(linia)
        try:
            # znacznik z danych treningowych - bez niego model czesciej robi muzyke niz efekt
            prompt = z["prompt"] if "tracktype" in z["prompt"].lower() else "TrackType: SFX, " + z["prompt"]
            a = m.generate(prompt=prompt, duration=z["sekundy"], steps=z["kroki"], seed=z["seed"])
            sf.write(z["out"], a[0].float().cpu().numpy().T, sr, subtype="FLOAT")
            odp = {"ok": True}
        except Exception as e:
            odp = {"ok": False, "blad": blad(e)}
        torch.cuda.empty_cache()
        proto.write(json.dumps(odp) + "\n")


main()
