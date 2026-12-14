"""
klipy/pm_s2v.py - Wan 2.2 S2V (spiewajaca postac sterowana wokalem) przez API ComfyUI.
Uruchamiane z katalogu programu:
    venv/bin/python -u -m klipy.pm_s2v <zadania.json>
zadania.json: [{"id", "keyframe", "audio" (wav z wokalem sceny), "prompt", "seed", "wyjscie"}, ...]
ComfyUI musi dzialac (COMFY_URL). Nazwy modeli dopasowywane do tego, co ComfyUI faktycznie widzi.
"""
import json
import sys
from pathlib import Path

import requests

from klipy.s2v_graf import (_move_comfy_output, _queue_prompt, _stage_file_for_comfy, _wait_for_result,
                            build_s2v_prompt, get_audio_duration_seconds)
from klipy.wan_ustawienia import S2V, SZER, WYS


def dopasuj(url: str, folder: str, nazwa: str) -> str:
    """Nazwa pliku modelu tak, jak widzi go ComfyUI (np. z podkatalogiem split_files/...)."""
    try:
        lista = requests.get(f"{url}/models/{folder}", timeout=20).json()
    except Exception:
        return nazwa
    if nazwa in lista:
        return nazwa
    koncowka = Path(nazwa.replace("\\", "/")).name
    znaleziony = next((m for m in lista if Path(m.replace("\\", "/")).name == koncowka), None)
    if znaleziony is None:
        raise FileNotFoundError(f"ComfyUI nie widzi pliku {koncowka} w models/{folder} - patrz README, sekcja Modele")
    return znaleziony


def losuj_seedy(graf: dict, seed: int) -> int:
    """Graf ma seedy na stale - kazde uruchomienie dostaje wlasne (kolejne probkowania: seed, seed+1...)."""
    n = 0
    for k in sorted(graf):
        wej = graf[k].get("inputs", {})
        if "seed" in wej and not isinstance(wej["seed"], list):
            wej["seed"] = seed + n
            n += 1
    return n


def main() -> int:
    zadania = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))
    if not zadania:
        return 0
    s2v = dict(S2V)
    url = s2v["comfy_url"]
    try:
        requests.get(f"{url}/system_stats", timeout=10).raise_for_status()
    except Exception:
        print(f"[s2v] BLAD: ComfyUI nie dziala ({url}) - kliknij 'Uruchom ComfyUI' w zakladce Klipy", flush=True)
        return 1
    try:
        for folder, klucz in (("diffusion_models", "diffusion_model"), ("audio_encoders", "audio_encoder"),
                              ("vae", "vae_model"), ("text_encoders", "clip_model")):
            s2v[klucz] = dopasuj(url, folder, s2v[klucz])
    except FileNotFoundError as e:
        print(f"[s2v] BLAD: {e}", flush=True)
        return 1
    print(f"[s2v] Wan 2.2 S2V {SZER}x{WYS}, kroki {s2v['steps']}, cfg {s2v['cfg']}, model {s2v['diffusion_model']}, "
          f"audio {s2v['audio_encoder']}, scen {len(zadania)}", flush=True)
    for n, z in enumerate(zadania, 1):
        tag = f"szeptun_{z['id']}"
        dl = get_audio_duration_seconds(Path(z["audio"]))
        obraz = _stage_file_for_comfy(Path(s2v["comfy_input_dir"]), Path(z["keyframe"]), tag)
        audio = _stage_file_for_comfy(Path(s2v["comfy_input_dir"]), Path(z["audio"]), tag)
        try:
            graf, chunki = build_s2v_prompt(obraz.name, audio.name, dl, z["prompt"], s2v, tag)
            losuj_seedy(graf, int(z["seed"]))
            print(f"[s2v] [{n}/{len(zadania)}] {z['id']}: {dl:.1f} s -> {chunki} chunk(i)", flush=True)
            pid = _queue_prompt(url, graf)
            wyniki = _wait_for_result(url, pid, "[s2v]", timeout_s=None)
            Path(z["wyjscie"]).parent.mkdir(parents=True, exist_ok=True)
            _move_comfy_output(Path(s2v["comfy_output_dir"]), wyniki, Path(z["wyjscie"]))
        except Exception as e:
            print(f"[s2v]   {z['id']}: nie wyszlo ({e})", flush=True)
            continue
        finally:
            obraz.unlink(missing_ok=True)
            audio.unlink(missing_ok=True)
        print(f"[s2v]   zapisano {Path(z['wyjscie']).name}", flush=True)
        print(f"@@GOTOWE {z['id']}", flush=True)
    try:
        requests.post(f"{url}/free", json={"unload_models": True, "free_memory": True}, timeout=30)
        print("[s2v] ComfyUI: modele zwolnione z kart", flush=True)
    except Exception:
        pass
    return 0


if __name__ == "__main__":
    sys.exit(main())
