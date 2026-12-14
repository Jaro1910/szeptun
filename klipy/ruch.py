"""
klipy/ruch.py - zakladka Ruch: VLM oglada GOTOWY keyframe i dopiero wtedy pisze ruch.

    venv/bin/python -m klipy.ruch <nazwa> [--tylko s001,s005] [--wszystkie]

typ "scena"   -> prompt ruchu dla Wan 2.2 i2v (zasady ruchu z songviz: tylko ruch, kotwiczenie sztywnych obiektow)
typ "spiewak" -> prompt sceny dla Wan 2.2 S2V (usta/spiew steruje AUDIO - tekst nigdy nie opisuje ust)
Model: vlm_model z ustawien (domyslnie qwen3-vl:32b przez Ollama).
"""
import argparse
import sys

from klipy.wspolne import do_zrobienia, nowy_wynik, reczny, ustaw_tekst, katalog, log, mmss, model_json, wczytaj_sceny, wczytaj_ustawienia, zapisz_sceny

SYSTEM_RUCH = """You are a cinematographer specifying camera and subject MOTION for the Wan 2.2 image-to-video model.
The attached keyframe image already exists and defines WHAT is in the scene. LOOK AT THE IMAGE CAREFULLY and
describe ONLY HOW it moves over the next few seconds.

=== CRITICAL RULES (learned from hundreds of iterations) ===
1. DESCRIBE ONLY MOTION, NEVER RE-DESCRIBE CONTENT. Camera movement (slow dolly in, push-in, pan, rising crane,
   tracking) and the motion of elements you actually SEE in the image (mist drifting, smoke rising, fire
   flickering, people walking, hair and cloth swaying, water flowing).
2. KEYFRAME = START STATE, MOTION = THE TRANSITION. Prefer simple continuous motion; for hard physics (falling,
   toppling, shattering) animate what follows, not the impact.
3. ANCHOR RIGID OBJECTS against morphing: for statues, furniture, vehicles, weapons, buildings or detailed
   solid props add a sentence such as "The solid surfaces remain completely static, rigid and unchanging
   throughout."
4. ONLY ELEMENTS VISIBLE IN THE IMAGE move. Fire only flickers where the image shows fire.
5. Camera moving through space is safe; complex human action and extreme close-up faces are risky - keep faces
   to a slow push-in and a small expression change.
6. MATCH THE ENERGY of the music moment: violent chorus = fast aggressive motion, mournful verse = slow drift.
7. Positive descriptions only, never negation.

=== OUTPUT ===
JSON field "prompt_ruch": one English motion prompt of 25-60 words: camera movement + element motion +
(anchor sentence if rigid objects are present) + pacing."""

SYSTEM_SPIEWAK = """You write scene-description prompts for an audio-driven singing video model (Wan2.2-S2V). The model
reads the ACTUAL SINGING AUDIO to animate the mouth and singing itself - your text NEVER mentions the mouth,
lips, jaw, singing words or lyrics. Describing or restricting mouth movement fights the audio-driven engine.

LOOK AT THE ATTACHED KEYFRAME: it defines the singer(s), clothing, pose and location; preserve that identity and
composition. Describe a living performance of everything EXCEPT the mouth, matched to the energy of the music:
breathing and chest movement, head and shoulder motion, eyes and brows carrying the emotion of the line, hair
and clothing responding; for intense metal or folk passages a stronger head movement and tension in the neck
and shoulders, for quiet passages calm and restrained. Hands stay low and mostly still (the model renders moving
hands badly). Then describe environmental motion already visible in the image (flames, smoke, embers, mist,
wind in hair and fabric, shifting light). One smooth, readable camera move (slow push-in, gentle orbit, slow
dolly). Positive descriptions only, no cuts, no new objects.

JSON field "prompt_ruch": 60-130 English words describing one continuous take."""

SCHEMAT = {"type": "object", "properties": {"prompt_ruch": {"type": "string"}}, "required": ["prompt_ruch"]}


def main() -> int:
    a = argparse.ArgumentParser()
    a.add_argument("nazwa")
    a.add_argument("--tylko", default="")
    a.add_argument("--wszystkie", action="store_true")
    a.add_argument("--niezaakceptowane", action="store_true")
    a.add_argument("--nadpisz", action="store_true", help="z --tylko: takze opisy poprawione recznie")
    A = a.parse_args()
    ust = wczytaj_ustawienia()
    dane = wczytaj_sceny(A.nazwa)
    kat = katalog(A.nazwa)
    tylko = {x.strip() for x in A.tylko.split(",") if x.strip()}
    sceny = do_zrobienia(dane["sceny"], "ruch", tylko, A.niezaakceptowane, A.wszystkie)
    # model pisze tylko brakujacy opis; istniejacy przepisuje wylacznie dla scen wskazanych (--tylko), recznego nie rusza
    zostaja = [s for s in sceny if s.get("prompt_ruch") and not A.nadpisz and (reczny(s, "prompt_ruch") or not tylko)]
    if zostaja:
        log(f"opis ruchu zostaje bez zmian ({len(zostaja)}): " + ", ".join(
            s["id"] + (" reczny" if reczny(s, "prompt_ruch") else "") for s in zostaja))
        sceny = [s for s in sceny if s not in zostaja]
    if not sceny:
        log("nic do napisania")
        return 0
    log(f"ruch: {len(sceny)} scen, VLM " + ("Strata" if ust.get("vlm_silnik") == "strata" else ust["vlm_model"]))
    for n, s in enumerate(sceny, 1):
        kto = {"M": "a man sings", "K": "a woman sings", "duet": "a man and a woman sing together"}.get(s["glos"], "")
        user = (f"SONG THEME: {dane.get('temat') or '-'}\n"
                f"MOMENT [{mmss(s['start'])}-{mmss(s['koniec'])}, {s['dlugosc']:.1f} s]: "
                f"{s['tekst'] or '(instrumental)'}{'  (' + kto + ')' if kto else ''}\n"
                f"KEYFRAME PROMPT (for reference): {s['prompt']}\n\nLook at the image and write the prompt now.")
        system = SYSTEM_SPIEWAK if s.get("typ") == "spiewak" else SYSTEM_RUCH
        log(f"[{n}/{len(sceny)}] {s['id']} ({s['typ']}) oglada {s['keyframe']}…")
        try:
            r = model_json("vlm", system, user, SCHEMAT, obraz=kat / s["keyframe"], temperatura=0.5)
        except Exception as e:
            log(f"   {s['id']}: nie wyszlo ({e})")
            if "nie dziala" in str(e):
                return 1
            continue
        ustaw_tekst(s, "prompt_ruch", r["prompt_ruch"], recznie=False)
        nowy_wynik(s, "ruch")
        zapisz_sceny(A.nazwa, dane)
        log(f"   -> {s['prompt_ruch'][:120]}…")
    log("gotowe")
    return 0


if __name__ == "__main__":
    sys.exit(main())
