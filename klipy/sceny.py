"""
klipy/sceny.py - zakladka Sceny: utwor + timestampy (z glosem M/K) -> sceny.json z kadrami od LLM.

    venv/bin/python -m klipy.sceny <nazwa_utworu> --temat "..." [--styl "..."] [--tylko id1,id2] [--bez-llm] [--od-nowa]

1. Podzial (bez LLM): os czasu od 0 do konca utworu bez dziur.
   - linia spiewu = scena [start linii, start nastepnej); linia dluzsza niz 10 s (dopasowanie doklejajace
     instrumental) jest przycinana, reszta idzie jako instrumental;
   - przerwy >= 1 s (intro, solo, outro) = sceny instrumentalne po max 5 s (kazda z wlasnym kadrem);
   - kto spiewa: z zakladki Timestampy (glos M / K / duet), NIE z tagow w tekscie.
2. LLM (Ollama), trzy kroki:
   a) obsada - staly wyglad spiewaka i spiewaczki dla calego klipu;
   b) SCENARIUSZ - LLM widzi CALY utwor (wszystkie sceny: czas, tekst, kto spiewa) i uklada spojna historie
      wizualna: dla kazdej sceny pomysl na ujecie. Domyslnie sceny tematyczne (to, o czym jest spiewane);
      zblizenie spiewaka ("spiewak", Wan S2V z audio) tylko tam, gdzie LLM uzna to za najmocniejszy obraz -
      bez zadnej kwoty. Warunek techniczny: spiewak tylko gdy w nagraniu naprawde ktos spiewa, z plcia z nagrania;
   c) KADR - dla kazdej sceny prompt obrazu wedlug scenariusza (zasady songviz).
Ponowny START wznawia (nie dzieli od nowa); --od-nowa = nowy podzial i nowy scenariusz.
"""
import argparse
import json
import sys

from klipy.wspolne import nowy_wynik, reczny, ustaw_tekst
from klipy.wspolne import (MAX_I2V, MAX_S2V, OUTPUT, czas_audio, log, mmss, model_json,
                           plik_scen, wczytaj_sceny, wczytaj_ustawienia, zapisz_sceny)

LINIA_MAX = 10.0      # dluzsze linie przycinane (reszta = instrumental)
PRZERWA_MIN = 1.0     # krotsze przerwy doklejane do poprzedniej sceny

SYSTEM_OBSADA = """You are the casting director of a music video. From the song theme, lyrics and style, define the
look of the on-screen singers so that every shot of the same singer looks like the same person.
Write each description as one dense English sentence of 25-45 words usable inside an image prompt: age, build,
face (hair, beard, eyes), clothing and props consistent with the song's world, era and culture. Positive
descriptions only. If a singer of that gender never sings, still describe one (it may be unused)."""

SCHEMAT_OBSADA = {"type": "object", "properties": {"spiewak_M": {"type": "string"}, "spiewak_K": {"type": "string"}},
                  "required": ["spiewak_M", "spiewak_K"]}

SYSTEM_SCENARIUSZ = """You are the director of a music video. You receive the WHOLE song as a numbered list of scenes
(time, lyric line or instrumental part, and WHO ACTUALLY SINGS it, detected from the recording: M = man,
K = woman, duet = both, - = instrumental) plus the theme. Write the shot list of the whole video.

For EVERY scene give:
- "typ": "scena" or "spiewak";
- "pomysl": one or two English sentences - what this shot shows.

HOW TO DIRECT:
- The video tells the STORY of the song: shots show what the lyrics are ABOUT - events, people, places,
  consequences - interpreting the meaning and metaphors, building one coherent visual narrative from the first
  to the last scene (recurring characters and places, escalation, climax, resolution). Instrumental scenes carry
  the story forward or set the mood.
- "spiewak" = a close performance shot of the singer singing (driven by the real vocal track). Use it ONLY where
  you, as the director, judge the performance itself to be the strongest image at that moment - it is a
  deliberate dramatic choice, not a quota. Many great videos use it rarely or for a single climax.
- A "spiewak" scene may only be chosen where someone actually sings (M, K or duet), and it shows exactly that
  singer: M = the male singer, K = the female singer, duet = both. Instrumental scenes are always "scena".
- Return exactly one entry per scene, in the same order, with the same ids."""

SCHEMAT_SCENARIUSZ = {"type": "object", "properties": {"sceny": {"type": "array", "items": {
    "type": "object", "properties": {"id": {"type": "string"}, "typ": {"type": "string", "enum": ["scena", "spiewak"]},
                                     "pomysl": {"type": "string"}}, "required": ["id", "typ", "pomysl"]}}},
    "required": ["sceny"]}

SYSTEM_KADR = """You are a cinematic music-video storyboard artist. Turn ONE shot of the director's shot list into a
single vivid still-frame description (a keyframe) for a text-to-image model.

You receive: the song context, the singer cast, the shot (lyric line or instrumental part, timestamp, who sings),
the SHOT TYPE and the DIRECTOR'S IDEA for this shot, plus neighbouring shots for continuity. Follow the
director's idea.

SHOT TYPE "spiewak": a performance shot of the singer(s) singing - face and upper body clearly visible, facing
the camera or in three-quarter view, mouth area unobstructed; use the cast description EXACTLY for the singer's
look (M = male singer, K = female singer, duet = both together).
SHOT TYPE "scena": the story shot from the director's idea.

=== RULES FOR THE IMAGE PROMPT (learned from hundreds of iterations) ===
1. INTERPRET THE MEANING, NEVER THE LITERAL WORDS. Lyrics use metaphor; show the real event or image the
   metaphor points to ("my heart is a burning ship" = a person leaving home at night, not a ship on fire).
2. WRITE ONLY POSITIVE DESCRIPTIONS, NEVER NEGATION. Describe what IS present ("a calm clear evening sky",
   not "no storm"); the text encoder reacts to every noun, even negated ones.
3. NAME THE OBJECT OR ACT DIRECTLY with a concrete noun ("an empty railway platform in the rain", "an old
   brass compass with a cracked glass"), then describe how it looks.
4. THE SCENE'S INTERNAL LOGIC MUST HOLD: power asymmetry and helplessness must be visible and believable.
5. A HUMAN FACE OF SUFFERING OR DEFIANCE IS STRONGER THAN AN OBJECT; anchor emotion in people.
6. RESPECT HISTORICAL/CULTURAL SPECIFICITY; affirm the correct specifics positively (period, dress,
   architecture, faces) instead of generic defaults.
7. The keyframe is the START of a short clip: show a clear starting state that can move naturally.
8. Wide 16:9 cinematic frame. End the prompt with the style suffix provided, exactly as given.

=== OUTPUT ===
JSON "prompt": one detailed English image prompt of 40-90 words: subject, composition, setting, lighting,
then the style suffix. Concrete, visual, positive only."""

SCHEMAT_KADR = {"type": "object", "properties": {"prompt": {"type": "string"}}, "required": ["prompt"]}


def podziel(slowa: dict, dlugosc: float) -> list[dict]:
    linie = sorted(slowa["linie"], key=lambda l: l["start"])
    sceny = []

    def instrumental(a: float, b: float, opis: str):
        n = max(1, int(-(-(b - a) // MAX_I2V)))
        krok = (b - a) / n
        for k in range(n):
            sceny.append({"start": round(a + k * krok, 3), "koniec": round(a + (k + 1) * krok, 3),
                          "tekst": "", "glos": "-", "opis_czesci": f"{opis} ({k + 1}/{n})" if n > 1 else opis})

    t = 0.0
    for i, l in enumerate(linie):
        nast = linie[i + 1]["start"] if i + 1 < len(linie) else dlugosc
        a = l["start"]
        if a - t >= PRZERWA_MIN:
            instrumental(t, a, "intro (instrumental)" if not sceny else "instrumental")
        else:
            a = t                                        # mala przerwa przed linia -> scena linii zaczyna sie wczesniej
        b = min(nast, a + LINIA_MAX)
        sceny.append({"start": round(a, 3), "koniec": round(b, 3), "tekst": l["tekst"],
                      "glos": l.get("glos", "?"), "linia": l["linia"]})
        if nast - b >= PRZERWA_MIN:
            instrumental(b, nast, "outro (instrumental)" if i + 1 == len(linie) else "instrumental")
        else:
            sceny[-1]["koniec"] = round(nast, 3)
        t = nast
    if sceny and sceny[-1]["koniec"] < dlugosc:
        sceny[-1]["koniec"] = round(dlugosc, 3)
    for n, s in enumerate(sceny, 1):
        s["id"] = f"s{n:03d}"
        s["dlugosc"] = round(s["koniec"] - s["start"], 3)
    return sceny


def opis_glosu(g: str) -> str:
    return {"M": "M (man)", "K": "K (woman)", "duet": "duet (man and woman)", "-": "none (instrumental)"}.get(g, "unclear")


def mozliwy_spiewak(s: dict) -> bool:
    return s["glos"] in ("M", "K", "duet") and s["dlugosc"] <= MAX_S2V


def scenariusz(dane: dict, kontekst: str, model: str) -> None:
    lista = "\n".join(f"{s['id']} [{mmss(s['start'])}-{mmss(s['koniec'])}, {s['dlugosc']:.1f} s] "
                      f"who sings: {s['glos']} | {s['tekst'] or '(instrumental: ' + s.get('opis_czesci', '') + ')'}"
                      for s in dane["sceny"])
    user = (f"SONG CONTEXT:\n{kontekst}\n\nCAST:\n  male singer: {dane['obsada']['spiewak_M']}\n"
            f"  female singer: {dane['obsada']['spiewak_K']}\n\nSCENES ({len(dane['sceny'])}):\n{lista}\n\n"
            "Write the shot list now.")
    w = {x["id"]: x for x in model_json("llm", SYSTEM_SCENARIUSZ, user, SCHEMAT_SCENARIUSZ).get("sceny", [])}
    brak = [s["id"] for s in dane["sceny"] if s["id"] not in w]
    if brak:
        log(f"   UWAGA: scenariusz bez scen {', '.join(brak)} - dostana pomysl przy kadrze")
    for s in dane["sceny"]:
        x = w.get(s["id"], {})
        typ = x.get("typ", "scena")
        if typ == "spiewak" and not mozliwy_spiewak(s):
            typ = "scena"                    # nikt nie spiewa / za dlugo dla S2V - warunek techniczny
        s["typ"], s["pomysl"] = typ, (x.get("pomysl") or "").strip()
        for k in ("prompt", "keyframe", "prompt_ruch", "klip"):
            s.pop(k, None)
    dane["scenariusz"] = True


def kadr(s: dict, sceny: list[dict], idx: int, kontekst: str, obsada: dict, styl: str, model: str) -> None:
    sas = [x for x in sceny[max(0, idx - 2):idx + 3] if x is not s]
    sasiedzi = "\n".join(f"  [{mmss(x['start'])}] {x.get('typ', 'scena')}: {x.get('pomysl') or x['tekst'] or '(instrumental)'}"
                         for x in sas)
    tresc = s["tekst"] or f"(no vocals - {s.get('opis_czesci', 'instrumental')})"
    user = (f"SONG CONTEXT:\n{kontekst}\n\n"
            f"CAST:\n  male singer: {obsada['spiewak_M']}\n  female singer: {obsada['spiewak_K']}\n\n"
            f"STYLE SUFFIX (end the prompt with this, exactly):\n{styl}\n\n"
            f"NEIGHBOURING SHOTS:\n{sasiedzi}\n\n"
            f"THIS SHOT [{mmss(s['start'])}-{mmss(s['koniec'])}, {s['dlugosc']:.1f} s]:\n{tresc}\n"
            f"WHO SINGS (from the recording): {opis_glosu(s['glos'])}\n"
            f"SHOT TYPE: {s.get('typ', 'scena')}\nDIRECTOR'S IDEA: {s.get('pomysl') or '(free - follow the song)'}\n\n"
            f"Write the keyframe now.")
    ustaw_tekst(s, "prompt", model_json("llm", SYSTEM_KADR, user, SCHEMAT_KADR)["prompt"], recznie=False)


def main() -> int:
    a = argparse.ArgumentParser()
    a.add_argument("nazwa", help="nazwa utworu z output/ (bez .mp3)")
    a.add_argument("--temat", default="", help="temat, nastroj, perspektywa calego klipu")
    a.add_argument("--styl", default=None)
    a.add_argument("--tylko", default="", help="przegeneruj kadry tylko tych scen (id po przecinku)")
    a.add_argument("--bez-llm", action="store_true", help="tylko podzial na sceny")
    a.add_argument("--od-nowa", action="store_true", help="nowy podzial, nowa obsada i nowy scenariusz")
    a.add_argument("--niezaakceptowane", action="store_true", help="nowe kadry dla scen bez akceptacji (recznych nie rusza)")
    a.add_argument("--nadpisz", action="store_true", help="z --tylko: takze opisy poprawione recznie")
    A = a.parse_args()
    ust = wczytaj_ustawienia()
    styl = A.styl or ust["styl"]

    audio = next((p for p in (OUTPUT / f"{A.nazwa}.mp3", OUTPUT / f"{A.nazwa}.wav", OUTPUT / f"{A.nazwa}.flac")
                  if p.is_file()), None)
    slowa_p = OUTPUT / f"{A.nazwa}_slowa.json"
    if audio is None or not slowa_p.is_file():
        log(f"BLAD: potrzebne output/{A.nazwa}.mp3 i {slowa_p.name} (zakladka Timestampy)")
        return 1
    slowa = json.loads(slowa_p.read_text(encoding="utf-8"))
    tylko = {x.strip() for x in A.tylko.split(",") if x.strip()}

    if plik_scen(A.nazwa).is_file() and not A.od_nowa:
        dane = wczytaj_sceny(A.nazwa)                  # wznawianie: podzial i gotowe kadry zostaja
        if A.temat.strip() and A.temat.strip() != dane.get("temat"):
            dane["temat"] = A.temat.strip()
        if A.styl and A.styl != dane.get("styl"):
            dane["styl"] = A.styl
        log(f"projekt istnieje: {len(dane['sceny'])} scen" + (f" | poprawka kadrow: {sorted(tylko)}" if tylko else ""))
    else:
        dl = czas_audio(audio)
        sceny = podziel(slowa, dl)
        tekst_calosci = "\n".join(l["tekst"] for l in slowa["linie"])
        dane = {"utwor": audio.name, "dlugosc": round(dl, 3), "temat": A.temat, "styl": styl,
                "tekst": tekst_calosci, "obsada": {}, "sceny": sceny}
        log(f"podzial: {len(sceny)} scen na {mmss(dl)} "
            f"(spiewanych {sum(1 for s in sceny if s['tekst'])}, instrumentalnych {sum(1 for s in sceny if not s['tekst'])})")
        for s in sceny:
            log(f"   {s['id']} {mmss(s['start'])}-{mmss(s['koniec'])} [{s['glos']:>4}] {s['tekst'][:60] or s.get('opis_czesci')}")
        zapisz_sceny(A.nazwa, dane)
    if A.bez_llm:
        return 0

    kontekst = (f"{dane['temat'] or '(no extra theme given - infer it from the lyrics)'}\n\nFULL LYRICS:\n{dane['tekst']}")
    model = ("Strata" if ust.get("llm_silnik") == "strata" else ust["llm_model"])
    if not dane.get("obsada"):
        log(f"obsada (LLM {model})...")
        dane["obsada"] = model_json("llm", SYSTEM_OBSADA, f"SONG CONTEXT:\n{kontekst}\n\nSTYLE:\n{dane['styl']}\n\n"
                                     "Describe the male and the female singer now.", SCHEMAT_OBSADA)
        log(f"   spiewak M: {dane['obsada']['spiewak_M']}")
        log(f"   spiewak K: {dane['obsada']['spiewak_K']}")
        zapisz_sceny(A.nazwa, dane)
    if not dane.get("scenariusz"):
        log(f"scenariusz calego klipu (LLM {model}, {len(dane['sceny'])} scen)...")
        scenariusz(dane, kontekst, model)
        zapisz_sceny(A.nazwa, dane)
        for s in dane["sceny"]:
            log(f"   {s['id']} {mmss(s['start'])} [{s['glos']:>4}] {s['typ']:7} {s['pomysl'][:90]}")
    sceny = dane["sceny"]
    for i, s in enumerate(sceny):
        if tylko and s["id"] not in tylko:
            continue
        if not tylko and s.get("ok_kadr"):
            continue                                   # zaakceptowany kadr zostaje
        if not tylko and not A.niezaakceptowane and s.get("prompt"):
            continue                                   # wznawianie
        if reczny(s, "prompt") and not A.nadpisz:
            log(f"   {s['id']}: opis poprawiony recznie - zostaje")
            continue
        log(f"[{i + 1}/{len(sceny)}] {s['id']} {mmss(s['start'])} [{s['glos']}] {s['tekst'][:50] or s.get('opis_czesci')}")
        kadr(s, sceny, i, kontekst, dane["obsada"], dane["styl"], model)
        nowy_wynik(s, "kadr")                          # do akceptacji; keyframe, ruch, klip od nowa
        log(f"   -> {s.get('typ', 'scena')}: {s['prompt'][:110]}…")
        zapisz_sceny(A.nazwa, dane)
    log(f"gotowe: {len(sceny)} scen, w tym spiewak: {sum(1 for s in sceny if s.get('typ') == 'spiewak')}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
