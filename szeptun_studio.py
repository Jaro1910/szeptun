#!/usr/bin/env python3
# -*- coding: utf-8 -*-
r"""
szeptun_studio.py — DESKTOPOWE UI do generowania muzyki i efektow przez Szeptuna.

Zastepuje zakladke JSON w przegladarce, ktora gubila polaczenia ("Failed to fetch").
Tu nie ma fetch, cache ani zakladki, ktora moze zasnac: zwykla aplikacja okienkowa,
requests z dlugim limitem, praca w watku roboczym, wznawianie i podglad postepu.

URUCHOMIENIE: venv/bin/python szeptun_studio.py  (albo ./start_music_json.sh)
    serwery uruchamiane przez program dostaja wlasne okno z logiem na zywo (core/okno.py)

CO POTRAFI
  - wczytuje manifest JSON (ten sam format co dotad: settings + items)
  - typ pozycji: "music" / "fx" -> /synthesize/song,  reszta -> /synthesize/book (lektor)
  - kazda pozycja: wlasny status, czas, dlugosc pliku, komunikat bledu
  - PONAWIANIE (domyslnie 3x) przy zerwaniu polaczenia i bledach serwera
  - kontrola integralnosci pobranego pliku (pusty/uszkodzony = ponowna proba)
  - przycinanie FX do zadanej dlugosci + fade (ffmpeg), muzyka bez przycinania
  - wznawianie: pozycje z gotowym plikiem sa pomijane
  - Stop w dowolnym momencie (konczy biezaca pozycje i staje)
"""
import json
import os
import queue
import subprocess
import threading
import time
import tkinter as tk
import urllib.parse
from pathlib import Path
from tkinter import filedialog, messagebox, ttk

import requests

from config import ACESTEP_API_URL, ACESTEP_DIR, OUTPUT_DIR, PORT
from core import okno

API_DOMYSLNE = f"http://127.0.0.1:{PORT}/api/v1"      # Szeptun (potrzebny TYLKO do lektora/XTTS)
# model DiT dla uruchamianego serwera ACE-Step (dziedziczony przez proces): XL-sft = najwyzsza jakosc
os.environ.setdefault("ACESTEP_CONFIG_PATH", "acestep-v15-xl-sft")
ACESTEP_DOMYSLNE = ACESTEP_API_URL        # ACE-Step - generuje muzyke i FX
OUT_DOMYSLNE = str(OUTPUT_DIR / "tts_output")
ACE_DIR_DOMYSLNY = str(ACESTEP_DIR)
TIMEOUT = 1800          # 30 min na pojedyncze zadanie
PROBY = 3               # tyle podejsc na pozycje
MIN_DURATION = 30       # schemat SongRequest wymaga >= 30 s
KONFIG = Path(__file__).with_name("szeptun_studio_config.json")   # zapamietane sciezki serwerow
START_TIMEOUT = 420     # ile czekamy, az wystartowany serwer zacznie odpowiadac

KANDYDACI_ACE = [Path("acestep") / "api_server.py", Path("api_server.py"), Path("acestep") / "server.py"]
KANDYDACI_SZEPTUN = [Path("main.py")]
VENVY = ["venv_acestep", "venv", ".venv", "env"]   # kolejnosc szukania srodowiska


# ---------------------------------------------------------------- logika
def ffprobe_sekundy(p: Path) -> float:
    try:
        out = subprocess.run(
            ["ffprobe", "-v", "error", "-show_entries", "format=duration",
             "-of", "default=noprint_wrappers=1:nokey=1", str(p)],
            capture_output=True, text=True, check=True,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0)).stdout.strip()
        return round(float(out), 2)
    except Exception:
        return 0.0


def ffmpeg_obrob(src: Path, dst: Path, sekundy, petla: bool) -> None:
    filtry = []
    if sekundy:
        filtry += [f"atrim=0:{sekundy}", "asetpts=N/SR/TB"]
        if petla:
            filtry += ["afade=t=in:st=0:d=0.03",
                       f"afade=t=out:st={max(0.0, sekundy-0.03):.3f}:d=0.03"]
        else:
            filtry += [f"afade=t=out:st={max(0.0, sekundy-0.08):.3f}:d=0.08"]
    cmd = ["ffmpeg", "-y", "-loglevel", "error", "-i", str(src)]
    if filtry:
        cmd += ["-af", ",".join(filtry)]
    cmd += ["-q:a", "4", str(dst)]
    subprocess.run(cmd, check=True,
                   creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
    src.unlink(missing_ok=True)


def wczytaj_konfig() -> dict:
    try:
        return json.loads(KONFIG.read_text(encoding="utf-8"))
    except Exception:
        return {}


def zapisz_konfig(d: dict) -> None:
    try:
        KONFIG.write_text(json.dumps(d, ensure_ascii=False, indent=2), encoding="utf-8")
    except Exception:
        pass


def znajdz_starter(katalog: Path, kandydaci) -> Path | None:
    """Pierwszy pasujacy plik startowy (takze w podkatalogu, np. acestep/api_server.py)."""
    for wzgledna in kandydaci:
        p = katalog / wzgledna
        if p.is_file():
            return p
    return None


def znajdz_python(katalog: Path) -> str:
    """Interpreter ze srodowiska serwera (venv_acestep / venv / .venv), inaczej systemowy."""
    for v in VENVY:
        for pod in (Path("Scripts") / "python.exe", Path("bin") / "python"):
            p = katalog / v / pod
            if p.is_file():
                return str(p)
    return "python"


def uruchom_serwer(starter: Path, katalog: Path, argumenty=None) -> None:
    """Odpala serwer w osobnym oknie z logiem (core/okno.py).
    katalog = katalog GLOWNY serwera (roboczy), starter moze byc w podkatalogu."""
    exe = znajdz_python(katalog)
    env = {k: v for k, v in os.environ.items() if k.startswith("ACESTEP_") or k.startswith("CUDA_")}
    okno.uruchom(f"{katalog.name}: {starter.name}", ["python3" if exe == "python" else exe, "-u", starter] +
                 list(argumenty or []), katalog, Path(__file__).parent / "logi" / f"studio_{starter.stem}.log", env)


def rozwiaz_sciezke(raw):
    """ACE-Step zwraca ENDPOINT (/v1/audio?path=E%3A%5C...mp3), nie sciezke pliku."""
    if not raw:
        return None
    t = str(raw).strip().strip('"')
    if "path=" in t:
        q = urllib.parse.parse_qs(urllib.parse.urlparse(t.replace("\\", "/")).query)
        k = (q.get("path") or [None])[0]
        return urllib.parse.unquote(k) if k else urllib.parse.unquote(t.split("path=", 1)[1].split("&")[0])
    return t


class Generator:
    """Cala robota sieciowa - bez zadnego kontaktu z UI (komunikacja przez kolejke).

    DWIE DROGI:
      * bezposrednio -> ACE-Step (8001): muzyka i FX. Zero posrednikow, zero pobierania
        po HTTP - plik powstaje na TYM SAMYM dysku, wiec tylko go kopiujemy.
      * przez Szeptuna (8765): lektor (XTTS zyje w Szeptunie, ACE-Step go nie ma).
    """

    def __init__(self, api: str, log: queue.Queue, acestep: str = ACESTEP_DOMYSLNE,
                 bezposrednio: bool = True):
        self.api = api.rstrip("/")
        self.acestep = acestep.rstrip("/")
        self.bezposrednio = bezposrednio
        self.log = log
        self.stop = False

    # ---------- ACE-Step wprost
    def acestep_zyje(self) -> bool:
        try:
            return requests.get(f"{self.acestep}/health", timeout=20).ok
        except Exception:
            return False

    def zapewnij_acestep(self, starter: Path | None, katalog: Path, info) -> bool:
        """True gdy ACE-Step odpowiada. Gdy nie zyje, a znamy plik startowy - URUCHAMIA GO
        i czeka, az wstanie (pierwszy start laduje modele, potrafi trwac minuty)."""
        if self.acestep_zyje():
            return True
        if starter is None:
            return False
        u = urllib.parse.urlparse(self.acestep)
        argumenty = ["--host", u.hostname or "127.0.0.1", "--port", str(u.port or 8001)]
        info(f"ACE-Step nie odpowiada — uruchamiam: {starter} {' '.join(argumenty)}")
        try:
            uruchom_serwer(starter, katalog, argumenty)
        except Exception as e:
            info(f"Nie udalo sie uruchomic: {e}")
            return False
        koniec = time.time() + START_TIMEOUT
        while time.time() < koniec:
            if self.stop:
                return False
            time.sleep(4.0)
            if self.acestep_zyje():
                info("ACE-Step wstal i odpowiada.")
                return True
            info(f"  czekam na ACE-Step… ({int(koniec - time.time())} s do konca limitu)")
        return False

    def zapewnij_szeptun(self, starter: Path | None, info) -> bool:
        try:
            self.status()
            return True
        except Exception:
            pass
        if starter is None:
            return False
        info(f"Szeptun nie odpowiada — uruchamiam: {starter}")
        try:
            uruchom_serwer(starter, starter.parent)
        except Exception as e:
            info(f"Nie udalo sie uruchomic: {e}")
            return False
        koniec = time.time() + START_TIMEOUT
        while time.time() < koniec:
            if self.stop:
                return False
            time.sleep(3.0)
            try:
                self.status()
                info("Szeptun wstal i odpowiada.")
                return True
            except Exception:
                info(f"  czekam na Szeptuna… ({int(koniec - time.time())} s)")
        return False

    def _acestep_zlec(self, item: dict, ustawienia: dict) -> str:
        typ = str(item.get("type", "")).lower()
        dur = float(item.get("duration") or (60 if typ == "music" else 8))
        prompt = f"language: {ustawienia.get('language', 'pl')}"
        styl = item.get("style") or item.get("prompt", "")
        if styl:
            prompt += f", {styl}"
        if item.get("bpm"):
            prompt += f", {int(item['bpm'])} BPM"
        payload = {
            "task_type": "text2music",
            "prompt": prompt,
            "lyrics": item.get("lyrics", "[instrumental]"),
            "audio_duration": max(MIN_DURATION, dur if typ == "music" else MIN_DURATION),
            "seed": int(item.get("seed", 0)) or int(time.time()),
            "infer_steps": int(item.get("steps", 8)),
            "output_format": "wav",
        }
        r = requests.post(f"{self.acestep}/release_task", json=payload, timeout=TIMEOUT)
        r.raise_for_status()
        d = r.json()
        if d.get("code") != 200:
            raise RuntimeError(f"ACEStep: {d.get('error')}")
        return d["data"]["task_id"]

    def _acestep_czekaj(self, task_id: str) -> str:
        koniec = time.time() + TIMEOUT
        bledy = 0
        while time.time() < koniec:
            if self.stop:
                raise RuntimeError("zatrzymane przez uzytkownika")
            try:
                r = requests.post(f"{self.acestep}/query_result",
                                  json={"task_id_list": [task_id]}, timeout=30)
                r.raise_for_status()
                bledy = 0
                wyniki = r.json().get("data", [])
                w = (wyniki[0] if isinstance(wyniki, list) else wyniki) if wyniki else None
                if isinstance(w, dict):
                    st = w.get("status")
                    if st in (2, "2", "failed"):
                        raise RuntimeError(f"ACEStep failed: {w.get('error')}")
                    if st not in (0, "0", None, "queued", "processing", "running"):
                        surowy = w.get("result")
                        if isinstance(surowy, str):
                            try:
                                surowy = json.loads(surowy)
                            except Exception:
                                pass
                        poz = surowy[0] if isinstance(surowy, list) and surowy else surowy
                        plik = (poz or {}).get("file") if isinstance(poz, dict) else None
                        sciezka = rozwiaz_sciezke(plik or w.get("file") or w.get("audio_path"))
                        if not sciezka:
                            raise RuntimeError(f"brak sciezki w wyniku: {w}")
                        return sciezka
            except RuntimeError:
                raise
            except Exception as e:
                bledy += 1
                if bledy >= 10:
                    raise RuntimeError(f"ACEStep: 10 nieudanych odpytan ({e})")
            time.sleep(3.0)
        raise RuntimeError(f"ACEStep: przekroczono {TIMEOUT} s")

    def status(self) -> dict:
        return requests.get(f"{self.api}/status", timeout=30).json()

    def _zlec(self, item: dict, ustawienia: dict) -> str:
        typ = str(item.get("type", "")).lower()
        if typ in ("music", "fx"):
            dur = float(item.get("duration") or (60 if typ == "music" else 8))
            payload = {
                "lyrics": item.get("lyrics", "[instrumental]"),
                "style_prompt": item.get("style") or item.get("prompt", ""),
                "duration": max(MIN_DURATION, dur if typ == "music" else MIN_DURATION),
                "bpm": int(item.get("bpm", 0) or 0),
                "language": ustawienia.get("language", "pl"),
                "output_format": "wav",
            }
            endpoint = "/synthesize/song"
        else:
            glos = ustawienia.get("voice", {})
            payload = {
                "text": item.get("text", ""),
                "tone": item.get("tone") or glos.get("tone", "energiczny"),
                "tts_engine": ustawienia.get("tts_engine", "voxcpm2"),
                "language": ustawienia.get("language", "pl"),
                "xtts_speaker": item.get("voice") or glos.get("wav", ""),
                "output_format": "wav",
                "book_title": str(item.get("id", "")),
                "z_json": {"item": item, "settings": ustawienia},   # glos VoxCPM2 z pliku (opis_glosu / vox)
            }
            endpoint = "/synthesize/book"
        r = requests.post(f"{self.api}{endpoint}", json=payload, timeout=TIMEOUT)
        if not r.ok:
            raise RuntimeError(f"HTTP {r.status_code}: {r.text[:250]}")
        res = r.json()
        for k in ("filename", "file", "output_file", "output_path", "path", "audio_file"):
            if res.get(k):
                return Path(str(res[k])).name
        raise RuntimeError(f"brak nazwy pliku w odpowiedzi: {res}")

    def _pobierz(self, nazwa: str, dst: Path) -> None:
        url = f"{self.api}/download/{urllib.parse.quote(nazwa)}"
        with requests.get(url, stream=True, timeout=600) as r:
            r.raise_for_status()
            with open(dst, "wb") as f:
                for chunk in r.iter_content(chunk_size=1 << 16):
                    f.write(chunk)

    def pozycja(self, item: dict, ustawienia: dict, out_dir: Path, gen_dur: float):
        """Zwraca (sciezka, sekundy). Rzuca wyjatek po wyczerpaniu prob."""
        iid = str(item.get("id", "item"))
        typ = str(item.get("type", "")).lower()
        fmt = ustawienia.get("format", "ogg")
        dst = out_dir / str(item.get("file", f"{iid}.{fmt}"))
        if dst.exists():
            return dst, ffprobe_sekundy(dst), True
        petla = typ == "music" or iid.startswith("steps_") or "loop" in str(item.get("style", "")).lower()
        # FX: generujemy minimum wymagane przez API i przycinamy do docelowej dlugosci
        przytnij = None
        if typ == "fx":
            d = float(item.get("duration") or 0)
            if 0 < d < MIN_DURATION:
                przytnij = d

        ostatni = None
        for proba in range(1, PROBY + 1):
            if self.stop:
                raise RuntimeError("zatrzymane przez uzytkownika")
            try:
                if proba > 1:
                    self.log.put(("log", f"  {iid}: proba {proba}/{PROBY}..."))
                if self.bezposrednio and typ in ("music", "fx"):
                    # ACE-Step wprost: plik powstaje lokalnie, wiec zamiast pobierania po
                    # HTTP (zrodlo urwanych plikow) robimy zwykle kopiowanie z dysku
                    zrodlo = Path(self._acestep_czekaj(self._acestep_zlec(item, ustawienia)))
                    if not zrodlo.exists():
                        raise RuntimeError(f"ACEStep zwrocil sciezke, ktorej nie ma: {zrodlo}")
                    tmp = out_dir / (dst.stem + zrodlo.suffix)
                    import shutil
                    shutil.copy2(zrodlo, tmp)
                else:
                    zdalna = self._zlec(item, ustawienia)
                    tmp = out_dir / (dst.stem + Path(zdalna).suffix)
                    self._pobierz(zdalna, tmp)
                if tmp.stat().st_size < 1024 or ffprobe_sekundy(tmp) <= 0.0:
                    tmp.unlink(missing_ok=True)
                    raise RuntimeError("pobrany plik uszkodzony lub pusty")
                ffmpeg_obrob(tmp, dst, przytnij, petla)
                sek = ffprobe_sekundy(dst)
                if sek <= 0.0:
                    dst.unlink(missing_ok=True)
                    raise RuntimeError("plik wynikowy uszkodzony po konwersji")
                return dst, sek, False
            except Exception as e:
                ostatni = e
                if proba < PROBY:
                    time.sleep(5 * proba)
        raise RuntimeError(str(ostatni))


# ---------------------------------------------------------------- UI
class App(tk.Tk):
    def __init__(self):
        super().__init__()
        self.title("Szeptun Studio — generowanie muzyki i efektow")
        self.geometry("1000x640")
        self.kolejka: queue.Queue = queue.Queue()
        self.konfig = wczytaj_konfig()
        self.dane = None
        self.plik_manifestu = None
        self.gen = None
        self.watek = None

        gora = ttk.Frame(self, padding=8)
        gora.pack(fill="x")
        ttk.Button(gora, text="Wczytaj manifest…", command=self.wczytaj).pack(side="left")
        self.lbl_plik = ttk.Label(gora, text="(brak pliku)")
        self.lbl_plik.pack(side="left", padx=8)
        ttk.Label(gora, text="API:").pack(side="left", padx=(16, 2))
        self.e_api = ttk.Entry(gora, width=34)
        self.e_api.insert(0, API_DOMYSLNE)
        self.e_api.pack(side="left")
        ttk.Label(gora, text="ACE-Step:").pack(side="left", padx=(16, 2))
        self.e_ace = ttk.Entry(gora, width=22)
        self.e_ace.insert(0, ACESTEP_DOMYSLNE)
        self.e_ace.pack(side="left")
        self.v_direct = tk.BooleanVar(value=True)
        ttk.Checkbutton(gora, text="muzyka/FX wprost z ACE-Step",
                        variable=self.v_direct).pack(side="left", padx=8)
        ttk.Label(gora, text="Wyjscie:").pack(side="left", padx=(16, 2))
        self.e_out = ttk.Entry(gora, width=22)
        self.e_out.insert(0, OUT_DOMYSLNE)
        self.e_out.pack(side="left")
        ttk.Button(gora, text="…", width=3, command=self.wybierz_folder).pack(side="left")

        # drugi pasek: katalogi serwerow (zapamietywane) - stad program sam je uruchamia
        pasek2 = ttk.Frame(self, padding=(8, 0, 8, 6))
        pasek2.pack(fill="x")
        ttk.Label(pasek2, text="Katalog ACE-Step:").pack(side="left")
        self.e_ace_dir = ttk.Entry(pasek2, width=38)
        self.e_ace_dir.insert(0, self.konfig.get("acestep_dir", ACE_DIR_DOMYSLNY))
        self.e_ace_dir.pack(side="left", padx=4)
        ttk.Button(pasek2, text="…", width=3,
                   command=lambda: self.wybierz_katalog(self.e_ace_dir)).pack(side="left")
        ttk.Label(pasek2, text="Katalog Szeptuna:").pack(side="left", padx=(16, 2))
        self.e_szeptun_dir = ttk.Entry(pasek2, width=30)
        self.e_szeptun_dir.insert(0, self.konfig.get("szeptun_dir", str(Path(__file__).parent)))
        self.e_szeptun_dir.pack(side="left", padx=4)
        ttk.Button(pasek2, text="…", width=3,
                   command=lambda: self.wybierz_katalog(self.e_szeptun_dir)).pack(side="left")
        self.v_autostart = tk.BooleanVar(value=self.konfig.get("autostart", True))
        ttk.Checkbutton(pasek2, text="uruchom serwery, jesli nie dzialaja",
                        variable=self.v_autostart).pack(side="left", padx=10)

        srodek = ttk.Frame(self, padding=(8, 0))
        srodek.pack(fill="both", expand=True)
        kolumny = ("id", "typ", "status", "sek", "info")
        self.tree = ttk.Treeview(srodek, columns=kolumny, show="headings", height=16)
        for k, w in zip(kolumny, (220, 70, 110, 70, 480)):
            self.tree.heading(k, text=k.upper())
            self.tree.column(k, width=w, anchor="w")
        self.tree.pack(side="left", fill="both", expand=True)
        sb = ttk.Scrollbar(srodek, orient="vertical", command=self.tree.yview)
        sb.pack(side="right", fill="y")
        self.tree.configure(yscrollcommand=sb.set)

        dol = ttk.Frame(self, padding=8)
        dol.pack(fill="x")
        self.btn_start = ttk.Button(dol, text="▶ Start", command=self.start)
        self.btn_start.pack(side="left")
        self.btn_stop = ttk.Button(dol, text="■ Stop", command=self.zatrzymaj, state="disabled")
        self.btn_stop.pack(side="left", padx=6)
        ttk.Button(dol, text="Otworz folder", command=self.otworz_folder).pack(side="left", padx=6)
        self.postep = ttk.Progressbar(dol, mode="determinate", length=320)
        self.postep.pack(side="left", padx=16)
        self.lbl_stan = ttk.Label(dol, text="gotowy")
        self.lbl_stan.pack(side="left")

        self.txt = tk.Text(self, height=8, bg="#101014", fg="#c8e6c9", insertbackground="#fff")
        self.txt.pack(fill="both", padx=8, pady=(0, 8))
        self.after(120, self.pompuj)

    # ---------- akcje
    def wczytaj(self):
        p = filedialog.askopenfilename(title="Manifest JSON", filetypes=[("JSON", "*.json")])
        if not p:
            return
        try:
            self.dane = json.loads(Path(p).read_text(encoding="utf-8"))
        except Exception as e:
            messagebox.showerror("Blad", f"Nie moge wczytac pliku:\n{e}")
            return
        self.plik_manifestu = Path(p)
        self.lbl_plik.config(text=self.plik_manifestu.name)
        self.tree.delete(*self.tree.get_children())
        for it in self.dane.get("items", []):
            iid = str(it.get("id", "?"))
            typ = str(it.get("type", "vo")).lower()
            self.tree.insert("", "end", iid=iid, values=(iid, typ, "oczekuje", "", ""))
        self.log(f"Wczytano {len(self.dane.get('items', []))} pozycji z {self.plik_manifestu.name}")

    def wybierz_katalog(self, entry):
        d = filedialog.askdirectory(title="Wskaz katalog serwera")
        if d:
            entry.delete(0, "end")
            entry.insert(0, d)

    def wybierz_folder(self):
        d = filedialog.askdirectory(title="Folder wyjsciowy")
        if d:
            self.e_out.delete(0, "end")
            self.e_out.insert(0, d)

    def otworz_folder(self):
        p = self.folder_wyjsciowy()
        p.mkdir(parents=True, exist_ok=True)
        os.startfile(str(p)) if os.name == "nt" else subprocess.run(["xdg-open", str(p)])

    def folder_wyjsciowy(self) -> Path:
        stem = self.plik_manifestu.stem if self.plik_manifestu else "wyjscie"
        return Path(self.e_out.get()) / stem

    def start(self):
        if not self.dane:
            messagebox.showwarning("Brak manifestu", "Najpierw wczytaj plik JSON.")
            return
        self.gen = Generator(self.e_api.get(), self.kolejka,
                             self.e_ace.get(), self.v_direct.get())
        zapisz_konfig({"acestep_dir": self.e_ace_dir.get(),
                       "szeptun_dir": self.e_szeptun_dir.get(),
                       "autostart": self.v_autostart.get()})
        self.btn_start.config(state="disabled")
        self.btn_stop.config(state="normal")
        self.postep.config(maximum=len(self.dane.get("items", [])), value=0)
        self.watek = threading.Thread(target=self.robota, daemon=True)
        self.watek.start()

    def zatrzymaj(self):
        if self.gen:
            self.gen.stop = True
        self.log("Zatrzymywanie po biezacej pozycji…")

    # ---------- watek roboczy
    def robota(self):
        ustawienia = self.dane.get("settings", {})
        items = self.dane.get("items", [])
        info = lambda t: self.kolejka.put(("log", t))
        typy = {str(i.get("type", "vo")).lower() for i in items}
        trzeba_ace = bool(typy & {"music", "fx"}) and self.gen.bezposrednio
        trzeba_szeptun = bool(typy - {"music", "fx"}) or not self.gen.bezposrednio

        # SERWERY: program sam je podnosi, gdy nie odpowiadaja
        if trzeba_ace:
            starter = None
            if self.v_autostart.get():
                kat = Path(self.e_ace_dir.get())
                starter = znajdz_starter(kat, KANDYDACI_ACE) if kat.is_dir() else None
                if kat.is_dir() and starter is None:
                    info(f"Nie znalazlem pliku startowego w {kat} "
                         f"(szukalem: {', '.join(str(k) for k in KANDYDACI_ACE)})")
                elif starter is not None:
                    info(f"Python serwera: {znajdz_python(kat)}")
            if not self.gen.zapewnij_acestep(starter, Path(self.e_ace_dir.get()), info):
                self.kolejka.put(("koniec", "ACE-Step nie wstal — przerwano"))
                return
        if trzeba_szeptun:
            starter = None
            if self.v_autostart.get():
                kat = Path(self.e_szeptun_dir.get())
                starter = znajdz_starter(kat, KANDYDACI_SZEPTUN) if kat.is_dir() else None
            if not self.gen.zapewnij_szeptun(starter, info):
                self.kolejka.put(("koniec", "Szeptun nie wstal — przerwano"))
                return
        out_dir = self.folder_wyjsciowy()
        out_dir.mkdir(parents=True, exist_ok=True)
        self.kolejka.put(("log", f"Wyjscie: {out_dir}"))
        ok = pominiete = bledy = 0
        for n, it in enumerate(items, 1):
            if self.gen.stop:
                break
            iid = str(it.get("id", f"item_{n}"))
            self.kolejka.put(("status", iid, "generuje", "", ""))
            self.kolejka.put(("stan", f"[{n}/{len(items)}] {iid}"))
            t0 = time.time()
            try:
                sciezka, sek, byl = self.gen.pozycja(it, ustawienia, out_dir, MIN_DURATION)
                if byl:
                    pominiete += 1
                    self.kolejka.put(("status", iid, "jest", f"{sek:.1f}", "pominieto (plik istnieje)"))
                else:
                    ok += 1
                    self.kolejka.put(("status", iid, "gotowe", f"{sek:.1f}",
                                      f"{sciezka.name} · {time.time()-t0:.0f}s"))
            except Exception as e:
                bledy += 1
                self.kolejka.put(("status", iid, "blad", "", str(e)[:200]))
                self.kolejka.put(("log", f"BLAD {iid}: {e}"))
            self.kolejka.put(("postep", n))
        self.kolejka.put(("koniec", f"gotowe: {ok} · pominiete: {pominiete} · bledy: {bledy}"))

    # ---------- pompa komunikatow z watku do UI
    def pompuj(self):
        try:
            while True:
                m = self.kolejka.get_nowait()
                if m[0] == "status":
                    _, iid, stan, sek, info = m
                    if self.tree.exists(iid):
                        typ = self.tree.set(iid, "typ")
                        self.tree.item(iid, values=(iid, typ, stan, sek, info))
                        self.tree.see(iid)
                elif m[0] == "log":
                    self.log(m[1])
                elif m[0] == "postep":
                    self.postep.config(value=m[1])
                elif m[0] == "stan":
                    self.lbl_stan.config(text=m[1])
                elif m[0] == "koniec":  # takze przy przerwaniu (serwer nie wstal)
                    self.lbl_stan.config(text=m[1])
                    self.log("== " + m[1])
                    self.btn_start.config(state="normal")
                    self.btn_stop.config(state="disabled")
        except queue.Empty:
            pass
        self.after(120, self.pompuj)

    def log(self, s: str):
        self.txt.insert("end", s + "\n")
        self.txt.see("end")


if __name__ == "__main__":
    App().mainloop()