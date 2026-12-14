"""Model GPU w osobnym procesie (wlasny venv): stdin/stdout = linie JSON. Uzywaja: modes/voxcpm.py, modes/fx.py.
Proces zostaje w VRAM miedzy zadaniami i zwalnia karte po `bezczynnosc_s` sekundach bez pracy."""
import json
import os
import subprocess
import threading
from pathlib import Path

KATALOG = Path(__file__).resolve().parent.parent
_wszystkie: list["WorkerGPU"] = []


class WorkerGPU:
    def __init__(self, nazwa: str, python: Path, skrypt: str, model: Path, bezczynnosc_s: float, env: dict | None = None):
        self.nazwa, self.python, self.skrypt, self.model = nazwa, Path(python), skrypt, Path(model)
        self.bezczynnosc_s, self.env = bezczynnosc_s, env or {}
        self.tag = f"[{nazwa.lower()}]"
        self.proc = None
        self.device = None
        self.sr = None
        self.lock = threading.Lock()       # jedno zadanie naraz; timer zamyka tylko, gdy lock wolny
        self.timer = None
        _wszystkie.append(self)

    def zapewnij(self, device: str):
        if self.timer:
            self.timer.cancel()
        if self.proc and self.proc.poll() is None and self.device == device:
            return
        self.zamknij()
        if not self.python.is_file():
            raise RuntimeError(f"Brak środowiska {self.nazwa}: {self.python} — patrz README, sekcja Instalacja")
        if not self.model.is_dir():
            raise RuntimeError(f"Brak modelu {self.nazwa}: {self.model} — patrz README, sekcja Modele")
        for inny in _wszystkie:            # bezczynny model Szeptuna na tej samej karcie ustepuje miejsca
            if inny is not self and inny.device == device and inny.lock.acquire(blocking=False):
                try:
                    inny.zamknij()
                finally:
                    inny.lock.release()
        print(f"{self.tag} Ładowanie {self.nazwa} na {device}...", flush=True)
        env = dict(os.environ, CUDA_DEVICE_ORDER="PCI_BUS_ID", CUDA_VISIBLE_DEVICES=device.split(":")[-1],
                   HF_HUB_OFFLINE="1", PYTHONDONTWRITEBYTECODE="1", **self.env)
        self.proc = subprocess.Popen([str(self.python), "-u", str(KATALOG / self.skrypt), str(self.model)],
                                     stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True, env=env)
        self.device = device
        odp = self._odpowiedz()
        if odp.get("blad"):
            self.zamknij()
            raise RuntimeError(odp["blad"])
        self.sr = odp["sr"]
        print(f"{self.tag} {self.nazwa} załadowany ✓ ({device})", flush=True)

    def _odpowiedz(self) -> dict:
        linia = self.proc.stdout.readline()
        if not linia:
            kod = self.proc.wait()
            self.proc = None
            raise RuntimeError(f"Proces {self.nazwa} zakończył się (kod {kod}) — szczegóły w oknie Szeptuna")
        return json.loads(linia)

    def generuj(self, **z) -> None:
        self.proc.stdin.write(json.dumps(z) + "\n")
        self.proc.stdin.flush()
        odp = self._odpowiedz()
        if not odp["ok"]:
            raise RuntimeError(odp["blad"])

    def zamknij(self):
        if self.proc and self.proc.poll() is None:
            self.proc.stdin.close()
            try:
                self.proc.wait(timeout=20)
            except subprocess.TimeoutExpired:
                self.proc.kill()
                self.proc.wait()
        self.proc = None

    def zaplanuj_zamkniecie(self):
        if self.timer:
            self.timer.cancel()
        self.timer = threading.Timer(self.bezczynnosc_s, self._bezczynny)
        self.timer.daemon = True
        self.timer.start()

    def _bezczynny(self):
        if self.lock.acquire(blocking=False):
            try:
                if self.proc:
                    self.zamknij()
                    print(f"{self.tag} Bezczynność — model zwolniony z karty", flush=True)
            finally:
                self.lock.release()
