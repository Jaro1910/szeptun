"""
core/acestep_launcher.py - Szeptun sam uruchamia serwer ACE-Step (port z ACESTEP_API_URL).

- uruchom_acestep(): jesli serwer nie odpowiada i nie startuje juz - odpala go w OSOBNYM oknie
  (core/okno.py: gnome-terminal z logiem na zywo albo tlo) + kopia w logi/ace_step.log.
- zapewnij_acestep(karta): to samo + czeka, az /health odpowie (wolane przed kazdym zadaniem).
  Gdy serwer dziala na innej karcie niz wybrana w UI - zamyka go i uruchamia na wybranej.
Model DiT bierze z ACESTEP_CONFIG_PATH (domyslnie XL-sft, patrz config.py).
"""
import os
import signal
import subprocess
import threading
import time
import urllib.parse
from pathlib import Path

from config import ACESTEP_API_URL, ACESTEP_AUTOSTART, ACESTEP_DIR, ACESTEP_GPU, ACESTEP_START_TIMEOUT
from core import okno
from core.karty import opis

SZEPTUN_DIR = Path(__file__).resolve().parent.parent
LOG = SZEPTUN_DIR / "logi" / "ace_step.log"
_lock = threading.Lock()
_uruchomiony = 0.0          # kiedy Szeptun odpalil serwer (0 = nie odpalal)
_karta = ACESTEP_GPU        # karta dla nastepnego startu serwera (ostatnio wybrana)


def _zyje() -> bool:
    from core.acestep_client import check_health
    return check_health()


def _python() -> Path | None:
    for v in (".venv", "venv_acestep", "venv"):
        for pod in (("bin", "python"), ("Scripts", "python.exe")):
            p = ACESTEP_DIR / v / Path(*pod)
            if p.is_file():
                return p
    return None


def _pidy() -> list[int]:
    # tylko sam proces pythona - nie okno terminala (bash -c ...), ktore po zamknieciu serwera czeka na Enter
    r = subprocess.run(["pgrep", "-f", r"^[^ ]*python[^ ]* -u [^ ]*acestep/api_server\.py"], capture_output=True, text=True)
    return [int(p) for p in r.stdout.split()]


def _proces_dziala() -> bool:
    """Czy proces serwera juz istnieje (np. laduje modele i jeszcze nie odpowiada)."""
    if os.name == "nt":
        return _uruchomiony > 0 and time.time() - _uruchomiony < ACESTEP_START_TIMEOUT
    return bool(_pidy())


def karta_serwera() -> str | None:
    """Karta, na ktorej dziala serwer (CUDA_VISIBLE_DEVICES z jego srodowiska); None = nie dziala albo nie wiadomo."""
    for pid in ([] if os.name == "nt" else _pidy()):
        try:
            srod = Path(f"/proc/{pid}/environ").read_bytes().split(b"\0")
        except OSError:
            continue
        for w in srod:
            if w.startswith(b"CUDA_VISIBLE_DEVICES="):
                return w.split(b"=", 1)[1].decode()
        return "?"          # dziala, ale bez wskazanej karty (uruchomiony recznie - widzi wszystkie)
    return None


def _zamknij() -> None:
    """Zamyka serwer i czeka, az proces zniknie (zwalnia karte). Zamyka tez jego okno (bash czekajacy na Enter)."""
    okna = []
    for pid in _pidy():
        try:
            rodzic = int(Path(f"/proc/{pid}/stat").read_text().rsplit(")", 1)[1].split()[1])
            if "acestep/api_server.py" in Path(f"/proc/{rodzic}/cmdline").read_text(errors="ignore"):
                okna.append(rodzic)
        except (OSError, ValueError, IndexError):
            pass
        try:
            os.kill(pid, signal.SIGTERM)
        except ProcessLookupError:
            pass
    koniec = time.time() + 60
    while _pidy() and time.time() < koniec:
        time.sleep(1)
    for pid in okna:
        try:
            os.kill(pid, signal.SIGHUP)
        except ProcessLookupError:
            pass
    if _pidy():
        raise RuntimeError("ACE-Step nie zamknal sie w 60 s - nie zmieniam karty, sprawdz okno ACEStep")


def uruchom_acestep() -> bool:
    """True gdy serwer odpowiada albo wlasnie startuje. Nie czeka."""
    global _uruchomiony
    if _zyje():
        return True
    with _lock:
        if _proces_dziala():
            return True
        if not ACESTEP_AUTOSTART:
            print("⚠️  ACEStep offline, autostart wylaczony (ACESTEP_AUTOSTART=0)", flush=True)
            return False
        exe = _python()
        skrypt = ACESTEP_DIR / "acestep" / "api_server.py"
        if exe is None or not skrypt.is_file():
            print(f"⚠️  ACEStep: brak {ACESTEP_DIR}/.venv albo acestep/api_server.py - zainstaluj ACE-Step albo ustaw ACESTEP_DIR w .env", flush=True)
            return False
        u = urllib.parse.urlparse(ACESTEP_API_URL)
        arg = [str(exe), "-u", str(skrypt), "--host", u.hostname or "127.0.0.1", "--port", str(u.port or 8001)]
        model = os.environ.get("ACESTEP_CONFIG_PATH", "")
        print(f"▶ ACEStep offline - uruchamiam w osobnym oknie (model {model}, {opis(_karta)}): {' '.join(arg)}", flush=True)
        gpu = {"CUDA_DEVICE_ORDER": "PCI_BUS_ID", "CUDA_VISIBLE_DEVICES": _karta}   # tylko karta muzyki
        srod = {k: v for k, v in os.environ.items() if k.startswith("ACESTEP_")}
        okno.uruchom(f"ACEStep Server ({model})", arg, ACESTEP_DIR, LOG, {**srod, **gpu})
        _uruchomiony = time.time()
        return True


def zapewnij_acestep(timeout: float = ACESTEP_START_TIMEOUT, karta: str | None = None) -> bool:
    """Uruchamia serwer w razie potrzeby i czeka, az odpowie. True = gotowy.
    karta (numer z nvidia-smi): serwer na innej karcie jest zamykany i startuje na tej; None = zostaje jak jest."""
    global _karta
    if karta is not None:
        with _lock:
            _karta = karta
            obecna = karta_serwera()
            if obecna is not None and obecna != karta:
                print(f"▶ ACEStep: zmiana karty {opis(obecna)} -> {opis(karta)}, zamykam serwer", flush=True)
                _zamknij()
    if _zyje():
        return True
    if not uruchom_acestep():
        return False
    koniec = time.time() + timeout
    while time.time() < koniec:
        time.sleep(5)
        if _zyje():
            print("✓ ACEStep wstal i odpowiada", flush=True)
            return True
        print(f"  czekam na ACEStep… ({int(koniec - time.time())} s do konca limitu)", flush=True)
    return False
