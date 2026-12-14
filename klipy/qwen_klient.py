"""klipy/qwen_klient.py - wywolanie lokalnego Qwen-Image 2.1. Gdy usluga (klipy/qwen_usluga.py, srodowisko venv_qwen)
nie dziala, generate() sama ja uruchamia w tle i czeka na model. Usluga zamyka sie po bezczynnosci."""
import json
import socket
import subprocess
import time
import urllib.error
import urllib.request

from config import BAZA, QWEN_MODEL, QWEN_PORT, QWEN_PYTHON

LOG_PATH = BAZA / "logi" / "qwen_image.log"
URL = f"http://127.0.0.1:{QWEN_PORT}"
START_TIMEOUT_S    = 300    # ile czekac na zaladowanie modelu po starcie uslugi
GENERATE_TIMEOUT_S = 900    # limit jednego zapytania (razem z czekaniem w kolejce)


class QwenError(RuntimeError):
    pass


def _status() -> str:
    """'ready' — usluga odpowiada, 'loading' — port zajety ale model sie jeszcze laduje, 'down' — nic nie nasluchuje."""
    try:
        with urllib.request.urlopen(URL + "/health", timeout=3) as r:
            data = json.loads(r.read().decode("utf-8"))
        return "ready" if data.get("status") == "ok" else "loading"
    except urllib.error.URLError as e:
        if isinstance(e.reason, (socket.timeout, TimeoutError)):
            return "loading"
        return "down"
    except (socket.timeout, TimeoutError):
        return "loading"
    except OSError:
        return "down"


def _spawn() -> subprocess.Popen:
    if not QWEN_PYTHON.is_file() or not (QWEN_MODEL / "model_index.json").is_file():
        raise QwenError(f"Brak srodowiska ({QWEN_PYTHON}) albo modelu ({QWEN_MODEL}) - patrz README, sekcja Modele")
    LOG_PATH.parent.mkdir(parents=True, exist_ok=True)
    with open(LOG_PATH, "ab") as log:
        return subprocess.Popen([str(QWEN_PYTHON), "-u", "-m", "klipy.qwen_usluga"], cwd=str(BAZA), stdin=subprocess.DEVNULL,
                                stdout=log, stderr=log, close_fds=True, start_new_session=True)


def _log_tail(lines: int = 15) -> str:
    try:
        with open(LOG_PATH, "r", encoding="utf-8", errors="replace") as f:
            return "".join(f.readlines()[-lines:])
    except OSError:
        return "(brak logu)"


def ensure_running(timeout: float = START_TIMEOUT_S) -> None:
    """Gwarantuje, ze usluga dziala i ma zaladowany model. Uruchamia ja, jesli trzeba."""
    deadline = time.time() + timeout
    proc = None
    spawns = 0
    while time.time() < deadline:
        status = _status()
        if status == "ready":
            return
        if status == "down":
            if proc is not None and proc.poll() is not None:
                if proc.returncode != 0 or spawns >= 3:
                    raise QwenError(f"Usluga Qwen nie wystartowala (kod {proc.returncode}). Koniec logu:\n{_log_tail()}")
                proc = None   # kod 0 = port byl chwilowo zajety (poprzednia instancja sie zamykala) — sprobuj ponownie
            if proc is None:
                proc = _spawn()
                spawns += 1
        time.sleep(2)
    raise QwenError(f"Usluga Qwen nie byla gotowa w ciagu {timeout:.0f} s. Koniec logu:\n{_log_tail()}")


def _post(endpoint: str, payload: dict) -> dict:
    req = urllib.request.Request(
        URL + endpoint, data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"}, method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=GENERATE_TIMEOUT_S) as r:
            return json.loads(r.read().decode("utf-8"))
    except urllib.error.HTTPError as e:
        try:
            detail = json.loads(e.read().decode("utf-8")).get("detail", "")
        except Exception:
            detail = ""
        raise QwenError(f"Qwen HTTP {e.code}: {detail}") from None


def generate(prompt: str, width: int = 1024, height: int = 1024, steps: int | None = None,
             seed: int | None = None, negative_prompt: str | None = None,
             true_cfg_scale: float | None = None) -> dict:
    """Generuje obraz. Zwraca dict: path, seed, width, height, steps, seconds.
    Parametry None sa pomijane, wiec obowiazuja domyslne z uslugi."""
    payload = {"prompt": prompt, "width": width, "height": height}
    for key, value in (("steps", steps), ("seed", seed),
                       ("negative_prompt", negative_prompt), ("true_cfg_scale", true_cfg_scale)):
        if value is not None:
            payload[key] = value

    return _call("/generate", payload)


def _call(endpoint: str, payload: dict) -> dict:
    ensure_running()
    try:
        return _post(endpoint, payload)
    except urllib.error.URLError:
        # usluga mogla sie wlasnie zamknac po bezczynnosci — uruchom ponownie i sprobuj jeszcze raz
        ensure_running()
        return _post(endpoint, payload)
