"""
core/acestep_client.py — klient HTTP do ACEStep API server (ACE-Step 1.5)

Kontrakt serwera (zweryfikowany w źródłach ace-step/ACE-Step-1.5):
- POST /query_result przyjmuje pole "task_id_list" (lista ID), NIE "task_ids"
- status jest liczbą: 0 = queued/running, 1 = succeeded, 2 = failed
- pole "result" to JSON zakodowany jako string; ścieżka audio pod kluczem "file"
"""
import json
import time
import requests
from config import ACESTEP_API_URL

ACESTEP_TIMEOUT = 1800  # 30 minut na zadanie (muzyka/dlugie klipy potrafia mielic)
POLL_BLEDY_LIMIT = 10   # tyle z rzedu nieudanych odpytan tolerujemy, zanim uznamy blad


def check_health() -> bool:
    try:
        r = requests.get(f"{ACESTEP_API_URL}/health", timeout=3)
        return r.ok
    except Exception:
        return False


RELEASE_TIMEOUT = 900   # FIX: PIERWSZY request lazy-laduje modele (DiT + LM 4B) i potrafi
                        # blokowac odpowiedz ~50-90 s. Przy timeout=30 klient zrywal polaczenie
                        # ("Read timed out"), mimo ze serwer zadanie PRZYJMOWAL - stad HTTP 500
                        # na pierwszym utworze i "Failed to fetch" na kolejnych.


def prewarm(timeout: float = 900.0) -> bool:
    """Wymusza zaladowanie modeli PRZED partia (unika zerwania na pierwszym zadaniu).
    Odpal raz na starcie batcha; zwraca True gdy serwer odpowiada."""
    try:
        r = requests.get(f"{ACESTEP_API_URL}/health", timeout=timeout)
        return r.ok
    except Exception:
        return False


def release_task(payload: dict, files: dict | None = None, karta: str | None = None) -> str:
    # ACE-Step offline -> Szeptun sam go uruchamia i czeka, az wstanie (core/acestep_launcher.py)
    from core.acestep_launcher import zapewnij_acestep
    if not zapewnij_acestep(karta=karta):
        raise RuntimeError("ACEStep nie odpowiada (autostart nieudany albo przekroczony limit startu) - sprawdz okno ACEStep / logi/ace_step.log")
    if files:
        # multipart/form-data: pola tekstowe jako form data + prawdziwe bajty pliku.
        # Wymagane bo ten serwer ACEStep odrzuca absolutne sciezki (patrz modul
        # modes/postprocess.py) - trzeba wgrac plik, nie wskazywac go po sciezce.
        r = requests.post(f"{ACESTEP_API_URL}/release_task", data=payload, files=files, timeout=RELEASE_TIMEOUT)
    else:
        r = requests.post(f"{ACESTEP_API_URL}/release_task", json=payload, timeout=RELEASE_TIMEOUT)
    if not r.ok:
        # M33 FIX: raise_for_status() dawal tylko "400 Client Error: Bad Request for url: ..."
        # - gubil tresc odpowiedzi, czyli WLASNIE to miejsce, gdzie ACEStep/FastAPI pisze
        # KONKRETNIE ktore pole payloadu jest niepoprawne (blad walidacji pydantic albo
        # wlasny komunikat ACEStep). Bez tego kazdy 400 byl czarna skrzynka.
        try:
            szczegoly = r.json()
        except Exception:
            szczegoly = r.text[:800]
        raise RuntimeError(f"ACEStep HTTP {r.status_code}: {szczegoly}")
    data = r.json()
    if data.get("code") != 200:
        raise RuntimeError(f"ACEStep error: {data.get('error')}")
    return data["data"]["task_id"]


def query_result(task_id: str) -> dict | None:  # noqa: C901
    """
    Pobiera wynik zadania. Zwraca None jeśli jeszcze nie gotowe (status 0),
    dict jeśli gotowe (status 1) lub błąd (status 2).
    """
    r = requests.post(
        f"{ACESTEP_API_URL}/query_result",
        json={"task_id_list": [task_id]},   # <-- poprawna nazwa pola
        timeout=30,
    )
    r.raise_for_status()
    data = r.json()

    results = data.get("data", [])
    if not results:
        return None

    result = results[0] if isinstance(results, list) else results
    if not isinstance(result, dict):
        return None

    status = result.get("status")
    # 0 = queued/running -> jeszcze czekamy
    if status in (0, "0", None, "queued", "processing", "running"):
        return None

    # "result" to JSON-string z listą pozycji ({"file": ścieżka, ...}) — rozpakuj
    raw = result.get("result")
    if isinstance(raw, str):
        try:
            result["result"] = json.loads(raw)
        except Exception:
            pass
    return result


def wait_for_result(task_id: str, poll_interval: float = 3.0,
                    timeout: float | None = None) -> dict:
    """Czeka na wynik. FIX: pojedyncze bledy sieci/HTTP podczas odpytywania NIE przerywaja
    czekania (serwer bywa zajety generowaniem i nie odpowiada) - dopiero POLL_BLEDY_LIMIT
    z rzedu uznajemy za awarie. Timeout liczony od startu, domyslnie ACESTEP_TIMEOUT."""
    limit = float(timeout if timeout is not None else ACESTEP_TIMEOUT)
    deadline = time.time() + limit
    bledy = 0
    while time.time() < deadline:
        try:
            result = query_result(task_id)
            bledy = 0
        except Exception as e:
            bledy += 1
            if bledy >= POLL_BLEDY_LIMIT:
                raise RuntimeError(f"ACEStep: {bledy} nieudanych odpytan z rzedu ({e})")
            time.sleep(poll_interval)
            continue
        if result is not None:
            status = result.get("status")
            if status in (2, "2", "failed"):
                # ACE-Step 1.5 (ca1e85f) podaje przyczyne w "progress_text" (np. brak VRAM)
                err = (result.get("error") or _extract_error(result)
                       or result.get("progress_text") or "nieznany błąd")
                raise RuntimeError(f"ACEStep failed: {err}")
            return result
        time.sleep(poll_interval)
    raise RuntimeError(f"ACEStep timeout po {int(limit)}s (task {task_id})")


def _extract_error(result: dict) -> str | None:
    inner = result.get("result")
    if isinstance(inner, list) and inner and isinstance(inner[0], dict):
        return inner[0].get("error")
    return None


def resolve_audio_path(raw: str | None) -> str | None:
    """ACE-Step 1.5 zwraca w polu "file" nie sciezke, tylko ENDPOINT serwera, np.
       /v1/audio?path=E%3A%5CBackend%5C...%5Capi_audio%5C<uuid>.mp3
    Proba otwarcia tego jako pliku konczy sie "Brak pliku zrodlowego: \v1\audio?path=...".
    Ta funkcja wyciaga z takiego adresu PRAWDZIWA sciezke (parametr ?path=, URL-decode).
    Zwykla sciezka lokalna przechodzi bez zmian."""
    if not raw:
        return None
    raw = str(raw).strip().strip('"')
    if "path=" in raw:
        from urllib.parse import urlparse, parse_qs, unquote
        q = parse_qs(urlparse(raw.replace("\\", "/")).query)
        kandydat = (q.get("path") or [None])[0]
        if kandydat:
            return unquote(kandydat)
        # awaryjnie: wszystko po pierwszym "path="
        return unquote(raw.split("path=", 1)[1].split("&")[0])
    return raw


def get_audio_path(result: dict) -> str | None:
    return resolve_audio_path(_get_audio_path_raw(result))


def get_all_audio_paths(result: dict) -> list[str]:
    """Jak get_audio_path, ale zwraca WSZYSTKIE pliki z wyniku, nie tylko pierwszy.
    Potrzebne dla zadan, ktore moga zwrocic wiecej niz jeden plik na raz
    (np. task_type="extract" - rozdzielenie na stemy). Nie dotyka get_audio_path,
    zeby nie ruszac dzialajacej sciezki generate_song()."""
    if not isinstance(result, dict):
        return []
    inner = result.get("result")
    if isinstance(inner, str):
        try:
            inner = json.loads(inner)
        except Exception:
            inner = None
    surowe: list[str] = []
    if isinstance(inner, list):
        for item in inner:
            if isinstance(item, dict):
                p = item.get("file") or item.get("audio_path") or item.get("path")
                if p:
                    surowe.append(p)
            elif isinstance(item, str) and item:
                surowe.append(item)
    if surowe:
        return surowe
    pojedynczy = get_audio_path(result)
    return [pojedynczy] if pojedynczy else []


def _get_audio_path_raw(result: dict) -> str | None:
    if not isinstance(result, dict):
        return None

    # ACE-Step 1.5: result["result"] = [{"file": "<ścieżka>", ...}]
    inner = result.get("result")
    if isinstance(inner, str):
        try:
            inner = json.loads(inner)
        except Exception:
            inner = None
    if isinstance(inner, list):
        for item in inner:
            if isinstance(item, dict):
                p = item.get("file") or item.get("audio_path") or item.get("path")
                if p:
                    return p
            elif isinstance(item, str) and item:
                return item

    # Szukaj bezpośrednio (starsze/inne warianty odpowiedzi)
    for key in ("file", "audio_path", "output_path", "file_path", "path"):
        if result.get(key):
            return result[key]

    # Szukaj w data/result/payload jako dict
    for inner_key in ("data", "result", "payload"):
        d = result.get(inner_key) or {}
        if isinstance(d, dict):
            for key in ("file", "audio_path", "output_path", "file_path", "path"):
                if d.get(key):
                    return d[key]
            outputs = d.get("outputs") or []
            if outputs and isinstance(outputs, list):
                first = outputs[0]
                if isinstance(first, str):
                    return first
                if isinstance(first, dict):
                    return first.get("path") or first.get("audio_path") or first.get("file")

    # Szukaj w outputs na górnym poziomie
    outputs = result.get("outputs") or result.get("audio_outputs") or []
    if outputs and isinstance(outputs, list):
        first = outputs[0]
        if isinstance(first, str):
            return first
        if isinstance(first, dict):
            return first.get("path") or first.get("audio_path") or first.get("file")

    return None
