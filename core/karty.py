"""Karty NVIDIA widoczne w komputerze - jedno zrodlo dla API, interfejsu i wartosci domyslnych.
Numery jak w nvidia-smi (CUDA_DEVICE_ORDER=PCI_BUS_ID ustawia config.py)."""
import functools
import subprocess


@functools.lru_cache(maxsize=1)
def karty() -> tuple[dict, ...]:
    """({"id": "0", "nazwa": "RTX 4090", "gb": 24.0}, ...); pusto = brak karty albo sterownika."""
    try:
        r = subprocess.run(["nvidia-smi", "--query-gpu=index,name,memory.total", "--format=csv,noheader,nounits"],
                           capture_output=True, text=True, timeout=15, check=True)
    except (OSError, subprocess.SubprocessError):
        return ()
    out = []
    for linia in r.stdout.splitlines():
        pola = [x.strip() for x in linia.split(",")]
        if len(pola) == 3 and pola[0].isdigit() and pola[2].isdigit():
            out.append({"id": pola[0], "nazwa": pola[1].replace("NVIDIA ", "").replace("GeForce ", ""),
                        "gb": round(int(pola[2]) / 1024, 1)})
    return tuple(out)


def _wg_pamieci() -> list[dict]:
    return sorted(karty(), key=lambda k: (-k["gb"], int(k["id"])))


def najwieksza() -> str:
    k = _wg_pamieci()
    return k[0]["id"] if k else "0"


def pomocnicza(glowna: str) -> str:
    """Najwieksza karta poza glowna (min. 10 GB); gdy takiej nie ma - glowna."""
    for k in _wg_pamieci():
        if k["id"] != glowna and k["gb"] >= 10:
            return k["id"]
    return glowna


def opis(nr: str) -> str:
    for k in karty():
        if k["id"] == str(nr):
            return f"{k['nazwa']} ({k['gb']:.0f} GB)"
    return f"karta {nr}"


def etykiety(min_gb: float = 0) -> dict[str, str]:
    """{"0": "RTX 4090 (24 GB)"} - karty z wystarczajaca pamiecia. Bez wykrytych kart: sama karta 0."""
    if not karty():
        return {"0": "karta 0 (nie wykryto)"}
    return {k["id"]: opis(k["id"]) for k in karty() if k["gb"] >= min_gb}
