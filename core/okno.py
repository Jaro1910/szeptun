"""Uruchamianie serwerow pomocniczych (ACE-Step, ComfyUI, Strata): osobne okno gnome-terminal z logiem na zywo,
a gdy go nie ma (inne srodowisko, serwer bez ekranu) - w tle. Log zawsze trafia tez do pliku."""
import os
import shlex
import shutil
import subprocess
from pathlib import Path


def uruchom(tytul: str, arg: list, katalog: Path, log: Path, env: dict | None = None) -> None:
    arg = [str(a) for a in arg]
    env = env or {}
    log.parent.mkdir(parents=True, exist_ok=True)
    terminal = shutil.which("gnome-terminal")
    if terminal and (os.environ.get("DISPLAY") or os.environ.get("WAYLAND_DISPLAY")):
        uid = os.getuid()
        # czyste srodowisko (env -i): gnome-terminal uruchomiony z programu ze snapa pada na jego bibliotekach
        srod = {"HOME": str(Path.home()), "USER": os.environ.get("USER", ""), "DISPLAY": os.environ.get("DISPLAY", ""),
                "WAYLAND_DISPLAY": os.environ.get("WAYLAND_DISPLAY", ""),
                "XDG_RUNTIME_DIR": os.environ.get("XDG_RUNTIME_DIR") or f"/run/user/{uid}",
                "DBUS_SESSION_BUS_ADDRESS": os.environ.get("DBUS_SESSION_BUS_ADDRESS") or f"unix:path=/run/user/{uid}/bus",
                "PATH": f"/usr/local/bin:/usr/bin:/bin:{Path.home()}/.local/bin",
                "LANG": os.environ.get("LANG", "C.UTF-8"), **env}
        bash = (f"cd {shlex.quote(str(katalog))} && {shlex.join(arg)} 2>&1 | tee {shlex.quote(str(log))}; "
                "echo; echo '[proces zakonczony - Enter zamyka okno]'; read")
        # zmienne trzeba podac takze w poleceniu: nowe okno otwiera dzialajacy juz serwer gnome-terminal
        if env:
            bash = "export " + " ".join(f"{k}={shlex.quote(str(v))}" for k, v in env.items()) + "; " + bash
        subprocess.Popen(["env", "-i"] + [f"{k}={v}" for k, v in srod.items() if v != ""] +
                         [terminal, f"--title={tytul}", "--", "bash", "-c", bash])
        return
    with open(log, "ab") as f:
        subprocess.Popen(arg, cwd=str(katalog), stdin=subprocess.DEVNULL, stdout=f, stderr=subprocess.STDOUT,
                         start_new_session=True, env={**os.environ, **env})
    print(f"▶ {tytul}: uruchomiony w tle, log: {log}", flush=True)
