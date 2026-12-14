"""
main.py — Szeptun backend
Uruchom: python main.py
UI: http://localhost:8765
API docs: http://localhost:8765/docs

ACEStep (http://127.0.0.1:8001): jesli nie dziala, Szeptun SAM go uruchamia w osobnym oknie (core/acestep_launcher.py,
wylaczenie: ACESTEP_AUTOSTART=0 w .env). Sciezki i karty: .env (wzor: .env.przyklad).
"""
from pathlib import Path
from fastapi import FastAPI
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse
import uvicorn

from config import HOST, PORT
from api.routes import router
from api.json_batch import router as json_router
from api.timestamps import router as timestamps_router
from api.klipy import router as klipy_router
from api.projekty import router as projekty_router

app = FastAPI(title="Szeptun", version="0.1.0")
app.include_router(router)
app.include_router(json_router)
app.include_router(timestamps_router)
app.include_router(klipy_router)
app.include_router(projekty_router)

frontend_dir = Path(__file__).parent / "frontend"
if frontend_dir.exists():
    app.mount("/static", StaticFiles(directory=str(frontend_dir)), name="static")

    @app.get("/")
    async def serve_ui():
        return FileResponse(str(frontend_dir / "index.html"))
else:
    @app.get("/")
    async def root():
        return {"message": "Szeptun API działa. Umieść index.html w ./frontend/"}


@app.on_event("startup")
async def startup():
    from core.acestep_client import check_health
    print("\n" + "="*50)
    print("  SZEPTUN — uruchamianie...")
    print("="*50)
    from core.wymagania import sprawdz
    d = sprawdz()
    for p in d["pozycje"]:
        if not p["ok"] and not p["opcja"]:
            print(f"○ {p['funkcja']}: brak {p['model']} ({p['zrodlo']})")
    print(f"Modele: {d['gotowe']}/{d['wszystkie']} gotowe, szczegoly: przycisk MODELE w interfejsie. {d['uwaga']}")
    if check_health():
        print("✓ ACEStep server: online")
    else:
        from core.acestep_launcher import uruchom_acestep
        if uruchom_acestep():
            print("… ACEStep startuje (pierwszy start laduje modele kilka minut)")
        else:
            print("⚠️  ACEStep server: OFFLINE — piosenki niedostepne do czasu uruchomienia")
    print(f"✓ Szeptun gotowy: http://localhost:{PORT}")
    print(f"✓ API docs: http://localhost:{PORT}/docs\n")


if __name__ == "__main__":
    uvicorn.run("main:app", host=HOST, port=PORT, reload=False, log_level="info")
