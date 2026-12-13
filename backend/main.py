from __future__ import annotations

from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from backend.config import ROOT_DIR, settings
from backend.database import SessionLocal, init_db
from backend.ml.inference_service import inference_service
from backend.routers import analyst_router, auth, data_router, models_router, predictions_router
from backend.services.db_seed import ensure_default_user, sync_datasets_and_zones, sync_models_to_db


@asynccontextmanager
async def lifespan(app: FastAPI):
    try:
        init_db()
        inference_service.load_metadata()
        db = SessionLocal()
        try:
            ensure_default_user(db)
            sync_datasets_and_zones(db)
            sync_models_to_db(db)
        finally:
            db.close()
    except Exception as exc:
        print(f"[SmartCity AI] Startup warning: {exc}", flush=True)
    yield


app = FastAPI(
    title="SmartCity AI — Predictive Urban Intelligence Platform",
    version=settings.app_version,
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "https://frontend-dub4c460f-shivanshiwingsfly-9862.vercel.app",
        "https://smartcityai-two.vercel.app",
        "http://localhost:5173",
        "http://127.0.0.1:5173",
        "http://127.0.0.1:8000",
    ],
    allow_origin_regex=r"https://.*\.vercel\.app",
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

app.include_router(auth.router)
app.include_router(models_router.router)
app.include_router(data_router.router)
app.include_router(predictions_router.router)
app.include_router(analyst_router.router)


@app.get("/api/health")
def health():
    return {
        "status": "ok",
        "app": settings.app_name,
        "environment": settings.environment,
        "database_engine": "postgresql" if settings.is_postgres else "sqlite",
        "models_loaded": {mid: inference_service.is_ready(mid) for mid in ["traffic", "air_quality", "energy", "anomaly"]},
    }


FRONTEND_DIST = ROOT_DIR / "frontend" / "dist"
if FRONTEND_DIST.exists():
    assets_dir = FRONTEND_DIST / "assets"
    if assets_dir.exists():
        app.mount("/assets", StaticFiles(directory=str(assets_dir)), name="assets")

    @app.get("/{full_path:path}")
    def serve_spa(full_path: str):
        if full_path.startswith("api/"):
            raise HTTPException(status_code=404, detail="API endpoint not found")
        target = FRONTEND_DIST / full_path
        if full_path and target.is_file():
            return FileResponse(str(target))
        return FileResponse(str(FRONTEND_DIST / "index.html"))
else:
    @app.get("/")
    def root_info():
        return {
            "app": settings.app_name,
            "status": "ok",
            "frontend_url": "https://frontend-dub4c460f-shivanshiwingsfly-9862.vercel.app/",
            "health": "/api/health",
            "docs": "/docs",
        }
