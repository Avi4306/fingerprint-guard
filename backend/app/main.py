from contextlib import asynccontextmanager

from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware

from app.api import auth, dashboard, fingerprints, images, leaks, models, recipients, robustness
from app.core.config import settings, validate_for_production
from app.database.session import init_db


@asynccontextmanager
async def lifespan(_app: FastAPI):
    validate_for_production(settings)
    init_db()
    yield


def create_app() -> FastAPI:
    is_production = settings.app_env == "production"

    app = FastAPI(
        title=settings.app_name,
        version="0.7.0",
        lifespan=lifespan,
        docs_url=None if is_production else "/api/docs",
        openapi_url=None if is_production else "/api/openapi.json",
        redoc_url=None,
    )

    app.add_middleware(
        CORSMiddleware,
        allow_origins=settings.cors_origins,
        allow_credentials=False,  # bearer tokens, not cookies
        allow_methods=["GET", "POST", "PATCH", "OPTIONS"],
        allow_headers=["Authorization", "Content-Type"],
    )

    @app.middleware("http")
    async def security_headers(request: Request, call_next):
        response = await call_next(request)
        response.headers.setdefault("X-Content-Type-Options", "nosniff")
        response.headers.setdefault("X-Frame-Options", "DENY")
        response.headers.setdefault("Referrer-Policy", "no-referrer")
        if request.url.path.startswith("/api/"):
            response.headers.setdefault("Cache-Control", "no-store")
        return response

    for module in (auth, dashboard, images, recipients, fingerprints, models, robustness, leaks):
        app.include_router(module.router, prefix="/api")

    @app.get("/api/health", tags=["system"])
    def health() -> dict[str, str]:
        return {"status": "ok", "version": app.version}

    return app


app = create_app()
