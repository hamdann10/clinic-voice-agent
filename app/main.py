from contextlib import asynccontextmanager
from typing import Any

from fastapi import FastAPI
from fastapi.responses import JSONResponse

from app import __version__
from app.config import ClinicConfig, ConfigError, load_clinic_config
from app.settings import Settings, get_settings


def _validate_startup(settings: Settings) -> None:
    """Fail fast when the configured store is missing what it needs.

    No network calls are made here; only local file existence is checked.
    """
    if settings.booking_store == "google":
        if not settings.google_sheet_id:
            raise ConfigError(
                "GOOGLE_SHEET_ID must be set when BOOKING_STORE=google"
            )
        if not settings.google_service_account_file.exists():
            raise ConfigError(
                "service account file not found: "
                f"{settings.google_service_account_file}"
            )


def create_app(settings: Settings | None = None) -> FastAPI:
    settings = settings or get_settings()
    cfg: ClinicConfig = load_clinic_config(settings.clinic_config_path)
    _validate_startup(settings)

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> Any:
        # Milestone 1: config is validated eagerly above. Store/transport
        # wiring is added in later milestones.
        yield

    app = FastAPI(
        title="Clinic Voice Agent",
        version=__version__,
        lifespan=lifespan,
    )
    app.state.settings = settings
    app.state.cfg = cfg

    @app.get("/health")
    async def health() -> dict[str, Any]:
        return {
            "status": "ok",
            "version": __version__,
            "clinic": cfg.clinic.name,
            "store": settings.booking_store,
        }

    @app.get("/health/ready")
    async def health_ready() -> JSONResponse:
        problems: list[str] = []
        if cfg is None:  # defensive; load_clinic_config always returns or raises
            problems.append("config_not_loaded")
        if settings.booking_store == "google":
            if not settings.google_sheet_id:
                problems.append("google_sheet_id_missing")
            if not settings.google_service_account_file.exists():
                problems.append("service_account_file_missing")

        if problems:
            return JSONResponse(
                status_code=503, content={"ready": False, "problems": problems}
            )
        return JSONResponse(status_code=200, content={"ready": True})

    return app


app = create_app()
