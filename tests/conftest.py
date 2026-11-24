import os
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

import pytest

# Importing app.main creates the module-level FastAPI app, which reads Settings
# (and therefore .env). Provide safe test defaults before any test module imports
# app.main so collection never depends on real credentials or a configured Google
# service account. Environment vars take precedence over .env in pydantic-settings.
os.environ.setdefault("SARVAM_API_KEY", "test-sarvam-key")
os.environ.setdefault("GROQ_API_KEY", "test-groq-key")
os.environ.setdefault("BOOKING_STORE", "memory")

from app.clock import FixedClock  # noqa: E402
from app.config import load_clinic_config  # noqa: E402


@pytest.fixture
def cfg():
    return load_clinic_config(Path("clinic_config.json"))


@pytest.fixture
def fixed_clock():
    tz = ZoneInfo("Asia/Kolkata")
    return FixedClock(datetime(2026, 11, 24, 10, 0, tzinfo=tz))


@pytest.fixture
def memory_store(cfg, fixed_clock):
    # Imported lazily: app.booking.memory_store is added in Step 1.5.
    from app.booking.memory_store import InMemoryBookingStore

    return InMemoryBookingStore(cfg, fixed_clock)


@pytest.fixture
def settings_memory(monkeypatch):
    monkeypatch.setenv("BOOKING_STORE", "memory")
    monkeypatch.setenv("SARVAM_API_KEY", "test-sarvam-key")
    monkeypatch.setenv("GROQ_API_KEY", "test-groq-key")

    from app.settings import Settings

    return Settings()
