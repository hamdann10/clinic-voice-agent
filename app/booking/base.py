from abc import ABC, abstractmethod

from app.booking.models import (
    AvailabilityQuery,
    AvailabilityResult,
    BookingRequest,
    BookingResult,
    CallbackRequest,
    CallbackResult,
)
from app.clock import Clock
from app.config import ClinicConfig
from app.settings import Settings


class BookingStore(ABC):
    @abstractmethod
    async def get_availability(self, query: AvailabilityQuery) -> AvailabilityResult:
        ...

    @abstractmethod
    async def book(self, req: BookingRequest) -> BookingResult:
        ...

    @abstractmethod
    async def log_callback(self, req: CallbackRequest) -> CallbackResult:
        ...

    async def aclose(self) -> None:
        return None


def build_booking_store(
    settings: Settings, cfg: ClinicConfig, clock: Clock
) -> BookingStore:
    # Imports are lazy so that this module can be imported before the concrete
    # stores exist, and so google-only dependencies are not loaded for memory.
    if settings.booking_store == "memory":
        from app.booking.memory_store import InMemoryBookingStore

        return InMemoryBookingStore(cfg, clock)

    from app.booking.google_store import GoogleBookingStore

    return GoogleBookingStore(settings, cfg, clock)
