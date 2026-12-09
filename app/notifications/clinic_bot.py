"""Fire-and-forget bridge from the voice agent to the Clinic-Bot service.

The bridge posts booking outcomes to ``POST /internal/voice-booking`` on the
Railway-hosted Clinic-Bot. Every HTTP path is best-effort: failures are logged
with concise ASCII codes and never propagate into the voice pipeline.
"""

from __future__ import annotations

import asyncio
import logging
import re
from typing import Any

import httpx

logger = logging.getLogger(__name__)

ENDPOINT = "/internal/voice-booking"
_DIGITS_RE = re.compile(r"\D")
_MOBILE_RE = re.compile(r"^[6-9]\d{9}$")


def normalize_indian_phone(raw: str) -> str:
    """Return ``91XXXXXXXXXX`` for a valid Indian mobile, else ``""``.

    Accepts ``9876543210``, ``09876543210``, ``+91 98765-43210`` and similar
    forms. The result is the digits-only international format used by both
    Google Sheets/Calendar and the Clinic-Bot so lookups match.
    """
    if raw is None:
        return ""
    digits = _DIGITS_RE.sub("", str(raw))
    digits = digits.lstrip("0")
    if len(digits) == 12 and digits.startswith("91"):
        candidate = digits[2:]
    elif len(digits) == 10:
        candidate = digits
    else:
        return ""
    if not _MOBILE_RE.fullmatch(candidate):
        return ""
    return "91" + candidate


class ClinicBotBridge:
    """Async client for the Clinic-Bot internal booking endpoint."""

    def __init__(
        self,
        base_url: str = "",
        internal_api_key: str = "",
        *,
        clinic_bot_url: str | None = None,
        api_key: str | None = None,
        timeout_s: float = 5.0,
        transport: httpx.AsyncBaseTransport | None = None,
    ) -> None:
        resolved_url = clinic_bot_url if clinic_bot_url is not None else base_url
        resolved_key = internal_api_key or (api_key or "")
        self._base_url = (resolved_url or "").strip().rstrip("/")
        self._internal_api_key = (resolved_key or "").strip()
        self._timeout_s = timeout_s
        self._transport = transport
        # Strong references keep fire-and-forget tasks alive until completion.
        self._tasks: set[asyncio.Task[Any]] = set()

    @classmethod
    def from_env(cls) -> "ClinicBotBridge":
        """Build the bridge from optional environment/.env settings."""
        from app.config import IntegrationSettings

        cfg = IntegrationSettings()
        return cls(
            base_url=cfg.CLINIC_BOT_URL,
            internal_api_key=cfg.INTERNAL_API_KEY,
        )

    @property
    def enabled(self) -> bool:
        return bool(self._base_url and self._internal_api_key)

    # ---- public API ---------------------------------------------------
    async def notify_booking(
        self,
        *,
        patient_name: str,
        phone: str,
        booking_id: str,
        treatment: str,
        date_str: str,
        time_str: str,
    ) -> bool:
        """Notify Clinic-Bot that a booking succeeded. Never raises."""
        if not self.enabled:
            return False
        normalized = normalize_indian_phone(phone)
        if not normalized:
            logger.warning("clinic_bot_failed reason=invalid_phone")
            return False
        return await self._post(
            {
                "patient_name": patient_name,
                "phone": normalized,
                "booking_id": booking_id,
                "treatment": treatment,
                "date": date_str,
                "time": time_str,
                "booked": True,
            }
        )

    async def notify_unbooked_call(
        self, *, phone: str, patient_name: str = ""
    ) -> bool:
        """Notify Clinic-Bot that a call ended without a booking."""
        if not self.enabled:
            return False
        normalized = normalize_indian_phone(phone)
        if not normalized:
            logger.warning("clinic_bot_failed reason=invalid_phone")
            return False
        return await self._post(
            {
                "patient_name": patient_name,
                "phone": normalized,
                "booking_id": "",
                "treatment": "",
                "date": "",
                "time": "",
                "booked": False,
            }
        )

    def fire_booking(
        self,
        *,
        patient_name: str,
        phone: str,
        booking_id: str,
        treatment: str,
        date_str: str,
        time_str: str,
    ) -> asyncio.Task[Any] | None:
        """Schedule :meth:`notify_booking` without blocking the turn."""
        return self._schedule(
            self.notify_booking(
                patient_name=patient_name,
                phone=phone,
                booking_id=booking_id,
                treatment=treatment,
                date_str=date_str,
                time_str=time_str,
            )
        )

    def fire_unbooked_call(
        self, *, phone: str, patient_name: str = ""
    ) -> asyncio.Task[Any] | None:
        """Schedule :meth:`notify_unbooked_call` without blocking cleanup."""
        return self._schedule(
            self.notify_unbooked_call(phone=phone, patient_name=patient_name)
        )

    async def drain(self) -> None:
        """Await every in-flight notification, including ones added meanwhile."""
        while True:
            pending = [task for task in self._tasks if not task.done()]
            if not pending:
                self._tasks = {task for task in self._tasks if not task.done()}
                return
            await asyncio.gather(*pending, return_exceptions=True)

    # ---- internals ----------------------------------------------------
    def _schedule(self, coro: Any) -> asyncio.Task[Any] | None:
        try:
            task = asyncio.get_running_loop().create_task(coro)
        except RuntimeError:
            logger.warning("clinic_bot_schedule_failed reason=no_running_loop")
            coro.close()
            return None
        self._tasks.add(task)
        task.add_done_callback(self._tasks.discard)
        return task

    async def _post(self, payload: dict[str, Any]) -> bool:
        if not self.enabled:
            return False

        url = f"{self._base_url}{ENDPOINT}"
        client_kwargs: dict[str, Any] = {"timeout": self._timeout_s}
        if self._transport is not None:
            client_kwargs["transport"] = self._transport
        try:
            async with httpx.AsyncClient(**client_kwargs) as client:
                response = await client.post(
                    url,
                    headers={"X-Internal-Key": self._internal_api_key},
                    json=payload,
                )
        except Exception as exc:  # noqa: BLE001 - notifications never raise
            logger.warning(
                "clinic_bot_failed error=%s", type(exc).__name__
            )
            return False

        if response.status_code >= 400:
            logger.warning(
                "clinic_bot_failed status=%s", response.status_code
            )
            return False

        logger.info(
            "clinic_bot_notified status=%s booked=%s",
            response.status_code,
            str(bool(payload.get("booked"))).lower(),
        )
        return True
