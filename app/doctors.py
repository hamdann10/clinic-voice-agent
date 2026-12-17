"""Active doctor roster parsing, merging and no-preference recommendations."""

from __future__ import annotations

import re
from typing import Any

from app.config import ClinicConfig, Doctor

DEFAULT_DOCTOR_NAME = "Dr. Meera Nair"

# Service-level defaults used when the caller says "any doctor" or gives no
# preference. Explicit concern words in ``recommend_doctor`` take priority.
_SERVICE_DOCTOR_DEFAULTS: dict[str, str] = {
    "Skin Consultation": "Dr. Meera Nair",
    "Acne & Scar Care": "Dr. Meera Nair",
    "HydraFacial & Glow": "Dr. Meera Nair",
    "Laser Treatment": "Dr. Arjun Menon",
    "Hair & Scalp Consultation": "Dr. Priya Varma",
    "Pigmentation Care": "Dr. Priya Varma",
}

_INACTIVE_STATUSES = {"inactive", "disabled", "cancelled", "canceled", "archived"}
_NAME_KEYS = ("display_name", "name", "full_name", "doctor_name", "doctor")
_SPECIALTY_KEYS = (
    "specialty",
    "specialization",
    "speciality",
    "department",
    "role",
)
_ID_KEYS = ("id", "doctor_id", "slug")


def _text(value: object) -> str:
    if value is None:
        return ""
    if isinstance(value, (list, tuple)):
        return ", ".join(part for part in (_text(item) for item in value) if part)
    return str(value).strip()


def _first_text(item: dict[str, Any], keys: tuple[str, ...]) -> str:
    for key in keys:
        value = _text(item.get(key))
        if value:
            return value
    return ""


def _is_active(item: dict[str, Any]) -> bool:
    for key in ("active", "is_active", "enabled"):
        if key in item:
            value = item[key]
            if value is False or value == 0:
                return False
            if isinstance(value, str) and value.strip().casefold() in {
                "false",
                "0",
                "no",
                "inactive",
            }:
                return False
    status = _text(item.get("status")).casefold()
    return status not in _INACTIVE_STATUSES


def _raw_doctor_items(parsed: object) -> list[object]:
    if isinstance(parsed, list):
        return parsed
    if not isinstance(parsed, dict):
        return []
    if parsed.get("ok") is False:
        return []
    for key in ("doctors", "active_doctors"):
        value = parsed.get(key)
        if isinstance(value, (list, tuple)):
            return list(value)
    data = parsed.get("data")
    if isinstance(data, (list, tuple)):
        return list(data)
    if isinstance(data, dict):
        if data.get("ok") is False:
            return []
        for key in ("doctors", "active_doctors"):
            value = data.get(key)
            if isinstance(value, (list, tuple)):
                return list(value)
    return []


def normalize_roster_payload(parsed: object) -> list[dict[str, str]]:
    """Return active doctors from the common ``/internal/doctors`` shapes.

    Accepts a bare list, ``{"ok": true, "doctors": [...]}``,
    ``{"doctors": [...]}`` or a ``{"data": ...}`` wrapper. Invalid and
    inactive entries are ignored.
    """
    entries: list[dict[str, str]] = []
    seen: set[str] = set()
    for raw in _raw_doctor_items(parsed):
        if isinstance(raw, str):
            item: dict[str, Any] = {"name": raw}
        elif isinstance(raw, dict):
            item = raw
        else:
            continue
        if not _is_active(item):
            continue
        name = _first_text(item, _NAME_KEYS)
        if not name:
            continue
        key = name.casefold()
        if key in seen:
            continue
        seen.add(key)
        entry = {
            "name": name,
            "specialty": _first_text(item, _SPECIALTY_KEYS),
            "id": _first_text(item, _ID_KEYS),
        }
        entries.append(entry)
    return entries


def _name_key(value: str) -> str:
    folded = value.casefold().replace(".", " ")
    folded = re.sub(r"^(dr|doctor)\s+", "", folded.strip())
    return re.sub(r"\s+", " ", folded).strip()


def _slug_doctor_id(raw_id: str, name: str, used: set[str]) -> str:
    source = raw_id or name
    base = re.sub(r"[^a-z0-9]+", "_", source.casefold()).strip("_")
    if not base:
        base = "doctor"
    if not base.startswith("dr_"):
        base = f"dr_{base}"
    base = base[:38].rstrip("_")
    candidate = base
    suffix = 2
    while candidate in used:
        tail = f"_{suffix}"
        candidate = f"{base[: 40 - len(tail)]}{tail}"
        suffix += 1
    used.add(candidate)
    return candidate


def _aliases_for(name: str) -> list[str]:
    stripped = re.sub(
        r"^(dr\.?|doctor)\s+", "", name.strip(), flags=re.IGNORECASE
    ).strip()
    parts = [part for part in stripped.split() if part]
    aliases = [stripped.casefold()] if stripped else []
    if parts:
        aliases.append(parts[0].casefold())
        if len(parts) > 1:
            aliases.append(parts[-1].casefold())
    return list(dict.fromkeys(alias for alias in aliases if alias))


def merge_doctor_roster(
    cfg: ClinicConfig, entries: object
) -> ClinicConfig | None:
    """Overlay an active remote roster on the configured fallback roster.

    Matching configured doctors keep their Malayalam name, aliases, ID and
    working hours while taking the remote display name/specialty. New remote
    doctors get sane defaults because clinic-bot only needs the exact name.
    """
    if isinstance(entries, dict) or (
        isinstance(entries, list) and entries and not isinstance(entries[0], dict)
    ):
        normalized = normalize_roster_payload(entries)
    elif isinstance(entries, list):
        normalized = normalize_roster_payload({"doctors": entries})
    else:
        normalized = []
    if not normalized:
        return None

    existing_by_key = {
        _name_key(doctor.display_name): doctor for doctor in cfg.doctors
    }
    used_ids = {doctor.id for doctor in cfg.doctors}
    doctors: list[Doctor] = []
    for entry in normalized:
        name = entry["name"]
        fallback = existing_by_key.get(_name_key(name))
        specialty = entry.get("specialty") or ""
        if fallback is not None:
            doctors.append(
                fallback.model_copy(
                    update={
                        "display_name": name,
                        "specialty": specialty or fallback.specialty,
                    }
                )
            )
            continue

        doctor_id = _slug_doctor_id(entry.get("id") or "", name, used_ids)
        resolved_specialty = specialty or "Dermatologist"
        doctors.append(
            Doctor(
                id=doctor_id,
                display_name=name,
                display_name_ml=name,
                specialty=resolved_specialty,
                specialty_ml=resolved_specialty,
                aliases=_aliases_for(name),
                calendar_id="",
                working_hours=None,
            )
        )
    if not doctors:
        return None
    return cfg.model_copy(update={"doctors": doctors})


_CONCERN_TERMS: tuple[tuple[str, ...], ...] = (
    ("hair", "scalp", "pigment", "melasma", "tricholog"),
    ("laser", "scar"),
    ("skin", "acne", "anti-aging", "anti aging", "hydrafacial"),
)


def _doctor_by_keywords(cfg: ClinicConfig, text: str) -> Doctor | None:
    folded = text.casefold()
    for terms in _CONCERN_TERMS:
        if not any(term in folded for term in terms):
            continue
        for doctor in cfg.doctors:
            haystack = " ".join(
                (
                    doctor.display_name,
                    doctor.specialty,
                    doctor.display_name_ml,
                    *doctor.aliases,
                )
            ).casefold()
            if any(term in haystack for term in terms):
                return doctor
    return None


def recommend_doctor(
    cfg: ClinicConfig, service: str = "", concern: str = ""
) -> Doctor | None:
    """Pick the best-matching active doctor for an "any doctor" caller."""
    if not cfg.doctors:
        return None
    if concern:
        by_concern = _doctor_by_keywords(cfg, concern)
        if by_concern is not None:
            return by_concern
    target_name = _SERVICE_DOCTOR_DEFAULTS.get(service, DEFAULT_DOCTOR_NAME)
    target = cfg.resolve_doctor(target_name)
    if target is not None:
        return target
    by_service = _doctor_by_keywords(cfg, service)
    if by_service is not None:
        return by_service
    return cfg.resolve_doctor(DEFAULT_DOCTOR_NAME) or cfg.doctors[0]
