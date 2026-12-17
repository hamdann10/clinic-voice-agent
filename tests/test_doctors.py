from __future__ import annotations

import httpx
import pytest

from app.booking.clinic_bot_store import ClinicBotStore
from app.doctors import merge_doctor_roster, normalize_roster_payload, recommend_doctor

BASE_URL = "https://clinic-bot.up.railway.app"
API_KEY = "secret-key"


def test_config_roster_is_dero_team(cfg):
    assert [doctor.display_name for doctor in cfg.doctors] == [
        "Dr. Meera",
        "Dr. Arjun",
        "Dr. Priya",
    ]
    assert "Skin, Acne & Anti-Aging" in cfg.doctors[0].specialty
    assert "Laser & Scar Revision" in cfg.doctors[1].specialty
    assert "Hair, Scalp & Pigmentation" in cfg.doctors[2].specialty
    assert cfg.resolve_doctor("meera").id == "dr_meera_nair"
    assert cfg.resolve_doctor("Dr. Arjun").id == "dr_arjun_menon"
    assert cfg.resolve_doctor("പ്രിയ").id == "dr_priya_varma"
    assert cfg.resolve_doctor("Dr. Anil Kumar") is None


def test_normalize_roster_payload_accepts_wrapped_and_bare_lists():
    doctors = [
        {"name": "Dr. Meera", "specialty": "Skin", "active": True},
        {"name": "Dr. Arjun", "specialty": "Laser"},
        {"name": "Dr. Inactive", "active": False},
        {"name": "Dr. Priya", "specialty": "Hair", "status": "active"},
    ]

    assert [
        item["name"] for item in normalize_roster_payload({"ok": True, "doctors": doctors})
    ] == ["Dr. Meera", "Dr. Arjun", "Dr. Priya"]
    assert [
        item["name"] for item in normalize_roster_payload(doctors)
    ] == ["Dr. Meera", "Dr. Arjun", "Dr. Priya"]
    assert normalize_roster_payload({"ok": False, "doctors": doctors}) == []


def test_merge_roster_keeps_fallback_metadata_and_adds_new_doctor(cfg):
    updated = merge_doctor_roster(
        cfg,
        [
            {
                "name": "Dr. Meera",
                "specialty": "Chief Dermatologist (Skin, Acne & Anti-Aging)",
            },
            {
                "name": "Dr. Kavya Das",
                "specialty": "Paediatric Dermatology",
            },
            {"name": "Dr. Removed", "active": False},
        ],
    )

    assert updated is not None
    assert [doctor.display_name for doctor in updated.doctors] == [
        "Dr. Meera",
        "Dr. Kavya Das",
    ]
    meera = updated.resolve_doctor("meera")
    assert meera.id == "dr_meera_nair"
    assert meera.display_name_ml == "ഡോക്ടർ മീര"
    kavya = updated.resolve_doctor("Dr. Kavya Das")
    assert kavya.id == "dr_kavya_das"
    assert kavya.specialty == "Paediatric Dermatology"
    assert updated.resolve_doctor("Dr. Removed") is None


def test_merge_roster_returns_none_for_empty_or_invalid_payload(cfg):
    assert merge_doctor_roster(cfg, []) is None
    assert merge_doctor_roster(cfg, {"ok": False, "doctors": []}) is None
    assert merge_doctor_roster(cfg, [{"name": ""}]) is None


async def test_fetch_doctors_uses_internal_key_and_filters_inactive():
    captured: dict = {}

    def handler(request: httpx.Request) -> httpx.Response:
        captured["method"] = request.method
        captured["path"] = request.url.path
        captured["header"] = request.headers.get("X-Internal-Key")
        return httpx.Response(
            200,
            json=[
                {"name": "Dr. Meera", "specialty": "Skin", "active": True},
                {"name": "Dr. Arjun", "active": False},
                {"name": "Dr. Priya", "specialty": "Hair"},
            ],
        )

    store = ClinicBotStore(
        base_url=BASE_URL,
        internal_api_key=API_KEY,
        transport=httpx.MockTransport(handler),
    )

    doctors = await store.fetch_doctors()

    assert captured == {
        "method": "GET",
        "path": "/internal/doctors",
        "header": API_KEY,
    }
    assert [doctor["name"] for doctor in doctors] == [
        "Dr. Meera",
        "Dr. Priya",
    ]
    await store.aclose()


async def test_fetch_doctors_returns_empty_on_backend_error():
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(503, json={"ok": False})

    store = ClinicBotStore(
        base_url=BASE_URL,
        internal_api_key=API_KEY,
        transport=httpx.MockTransport(handler),
    )

    assert await store.fetch_doctors() == []
    await store.aclose()


@pytest.mark.parametrize(
    ("service", "concern", "expected"),
    [
        ("Hair & Scalp Consultation", "", "Dr. Priya"),
        ("Pigmentation Care", "", "Dr. Priya"),
        ("", "hair fall and itchy scalp", "Dr. Priya"),
        ("Laser Treatment", "", "Dr. Arjun"),
        ("Acne & Scar Care", "old scar", "Dr. Arjun"),
        ("Acne & Scar Care", "", "Dr. Meera"),
        ("Skin Consultation", "", "Dr. Meera"),
        ("HydraFacial & Glow", "", "Dr. Meera"),
        ("", "acne and dull skin", "Dr. Meera"),
        ("", "", "Dr. Meera"),
    ],
)
def test_recommend_doctor_for_any_preference(cfg, service, concern, expected):
    doctor = recommend_doctor(cfg, service=service, concern=concern)
    assert doctor is not None
    assert doctor.display_name == expected


async def test_apply_remote_roster_updates_shared_config(cfg):
    from app.main import _apply_remote_roster

    class FakeStore:
        def __init__(self) -> None:
            self.cfg = cfg

        async def fetch_doctors(self):
            return [{"name": "Dr. Priya", "specialty": "Hair & Scalp"}]

        def set_config(self, updated):
            self.cfg = updated

    store = FakeStore()
    updated = await _apply_remote_roster(store, cfg)

    assert [doctor.display_name for doctor in updated.doctors] == [
        "Dr. Priya"
    ]
    assert store.cfg is updated


async def test_apply_remote_roster_falls_back_to_config(cfg):
    from app.main import _apply_remote_roster

    class FakeStore:
        async def fetch_doctors(self):
            return []

        def set_config(self, updated):  # pragma: no cover - must not be called
            raise AssertionError("empty roster must keep the fallback config")

    updated = await _apply_remote_roster(FakeStore(), cfg)

    assert updated is cfg
