import pytest

from app.speech.tts_normalizer import normalize_for_tts


@pytest.mark.parametrize(
    ("english", "malayalam"),
    [
        ("Skin Consultation", "സ്കിൻ കൺസൾട്ടേഷൻ"),
        ("Acne & Scar Care", "ആക്നി ആൻഡ് സ്കാർ കെയർ"),
        ("Laser Treatment", "ലേസർ ട്രീറ്റ്മെന്റ്"),
        (
            "Hair & Scalp Consultation",
            "ഹെയർ ആൻഡ് സ്കാൽപ് കൺസൾട്ടേഷൻ",
        ),
        (
            "HydraFacial & Glow",
            "ഹൈഡ്രാഫേഷ്യൽ ആൻഡ് ഗ്ലോ",
        ),
        ("Pigmentation Care", "പിഗ്മെന്റേഷൻ കെയർ"),
    ],
)
def test_normalizes_all_service_names(english, malayalam):
    text = f"നിങ്ങളുടെ {english} ബുക്ക് ചെയ്യാം."

    normalized = normalize_for_tts(text)

    assert malayalam in normalized
    assert english not in normalized


def test_longest_service_name_wins_before_hydrafacial():
    normalized = normalize_for_tts(
        "നിങ്ങൾക്ക് HydraFacial & Glow വേണോ? അതല്ലെങ്കിൽ HydraFacial മതി."
    )

    assert "ഹൈഡ്രാഫേഷ്യൽ ആൻഡ് ഗ്ലോ" in normalized
    assert "ഹൈഡ്രാഫേഷ്യൽ മതി" in normalized
    assert "HydraFacial" not in normalized


def test_service_matching_is_case_insensitive():
    normalized = normalize_for_tts(
        "നിങ്ങളുടെ skin consultation ബുക്ക് ചെയ്യാം."
    )

    assert "സ്കിൻ കൺസൾട്ടേഷൻ" in normalized


def test_normalizes_clinic_terms():
    text = (
        "ഡെറോ സ്കിൻ ക്ലിനിക്കിലേക്ക് Dero Skin Clinic, Edappally, "
        "Kochi-യിൽ WhatsApp വഴി അയക്കാം."
    )

    normalized = normalize_for_tts(text)

    assert "ഡെറോ സ്കിൻ ക്ലിനിക്ക്" in normalized
    assert "എടപ്പള്ളി" in normalized
    assert "കൊച്ചി" in normalized
    assert "വാട്സ്ആപ്പ്" in normalized
    assert "Edappally" not in normalized
    assert "Kochi" not in normalized
    assert "WhatsApp" not in normalized


@pytest.mark.parametrize(
    ("english", "malayalam"),
    [
        ("9:00 AM", "രാവിലെ 9 മണി"),
        ("9:30 AM", "രാവിലെ 9:30"),
        ("11:59 AM", "രാവിലെ 11:59"),
        ("12:00 PM", "ഉച്ചയ്ക്ക് 12 മണി"),
        ("1:00 PM", "ഉച്ചയ്ക്ക് 1 മണി"),
        ("2:00 PM", "ഉച്ചയ്ക്ക് 2 മണി"),
        ("3:59 PM", "ഉച്ചയ്ക്ക് 3:59"),
        ("4:00 PM", "വൈകുന്നേരം 4 മണി"),
        ("4:30 PM", "വൈകുന്നേരം 4:30"),
        ("6:59 PM", "വൈകുന്നേരം 6:59"),
    ],
)
def test_normalizes_twelve_hour_times(english, malayalam):
    normalized = normalize_for_tts(f"നാളെ {english} ബുക്ക് ചെയ്യാം.")

    assert malayalam in normalized
    assert english not in normalized


def test_pure_english_text_is_left_untouched():
    text = (
        "Skin Consultation at Dero Skin Clinic, Edappally, Kochi "
        "at 2:00 PM on WhatsApp"
    )

    assert normalize_for_tts(text) == text


def test_pure_malayalam_text_without_terms_is_untouched():
    text = "നാളെ രാവിലെ പത്ത് മണിക്ക് കാണാം."

    assert normalize_for_tts(text) == text
