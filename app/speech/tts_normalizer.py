"""Pre-TTS pronunciation normalization for Malayalam replies.

This runs immediately before text is sent to the active TTS engine. It only
changes the text spoken by TTS; transcripts, logs and tool arguments keep the
original English clinic/service names.
"""

from __future__ import annotations

import re

_MALAYALAM_RE = re.compile(r"[\u0d00-\u0d7f]")

_TERM_REPLACEMENTS: tuple[tuple[str, str], ...] = (
    ("Hair & Scalp Consultation", "ഹെയർ ആൻഡ് സ്കാൽപ് കൺസൾട്ടേഷൻ"),
    ("Dr. Meera Nair", "ഡോക്ടർ മീര നായർ"),
    ("Dr. Arjun Menon", "ഡോക്ടർ അർജുൻ മേനോൻ"),
    ("Dr. Priya Varma", "ഡോക്ടർ പ്രിയ വർമ്മ"),
    ("Dr. Meera", "ഡോക്ടർ മീര"),
    ("Dr. Arjun", "ഡോക്ടർ അർജുൻ"),
    ("Dr. Priya", "ഡോക്ടർ പ്രിയ"),
    ("HydraFacial & Glow", "ഹൈഡ്രാഫേഷ്യൽ ആൻഡ് ഗ്ലോ"),
    ("Acne & Scar Care", "ആക്നി ആൻഡ് സ്കാർ കെയർ"),
    ("Skin Consultation", "സ്കിൻ കൺസൾട്ടേഷൻ"),
    ("Laser Treatment", "ലേസർ ട്രീറ്റ്മെന്റ്"),
    ("Pigmentation Care", "പിഗ്മെന്റേഷൻ കെയർ"),
    ("Dero Skin Clinic", "ഡെറോ സ്കിൻ ക്ലിനിക്ക്"),
    ("HydraFacial", "ഹൈഡ്രാഫേഷ്യൽ"),
    ("Edappally", "എടപ്പള്ളി"),
    ("WhatsApp", "വാട്സ്ആപ്പ്"),
    ("Kochi", "കൊച്ചി"),
)

# Longest-match-first avoids turning the "HydraFacial" prefix of
# "HydraFacial & Glow" into Malayalam before its full phrase is matched.
_TERM_PATTERNS: tuple[tuple[re.Pattern[str], str], ...] = tuple(
    (
        re.compile(
            rf"(?<![A-Za-z0-9]){re.escape(term)}(?![A-Za-z0-9])",
            re.IGNORECASE,
        ),
        replacement,
    )
    for term, replacement in sorted(
        _TERM_REPLACEMENTS, key=lambda item: len(item[0]), reverse=True
    )
)

_TIME_RE = re.compile(
    r"(?<![\d:])(\d{1,2}):(\d{2})(?:\s*(AM|PM)\b)?(?!\d)", re.IGNORECASE
)


def _malayalam_period(hour: int, meridiem: str) -> str:
    if meridiem == "AM":
        return "രാവിലെ"
    if hour == 12 or hour < 4:
        return "ഉച്ചയ്ക്ക്"
    if hour < 7:
        return "വൈകുന്നേരം"
    return "രാത്രി"


def _replace_time(match: re.Match[str]) -> str:
    hour = int(match.group(1))
    minute = int(match.group(2))
    meridiem = (match.group(3) or "").upper()
    if not 0 <= minute <= 59:
        return match.group(0)
    if meridiem:
        if not 1 <= hour <= 12:
            return match.group(0)
        display_hour = hour
        period = _malayalam_period(hour, meridiem)
    else:
        # Only convert unambiguous 24-hour values (13:00-23:59); bare
        # 1:00-12:59 values are left as the model wrote them.
        if not 13 <= hour <= 23:
            return match.group(0)
        display_hour = hour - 12
        period = _malayalam_period(display_hour, "PM")
    if minute == 0:
        return f"{period} {display_hour} മണി"
    return f"{period} {display_hour}:{minute:02d}"


def normalize_for_tts(text: str) -> str:
    """Normalize clinic terms and 12-hour times for Malayalam TTS output.

    Pure-English text is returned untouched. No state outside the given text
    is read or modified.
    """
    if not text or _MALAYALAM_RE.search(text) is None:
        return text

    normalized = text
    for pattern, replacement in _TERM_PATTERNS:
        normalized = pattern.sub(replacement, normalized)
    normalized = _TIME_RE.sub(_replace_time, normalized)
    return normalized
