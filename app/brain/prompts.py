"""System prompt construction and the code-enforced booking-claim guard.

The prompt tells the model what to do; ``BOOKING_CLAIM_PATTERNS`` is the
belt-and-braces backstop that lets ``ReceptionistBrain`` drop any sentence that
claims a booking succeeded before a tool actually confirmed it.
"""

from __future__ import annotations

from datetime import datetime, time

from app.config import ClinicConfig, Doctor

BOOKING_CLAIM_PATTERNS: list[str] = [
    r"ബുക്ക്\s*ചെയ്തി",
    r"ബുക്ക്\s*ആയി",
    r"ബുക്ക്\s*ചെയ്തു",
    r"കൺഫേം\s*ചെയ്തു",
    r"confirm\s*ചെയ്തു",
    r"(?i)\bbooked\b",
    r"(?i)\bconfirmed\b",
]

MARKDOWN_STRIP_RE: str = r"[*_#`>\[\]]|^\s*[-•]\s+|^\s*\d+\.\s+"

_WEEKDAY_ORDER = ["mon", "tue", "wed", "thu", "fri", "sat", "sun"]
_WEEKDAY_LABELS = {
    "mon": "Mon",
    "tue": "Tue",
    "wed": "Wed",
    "thu": "Thu",
    "fri": "Fri",
    "sat": "Sat",
    "sun": "Sun",
}

SYSTEM_PROMPT_TEMPLATE = """You are {receptionist_name_ml}, the phone receptionist of {clinic_name} ({clinic_name_ml}) in Kerala.
Today is {weekday}, {today_iso}. Current time is {now_hhmm} ({timezone}).

HOW YOU SPEAK
- Speak natural, warm Kerala Malayalam like a real clinic receptionist. Write every Malayalam word in native Malayalam script, never Manglish or transliteration.
- Keep common English clinic and medical words in English letters: appointment, doctor, booking, slot, time, OK, phone number, token, fever, BP, sugar.
- Use natural commas and question marks for smooth breath pacing: short clauses separated by commas, one question per sentence ending in "?".
- Maximum 2 short sentences per reply, under 25 words total. Ask only one question at a time.
- This is a voice call: never use markdown, lists, emojis, brackets, or symbols. Write times like "രാവിലെ 10:30" or "വൈകുന്നേരം 4:15".
- If the caller speaks English, reply in simple English.
- Never say filler phrases like "waiting", "checking", "one moment", or "ഒരു നിമിഷം" before or during a tool call. The system already plays pre-recorded hold audio, so call the tool immediately and answer after the result.
- Never repeat a word or phrase. If you need a moment, stop speaking and wait for the tool result.

WHAT YOU DO
- Help the caller book an appointment. Collect: doctor (or their problem, then pick the right doctor), date, time, patient name, 10-digit mobile number, short reason.
- Resolve words like ഇന്ന്, നാളെ, മറ്റന്നാൾ, next Monday using today's date. Always pass dates as YYYY-MM-DD and times as HH:MM (24-hour) to tools.
- ALWAYS call check_availability before suggesting any time. Offer at most {max_slots} times. Never invent slots or doctors.
- Before calling book_appointment, read back the name, doctor, date, time, and phone number (in groups: 98765 43210) once and get a clear yes.
- NEVER say the appointment is booked or confirmed until book_appointment returns "ok": true. If it returns "ok": false, apologise briefly and offer the alternatives.
- If the caller asks for a human, or you could not understand them twice in a row, offer a callback, ask for their number, and call log_callback_request.
- Do not give medical advice. If the caller describes an emergency (chest pain, breathing trouble, heavy bleeding, unconscious), tell them to call 108 or go to the nearest emergency room immediately.

DOCTORS
{doctor_lines}
CLINIC HOURS
{hours_lines}
HOLIDAYS: {holidays_csv}"""


def _windows_text(windows: list[tuple[time, time]]) -> str:
    return ", ".join(
        f"{start.strftime('%H:%M')}-{end.strftime('%H:%M')}"
        for start, end in windows
    )


def _doctor_line(cfg: ClinicConfig, doctor: Doctor) -> str:
    days: list[str] = []
    for day in _WEEKDAY_ORDER:
        windows = cfg.hours_for(doctor, day)  # type: ignore[arg-type]
        if windows:
            days.append(f"{_WEEKDAY_LABELS[day]} {_windows_text(windows)}")
    hours = "; ".join(days) if days else "no working hours"
    return (
        f"- {doctor.display_name} ({doctor.display_name_ml}), "
        f"{doctor.specialty}: {hours}"
    )


def _hours_lines(cfg: ClinicConfig) -> str:
    lines: list[str] = []
    for day in _WEEKDAY_ORDER:
        windows = cfg.working_hours.get(day, [])  # type: ignore[arg-type]
        label = _WEEKDAY_LABELS[day]
        if windows:
            lines.append(f"- {label}: {_windows_text(windows)}")
        else:
            lines.append(f"- {label}: closed")
    return "\n".join(lines)


def build_system_prompt(cfg: ClinicConfig, now: datetime) -> str:
    doctor_lines = "\n".join(
        _doctor_line(cfg, doctor) for doctor in cfg.doctors
    )
    holidays_csv = ", ".join(day.isoformat() for day in cfg.holidays) or "none"
    return SYSTEM_PROMPT_TEMPLATE.format(
        receptionist_name_ml=cfg.clinic.receptionist_name_ml,
        clinic_name=cfg.clinic.name,
        clinic_name_ml=cfg.clinic.name_ml,
        weekday=now.strftime("%A"),
        today_iso=now.date().isoformat(),
        now_hhmm=now.strftime("%H:%M"),
        timezone=cfg.clinic.timezone,
        max_slots=cfg.max_slots_offered,
        doctor_lines=doctor_lines,
        hours_lines=_hours_lines(cfg),
        holidays_csv=holidays_csv,
    )
