# Feature Specification: Malayalam AI Voice Receptionist for Clinics (v1)

> **Executor directives (read first, apply to every milestone)**
> - Root directory: `C:\dev\clinic-voice-agent`. All paths below are relative to it. Shell = **PowerShell** on Windows 11. Python = `.venv\Scripts\python.exe` (always invoke via `.venv\Scripts\python -m ...`; never the global interpreter).
> - Before writing code against **FastAPI, Starlette WebSockets, `websockets`, `groq`, `google-api-python-client`, `pydantic`, `pydantic-settings`, `pytest-asyncio`, Web Audio `AudioWorklet`**, query the **`context7` MCP** for current syntax. For Sarvam APIs, query `context7` and/or read `https://docs.sarvam.ai/llms.txt`; the wire contracts in §2.6 are authoritative for this build.
> - Use the **`playwright` MCP** for browser UI verification in Milestone 4.4 and 5.3.
> - Do the milestones in order. Do not start step N+1 until step N's verification command meets its pass criteria. If a verification fails, fix only files listed in that step.
> - "Scaffold files" (empty `__init__.py`, `.gitignore`, `pytest.ini`) do not count toward the 3-file-per-step limit.
> - Use `curl.exe` (not the PowerShell `curl` alias).

---

## 1. Objective & Scope

- **Goal:** A single-process FastAPI server takes a caller's live 16 kHz PCM mic audio from a browser over WebSocket. It transcribes the audio with Sarvam `saaras:v4` (codemix, `ml-IN`), runs a Groq LLM receptionist with strict tool calling against a `BookingStore` (Google Calendar + Google Sheets), and streams Sarvam TTS Malayalam audio back to the browser. The output is a booked Calendar event plus a Sheets row (or a logged callback request), with spoken confirmation only after the booking succeeds.

- **Chosen Stack & Rationale:**
  - Python 3.11, single `uvicorn` process, `.venv`. No Docker, no local models, no Node. The browser UI is plain HTML and Vanilla JS served by FastAPI `StaticFiles`.
  - `fastapi==0.115.6`, `uvicorn[standard]==0.34.0`: async HTTP + WebSocket server.
  - `websockets==14.1`: raw client for the Sarvam STT/TTS WebSockets. The Sarvam SDK is **not** used, because its `connect()` does not expose `keyterms` on the realtime endpoint and its WAV-only encoding is fixed.
  - `groq==0.15.0` (+ `httpx==0.27.2`, pinned for SDK compatibility): OpenAI-compatible chat completions with streaming tool calls.
  - `google-api-python-client==2.159.0`, `google-auth==2.37.0`, `google-auth-httplib2==0.2.0`, `httplib2==0.22.0`: Calendar v3 + Sheets v4 through a **service account**, so there is no OAuth browser flow.
  - `pydantic==2.10.4`, `pydantic-settings==2.7.1`, `python-dotenv==1.0.1`: config and contracts.
  - `tzdata==2024.2`: **required on Windows** for `zoneinfo.ZoneInfo("Asia/Kolkata")`.
  - `pytest==8.3.4`, `pytest-asyncio==0.25.2`: tests.
  - Pin policy: if `pip` cannot resolve an exact pin on Python 3.11, pick the nearest newer **patch** release, update `requirements.txt`, and note it in a comment. Never change a major version.

- **⚠️ Mandatory deviations from the feature brief (verified against vendor docs, Nov 2026):**
  1. **TTS model:** Sarvam `bulbul:v4-flash` has **no Malayalam (`ml-IN`) personas yet**. Malayalam is supported only on `bulbul:v3`. Default config is therefore `tts_model="bulbul:v3"`, `tts_speaker="pooja"` (Sarvam's production-recommended female ml-IN voice; male alternative `"shubh"`). The TTS client stays model-agnostic, so switching to `bulbul:v4-flash` later is a config change only. `app/config.py` MUST reject `bulbul:v4-flash` combined with `language_code="ml-IN"` unless the speaker ID contains `_ml_`. If it rejects, it raises `ConfigError("bulbul:v4-flash has no ml-IN persona; use bulbul:v3")`.
  2. **LLM model:** Groq deprecated `llama-3.3-70b-versatile` / `llama-3.1-8b-instant`. Default `GROQ_MODEL=openai/gpt-oss-120b`, fallback `GROQ_FALLBACK_MODEL=openai/gpt-oss-20b`, `reasoning_effort="low"` (passed via `extra_body`) for latency. Both IDs are env-configurable.

- **Out of Scope (must NOT build):**
  - Telephony adapters (Exotel/Plivo). Only the `AudioTransport` ABC + `BrowserWebSocketTransport` are built.
  - CRM adapters, appointment cancellation/rescheduling, SMS/WhatsApp confirmations, patient authentication.
  - Any database (SQLite included), Docker, background workers, Redis, a React/Node build step, TypeScript.
  - Firefox/Safari support (target: Chrome/Edge desktop on `http://127.0.0.1:8000`).
  - Medical advice or triage logic beyond the emergency redirect line in the prompt.
  - Audio resampling code. Each transport format gets its own pre-generated filler files.
  - Refactoring files from earlier milestones except where a step lists them as MODIFY.

---

## 2. File Manifest & Exact Interfaces

### 2.0 Directory tree

```
C:\dev\clinic-voice-agent\
├── .env.example
├── .gitignore                      # .venv/, .env, credentials/, logs/, static/audio/*.wav, tests/fixtures/*.wav, __pycache__/
├── requirements.txt
├── pytest.ini
├── clinic_config.json
├── credentials\                    # gitignored; service_account.json lives here
├── logs\                           # gitignored; latency.jsonl, sheets_failed.jsonl, app.log
├── app\
│   ├── __init__.py                 # __version__ = "0.1.0"
│   ├── main.py
│   ├── settings.py
│   ├── config.py
│   ├── clock.py
│   ├── booking\
│   │   ├── __init__.py
│   │   ├── models.py
│   │   ├── base.py
│   │   ├── slots.py
│   │   ├── memory_store.py
│   │   └── google_store.py
│   ├── brain\
│   │   ├── __init__.py
│   │   ├── prompts.py
│   │   ├── llm.py
│   │   ├── tools.py
│   │   └── receptionist.py
│   ├── speech\
│   │   ├── __init__.py
│   │   ├── audio_format.py
│   │   ├── stt_sarvam.py
│   │   ├── tts_sarvam.py
│   │   └── filler.py
│   ├── transport\
│   │   ├── __init__.py
│   │   ├── protocol.py
│   │   ├── base.py
│   │   └── browser_ws.py
│   ├── pipeline\
│   │   ├── __init__.py
│   │   ├── metrics.py
│   │   └── orchestrator.py
│   └── cli\
│       ├── __init__.py
│       ├── booking_cli.py
│       ├── chat_cli.py
│       ├── tts_cli.py
│       ├── stt_cli.py
│       └── ws_probe.py
├── scripts\
│   └── generate_audio_assets.py
├── static\
│   ├── index.html
│   ├── app.js
│   ├── worklets.js                 # registers "pcm-capture" and "pcm-player" AudioWorkletProcessors
│   └── audio\                      # generated: filler_<id>_<encoding>_<rate>.wav
└── tests\
    ├── __init__.py
    ├── conftest.py
    ├── fixtures\                   # generated: ml_booking_request_16k.wav; chat_script_booking.txt (committed)
    ├── test_health.py
    ├── test_slots.py
    ├── test_booking_memory.py
    ├── test_google_store_unit.py
    ├── test_tools.py
    ├── test_receptionist.py
    ├── test_audio_format.py
    ├── test_sarvam_parsing.py
    ├── test_protocol.py
    ├── test_orchestrator.py
    └── test_hardening.py
```

### 2.1 Environment: `.env.example` — CREATE

```dotenv
# --- Required API keys ---
SARVAM_API_KEY=
GROQ_API_KEY=

# --- LLM ---
GROQ_MODEL=openai/gpt-oss-120b
GROQ_FALLBACK_MODEL=openai/gpt-oss-20b
GROQ_REASONING_EFFORT=low
GROQ_TEMPERATURE=0.3
GROQ_TIMEOUT_S=10

# --- Booking store: "google" or "memory" ---
BOOKING_STORE=google
GOOGLE_SERVICE_ACCOUNT_FILE=credentials/service_account.json
GOOGLE_SHEET_ID=
GOOGLE_SHEET_APPOINTMENTS_TAB=Appointments
GOOGLE_SHEET_CALLBACKS_TAB=Callbacks

# --- App ---
CLINIC_CONFIG_PATH=clinic_config.json
HOST=127.0.0.1
PORT=8000
LOG_LEVEL=INFO
LATENCY_LOG_PATH=logs/latency.jsonl
SHEETS_FAILED_LOG_PATH=logs/sheets_failed.jsonl
MAX_SESSION_SECONDS=900
```

`app/settings.py` — CREATE
```python
from typing import Literal
from pathlib import Path
from pydantic import SecretStr, Field
from pydantic_settings import BaseSettings, SettingsConfigDict

class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8", extra="ignore")
    sarvam_api_key: SecretStr
    groq_api_key: SecretStr
    groq_model: str = "openai/gpt-oss-120b"
    groq_fallback_model: str = "openai/gpt-oss-20b"
    groq_reasoning_effort: Literal["low", "medium", "high"] = "low"
    groq_temperature: float = Field(0.3, ge=0.0, le=1.0)
    groq_timeout_s: float = 10.0
    booking_store: Literal["google", "memory"] = "google"
    google_service_account_file: Path = Path("credentials/service_account.json")
    google_sheet_id: str = ""
    google_sheet_appointments_tab: str = "Appointments"
    google_sheet_callbacks_tab: str = "Callbacks"
    clinic_config_path: Path = Path("clinic_config.json")
    host: str = "127.0.0.1"
    port: int = 8000
    log_level: str = "INFO"
    latency_log_path: Path = Path("logs/latency.jsonl")
    sheets_failed_log_path: Path = Path("logs/sheets_failed.jsonl")
    max_session_seconds: int = 900

def get_settings() -> Settings: ...   # functools.lru_cache(maxsize=1)
```
Failure modes: missing `SARVAM_API_KEY`/`GROQ_API_KEY` → `pydantic.ValidationError` at startup (process exits non-zero). If `booking_store == "google"` and `google_sheet_id == ""` or the credentials file is missing → `ConfigError` raised from `app.main.create_app()`.

### 2.2 Clinic config: `clinic_config.json` — CREATE, and `app/config.py` — CREATE

`clinic_config.json` (sample values; the executor creates exactly this):
```json
{
  "clinic": {
    "name": "Sree Clinic",
    "name_ml": "ശ്രീ ക്ലിനിക്",
    "receptionist_name_ml": "മീര",
    "timezone": "Asia/Kolkata",
    "address_ml": "MG Road, കോട്ടയം"
  },
  "slot_minutes": 15,
  "booking_horizon_days": 14,
  "min_lead_minutes": 30,
  "max_slots_offered": 3,
  "working_hours": {
    "mon": [["09:00", "13:00"], ["16:00", "19:00"]],
    "tue": [["09:00", "13:00"], ["16:00", "19:00"]],
    "wed": [["09:00", "13:00"], ["16:00", "19:00"]],
    "thu": [["09:00", "13:00"], ["16:00", "19:00"]],
    "fri": [["09:00", "13:00"], ["16:00", "19:00"]],
    "sat": [["09:00", "13:00"]],
    "sun": []
  },
  "holidays": ["2026-12-25"],
  "doctors": [
    {
      "id": "dr_anil",
      "display_name": "Dr. Anil Kumar",
      "display_name_ml": "ഡോക്ടർ അനിൽ കുമാർ",
      "specialty": "General Physician",
      "specialty_ml": "ജനറൽ ഫിസിഷ്യൻ",
      "aliases": ["anil", "anil kumar", "അനിൽ", "അനിൽ കുമാർ", "general"],
      "calendar_id": "REPLACE_ME@group.calendar.google.com",
      "working_hours": null
    },
    {
      "id": "dr_lakshmi",
      "display_name": "Dr. Lakshmi Nair",
      "display_name_ml": "ഡോക്ടർ ലക്ഷ്മി നായർ",
      "specialty": "Paediatrician",
      "specialty_ml": "കുട്ടികളുടെ ഡോക്ടർ",
      "aliases": ["lakshmi", "lakshmi nair", "ലക്ഷ്മി", "child", "kids", "കുട്ടി"],
      "calendar_id": "REPLACE_ME_2@group.calendar.google.com",
      "working_hours": { "mon": [["10:00", "13:00"]], "wed": [["10:00", "13:00"]], "fri": [["16:00", "19:00"]] }
    }
  ],
  "keyterms": ["Sree Clinic", "ശ്രീ ക്ലിനിക്", "Anil Kumar", "Lakshmi Nair", "appointment", "paediatrician"],
  "speech": {
    "language_code": "ml-IN",
    "stt_model": "saaras:v4",
    "stt_mode": "codemix",
    "stt_stream_type": "fast",
    "stt_silence_duration_ms": 700,
    "stt_min_speech_duration_ms": 250,
    "stt_vad_threshold": 0.3,
    "tts_model": "bulbul:v3",
    "tts_speaker": "pooja",
    "tts_pace": 1.0,
    "tts_enable_preprocessing": true
  },
  "greeting_ml": "നമസ്കാരം, ശ്രീ ക്ലിനിക്കിലേക്ക് സ്വാഗതം. ഞാൻ മീര. എങ്ങനെ സഹായിക്കണം?",
  "fillers": [
    { "id": "greeting", "text": "നമസ്കാരം, ശ്രീ ക്ലിനിക്കിലേക്ക് സ്വാഗതം. ഞാൻ മീര. എങ്ങനെ സഹായിക്കണം?" },
    { "id": "checking", "text": "ഒരു നിമിഷം, ഞാൻ ചെക്ക് ചെയ്യാം..." },
    { "id": "booking", "text": "ശരി, ഞാൻ ബുക്ക് ചെയ്യുകയാണ്, ഒരു നിമിഷം..." },
    { "id": "still_there", "text": "ഹലോ, നിങ്ങൾ ലൈനിൽ ഉണ്ടോ?" },
    { "id": "tech_error", "text": "ക്ഷമിക്കണം, ഒരു ചെറിയ technical പ്രശ്നം ഉണ്ട്. ഞങ്ങളുടെ staff നിങ്ങളെ തിരിച്ചു വിളിക്കും." }
  ]
}
```
(`greeting_ml` and filler `greeting` MUST be identical strings; the config validator enforces this.)

`app/config.py`:
```python
from datetime import time, date
from typing import Literal
from pydantic import BaseModel, Field, field_validator, model_validator

class ConfigError(Exception): ...

Weekday = Literal["mon", "tue", "wed", "thu", "fri", "sat", "sun"]
HourWindow = tuple[time, time]          # parsed from ["HH:MM","HH:MM"]; start < end enforced

class ClinicInfo(BaseModel):
    name: str
    name_ml: str
    receptionist_name_ml: str
    timezone: str = "Asia/Kolkata"      # validated via zoneinfo.ZoneInfo
    address_ml: str = ""

class Doctor(BaseModel):
    id: str = Field(pattern=r"^[a-z0-9_]{2,40}$")
    display_name: str
    display_name_ml: str
    specialty: str
    specialty_ml: str
    aliases: list[str]
    calendar_id: str
    working_hours: dict[Weekday, list[HourWindow]] | None = None  # None => clinic hours

class SpeechConfig(BaseModel):
    language_code: Literal["ml-IN"] = "ml-IN"
    stt_model: Literal["saaras:v4"] = "saaras:v4"
    stt_mode: Literal["codemix", "transcribe"] = "codemix"
    stt_stream_type: Literal["fast", "balanced"] = "fast"
    stt_silence_duration_ms: int = Field(700, ge=300, le=2000)
    stt_min_speech_duration_ms: int = Field(250, ge=100, le=1000)
    stt_vad_threshold: float = Field(0.3, ge=0.0, le=1.0)
    tts_model: Literal["bulbul:v3", "bulbul:v4-flash"] = "bulbul:v3"
    tts_speaker: str = "pooja"
    tts_pace: float = Field(1.0, ge=0.5, le=2.0)
    tts_enable_preprocessing: bool = True

class FillerPhrase(BaseModel):
    id: Literal["greeting", "checking", "booking", "still_there", "tech_error"]
    text: str = Field(min_length=1, max_length=300)

class ClinicConfig(BaseModel):
    clinic: ClinicInfo
    slot_minutes: Literal[10, 15, 20, 30]
    booking_horizon_days: int = Field(ge=1, le=60)
    min_lead_minutes: int = Field(ge=0, le=240)
    max_slots_offered: int = Field(ge=1, le=5)
    working_hours: dict[Weekday, list[HourWindow]]
    holidays: list[date]
    doctors: list[Doctor] = Field(min_length=1)
    keyterms: list[str] = Field(max_length=50)       # each item <= 64 chars (validator)
    speech: SpeechConfig
    greeting_ml: str
    fillers: list[FillerPhrase]                      # all 5 ids required exactly once (validator)

    def hours_for(self, doctor: Doctor, weekday: Weekday) -> list[HourWindow]: ...
    def resolve_doctor(self, name: str | None) -> Doctor | None: ...
        # casefold + strip; matches id, display_name, display_name_ml, or any alias; also strips
        # prefixes "dr", "dr.", "doctor", "ഡോക്ടർ". Returns None when no match. Exact match first,
        # then substring containment of an alias in the input. Never fuzzy beyond that.
    def filler_text(self, filler_id: str) -> str: ...

def load_clinic_config(path: "Path") -> ClinicConfig: ...
    # raises ConfigError(f"...") wrapping FileNotFoundError / json.JSONDecodeError / pydantic.ValidationError
```
Validators (all raise `ConfigError` via `load_clinic_config`): duplicate doctor ids; overlapping windows within a day; keyterm > 64 chars; missing filler id; `greeting_ml != filler_text("greeting")`; the `bulbul:v4-flash` + `ml-IN` rule from §1.

### 2.3 Clock: `app/clock.py` — CREATE
```python
from datetime import datetime
from typing import Protocol
from zoneinfo import ZoneInfo

class Clock(Protocol):
    def now(self) -> datetime: ...          # timezone-aware, clinic tz

class SystemClock:
    def __init__(self, tz: ZoneInfo) -> None: ...
    def now(self) -> datetime: ...

class FixedClock:
    def __init__(self, fixed: datetime) -> None: ...   # tests; fixed must be tz-aware else ValueError
    def now(self) -> datetime: ...
```

### 2.4 BookingStore adapter

`app/booking/models.py` — CREATE
```python
from datetime import date, time, datetime
from pydantic import BaseModel, Field, field_validator

PHONE_RE = r"^\+91[6-9]\d{9}$"

def normalize_indian_phone(raw: str) -> str: ...
    # strips spaces, '-', '(', ')'; accepts "9876543210", "09876543210", "919876543210", "+919876543210"
    # returns "+919876543210"; raises BookingValidationError("invalid_phone") otherwise

class Slot(BaseModel):
    doctor_id: str
    doctor_name: str
    date: date
    start: time
    end: time

class AvailabilityQuery(BaseModel):
    date: date
    doctor_id: str | None = None

class AvailabilityResult(BaseModel):
    date: date
    slots: list[Slot]
    reason_if_empty: Literal["holiday", "closed", "fully_booked", "past", None] = None

class BookingRequest(BaseModel):
    patient_name: str = Field(min_length=1, max_length=80)
    phone_number: str                        # normalized via validator -> PHONE_RE
    date: date
    start: time
    doctor_id: str
    reason: str = Field(default="", max_length=200)
    session_id: str

    def booking_key(self) -> str: ...        # sha256(f"{phone}|{doctor_id}|{date.isoformat()}|{start:%H:%M}").hexdigest()[:32]

class BookingResult(BaseModel):
    booking_id: str                          # == booking_key()
    calendar_event_id: str
    doctor_id: str
    doctor_name: str
    date: date
    start: time
    end: time
    already_existed: bool = False
    sheet_logged: bool

class CallbackRequest(BaseModel):
    phone_number: str                        # normalized, same rule
    notes: str = Field(default="", max_length=500)
    session_id: str

class CallbackResult(BaseModel):
    callback_id: str                         # uuid4 hex[:12]
    logged_at: datetime

# Exceptions
class BookingStoreError(Exception): ...
class BookingValidationError(BookingStoreError):
    def __init__(self, code: str, message: str = "") -> None: ...
    # code ∈ {"invalid_phone","invalid_date","date_in_past","beyond_horizon","unknown_doctor",
    #          "outside_hours","invalid_time","not_on_slot_grid"}
class SlotUnavailableError(BookingStoreError):
    def __init__(self, alternatives: list[Slot]) -> None: ...
class StoreUnavailableError(BookingStoreError): ...   # network / 5xx / 429 after retries
```

`app/booking/base.py` — CREATE
```python
from abc import ABC, abstractmethod

class BookingStore(ABC):
    @abstractmethod
    async def get_availability(self, query: AvailabilityQuery) -> AvailabilityResult: ...
    @abstractmethod
    async def book(self, req: BookingRequest) -> BookingResult: ...
        # MUST: validate -> acquire per-doctor asyncio.Lock -> re-check freebusy -> idempotency lookup
        #       -> create -> log row. Raises SlotUnavailableError(alternatives=<= max_slots_offered same day>)
    @abstractmethod
    async def log_callback(self, req: CallbackRequest) -> CallbackResult: ...
    async def aclose(self) -> None: ...      # default no-op

def build_booking_store(settings: "Settings", cfg: "ClinicConfig", clock: "Clock") -> BookingStore: ...
    # "memory" -> InMemoryBookingStore ; "google" -> GoogleBookingStore
```

`app/booking/slots.py` — CREATE (pure functions, no I/O)
```python
def validate_request_date(d: date, cfg: ClinicConfig, now: datetime) -> None: ...
    # raises BookingValidationError("date_in_past" | "beyond_horizon")
def compute_free_slots(
    day: date, doctor: Doctor, cfg: ClinicConfig,
    busy: list[tuple[datetime, datetime]],   # tz-aware
    now: datetime,
) -> list[Slot]: ...
    # grid = each window stepped by slot_minutes; drop slots where slot.end > window.end;
    # drop slots overlapping any busy interval (half-open [start,end));
    # if day == now.date(): drop slots with start < now + min_lead_minutes;
    # holiday or no windows -> []. Sorted ascending.
def pick_offer_slots(slots: list[Slot], n: int) -> list[Slot]: ...
    # spread picks: first, middle, last when len > n; else all
```

`app/booking/memory_store.py` — CREATE
```python
class InMemoryBookingStore(BookingStore):
    def __init__(self, cfg: ClinicConfig, clock: Clock) -> None: ...
    bookings: dict[str, BookingResult]       # key = booking_key
    callbacks: list[CallbackRequest]
    def seed_busy(self, doctor_id: str, start: datetime, end: datetime) -> None: ...  # tests only
```

`app/booking/google_store.py` — CREATE
```python
SCOPES = ["https://www.googleapis.com/auth/calendar", "https://www.googleapis.com/auth/spreadsheets"]
APPOINTMENT_COLUMNS = ["logged_at_ist","booking_id","patient_name","phone","date","time","doctor_id",
                       "doctor_name","reason","calendar_event_id","status","session_id"]
CALLBACK_COLUMNS = ["logged_at_ist","callback_id","phone","notes","status","session_id"]

class GoogleBookingStore(BookingStore):
    def __init__(self, settings: Settings, cfg: ClinicConfig, clock: Clock,
                 calendar_service: Any | None = None, sheets_service: Any | None = None) -> None: ...
        # if services are None: build via service_account.Credentials.from_service_account_file(SCOPES),
        # googleapiclient.discovery.build(..., http=AuthorizedHttp(creds, http=httplib2.Http(timeout=10)),
        # cache_discovery=False). Injected services are used by unit tests (MagicMock).
    async def get_availability(self, query: AvailabilityQuery) -> AvailabilityResult: ...
        # calendar.freebusy().query(body={"timeMin","timeMax","timeZone":cfg tz,"items":[{"id":cal}...]})
    async def book(self, req: BookingRequest) -> BookingResult: ...
        # 1) idempotency: events().list(calendarId, privateExtendedProperty=f"booking_key={key}",
        #    timeMin=day start, timeMax=day end, singleEvents=True) -> non-cancelled hit => already_existed=True
        # 2) freebusy re-check for [start,end) -> busy => SlotUnavailableError
        # 3) events().insert(calendarId, body={summary:f"{patient_name} - {reason or 'Consultation'}",
        #    description: f"Phone: {phone}\nReason: {reason}\nBooked by AI receptionist (session {session_id})",
        #    start/end {dateTime, timeZone}, extendedProperties.private {booking_key, phone, session_id}})
        #    NO attendees (service accounts cannot invite without domain-wide delegation).
        # 4) sheets values().append(range=f"{tab}!A:L", valueInputOption="RAW",
        #    insertDataOption="INSERT_ROWS", body={"values":[[...APPOINTMENT_COLUMNS order...]]})
        #    Sheets failure after calendar success => sheet_logged=False, append JSON line to
        #    settings.sheets_failed_log_path, still return success.
    async def log_callback(self, req: CallbackRequest) -> CallbackResult: ...
        # append row to callbacks tab; failure => StoreUnavailableError
    async def ensure_sheet_headers(self) -> None: ...
        # if row 1 of each tab is empty, write header row; called by booking_cli "init-sheet"
```
Failure modes: every Google call runs through `_call(fn) -> Any`, which uses `asyncio.to_thread` under a per-service `asyncio.Lock` (googleapiclient objects are not thread-safe). It retries 3 attempts with 0.5 s / 1 s / 2 s backoff on `HttpError` status ∈ {429, 500, 502, 503, 504}, `TimeoutError`, `socket.timeout`, and `httplib2.ServerNotFoundError`. After the last attempt it raises `StoreUnavailableError`. `HttpError` 403/404 on a calendar → `StoreUnavailableError("calendar_access_denied:<doctor_id>")`, with no retry.

### 2.5 LLM brain

`app/brain/llm.py` — CREATE
```python
from dataclasses import dataclass
from typing import AsyncIterator, Protocol, Any

@dataclass(frozen=True)
class LLMTextDelta:
    text: str

@dataclass(frozen=True)
class LLMToolCall:
    id: str
    name: str
    arguments_json: str          # raw JSON string as produced by the model (fully assembled)

LLMChunk = LLMTextDelta | LLMToolCall

class LLMError(Exception): ...
class LLMRateLimited(LLMError): ...
class LLMTimeout(LLMError): ...

class LLMClient(Protocol):
    def stream_chat(self, messages: list[dict[str, Any]], tools: list[dict[str, Any]]) -> AsyncIterator[LLMChunk]: ...

class GroqLLMClient:
    def __init__(self, settings: Settings) -> None: ...     # groq.AsyncGroq(api_key, timeout=settings.groq_timeout_s, max_retries=0)
    async def stream_chat(self, messages, tools) -> AsyncIterator[LLMChunk]: ...
        # chat.completions.create(model, messages, tools, tool_choice="auto", stream=True,
        #   temperature, max_completion_tokens=300, parallel_tool_calls=False,
        #   extra_body={"reasoning_effort": settings.groq_reasoning_effort})
        # Ignore any `reasoning`/`reasoning_content` delta fields. Assemble tool_call deltas by index;
        # yield LLMToolCall only when finish_reason == "tool_calls" (or stream end).
        # 429 => wait min(retry-after, 2.0)s, retry once on primary; then one attempt on fallback model;
        #   then raise LLMRateLimited. Timeout => one attempt on fallback; then raise LLMTimeout.
        # Retries are allowed ONLY if no chunk has been yielded yet in this call.

class ScriptedLLMClient:
    """Test double: each call to stream_chat pops the next scripted list[LLMChunk]."""
    def __init__(self, script: list[list[LLMChunk]]) -> None: ...
    calls: list[list[dict[str, Any]]]     # captured messages per call
```

`app/brain/tools.py` — CREATE
```python
TOOL_SCHEMAS: list[dict]  # exact OpenAI "function" tool JSON below

class ToolExecutor:
    def __init__(self, store: BookingStore, cfg: ClinicConfig, clock: Clock, session_id: str) -> None: ...
    successful_booking_ids: set[str]
    async def execute(self, name: str, arguments_json: str) -> dict: ...
        # NEVER raises. Unknown tool => {"ok": False, "error": "unknown_tool"}.
        # Bad JSON / missing fields => {"ok": False, "error": "invalid_arguments", "message": "<pydantic msg>"}.
```
Exact tool schemas (`TOOL_SCHEMAS`):
```json
[
  {"type": "function", "function": {
    "name": "check_availability",
    "description": "Get free appointment slots for a date. Call this before offering any time.",
    "parameters": {"type": "object", "additionalProperties": false,
      "properties": {
        "date": {"type": "string", "description": "YYYY-MM-DD in clinic timezone"},
        "doctor_name": {"type": ["string", "null"], "description": "Doctor name as the caller said it, or null for any doctor"}
      },
      "required": ["date"]}}},
  {"type": "function", "function": {
    "name": "book_appointment",
    "description": "Book a slot. Only call after the caller confirmed name, phone, date, time and doctor.",
    "parameters": {"type": "object", "additionalProperties": false,
      "properties": {
        "patient_name": {"type": "string"},
        "phone_number": {"type": "string", "description": "10-digit Indian mobile, digits only"},
        "date": {"type": "string", "description": "YYYY-MM-DD"},
        "time_slot": {"type": "string", "description": "HH:MM 24-hour, must be a slot returned by check_availability"},
        "doctor_name": {"type": "string"},
        "reason": {"type": "string"}
      },
      "required": ["patient_name", "phone_number", "date", "time_slot", "doctor_name", "reason"]}}},
  {"type": "function", "function": {
    "name": "log_callback_request",
    "description": "Log that clinic staff should call the caller back. Use when the caller wants a human or you could not understand them twice.",
    "parameters": {"type": "object", "additionalProperties": false,
      "properties": {
        "phone_number": {"type": "string"},
        "notes": {"type": "string", "description": "Short English summary of what the caller needs"}
      },
      "required": ["phone_number", "notes"]}}}
]
```
Exact tool result contracts (JSON returned to the LLM as the `tool` message content, `ensure_ascii=False`):
```jsonc
// check_availability success
{"ok": true, "date": "2026-11-25", "weekday": "Wednesday",
 "slots": [{"doctor": "Dr. Anil Kumar", "doctor_ml": "ഡോക്ടർ അനിൽ കുമാർ", "time": "10:30"}],  // ≤ max_slots_offered, via pick_offer_slots
 "total_free": 14, "reason_if_empty": null}
// book_appointment success
{"ok": true, "booking_id": "…", "doctor_ml": "ഡോക്ടർ അനിൽ കുമാർ", "date": "2026-11-25", "time": "10:30",
 "already_existed": false}
// log_callback_request success
{"ok": true, "callback_id": "…"}
// any failure
{"ok": false, "error": "<code>", "message": "<short English>", "alternatives": [/* slots, only for slot_taken */],
 "valid_doctors": [/* only for unknown_doctor: display_name list */]}
```
Error codes: every `BookingValidationError.code`, plus `slot_taken`, `store_unavailable`, `invalid_arguments`, and `unknown_tool`.

`app/brain/prompts.py` — CREATE
```python
def build_system_prompt(cfg: ClinicConfig, now: datetime) -> str: ...
BOOKING_CLAIM_PATTERNS: list[str] = [
    r"ബുക്ക്\s*ചെയ്തി", r"ബുക്ക്\s*ആയി", r"ബുക്ക്\s*ചെയ്തു", r"കൺഫേം\s*ചെയ്തു", r"confirm\s*ചെയ്തു",
    r"(?i)\bbooked\b", r"(?i)\bconfirmed\b",
]
MARKDOWN_STRIP_RE: str = r"[*_#`>\[\]]|^\s*[-•]\s+|^\s*\d+\.\s+"
```
`build_system_prompt` returns this template, formatted. Doctors and hours are rendered as plain lines:
```text
You are {receptionist_name_ml}, the phone receptionist of {clinic_name} ({clinic_name_ml}) in Kerala.
Today is {weekday}, {today_iso}. Current time is {now_hhmm} ({timezone}).

HOW YOU SPEAK
- Speak natural, warm Kerala Malayalam like a real clinic receptionist. Write Malayalam words in Malayalam script.
- Keep common English clinic words in English letters: appointment, doctor, booking, slot, time, OK, phone number, token.
- Maximum 2 short sentences per reply, under 25 words total. Ask only one question at a time.
- This is a voice call: never use markdown, lists, emojis, brackets, or symbols. Write times like "രാവിലെ 10:30" or "വൈകുന്നേരം 4:15".
- If the caller speaks English, reply in simple English.

WHAT YOU DO
- Help the caller book an appointment. Collect: doctor (or their problem, then pick the right doctor), date, time, patient name, 10-digit mobile number, short reason.
- Resolve words like ഇന്ന്, നാളെ, മറ്റന്നാൾ, next Monday using today's date. Always pass dates as YYYY-MM-DD and times as HH:MM (24-hour) to tools.
- ALWAYS call check_availability before suggesting any time. Offer at most {max_slots} times. Never invent slots or doctors.
- Before calling book_appointment, read back the name, doctor, date, time, and phone number (in groups: 98765 43210) once and get a clear yes.
- NEVER say the appointment is booked or confirmed until book_appointment returns "ok": true. If it returns "ok": false, apologise briefly and offer the alternatives.
- If the caller asks for a human, or you could not understand them twice in a row, offer a callback, ask for their number, and call log_callback_request.
- Do not give medical advice. If the caller describes an emergency (chest pain, breathing trouble, heavy bleeding, unconscious), tell them to call 108 or go to the nearest emergency room immediately.

DOCTORS
{doctor_lines}          # "- Dr. Anil Kumar (ഡോക്ടർ അനിൽ കുമാർ), General Physician: Mon 09:00-13:00, 16:00-19:00; ..."
CLINIC HOURS
{hours_lines}
HOLIDAYS: {holidays_csv}
```

`app/brain/receptionist.py` — CREATE
```python
from dataclasses import dataclass, field

@dataclass(frozen=True)
class BrainTextDelta:      # sanitized text safe for TTS (one sentence or fragment)
    text: str
@dataclass(frozen=True)
class BrainToolStarted:
    name: str
    arguments: dict
@dataclass(frozen=True)
class BrainToolFinished:
    name: str
    result: dict
    duration_ms: float
@dataclass(frozen=True)
class BrainTurnComplete:
    spoken_text: str
    llm_first_token_ms: float | None
    fallback_used: bool

BrainEvent = BrainTextDelta | BrainToolStarted | BrainToolFinished | BrainTurnComplete

@dataclass
class ConversationState:
    session_id: str
    messages: list[dict] = field(default_factory=list)   # OpenAI-format history, excludes system prompt
    failed_understandings: int = 0                        # consecutive
    callback_logged: bool = False

class ReceptionistBrain:
    MAX_TOOL_ROUNDS: int = 4
    def __init__(self, llm: LLMClient, tools: ToolExecutor, cfg: ClinicConfig, clock: Clock) -> None: ...
    def start(self, state: ConversationState) -> None: ...
        # appends {"role":"assistant","content": cfg.greeting_ml}
    async def respond(self, state: ConversationState, user_text: str) -> AsyncIterator[BrainEvent]: ...
    def note_not_understood(self, state: ConversationState) -> None: ...   # increments failed_understandings
```
`respond` algorithm (deterministic):
1. Append `{"role":"user","content":user_text}` to a **turn-local buffer** `turn_msgs`, and reset `state.failed_understandings = 0` if `user_text` contains ≥ 2 letters.
2. If `state.failed_understandings >= 2` and `not state.callback_logged`: append a `{"role":"system","content":"The caller was not understood twice. Offer a callback now and ask for their phone number."}` message to `turn_msgs`.
3. Loop ≤ `MAX_TOOL_ROUNDS`: call `llm.stream_chat([system] + state.messages + turn_msgs, TOOL_SCHEMAS)`.
   - For text deltas, accumulate them in a sentence buffer and split on the regex `(?<=[.!?।])\s+` or when the buffer exceeds 120 chars at a whitespace. Each sentence: apply `MARKDOWN_STRIP_RE` removal. If it matches any `BOOKING_CLAIM_PATTERNS` while `tools.successful_booking_ids` is empty, **drop the sentence** and log a WARNING `booking_claim_blocked`. Otherwise yield `BrainTextDelta`.
   - For tool calls, yield `BrainToolStarted` and execute. `book_appointment` runs inside `asyncio.shield(...)` so barge-in cannot abort a half-written booking. Append the assistant `tool_calls` message and the `tool` result message to `turn_msgs`, yield `BrainToolFinished`, and loop.
   - With no tool call, break.
4. If rounds are exhausted, or `LLMError` is raised before any text was yielded: yield `BrainTextDelta(cfg.filler_text("tech_error"))` and set `fallback_used=True`.
5. `finally` (also on `CancelledError`): commit `turn_msgs` to `state.messages` with the **rollback rule**. Drop any trailing assistant `tool_calls` message lacking its matching `tool` result(s). Append `{"role":"assistant","content": spoken_text_so_far}` only if non-empty. Set `state.callback_logged=True` if a `log_callback_request` returned ok. Re-raise `CancelledError`.
6. Yield `BrainTurnComplete` (not on cancellation).

### 2.6 Speech (Sarvam)

`app/speech/audio_format.py` — CREATE
```python
from typing import Literal
from pydantic import BaseModel

class AudioFormat(BaseModel, frozen=True):
    encoding: Literal["linear16", "mulaw"]
    sample_rate: Literal[8000, 16000, 22050, 24000]
    channels: Literal[1] = 1
    @property
    def bytes_per_sample(self) -> int: ...      # linear16 -> 2, mulaw -> 1
    def bytes_for_ms(self, ms: int) -> int: ...
    def duration_ms(self, n_bytes: int) -> float: ...

BROWSER_INPUT = AudioFormat(encoding="linear16", sample_rate=16000)
BROWSER_OUTPUT = AudioFormat(encoding="linear16", sample_rate=24000)

def strip_wav_header(data: bytes) -> bytes: ...
    # if data[:4] == b"RIFF": locate b"data" chunk and return bytes after its 8-byte header; else return data
def read_wav_pcm(path: Path) -> tuple[bytes, AudioFormat]: ...   # via `wave`; raises ValueError if not mono 16-bit
def write_wav_pcm(path: Path, pcm: bytes, fmt: AudioFormat) -> None: ...  # linear16 only, else ValueError
def chunk_bytes(data: bytes, chunk_size: int) -> list[bytes]: ...
def silence(fmt: AudioFormat, ms: int) -> bytes: ...
```

`app/speech/stt_sarvam.py` — CREATE
```python
STT_URL = "wss://api.sarvam.ai/speech-to-text-realtime/ws"

@dataclass(frozen=True)
class STTSpeechStarted:  utterance_idx: int
@dataclass(frozen=True)
class STTSpeechEnded:    utterance_idx: int
@dataclass(frozen=True)
class STTPartial:        utterance_idx: int; text: str
@dataclass(frozen=True)
class STTFinal:          utterance_idx: int; text: str
@dataclass(frozen=True)
class STTFailure:        code: str; message: str; fatal: bool
STTEvent = STTSpeechStarted | STTSpeechEnded | STTPartial | STTFinal | STTFailure

class STTClient(Protocol):
    async def connect(self) -> None: ...
    async def send_audio(self, chunk: bytes) -> None: ...
    def events(self) -> AsyncIterator[STTEvent]: ...
    async def close(self) -> None: ...

def build_stt_url(cfg: ClinicConfig, fmt: AudioFormat) -> str: ...
def parse_stt_message(raw: str) -> STTEvent | None: ...   # pure; unknown events -> None

class SarvamSTTClient:
    def __init__(self, api_key: str, cfg: ClinicConfig, fmt: AudioFormat) -> None: ...
```
Wire contract (authoritative):
- Connect: `websockets.asyncio.client.connect(build_stt_url(...), additional_headers={"Api-Subscription-Key": key}, max_size=2**20, open_timeout=10, ping_interval=None)`.
- Query string (built with `urllib.parse.urlencode`): `language_code=ml-IN`, `model=saaras:v4`, `mode=codemix`, `stream_type=fast`, `endpointing=vad`, `encoding=linear16|mulaw` (from `fmt`), `sample_rate=16000|8000`, `threshold`, `silence_duration_ms`, `min_speech_duration_ms`, `keyterms=<json.dumps(cfg.keyterms, ensure_ascii=False)>`.
- Client → server: `{"event":"audio_input","audio":"<base64 of raw PCM chunk>"}` with chunks of **100 ms** (3200 bytes at 16 kHz linear16); `{"event":"ping"}` every 20 s; `{"event":"end"}` on close.
- Server → client mapping: `vad.speech_start`→`STTSpeechStarted`, `vad.speech_end`→`STTSpeechEnded`, `transcript.partial`→`STTPartial`, `transcript.final`→`STTFinal`, `error`→`STTFailure(code, message, fatal=is_fatal)`. Ignore `session.begin`, `pong`, `config.updated`, and `session.end`; log them at DEBUG.
- Error codes to expect: `invalid_request`, `invalid_model`, `invalid_subscription_key`, `inactivity_timeout`, `chunk_too_large`, `invalid_config`. Close code 4000 means a bad sample rate, which maps to `STTFailure("invalid_config", ..., fatal=True)`.

`app/speech/tts_sarvam.py` — CREATE
```python
TTS_WS_URL = "wss://api.sarvam.ai/text-to-speech/ws"
TTS_REST_URL = "https://api.sarvam.ai/text-to-speech"

class TTSError(Exception): ...

class TTSClient(Protocol):
    async def warm(self) -> None: ...
    def synthesize_stream(self, text_chunks: AsyncIterator[str]) -> AsyncIterator[bytes]: ...
    async def aclose(self) -> None: ...

def build_tts_config_message(cfg: ClinicConfig, fmt: AudioFormat) -> dict: ...  # pure
def parse_tts_message(raw: str) -> tuple[Literal["audio", "final", "error", "other"], bytes | str | None]: ...  # pure

class SarvamTTSClient:
    def __init__(self, api_key: str, cfg: ClinicConfig, fmt: AudioFormat) -> None: ...
    async def warm(self) -> None: ...
        # opens + configures ONE spare connection so the next turn skips the handshake
    def synthesize_stream(self, text_chunks: AsyncIterator[str]) -> AsyncIterator[bytes]: ...
        # takes the spare connection (or opens one), spawns warm() for the next turn,
        # sends {"type":"text","data":{"text":chunk}} per chunk, then {"type":"flush"} when text_chunks ends,
        # yields raw PCM (strip_wav_header applied to every decoded chunk) until event_type=="final".
        # The connection is single-use: closed in `finally` (also on CancelledError) -> no stale audio.

async def synthesize_rest_wav(api_key: str, text: str, cfg: ClinicConfig, sample_rate: int) -> bytes: ...
    # httpx POST TTS_REST_URL, headers {"api-subscription-key": key}, json:
    # {"text", "target_language_code": cfg.speech.language_code, "speaker", "model": cfg.speech.tts_model,
    #  "pace", "speech_sample_rate": sample_rate, "enable_preprocessing"} -> base64-decode resp["audios"][0] (WAV bytes)
    # non-2xx -> TTSError(f"{status}: {body[:200]}"); timeout 20 s
```
Wire contract (authoritative):
- Connect: `f"{TTS_WS_URL}?model={cfg.speech.tts_model}&send_completion_event=true"`, header `Api-Subscription-Key`.
- First message (from `build_tts_config_message`): `{"type":"config","data":{"language_code":"ml-IN","speaker":"pooja","pace":1.0,"speech_sample_rate":"24000","output_audio_codec":"linear16","enable_preprocessing":true,"min_buffer_size":30,"max_chunk_length":150}}`. `speech_sample_rate` is a **string**. Codec is `linear16` or `mulaw` from `fmt.encoding`.
- Text messages are ≤ 2,500 chars. Longer text raises `TTSError("text_too_long")`.
- Server messages: `{"type":"audio","data":{"audio":"<b64>","content_type":...}}`, `{"type":"event","data":{"event_type":"final"}}`, `{"type":"error","data":{"message","code"}}`. An error maps to `TTSError(f"{code}: {message}")`.
- Idle spare connections: send `{"type":"ping"}` every 30 s; the server closes after 60 s idle (code 408).

`app/speech/filler.py` — CREATE
```python
class FillerBank:
    def __init__(self, audio_dir: Path, fmt: AudioFormat) -> None: ...
    def load(self, required_ids: list[str]) -> None: ...
        # reads static/audio/filler_<id>_<encoding>_<rate>.wav for each id;
        # missing file -> FileNotFoundError(f"run scripts/generate_audio_assets.py: missing {path}")
    def get(self, filler_id: str) -> bytes: ...    # raw PCM; KeyError if not loaded
def filler_path(audio_dir: Path, filler_id: str, fmt: AudioFormat) -> Path: ...
```

`scripts/generate_audio_assets.py` — CREATE. CLI: `python -m scripts.generate_audio_assets [--fixtures] [--force]`. Generates `static/audio/filler_<id>_linear16_24000.wav` for every `cfg.fillers` item via `synthesize_rest_wav(..., sample_rate=24000)`, skipping existing files unless `--force`. With `--fixtures` it also writes `tests/fixtures/ml_booking_request_16k.wav` (text: `"നാളെ രാവിലെ ഡോക്ടർ അനിൽ കുമാറിനെ കാണാൻ ഒരു appointment വേണം."`, 16000 Hz) and `tests/fixtures/ml_interrupt_16k.wav` (text: `"ഒരു മിനിറ്റ്, വൈകുന്നേരം പറ്റുമോ?"`, 16000 Hz). Prints one line per file: `WROTE <path> <duration_ms>ms` or `SKIP <path>`. (`scripts\__init__.py` scaffold required.)

### 2.7 AudioTransport adapter + browser protocol

`app/transport/protocol.py` — CREATE (the browser ↔ FastAPI contract)
```python
from typing import Literal, Annotated
from pydantic import BaseModel, Field, TypeAdapter

# ---- Client -> Server (JSON text frames) ----
class ClientStart(BaseModel):
    type: Literal["start"]
    sample_rate: Literal[16000]
    encoding: Literal["linear16"]
    client_version: str
class ClientStop(BaseModel):
    type: Literal["stop"]
class ClientPlaybackDone(BaseModel):
    type: Literal["playback_done"]
    turn_id: int
ClientEvent = Annotated[ClientStart | ClientStop | ClientPlaybackDone, Field(discriminator="type")]
CLIENT_EVENT_ADAPTER = TypeAdapter(ClientEvent)
# Client -> Server binary frames: raw PCM16LE mono 16 kHz, 20–200 ms per frame (640–6400 bytes). Larger -> close 1009.

# ---- Server -> Client (JSON text frames) ----
class ServerSession(BaseModel):
    type: Literal["session"] = "session"
    session_id: str
    output_sample_rate: Literal[24000]
    output_encoding: Literal["linear16"]
class ServerState(BaseModel):
    type: Literal["state"] = "state"
    state: Literal["idle", "listening", "thinking", "speaking"]
class ServerTranscript(BaseModel):
    type: Literal["transcript"] = "transcript"
    role: Literal["user", "assistant"]
    text: str
    final: bool
    turn_id: int
class ServerAudioStart(BaseModel):
    type: Literal["audio_start"] = "audio_start"
    turn_id: int
class ServerAudioEnd(BaseModel):
    type: Literal["audio_end"] = "audio_end"
    turn_id: int
class ServerClear(BaseModel):            # barge-in: drop all buffered audio with turn_id <= this
    type: Literal["clear"] = "clear"
    turn_id: int
class ServerTool(BaseModel):
    type: Literal["tool"] = "tool"
    name: str
    status: Literal["started", "ok", "error"]
class ServerMetrics(BaseModel):
    type: Literal["metrics"] = "metrics"
    turn_id: int
    stt_ms: float | None
    llm_first_token_ms: float | None
    tool_ms: float | None
    tts_first_audio_ms: float | None
    e2e_ms: float | None
class ServerError(BaseModel):
    type: Literal["error"] = "error"
    code: Literal["stt_unavailable", "llm_unavailable", "tts_unavailable", "store_unavailable",
                  "bad_message", "session_timeout", "internal"]
    message: str
    fatal: bool
ServerEvent = ServerSession | ServerState | ServerTranscript | ServerAudioStart | ServerAudioEnd | ServerClear | ServerTool | ServerMetrics | ServerError

# Server -> Client binary frames: 4-byte little-endian uint32 turn_id header + PCM16LE mono 24 kHz payload.
def pack_audio_frame(turn_id: int, pcm: bytes) -> bytes: ...     # struct.pack("<I", turn_id) + pcm
def unpack_audio_frame(frame: bytes) -> tuple[int, bytes]: ...   # ValueError if len < 4
```

`app/transport/base.py` — CREATE
```python
from abc import ABC, abstractmethod
from typing import AsyncIterator

class TransportClosed(Exception): ...

class AudioTransport(ABC):
    """One caller connection. Phase 2 telephony adapters (Exotel/Plivo, 8 kHz mulaw/linear16) implement this
    same ABC; the orchestrator never touches transport-specific framing."""
    input_format: AudioFormat
    output_format: AudioFormat
    @abstractmethod
    async def accept(self) -> None: ...                          # handshake; raises TransportClosed
    @abstractmethod
    def incoming(self) -> AsyncIterator[bytes | ClientEvent]: ...   # caller audio (input_format) or control events
    @abstractmethod
    async def send_audio(self, pcm: bytes, turn_id: int) -> None: ...   # output_format bytes
    @abstractmethod
    async def send_event(self, event: ServerEvent) -> None: ...
    @abstractmethod
    async def clear_playback(self, turn_id: int) -> None: ...   # must stop caller-side playback ASAP
    @abstractmethod
    async def close(self, code: int = 1000, reason: str = "") -> None: ...
    # All send_* methods on a closed transport: silently no-op (never raise into the pipeline).
```

`app/transport/browser_ws.py` — CREATE
```python
class BrowserWebSocketTransport(AudioTransport):
    input_format = BROWSER_INPUT
    output_format = BROWSER_OUTPUT
    MAX_FRAME_BYTES = 6400
    def __init__(self, websocket: "starlette.websockets.WebSocket", allowed_origins: set[str]) -> None: ...
    # accept(): Origin header must be in allowed_origins = {f"http://127.0.0.1:{port}", f"http://localhost:{port}"}
    #   else close(1008,"origin"). The first message must be ClientStart within 5 s, else close(1008,"no start").
    # incoming(): yields bytes for binary frames; parses text via CLIENT_EVENT_ADAPTER;
    #   invalid JSON -> send ServerError(code="bad_message", fatal=False) and continue.
    # clear_playback(t): send_event(ServerClear(turn_id=t)).
    # Sends are serialized with an asyncio.Lock (Starlette websockets are not concurrency-safe for sends).
```

### 2.8 Pipeline

`app/pipeline/metrics.py` — CREATE
```python
@dataclass
class TurnMetrics:
    session_id: str
    turn_id: int
    t_speech_end: float | None = None        # time.perf_counter() at STTSpeechEnded
    t_stt_final: float | None = None
    t_llm_first_token: float | None = None
    t_tool_start: float | None = None
    t_tool_end: float | None = None
    t_first_text_queued: float | None = None # first BrainTextDelta put on the TTS queue
    t_tts_first_audio: float | None = None   # first TTS PCM chunk sent (filler excluded)
    tool_ms_total: float = 0.0
    tools: list[str] = field(default_factory=list)
    interrupted: bool = False
    fallback_used: bool = False
    def to_event(self) -> ServerMetrics: ...      # ms deltas exactly as defined in §3 "Latency definitions";
                                                  # any delta with a None operand -> None
    def to_json_line(self) -> str: ...

class MetricsSink:
    def __init__(self, path: Path) -> None: ...   # creates parent dir
    def write(self, m: TurnMetrics) -> None: ...  # append one JSON line, UTF-8; IOError -> log WARNING, never raise
```

`app/pipeline/orchestrator.py` — CREATE
```python
STTFactory = Callable[[AudioFormat], STTClient]
TTSFactory = Callable[[AudioFormat], TTSClient]

class VoiceSession:
    INACTIVITY_PROMPT_S: float = 20.0       # play "still_there" once
    INACTIVITY_HANGUP_S: float = 45.0       # after prompt: send ServerError(session_timeout, fatal=True), close
    def __init__(self, transport: AudioTransport, stt_factory: STTFactory, tts_factory: TTSFactory,
                 brain: ReceptionistBrain, fillers: FillerBank, cfg: ClinicConfig,
                 metrics: MetricsSink, session_id: str, max_session_s: int) -> None: ...
    turn_id: int                             # starts 0 (greeting), increments per response turn
    async def run(self) -> None: ...
    async def _handle_speech_started(self) -> None: ...     # barge-in
    async def _start_turn(self, user_text: str) -> None: ...
    async def _run_turn(self, turn_id: int, user_text: str, m: TurnMetrics) -> None: ...
    async def _play_pcm(self, turn_id: int, pcm: bytes) -> None: ...   # chunks of 100 ms of output_format
```
`run()` structure: `transport.accept()` → send `ServerSession` → `brain.start(state)` → play the `greeting` filler as turn 0 (`audio_start` / frames / `audio_end`) → state `listening`. Then run concurrently under one `asyncio.TaskGroup`:
- `_pump_mic`: `transport.incoming()` → bytes go to `stt.send_audio`. `ClientStop` ends the session. `ClientPlaybackDone(turn_id == self.turn_id)` sets state `listening`.
- `_pump_stt`: `stt.events()` → `STTSpeechStarted` → `_handle_speech_started()`; `STTPartial` → `ServerTranscript(role=user, final=False)`; `STTFinal` → non-empty: `_start_turn(text)`, empty: `brain.note_not_understood`; `STTFailure(fatal)` → reconnect rule (§3).
- `_watchdog`: inactivity + `max_session_s`.

`_handle_speech_started`: if `self._turn_task` is running → `self._turn_task.cancel()` and `await` it (suppress `CancelledError`), `m.interrupted=True`. Always `await transport.clear_playback(self.turn_id)`. State → `listening`.

`_run_turn`: state `thinking`. Then `brain.respond(...)`:
- `BrainTextDelta` → put on the `asyncio.Queue[str|None]` feeding `tts.synthesize_stream`. The first delta sends `audio_start` + state `speaking`.
- `BrainToolStarted` → `ServerTool(started)`. If **no text has been queued yet this turn**, `_play_pcm(filler "checking" if name=="check_availability" else "booking" if name=="book_appointment" else none)`.
- `BrainToolFinished` → `ServerTool(ok|error)`.
- `BrainTurnComplete` → queue `None` (ends TTS), and send the assistant `ServerTranscript(final=True)`.

The TTS consumer task forwards PCM via `transport.send_audio(pcm, turn_id)`, then `audio_end`. Metrics are written in `finally`.

### 2.9 App entry + CLIs

`app/main.py` — CREATE (M1) / MODIFY (M4)
```python
def create_app(settings: Settings | None = None) -> FastAPI: ...
    # lifespan: load cfg, build store, (M4) load FillerBank(BROWSER_OUTPUT) + warm nothing global
    # routes:
    #   GET /health -> 200 {"status":"ok","version":__version__,"clinic":cfg.clinic.name,"store":settings.booking_store}
    #   GET /health/ready -> 200 {"ready":true} | 503 {"ready":false,"problems":[...]}  (no network calls:
    #        checks config loaded, creds file exists if google, filler wavs exist (M4+))
    #   WS  /ws (M4) -> BrowserWebSocketTransport + VoiceSession(...).run()
    #   GET / and /static/* -> StaticFiles(directory="static", html=True) mounted at "/" LAST
app = create_app()   # module-level for `uvicorn app.main:app`
```
Run command (all milestones): `.venv\Scripts\python -m uvicorn app.main:app --host 127.0.0.1 --port 8000`. **No `--reload`** (it spawns a second process and doubles RAM).

CLIs (all `argparse`, all exit 0 on success, 1 on handled failure, print exactly the lines named in pass criteria):
- `app/cli/booking_cli.py`: subcommands `init-sheet`; `slots --date YYYY-MM-DD [--doctor NAME]` (prints JSON of `AvailabilityResult`); `book --name --phone --date --time --doctor [--reason]` (prints JSON of `BookingResult`); `callback --phone --notes`. Flag `--store memory|google` overrides env.
- `app/cli/chat_cli.py`: `[--store memory|google] [--script PATH]`. Interactive text REPL over `ReceptionistBrain`. Prints `ASSISTANT: <text>`, `TOOL <name> ok=<true|false> <compact json>`. With `--script`, it feeds each non-empty line as a user turn and exits at EOF.
- `app/cli/tts_cli.py`: `--text TEXT --out PATH [--rate 24000|16000]`. Streams via `SarvamTTSClient`, writes WAV, prints `TTS_OK bytes=<n> first_audio_ms=<x> duration_ms=<y>`.
- `app/cli/stt_cli.py`: `--wav PATH`. Streams a 16 kHz mono WAV in real-time-paced 100 ms chunks + 1500 ms silence, prints `PARTIAL: ...` lines then `FINAL: <text>` and `STT_OK utterances=<n>`. Times out after 30 s with `STT_FAIL timeout`.
- `app/cli/ws_probe.py`: `--wav PATH [--barge-in-wav PATH] [--url ws://127.0.0.1:8000/ws]`. Acts as a fake browser (sets `Origin: http://127.0.0.1:8000`) and prints `PROBE PASS ...` or `PROBE FAIL <reason>`.

### 2.10 Browser UI: `static/index.html`, `static/app.js`, `static/worklets.js` — CREATE

DOM contract (Playwright verifies these IDs):
- `#status` (text ∈ `Idle | Connecting | Listening | Thinking | Speaking | Error`, plus `data-state` attribute), `#start-btn`, `#stop-btn` (disabled until connected), `#transcript` (`<ol>`; each `<li class="user|assistant" data-final="true|false">`), `#metrics` (last turn's latencies), `#error` (hidden unless error).
- `window.__voiceAgent = { version: "0.1.0", state: <string> }` for test introspection.

`worklets.js` registers:
- `pcm-capture`: receives Float32 at the context rate. The capture `AudioContext` is created with `{ sampleRate: 16000 }`, so no resampling is needed. It converts to Int16 (clamped), batches **1600 samples (100 ms)**, posts `ArrayBuffer` (transferable), and also posts `{rms}` per batch.
- `pcm-player`: ring buffer of Float32 (capacity 30 s at 24 kHz). Messages: `{type:"push", turnId, samples}`, `{type:"clear"}`. It posts `{type:"drained"}` when the buffer empties after having data.

`app.js` behavior:
1. Start: `getUserMedia({audio:{channelCount:1, echoCancellation:true, noiseSuppression:true, autoGainControl:true}})`. Capture context at 16 kHz, playback context `{ sampleRate: 24000 }`. Then open `ws://${location.host}/ws` with `binaryType="arraybuffer"` and send `ClientStart` `{type:"start",sample_rate:16000,encoding:"linear16",client_version:"0.1.0"}`.
2. Mic frames → `ws.send(arrayBuffer)` only when `ws.readyState===OPEN`.
3. Binary from server: unpack the uint32 LE `turnId`. **Drop if `turnId < currentTurnId`**, where `currentTurnId` = max of `audio_start.turn_id` and `clear.turn_id + 1` seen. Otherwise convert Int16 → Float32 and push to the player.
4. `clear` → post `{type:"clear"}` to the player immediately and set `currentTurnId = clear.turn_id + 1`.
5. Local instant duck (before server VAD confirms): while state is `speaking`, if mic `rms > 0.04` for 3 consecutive batches (300 ms), set the player gain to 0.2. Restore to 1.0 if no `clear` arrives within 800 ms.
6. Player `drained` after `audio_end` → send `{type:"playback_done",turn_id}` and show `Listening`.
7. Stop: send `{type:"stop"}`, close the ws, stop tracks, close both AudioContexts.
No frameworks, no CDN imports, no build step. ES2020 only.

---

## 3. Edge Cases & Invariants

**Booking correctness**
- The assistant never speaks a booking confirmation unless `book_appointment` returned `"ok": true` in this session. This is enforced by the prompt **and** by the `BOOKING_CLAIM_PATTERNS` sentence filter in `ReceptionistBrain`.
- `book()` is idempotent per `booking_key` (phone+doctor+date+time). A retry returns the existing event with `already_existed=true` and does not create a duplicate.
- Double-booking guard: a per-doctor `asyncio.Lock` wraps freebusy re-check + insert. This is single-process only, which is acceptable for v1.
- Google Calendar is the source of truth. A Sheets append failure never fails the booking (`sheet_logged=false` + replay line in `logs/sheets_failed.jsonl`).
- `time_slot` must lie on the slot grid and inside working hours (`not_on_slot_grid` / `outside_hours`). The date must satisfy `today ≤ date ≤ today + booking_horizon_days` (`date_in_past` / `beyond_horizon`), and today's slots respect `min_lead_minutes`. All date math uses `cfg.clinic.timezone` via `Clock`. Never call naive `datetime.now()` outside `clock.py`.
- `book_appointment` is wrapped in `asyncio.shield`. On barge-in it still completes, and its result is committed to history.

**Conversation state**
- History commit uses the rollback rule (§2.5 step 5), so the Groq API never receives an assistant `tool_calls` message without its `tool` responses.
- A tool round limit of 4 per turn. After that, speak the `tech_error` filler text.
- Failed understanding = an `STTFinal` with < 2 letters, or a tool result with `error == "invalid_arguments"`. Two consecutive failures inject the callback system instruction. A successful, understood user turn resets the counter.

**Audio / latency**
- Every server→browser audio frame carries `turn_id`. The browser drops stale frames, so a cancelled turn can never leak audio.
- On every `STTSpeechStarted`, the server sends `clear(turn_id=current)`, even if no turn is running, because the browser may still be playing a finished turn.
- Barge-in cancellation order: cancel the turn task, then await it (≤ 500 ms timeout, then log a WARNING and move on), then `clear_playback`. The TTS WebSocket for the cancelled turn closes in its `finally` (single-use connections).
- Filler plays only if no `BrainTextDelta` has been queued in the current turn, and at most once per turn.
- `strip_wav_header` runs on every TTS chunk (Sarvam may wrap `linear16` in WAV).
- TTS output and filler files are always in `transport.output_format`. v1 = linear16 @ 24 kHz. Phase 2 telephony regenerates fillers for its format, with no runtime resampling.
- Latency definitions (ms, from `time.perf_counter`): `stt_ms = t_stt_final − t_speech_end`; `llm_first_token_ms = t_llm_first_token − t_stt_final`; `tool_ms = t_tool_end − t_tool_start` (summed over tools); `tts_first_audio_ms = t_tts_first_audio − (t_first_text_queued)`; `e2e_ms = t_tts_first_audio − t_speech_end`. Filler audio does **not** count as first audio.

**Resilience**
- STT fatal error or socket drop: reconnect once (new `SarvamSTTClient`). A second failure sends `ServerError(stt_unavailable, fatal=True)`, plays `tech_error`, and closes.
- TTS error mid-turn: stop that turn's audio and play the `tech_error` filler. The session continues.
- `LLMRateLimited`/`LLMTimeout` after fallback: speak `tech_error` text via filler PCM (not TTS). The session continues.
- `StoreUnavailableError` → tool result `{"ok":false,"error":"store_unavailable"}`. The LLM offers a callback. If `log_callback` also fails, write the callback to `logs/sheets_failed.jsonl` with `"kind":"callback"`.
- Every external call has a timeout: Sarvam WS open 10 s, TTS first audio 8 s (else `TTSError("first_audio_timeout")`), Groq 10 s, Google 10 s per HTTP call.

**Security / env**
- Server binds `127.0.0.1` only. `/ws` enforces the Origin allowlist. API keys never reach the browser and are never logged (`SecretStr`).
- Logs mask phone numbers to `+91******3210` using `mask_phone()` in `app/booking/models.py`. Sheets/Calendar store full numbers, which is intended.
- Max inbound frame 6400 bytes. Max session `MAX_SESSION_SECONDS`. One `VoiceSession` per WebSocket; no shared mutable state between sessions except the `BookingStore` (locks inside).
- Startup fails fast (non-zero exit) on: missing API keys, invalid `clinic_config.json`, missing credentials file or sheet ID when `BOOKING_STORE=google`, and (M4+) missing filler WAVs.
- No `print()` in `app/` outside `app/cli/`. Use `logging`, configured in `create_app()` to stdout + `logs/app.log`.

---

## 4. Sequential Execution Milestones

> Common test command: `.venv\Scripts\python -m pytest -m "not live" -q`. `pytest.ini` content:
> ```ini
> [pytest]
> asyncio_mode = auto
> asyncio_default_fixture_loop_scope = function
> testpaths = tests
> markers =
>     live: hits real external APIs (Sarvam/Groq/Google); requires .env
> ```
> `tests/conftest.py` provides these fixtures: `cfg` (loads `clinic_config.json`), `fixed_clock` (`FixedClock(2026-11-24 10:00 Asia/Kolkata)`, a Tuesday), `memory_store`, and `settings_memory` (Settings with `BOOKING_STORE=memory` and dummy keys via `monkeypatch.setenv`).

### Milestone 1: Skeleton, Config, Healthcheck, BookingStore

**Step 1.1 — Environment**
- **Files touched:** `requirements.txt`, `.env.example` (+ scaffold `.gitignore`, `pytest.ini`, all `__init__.py` in the tree, empty dirs `credentials\`, `logs\`, `static\audio\`, `tests\fixtures\`)
- **Exact tasks:**
  1. `py -3.11 -m venv .venv`
  2. Write `requirements.txt` with exactly the pins in §1.
  3. `.venv\Scripts\python -m pip install -r requirements.txt`
  4. Copy `.env.example` to `.env` (user fills keys later).
- **Verification command:**
```powershell
.venv\Scripts\python -c "import fastapi, uvicorn, websockets, groq, googleapiclient, pydantic_settings, zoneinfo; zoneinfo.ZoneInfo('Asia/Kolkata'); print('ENV_OK', fastapi.__version__, websockets.__version__)"
```
- **Pass criteria:** stdout starts with `ENV_OK 0.115.6 14.1`; exit code 0.

**Step 1.2 — Settings, clinic config, clock**
- **Files touched:** `app/settings.py`, `app/config.py`, `app/clock.py` (+ `clinic_config.json` data file)
- **Exact tasks:**
  1. Implement §2.1 `Settings` and §2.2 models, validators, `resolve_doctor`, `hours_for`, `filler_text`, `load_clinic_config`.
  2. Implement §2.3 clocks.
  3. Write `clinic_config.json` exactly as §2.2.
- **Verification command:**
```powershell
.venv\Scripts\python -c "from pathlib import Path; from app.config import load_clinic_config as L; c=L(Path('clinic_config.json')); print('CFG_OK', len(c.doctors), c.resolve_doctor('ഡോക്ടർ ലക്ഷ്മി').id, c.resolve_doctor('Dr. Anil').id, c.resolve_doctor('nobody'))"
```
- **Pass criteria:** stdout exactly `CFG_OK 2 dr_lakshmi dr_anil None`; exit code 0.

**Step 1.3 — FastAPI healthcheck**
- **Files touched:** `app/main.py`, `tests/conftest.py`, `tests/test_health.py`
- **Exact tasks:**
  1. Implement `create_app()` with `/health` and `/health/ready` only (no `/ws`, and no StaticFiles yet unless `static/` exists).
  2. Tests: `/health` returns 200 with `status=="ok"` and `store=="memory"`. `/health/ready` returns 200 under `settings_memory`. With `BOOKING_STORE=google` and a missing creds file, `create_app()` raises `ConfigError`.
- **Verification command:**
```powershell
.venv\Scripts\python -m pytest tests/test_health.py -q
```
- **Pass criteria:** `3 passed`, exit code 0.

**Step 1.4 — Booking contracts + slot engine**
- **Files touched:** `app/booking/models.py`, `app/booking/base.py`, `app/booking/slots.py`
- **Exact tasks:**
  1. Implement §2.4 models, exceptions, `normalize_indian_phone`, `mask_phone`, `booking_key`.
  2. Implement `BookingStore` ABC and `build_booking_store`. The memory/google imports are lazy inside the function.
  3. Implement `validate_request_date`, `compute_free_slots`, `pick_offer_slots`.
- **Verification command:**
```powershell
.venv\Scripts\python -c "from app.booking.models import normalize_indian_phone as n, mask_phone as m; print('BOOK_MODELS_OK', n('098765 43210'), m('+919876543210'))"
```
- **Pass criteria:** stdout exactly `BOOK_MODELS_OK +919876543210 +91******3210`; exit code 0.

**Step 1.5 — In-memory store + tests**
- **Files touched:** `app/booking/memory_store.py`, `tests/test_slots.py`, `tests/test_booking_memory.py`
- **Exact tasks:**
  1. Implement `InMemoryBookingStore`, following the §2.4 `book` order exactly.
  2. `test_slots.py` (≥ 6 tests): 15-min grid on Wed 2026-11-25 for `dr_anil` → first `09:00`, last `18:45`, count 28. Sunday → `[]`. Holiday 2026-12-25 → `[]`. Today (fixed clock 10:00, lead 30) → first slot `10:30`. A busy 09:00–09:30 removes exactly 2 slots. `dr_lakshmi` on Tue → `[]` (override hours).
  3. `test_booking_memory.py` (≥ 6 tests): book success. The same request twice → second `already_existed=True` and one stored booking. A different phone on the same slot → `SlotUnavailableError` with ≤ 3 alternatives. Invalid phone → `BookingValidationError("invalid_phone")`. Past date → `date_in_past`. `09:07` → `not_on_slot_grid`.
- **Verification command:**
```powershell
.venv\Scripts\python -m pytest tests/test_slots.py tests/test_booking_memory.py -q
```
- **Pass criteria:** `≥ 12 passed`, `0 failed`, exit code 0.

**Step 1.6 — Google store (unit, mocked)**
- **Files touched:** `app/booking/google_store.py`, `tests/test_google_store_unit.py`
- **Exact tasks:**
  1. Implement `GoogleBookingStore` per §2.4, with the `_call` retry wrapper and injected services.
  2. Unit tests with `unittest.mock.MagicMock` services:
     - freebusy body uses the doctor's `calendar_id` and clinic tz;
     - a busy freebusy response → `SlotUnavailableError`;
     - an idempotency hit → `already_existed=True` and `events().insert` not called;
     - insert body has `extendedProperties.private.booking_key` and **no** `attendees`;
     - a Sheets `HttpError(500)` ×3 → `sheet_logged=False` and a line written to a tmp `sheets_failed_log_path`;
     - a Calendar `HttpError(503)` ×3 → `StoreUnavailableError`.
  3. Patch `asyncio.sleep` in tests to avoid real backoff.
- **Verification command:**
```powershell
.venv\Scripts\python -m pytest tests/test_google_store_unit.py -q
```
- **Pass criteria:** `6 passed`, exit code 0.

**Step 1.7 — Booking CLI + live Google check**
- **Files touched:** `app/cli/booking_cli.py`
- **Exact tasks:**
  1. Implement subcommands per §2.9.
  2. **User prerequisite (executor prints these instructions and pauses if `.env` lacks `GOOGLE_SHEET_ID`):**
     - Create a GCP service account and enable the Calendar API + Sheets API.
     - Download its JSON key to `credentials\service_account.json`.
     - Share each doctor calendar with the service-account email ("Make changes to events") and paste the calendar IDs into `clinic_config.json`.
     - Create a Sheet with tabs `Appointments` and `Callbacks`, share it with the service-account email as Editor, and set `GOOGLE_SHEET_ID`.
- **Verification command:**
```powershell
.venv\Scripts\python -m app.cli.booking_cli --store memory slots --date 2026-11-25 --doctor anil; .venv\Scripts\python -m pytest -m "not live" -q; .venv\Scripts\python -m app.cli.booking_cli --store google init-sheet; .venv\Scripts\python -m app.cli.booking_cli --store google slots --date (Get-Date).AddDays(1).ToString('yyyy-MM-dd')
```
- **Pass criteria:**
  - Memory `slots` prints valid JSON with `"slots"` containing `"doctor_id": "dr_anil"`.
  - pytest reports `0 failed`.
  - `init-sheet` prints `SHEET_OK`.
  - The google `slots` call prints valid JSON (empty list allowed on a closed day).
  - All exit codes are 0.

### Milestone 2: Groq Receptionist Brain + Tool Calling (text-only)

**Step 2.1 — Tool executor**
- **Files touched:** `app/brain/tools.py`, `tests/test_tools.py`
- **Exact tasks:**
  1. Implement `TOOL_SCHEMAS` verbatim from §2.5 and `ToolExecutor.execute` with the exact result contracts.
  2. Tests (memory store, fixed clock):
     - `check_availability` with `doctor_name=null` returns ≤ 3 slots across doctors;
     - with `"ലക്ഷ്മി"` on Wed it returns Lakshmi slots only;
     - with an unknown doctor → `unknown_doctor` + `valid_doctors`;
     - a booking success adds to `successful_booking_ids`;
     - a booking on a taken slot → `slot_taken` + `alternatives`;
     - malformed JSON → `invalid_arguments`;
     - an unknown tool → `unknown_tool`;
     - `log_callback_request` success.
- **Verification command:**
```powershell
.venv\Scripts\python -m pytest tests/test_tools.py -q
```
- **Pass criteria:** `≥ 8 passed`, exit code 0.

**Step 2.2 — Prompt + LLM client**
- **Files touched:** `app/brain/prompts.py`, `app/brain/llm.py`
- **Exact tasks:**
  1. Query `context7` for `groq` Python SDK streaming + tool-call delta shape.
  2. Implement `build_system_prompt` (template verbatim from §2.5), `BOOKING_CLAIM_PATTERNS`, `MARKDOWN_STRIP_RE`.
  3. Implement `GroqLLMClient` (retry/fallback rules) and `ScriptedLLMClient`.
- **Verification command:**
```powershell
.venv\Scripts\python -c "import asyncio; from app.settings import get_settings as g; from app.brain.llm import GroqLLMClient as C, LLMTextDelta as T
async def m():
  out=''
  async for ch in C(g()).stream_chat([{'role':'user','content':'Reply with exactly: ശരി OK'}], []):
    out += ch.text if isinstance(ch,T) else ''
  print('GROQ_OK', len(out)>0)
asyncio.run(m())"
```
- **Pass criteria:** stdout `GROQ_OK True`; exit code 0. (Requires `GROQ_API_KEY` in `.env`.)

**Step 2.3 — Receptionist brain + tests**
- **Files touched:** `app/brain/receptionist.py`, `tests/test_receptionist.py`
- **Exact tasks:**
  1. Implement §2.5 `respond` exactly (sentence splitting, sanitizing, claim guard, shield, rollback commit, failure counter).
  2. Tests with `ScriptedLLMClient` + memory store:
     1. A text-only reply yields `BrainTextDelta`s then `BrainTurnComplete`, and history gains user + assistant.
     2. Tool round-trip: the script `[[ToolCall check_availability]], [[TextDelta "നാളെ 10:30 ഫ്രീ ആണ്."]]` → events `ToolStarted, ToolFinished, TextDelta, TurnComplete`. History contains assistant `tool_calls` + `tool` messages in valid order.
     3. Claim guard: the text "അപ്പോയിന്റ്മെന്റ് ബുക്ക് ചെയ്തു." with no booking → no `BrainTextDelta` emitted for it.
     4. Claim guard is allowed after a successful `book_appointment`.
     5. Cancellation mid-stream after a tool_call is appended but before its result → history has **no** dangling `tool_calls`.
     6. Two `note_not_understood` → the next LLM call's messages contain the callback system instruction.
     7. Markdown `**10:30**` → spoken text `10:30`.
     8. A `ScriptedLLMClient` that raises `LLMRateLimited` → yields the `tech_error` text and `fallback_used=True`.
- **Verification command:**
```powershell
.venv\Scripts\python -m pytest tests/test_receptionist.py -q
```
- **Pass criteria:** `8 passed`, exit code 0.

**Step 2.4 — Text chat CLI (live LLM)**
- **Files touched:** `app/cli/chat_cli.py`, `tests/fixtures/chat_script_booking.txt`
- **Exact tasks:**
  1. Implement the CLI per §2.9.
  2. Script file content (one turn per line):
     ```
     നമസ്കാരം, എനിക്ക് നാളെ ഡോക്ടർ അനിലിനെ കാണാൻ appointment വേണം
     രാവിലെ ആദ്യത്തെ slot മതി
     എന്റെ പേര് രാഹുൽ മേനോൻ, നമ്പർ 9876543210, പനി ആണ്
     അതെ, ശരിയാണ്, ബുക്ക് ചെയ്യൂ
     ```
- **Verification command:**
```powershell
.venv\Scripts\python -m app.cli.chat_cli --store memory --script tests/fixtures/chat_script_booking.txt
```
- **Pass criteria:**
  - Exit code 0.
  - stdout contains ≥ 1 line starting with `TOOL check_availability ok=true`.
  - No `ASSISTANT:` line contains `*`, `#`, or a leading `-`.
  - If a `TOOL book_appointment` line appears, it shows `ok=true`. LLM variance is tolerated, but a booking claim without `ok=true` is a failure.

### Milestone 3: Sarvam STT + TTS Streaming + Filler Assets

**Step 3.1 — Audio format utilities**
- **Files touched:** `app/speech/audio_format.py`, `tests/test_audio_format.py`
- **Exact tasks:**
  1. Implement §2.6 `AudioFormat` + helpers.
  2. Tests:
     - `bytes_for_ms(100)` = 3200 for 16 k linear16 and 4800 for 24 k;
     - `strip_wav_header` round-trips a `write_wav_pcm` file to identical PCM;
     - non-RIFF input is returned unchanged;
     - `silence(BROWSER_INPUT, 1500)` has length 48000 and all zero bytes;
     - `chunk_bytes` keeps the last partial chunk.
- **Verification command:**
```powershell
.venv\Scripts\python -m pytest tests/test_audio_format.py -q
```
- **Pass criteria:** `≥ 5 passed`, exit code 0.

**Step 3.2 — TTS client + CLI**
- **Files touched:** `app/speech/tts_sarvam.py`, `app/cli/tts_cli.py`, `tests/test_sarvam_parsing.py`
- **Exact tasks:**
  1. Query `context7` for `websockets` 14 asyncio client (`additional_headers`).
  2. Implement `SarvamTTSClient`, `build_tts_config_message`, `parse_tts_message`, `synthesize_rest_wav`.
  3. Start `test_sarvam_parsing.py` with TTS cases:
     - the config message equals the §2.6 JSON for `BROWSER_OUTPUT`;
     - `speech_sample_rate` is the string `"24000"`;
     - an audio message decodes base64;
     - the final event maps to `"final"`;
     - an error maps to `"error"`.
- **Verification command:**
```powershell
.venv\Scripts\python -m pytest tests/test_sarvam_parsing.py -q; .venv\Scripts\python -m app.cli.tts_cli --text "നമസ്കാരം, ശ്രീ ക്ലിനിക്കിലേക്ക് സ്വാഗതം. നാളെ രാവിലെ 10:30-ന് appointment ഉണ്ട്." --out logs/tts_test.wav
```
- **Pass criteria:** pytest `≥ 5 passed`. The CLI prints `TTS_OK bytes=<n>` with n > 48000 and `first_audio_ms` < 3000. `logs/tts_test.wav` plays audible Malayalam (the user confirms by ear once). Exit code 0.

**Step 3.3 — STT client + CLI + fixture audio**
- **Files touched:** `app/speech/stt_sarvam.py`, `app/cli/stt_cli.py`, `scripts/generate_audio_assets.py` (+ scaffold `scripts/__init__.py`)
- **Exact tasks:**
  1. Implement `SarvamSTTClient`, `build_stt_url`, `parse_stt_message`.
  2. Implement `generate_audio_assets.py` per §2.6.
  3. Append STT cases to `tests/test_sarvam_parsing.py` (allowed MODIFY):
     - the URL contains `model=saaras%3Av4`, `mode=codemix`, `language_code=ml-IN`, `sample_rate=16000`, and a URL-encoded JSON `keyterms`;
     - each of the 4 server event types parses to the right dataclass;
     - `session.begin` → `None`;
     - a fatal error → `STTFailure(fatal=True)`.
- **Verification command:**
```powershell
.venv\Scripts\python -m scripts.generate_audio_assets --fixtures; .venv\Scripts\python -m pytest tests/test_sarvam_parsing.py -q; .venv\Scripts\python -m app.cli.stt_cli --wav tests/fixtures/ml_booking_request_16k.wav
```
- **Pass criteria:**
  - The generator prints `WROTE` or `SKIP` for 5 filler files + 2 fixtures.
  - pytest `≥ 11 passed`.
  - The STT CLI prints a `FINAL:` line containing ≥ 1 Malayalam-script character (U+0D00–U+0D7F) **and** one of `അനിൽ|Anil|appointment|അപ്പോയിന്റ്`, then `STT_OK utterances=1` (or more).
  - All exit codes are 0.

**Step 3.4 — Filler bank**
- **Files touched:** `app/speech/filler.py`
- **Exact tasks:**
  1. Implement `FillerBank` + `filler_path`.
- **Verification command:**
```powershell
.venv\Scripts\python -c "from pathlib import Path; from app.speech.filler import FillerBank; from app.speech.audio_format import BROWSER_OUTPUT as F; b=FillerBank(Path('static/audio'),F); ids=['greeting','checking','booking','still_there','tech_error']; b.load(ids); print('FILLER_OK', all(len(b.get(i))>F.bytes_for_ms(500) for i in ids))"
```
- **Pass criteria:** stdout `FILLER_OK True`; exit code 0.

### Milestone 4: WebSocket Orchestrator + Browser Mic UI

**Step 4.1 — Transport contracts**
- **Files touched:** `app/transport/protocol.py`, `app/transport/base.py`, `tests/test_protocol.py`
- **Exact tasks:**
  1. Implement §2.7 models, `pack_audio_frame`/`unpack_audio_frame`, and the `AudioTransport` ABC.
  2. Tests:
     - client `start`/`stop`/`playback_done` parse via `CLIENT_EVENT_ADAPTER`;
     - an unknown `type` raises `ValidationError`;
     - pack/unpack round-trip with `turn_id=7`;
     - `unpack` of 3 bytes → `ValueError`;
     - every Server model `model_dump_json()` contains its `type` literal.
- **Verification command:**
```powershell
.venv\Scripts\python -m pytest tests/test_protocol.py -q
```
- **Pass criteria:** `≥ 5 passed`, exit code 0.

**Step 4.2 — Orchestrator + metrics (fake I/O tests)**
- **Files touched:** `app/pipeline/orchestrator.py`, `app/pipeline/metrics.py`, `tests/test_orchestrator.py`
- **Exact tasks:**
  1. Implement §2.8 `VoiceSession`, `TurnMetrics`, `MetricsSink`.
  2. Test doubles defined inside the test file:
     - `FakeTransport` (an `asyncio.Queue` of incoming items; records sent events/frames);
     - `FakeSTT` (emits a scripted `STTEvent` sequence when audio arrives);
     - `FakeTTS` (yields 2 × 4800-byte chunks per text chunk with `await asyncio.sleep(0.05)` between them);
     - `ScriptedLLMClient` brain.
  3. Tests:
     1. The greeting plays as turn 0 (`audio_start(0)`, ≥ 1 frame, `audio_end(0)`).
     2. A final transcript → states `thinking`→`speaking`, frames tagged turn 1, assistant transcript, and a metrics line in a tmp jsonl with non-null `llm_first_token_ms`.
     3. A tool call with no prior text → the `checking` filler frames are sent **before** TTS frames.
     4. **Barge-in:** `STTSpeechStarted` during the turn-1 TTS → `clear(turn_id=1)` is sent, no turn-1 frames after the `clear`, metrics `interrupted=true`, and the next final starts turn 2.
     5. An empty final → no turn, and `failed_understandings == 1`.
     6. `ClientStop` → `run()` returns within 1 s and the STT `close()` is called.
- **Verification command:**
```powershell
.venv\Scripts\python -m pytest tests/test_orchestrator.py -q
```
- **Pass criteria:** `6 passed`, exit code 0, total runtime < 20 s.

**Step 4.3 — Browser transport, `/ws` route, WebSocket probe (live)**
- **Files touched:** `app/transport/browser_ws.py`, `app/main.py` (MODIFY), `app/cli/ws_probe.py`
- **Exact tasks:**
  1. Implement `BrowserWebSocketTransport` (origin check, start handshake, send lock, frame-size limit).
  2. In `main.py`:
     - add `WS /ws`, which builds a per-connection `ToolExecutor`, `ReceptionistBrain(GroqLLMClient)`, `SarvamSTTClient` factory, `SarvamTTSClient` factory, and `VoiceSession(session_id=uuid4().hex[:12])`;
     - load `FillerBank` in lifespan;
     - add the filler check to `/health/ready`;
     - mount `StaticFiles` last.
  3. Implement `ws_probe.py`:
     - connect, send `start`, wait for `audio_end(0)` (greeting);
     - stream `--wav` in real-time-paced 100 ms frames + 2000 ms silence (16 kHz zeros);
     - collect until `audio_end(1)` or 25 s;
     - assert: `transcript(role=user, final=true)` non-empty, `state` sequence includes `thinking` and `speaking`, ≥ 1 binary frame with `turn_id==1`, `transcript(role=assistant)` non-empty;
     - print `PROBE PASS e2e_ms=<metrics.e2e_ms>`.
     - With `--barge-in-wav`, start streaming it 800 ms after the first turn-1 frame, then additionally assert a `clear` event and frames with `turn_id ≥ 2`, and print `PROBE PASS barge_in=true`.
- **Verification command (two terminals):**
```powershell
# Terminal A
.venv\Scripts\python -m uvicorn app.main:app --host 127.0.0.1 --port 8000
# Terminal B
curl.exe -s http://127.0.0.1:8000/health/ready; .venv\Scripts\python -m app.cli.ws_probe --wav tests/fixtures/ml_booking_request_16k.wav; .venv\Scripts\python -m app.cli.ws_probe --wav tests/fixtures/ml_booking_request_16k.wav --barge-in-wav tests/fixtures/ml_interrupt_16k.wav
```
- **Pass criteria:** `/health/ready` returns `{"ready":true}`. The first probe prints `PROBE PASS e2e_ms=` with a value < 4000. The second prints `PROBE PASS barge_in=true`. Both exit 0. The Terminal A log has no `ERROR` lines.

**Step 4.4 — Browser UI**
- **Files touched:** `static/index.html`, `static/app.js`, `static/worklets.js`
- **Exact tasks:**
  1. Query `context7` for `AudioWorkletNode` / `AudioContext({sampleRate})` usage.
  2. Implement §2.10 exactly (DOM IDs, worklets, turn-id dropping, clear handling, local duck, playback_done).
  3. Minimal CSS inline in `index.html`. Show the status as a coloured dot + label (Listening=green, Thinking=amber, Speaking=blue, Error=red), and use Malayalam-capable font stack `"Noto Sans Malayalam", "Nirmala UI", sans-serif` (Nirmala UI ships with Windows 11).
- **Verification command:** with the server running (Terminal A), use **`playwright` MCP**:
  1. `browser_navigate` → `http://127.0.0.1:8000/`
  2. `browser_evaluate` → `JSON.stringify({v: window.__voiceAgent.version, s: document.querySelector('#status').dataset.state, ids: ['#start-btn','#stop-btn','#transcript','#metrics','#error'].every(q => !!document.querySelector(q))})`
  3. `browser_console_messages` → collect errors.
- **Pass criteria:** the evaluate result is exactly `{"v":"0.1.0","s":"idle","ids":true}`, with zero console errors. **Manual check (user, once, in Chrome/Edge with headphones):**
  - click Start, allow the mic, hear the greeting;
  - ask in Malayalam for a slot tomorrow, and the status cycles Listening → Thinking → Speaking;
  - speaking over the assistant stops playback in < 1 s.

### Milestone 5: End-to-End Hardening, Fallbacks, Latency Logging

**Step 5.1 — Brain/LLM hardening tests**
- **Files touched:** `app/brain/llm.py` (MODIFY, only if tests reveal gaps), `app/brain/receptionist.py` (MODIFY, only if tests reveal gaps), `tests/test_hardening.py`
- **Exact tasks:**
  1. Test `GroqLLMClient` with `unittest.mock.AsyncMock` patching `AsyncGroq.chat.completions.create`:
     - a 429 on primary twice → the fallback model is called (assert the `model` kwarg);
     - a 429 everywhere → `LLMRateLimited`;
     - a timeout → the fallback is called;
     - **no retry once a chunk has been yielded** (a mid-stream error → `LLMError` propagates, `create` called once).
  2. Test the brain: a `StoreUnavailableError` from the store → a tool result `store_unavailable` reaches the LLM messages. After `log_callback_request` ok → `state.callback_logged is True`, and the next turn has no callback system instruction.
- **Verification command:**
```powershell
.venv\Scripts\python -m pytest tests/test_hardening.py -q
```
- **Pass criteria:** `≥ 6 passed`, exit code 0.

**Step 5.2 — Pipeline resilience**
- **Files touched:** `app/pipeline/orchestrator.py` (MODIFY), `tests/test_orchestrator.py` (MODIFY: append tests)
- **Exact tasks:** implement and test the §3 Resilience rules:
  1. A `FakeSTT` fatal failure once → reconnect via factory (factory call count 2), and the session continues.
  2. Fatal twice → `ServerError(stt_unavailable, fatal=True)`, `tech_error` filler frames, then transport closed.
  3. `FakeTTS` raising `TTSError` mid-turn → `tech_error` filler frames are sent with the same `turn_id`, and the session stays open.
  4. Inactivity: with `INACTIVITY_PROMPT_S=0.2`/`INACTIVITY_HANGUP_S=0.4` patched → `still_there` filler, then `ServerError(session_timeout)` + close.
  5. A metrics jsonl line exists for every turn, including interrupted ones (`interrupted=true`).
- **Verification command:**
```powershell
.venv\Scripts\python -m pytest tests/test_orchestrator.py -q
```
- **Pass criteria:** `11 passed` (6 from 4.2 + 5 new), exit code 0.

**Step 5.3 — Full regression + live E2E booking + latency report**
- **Files touched:** `app/cli/ws_probe.py` (MODIFY: add `--expect-tool NAME` and `--report`)
- **Exact tasks:**
  1. `--expect-tool check_availability` asserts that a `ServerTool(name, status="ok")` event was received.
  2. `--report` reads `LATENCY_LOG_PATH` and prints p50/p90 for `stt_ms, llm_first_token_ms, tool_ms, tts_first_audio_ms, e2e_ms` over the last 20 turns. Format: `LATENCY <field> p50=<x> p90=<y> n=<k>`.
  3. Run the full non-live suite, then the live probe against a running server with `BOOKING_STORE=google`.
- **Verification command:**
```powershell
.venv\Scripts\python -m pytest -m "not live" -q; .venv\Scripts\python -m app.cli.ws_probe --wav tests/fixtures/ml_booking_request_16k.wav --expect-tool check_availability; .venv\Scripts\python -m app.cli.ws_probe --report
```
- **Pass criteria:**
  - pytest has `0 failed` and `≥ 70 passed` in total.
  - The probe prints `PROBE PASS` and `tool=check_availability`.
  - The report prints 5 `LATENCY` lines with `e2e_ms p50` < 3000.
  - All exit codes are 0.
  - Final **`playwright` MCP** check repeats Step 4.4 (still `{"v":"0.1.0","s":"idle","ids":true}`, 0 console errors).
  - **Manual acceptance (user):** one full spoken booking in the browser creates exactly one Calendar event on the doctor's calendar plus one `Appointments` row. Repeating the same confirmation does not create a duplicate. Saying "എനിക്ക് staff-നോട് സംസാരിക്കണം" leads to a `Callbacks` row.
