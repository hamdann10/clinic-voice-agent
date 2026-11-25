"""Turn latency metrics and the JSON-lines sink (SPEC §2.8, §3 latency defs)."""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass, field
from pathlib import Path

from app.transport.protocol import ServerMetrics

logger = logging.getLogger(__name__)


@dataclass
class TurnMetrics:
    session_id: str
    turn_id: int
    t_speech_end: float | None = None        # time.perf_counter() at STTSpeechEnded
    t_stt_final: float | None = None
    t_llm_first_token: float | None = None
    t_tool_start: float | None = None
    t_tool_end: float | None = None
    t_first_text_queued: float | None = None  # first BrainTextDelta put on the TTS queue
    t_tts_first_audio: float | None = None    # first TTS PCM chunk sent (filler excluded)
    tool_ms_total: float = 0.0
    tools: list[str] = field(default_factory=list)
    interrupted: bool = False
    fallback_used: bool = False

    def to_event(self) -> ServerMetrics:
        # perf_counter deltas are seconds; every published field is milliseconds.
        stt_ms = None
        if self.t_stt_final is not None and self.t_speech_end is not None:
            stt_ms = (self.t_stt_final - self.t_speech_end) * 1000.0

        llm_first_token_ms = None
        if self.t_llm_first_token is not None and self.t_stt_final is not None:
            llm_first_token_ms = (
                self.t_llm_first_token - self.t_stt_final
            ) * 1000.0

        tool_ms = self.tool_ms_total

        tts_first_audio_ms = None
        if self.t_tts_first_audio is not None and self.t_first_text_queued is not None:
            tts_first_audio_ms = (
                self.t_tts_first_audio - self.t_first_text_queued
            ) * 1000.0

        e2e_ms = None
        if self.t_tts_first_audio is not None and self.t_speech_end is not None:
            e2e_ms = (self.t_tts_first_audio - self.t_speech_end) * 1000.0

        return ServerMetrics(
            turn_id=self.turn_id,
            stt_ms=stt_ms,
            llm_first_token_ms=llm_first_token_ms,
            tool_ms=tool_ms,
            tts_first_audio_ms=tts_first_audio_ms,
            e2e_ms=e2e_ms,
        )

    def to_json_line(self) -> str:
        payload = self.to_event().model_dump()
        payload["interrupted"] = self.interrupted
        payload["fallback_used"] = self.fallback_used
        return json.dumps(payload)


class MetricsSink:
    def __init__(self, path: Path) -> None:
        self._path = Path(path)
        self._path.parent.mkdir(parents=True, exist_ok=True)

    def write(self, m: TurnMetrics) -> None:
        line = m.to_json_line()
        try:
            with open(self._path, "a", encoding="utf-8") as fh:
                fh.write(line + "\n")
        except OSError:
            logger.warning("metrics_write_failed", exc_info=True)
