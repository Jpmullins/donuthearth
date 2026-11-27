"""Render Luna's spoken lines as the distinct voices of Hearth's residents."""

from __future__ import annotations

from base64 import b64decode
from functools import lru_cache
from io import BytesIO
import json
from pathlib import Path
import re
from time import monotonic
import wave

from websockets.sync.client import connect

from .english.caregiver import OPENAI_KEY


VOICES = {
    "Mara": ("marin", "Warm, patient and close. A caregiver speaking to someone beside her."),
    "Iona": ("coral", "Lively and matter-of-fact, as in a friendly market conversation."),
    "Nell": ("shimmer", "Curious and lightly expressive. Everyday speech with a storyteller's inflection."),
    "Idris": ("cedar", "Steady, warm and conversational. A measured pace without theatrical delivery."),
}
MODEL = "gpt-realtime-2.1-mini"


class ResidentVoice:
    def __init__(self, key_file: Path):
        keys = set(OPENAI_KEY.findall(key_file.expanduser().read_text()))
        if len(keys) != 1:
            raise ValueError("Expected one OpenAI key in the resident key file")
        self.authorization = "Bearer " + keys.pop()

    @lru_cache(maxsize=256)
    def __call__(self, name: str, line: str) -> bytes:
        voice, manner = VOICES[name]
        chunks = bytearray()
        spoken = ""
        limit = monotonic() + 24
        uri = f"wss://api.openai.com/v1/realtime?model={MODEL}"
        with connect(uri, additional_headers={"Authorization": self.authorization},
                     proxy=None, open_timeout=8, close_timeout=1) as connection:
            connection.send(json.dumps({"type": "session.update", "session": {
                "type": "realtime", "output_modalities": ["audio"],
                "audio": {"output": {"voice": voice, "format": {"type": "audio/pcm", "rate": 24000}}},
                "instructions": (manner + " Read exactly the line in the user's next message. "
                                 "Speak only that line without introduction, commentary or extra words."),
            }}))
            while True:
                event = json.loads(connection.recv(timeout=max(0, limit - monotonic())))
                if event["type"] == "session.updated":
                    break
                if event["type"] == "error":
                    raise RuntimeError(event["error"].get("code", "realtime_session_error"))
            connection.send(json.dumps({"type": "conversation.item.create", "item": {
                "type": "message", "role": "user", "content": [{"type": "input_text", "text": line}],
            }}))
            connection.send(json.dumps({"type": "response.create"}))
            while True:
                event = json.loads(connection.recv(timeout=max(0, limit - monotonic())))
                kind = event["type"]
                if kind == "response.output_audio.delta":
                    chunks.extend(b64decode(event["delta"], validate=True))
                elif kind == "response.output_audio_transcript.done":
                    spoken = event["transcript"]
                elif kind == "response.done":
                    if event["response"]["status"] != "completed":
                        raise RuntimeError("Resident speech was incomplete")
                    break
                elif kind == "error":
                    raise RuntimeError(event["error"].get("code", "realtime_voice_error"))
        words = lambda text: re.findall(r"\w+", text.casefold())
        if not chunks or words(spoken) != words(line):
            raise ValueError("The voice did not render the resident's line verbatim")
        output = BytesIO()
        with wave.open(output, "wb") as audio:
            audio.setparams((1, 2, 24000, 0, "NONE", "not compressed"))
            audio.writeframes(chunks)
        return output.getvalue()
