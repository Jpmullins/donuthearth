"""Language models participate through the caregiver's side of the bench."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from ipaddress import ip_address
import json
from os import environ
from pathlib import Path
import re
from typing import Protocol
from urllib.error import URLError
from urllib.parse import urlsplit
from urllib.request import Request, build_opener, HTTPRedirectHandler, ProxyHandler

import numpy as np

from .listen import WIDTH
from .report_voice import AudibleReportingBench


SIDES = ("left", "right")
TOOLS = ("seal", "free")
HIDDEN = "details hidden by divider"
LUNA_MODEL = "gpt-6-luna"
OPENAI_KEY = re.compile(r"(?<![\w-])sk-(?:(?:proj-|svcacct-)[A-Za-z0-9_-]{20,}|[A-Za-z0-9]{48})(?![\w-])")
MOTORS = {"move": ("stay", "this", "other"), "point": ("keep", *SIDES), "tool": ("keep", "none", *TOOLS)}
SCHEMA = {
    "type": "object", "additionalProperties": False,
    "properties": {**{key: {"type": "string", "enum": list(choices)} for key, choices in MOTORS.items()},
                   "say": {"type": "string", "maxLength": WIDTH}},
    "required": [*MOTORS, "say"],
}
INSTRUCTIONS = (
    "You and Ember repair fittings together. You operate tools. Ember holds the fitting steady. "
    "The lamp is on this_one. The other_one is outside the light. Choose move this or other to approach one. "
    "Pooling is a leak and needs tool seal. Rattling means jammed and needs tool free. "
    "If you can see the fault, tell Ember both which one to hold and whether it is leaking or jammed. "
    "If the divider hides it, learn from Ember's report. Keep the lamp fixed while responding to her words. "
    "If you move the lamp, both your move and your words refer to the new spot. "
    "Write one short spoken line, up to 60 characters. Use an empty line to stay quiet. "
    "Return your move, point, tool, and spoken line as JSON. Examples for unrelated turns follow. "
    "Blind and no report: {\"move\":\"stay\",\"point\":\"keep\",\"tool\":\"none\",\"say\":\"Which one needs work?\"}. "
    "Hear 'This one is jammed' while blind: {\"move\":\"this\",\"point\":\"keep\",\"tool\":\"free\","
    "\"say\":\"I'll check this one.\"}. "
    "See pooling at other_one: {\"move\":\"other\",\"point\":\"keep\",\"tool\":\"seal\","
    "\"say\":\"Hold the other one. It is leaking.\"}."
)


@dataclass(frozen=True)
class CaregiverView:
    left: str
    right: str
    lamp: str
    hose: str | None
    at: str
    heard: str
    conversation: tuple[tuple[str, str], ...]

    @property
    def awaiting_report(self) -> bool:
        return self.left == self.right == HIDDEN and not self.heard


@dataclass(frozen=True)
class CaregiverTurn:
    say: str
    move: str
    point: str
    tool: str

    @classmethod
    def from_response(cls, data: dict, motors=MOTORS) -> CaregiverTurn:
        if not isinstance(data, dict) or set(data) != {"say", *motors} or not isinstance(data["say"], str):
            raise ValueError("The caregiver response has invalid fields")
        if any(data[key] not in choices for key, choices in motors.items()):
            raise ValueError("The caregiver response has an unavailable action")
        text = " ".join(data["say"].split())
        encoded = text.encode("utf-8")
        if len(encoded) > WIDTH:
            encoded = encoded[:WIDTH].rsplit(b" ", 1)[0]
        return cls(encoded.decode("utf-8", errors="ignore"), data["move"], data["point"], data["tool"])


class NoRedirect(HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return None


class CaregiverModel(Protocol):
    model: str

    def decide(self, view: CaregiverView) -> CaregiverTurn: ...


def caregiver_prompt(view: CaregiverView) -> tuple[str, dict]:
    shown = asdict(view)
    shown["this_one"] = shown.pop(view.lamp)
    shown["other_one"] = shown.pop(SIDES[1 - SIDES.index(view.lamp)])
    task = "Keep the lamp in place and guide Ember to hold the damaged fitting. Say whether it is leaking or jammed."
    properties = SCHEMA["properties"].copy()
    if view.awaiting_report:
        properties.update(move={"type": "string", "enum": ["stay"]},
                          tool={"type": "string", "enum": ["none"]})
        task = "Your view is blocked and you have heard nothing. Ask Ember what she sees."
    elif view.left == view.right == HIDDEN:
        task = ("This is a reply to Ember's report. 'This one' means move this. 'The other one' means move other. "
                "If her report is unclear, ask for clarification and wait. Keep the lamp in place.")
        properties["point"] = {"type": "string", "enum": ["keep"]}
    return task + "\n" + json.dumps(shown), {**SCHEMA, "properties": properties}


class LocalCaregiver:
    def __init__(self, base_url: str, model: str, timeout: float = 25) -> None:
        address = urlsplit(base_url)
        if address.hostname != "localhost":
            try:
                local = bool(address.hostname and ip_address(address.hostname).is_loopback)
            except ValueError:
                local = False
            if not local:
                raise ValueError("The caregiver endpoint must run on this host's loopback interface")
        if address.scheme != "http" or address.username or address.password or address.query or address.fragment:
            raise ValueError("Supply an HTTP URL for the local caregiver")
        self.endpoint = base_url.rstrip("/") + "/chat/completions"
        self.model, self.timeout = model, timeout
        self.http = build_opener(ProxyHandler({}), NoRedirect())

    def decide(self, view: CaregiverView) -> CaregiverTurn:
        prompt, schema = caregiver_prompt(view)
        payload = {"model": self.model, "max_tokens": 130, "temperature": 0.2,
                   "response_format": {"type": "json_schema", "schema": schema},
                   "messages": [{"role": "system", "content": INSTRUCTIONS},
                                {"role": "user", "content": prompt}]}
        request = Request(self.endpoint, data=json.dumps(payload).encode(), headers={"Content-Type": "application/json"})
        with self.http.open(request, timeout=self.timeout) as reply:
            response = json.loads(reply.read(65536))
        spoken = response["choices"][0]["message"]["content"]
        return CaregiverTurn.from_response(json.loads(spoken))


class OpenAICaregiver:
    max_output_tokens = 300

    def __init__(self, model: str = LUNA_MODEL, key_file: Path | None = None, timeout: float = 25) -> None:
        if key_file is None:
            key = environ.get("OPENAI_API_KEY", "").strip()
            if not key:
                raise ValueError("Set OPENAI_API_KEY or supply --openai-key-file")
        else:
            keys = set(OPENAI_KEY.findall(key_file.expanduser().read_text()))
            if len(keys) != 1:
                raise ValueError("The key file must contain one recognizable OpenAI API key")
            key = keys.pop()
        self.model, self.timeout = model, timeout
        self._headers = {"Content-Type": "application/json", "Authorization": f"Bearer {key}"}
        self.http = build_opener(ProxyHandler({}), NoRedirect())

    def decide(self, view: CaregiverView) -> CaregiverTurn:
        prompt, schema = caregiver_prompt(view)
        return CaregiverTurn.from_response(self.respond(INSTRUCTIONS, prompt, schema))

    def respond(self, instructions: str, prompt: str, schema: dict) -> dict:
        payload = {"model": self.model, "instructions": instructions, "input": prompt, "store": False,
                   "reasoning": {"effort": "low"}, "max_output_tokens": self.max_output_tokens,
                   "text": {"format": {"type": "json_schema", "name": "caregiver_turn",
                                       "strict": True, "schema": schema}}}
        request = Request("https://api.openai.com/v1/responses", data=json.dumps(payload).encode(),
                          headers=self._headers)
        with self.http.open(request, timeout=self.timeout) as reply:
            response = json.loads(reply.read(65536))
        if response["status"] != "completed":
            raise ValueError("The caregiver turn was incomplete")
        output = [part["text"] for item in response["output"] if item["type"] == "message"
                  for part in item["content"] if part["type"] == "output_text"]
        return json.loads("".join(output))


class ModelCaregiverBench(AudibleReportingBench):
    def __init__(self, count: int, seed: int, *, decision_model: CaregiverModel, **options) -> None:
        self.decision_model = decision_model
        self.memory: list[list[tuple[str, str]]] = [[] for _ in range(count)]
        self.latest = [""] * count
        self.last_turn = [None] * count
        self.errors = [None] * count
        self.pending_tool = np.full(count, -1, dtype=np.int64)
        super().__init__(count, seed, **options)

    def _next_jobs(self, mask: np.ndarray) -> None:
        super()._next_jobs(mask)
        for i in np.flatnonzero(mask):
            self.memory[i].clear()
            self.latest[i] = ""
            self.last_turn[i] = None
            self.errors[i] = None
        self.pending_tool[mask] = -1

    def can_hear_ember(self) -> np.ndarray:
        return self.active & (np.abs(self.body_position - self.partner_x) < 4.5)

    def receive_from_ember(self, utterances: list[bytes]) -> None:
        if len(utterances) != self.count:
            raise ValueError("Expected one utterance per body")
        if not self.muted:
            for i, heard in enumerate(utterances):
                if heard:
                    self.latest[i] = " ".join(heard.decode("utf-8", errors="replace").split())[:160]

    def _observation(self, i: int) -> CaregiverView:
        if self.teacher_has_view[i]:
            symptoms = ["still and dry", "still and dry"]
            symptoms[self.fault_site[i]] = ("liquid is pooling below it" if self.fault[i] == 0
                                           else "it rattles when the pump runs")
        else:
            symptoms = [HIDDEN, HIDDEN]
        position = self.partner_x[i]
        at = "left" if position < -0.4 else "right" if position > 0.4 else "center"
        return CaregiverView(symptoms[0], symptoms[1], SIDES[self.pointed[i]],
                             SIDES[self.connected[i]] if self.connected[i] >= 0 else None,
                             at, self.latest[i], tuple(self.memory[i][-4:]))

    def _caregiver_turns(self) -> np.ndarray:
        return self.active

    def _on_first_grip(self, first_grip: np.ndarray, nearest: np.ndarray) -> None:
        engaged = first_grip & self.teacher_has_view
        self.connected[engaged] = nearest[engaged]
        for i in np.flatnonzero(engaged):
            self._place_tool(i)

    def _place_tool(self, i: int) -> None:
        reachable = self.partner_site[i] >= 0 and (
            not self.teacher_has_view[i] or self.connected[i] == self.partner_site[i]
        )
        self.tool[i] = self.pending_tool[i] if reachable else -1

    def _apply_turn(self, i: int, view: CaregiverView, turn: CaregiverTurn) -> None:
        if turn.point != "keep":
            self.pointed[i] = SIDES.index(turn.point)
        if view.awaiting_report:
            return
        if turn.move != "stay":
            self.partner_site[i] = int(self.pointed[i]) ^ int(turn.move == "other")
        if turn.tool != "keep":
            self.pending_tool[i] = TOOLS.index(turn.tool) if turn.tool in TOOLS else -1
        self._place_tool(i)

    def _turn_event(self, i: int) -> tuple:
        return int(self.connected[i]), self.latest[i]

    def _caregiver_words(self, i: int) -> bytes | None:
        event = self._turn_event(i)
        if self.last_turn[i] == event:
            return None
        self.last_turn[i] = event
        view = self._observation(i)
        try:
            turn = self.decision_model.decide(view)
        except (URLError, OSError, KeyError, ValueError, TypeError, IndexError):
            self.errors[i] = "The caregiver returned no usable turn."
            return None
        self.errors[i] = None
        self.memory[i].append((view.heard, turn.say))
        self._apply_turn(i, view, turn)
        return turn.say.encode("utf-8") or None
