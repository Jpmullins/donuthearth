"""Serve an interactive live workshop or export a self-contained recording."""

from __future__ import annotations

import argparse
from collections.abc import Callable
from base64 import b64encode
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from ipaddress import IPv4Address
import json
from pathlib import Path
import secrets
from threading import Event, Lock
from time import monotonic
from urllib.parse import parse_qs, urlsplit

import torch

from hearth.english.air import CaregiverEar
from hearth.english.caregiver import LUNA_MODEL, LocalCaregiver, OpenAICaregiver
from hearth.english.mara import MaraCaregiver
from hearth.english.ear import CaregiverVoice
from .session import CUE_CONDITIONS, ConversationSession, EnglishSession, ReferenceSession, Session


ASSETS = Path(__file__).with_name("static")
TYPES = {
    "/": ("index.html", "text/html; charset=utf-8"),
    "/app.css": ("app.css", "text/css; charset=utf-8"),
    "/app.js": ("app.js", "application/javascript; charset=utf-8"),
}


def handler(session: Session, token: str | None = None) -> type[BaseHTTPRequestHandler]:
    lock = Lock()
    stream_stop = Event()

    class Inspector(BaseHTTPRequestHandler):
        def content(self, kind: str, data: bytes) -> None:
            self.send_response(HTTPStatus.OK)
            self.send_header("Content-Type", kind)
            self.send_header("Content-Length", str(len(data)))
            self.send_header("Cache-Control", "no-store")
            self.send_header("X-Content-Type-Options", "nosniff")
            self.end_headers()
            self.wfile.write(data)

        def state(self) -> None:
            self.content("application/json; charset=utf-8", json.dumps({
                "info": {**session.info(), "liveTransport": True}, "frame": session.frame(),
            }, separators=(",", ":")).encode())

        def authorized(self) -> bool:
            if token is None or secrets.compare_digest(self.headers.get("Authorization", ""), f"Bearer {token}"):
                return True
            self.send_error(HTTPStatus.UNAUTHORIZED)
            return False

        def do_GET(self) -> None:
            location = urlsplit(self.path)
            if location.path == "/stream":
                if self.authorized():
                    self.stream(parse_qs(location.query).get("speed", ["1"])[0])
                return
            if self.path == "/state":
                if self.authorized():
                    with lock:
                        self.state()
                return
            if self.path.startswith("/audio/"):
                if self.authorized():
                    tick = self.path.removeprefix("/audio/")
                    with lock:
                        wav = (getattr(session, "waveforms", {}).get(int(tick))
                               if len(tick) <= 18 and tick.isdecimal() else None)
                    if wav is None:
                        self.send_error(HTTPStatus.NOT_FOUND)
                    else:
                        self.content("audio/wav", wav)
                return
            resource = TYPES.get(self.path)
            if resource is None:
                self.send_error(HTTPStatus.NOT_FOUND)
                return
            name, kind = resource
            self.content(kind, (ASSETS / name).read_bytes())

        def stream(self, speed: str) -> None:
            nonlocal stream_stop
            try:
                rate = float(speed)
                if rate not in (0.25, 0.5, 1, 2, 4):
                    raise ValueError()
            except ValueError:
                self.send_error(HTTPStatus.BAD_REQUEST)
                return
            with lock:
                stream_stop.set()
                stop = stream_stop = Event()
                interval = session.info().get("audioTickSeconds", 0.23) / rate
            self.send_response(HTTPStatus.OK)
            self.send_header("Content-Type", "application/x-ndjson")
            self.send_header("Cache-Control", "no-store")
            self.send_header("X-Content-Type-Options", "nosniff")
            self.end_headers()
            due = monotonic()
            try:
                self.wfile.write(b'{"open":true}\n')
                self.wfile.flush()
                while not stop.wait(max(0, due - monotonic())):
                    with lock:
                        if stop.is_set():
                            break
                        session.step()
                        frame = session.frame()
                        audio = None
                        if "audioSlice" in frame:
                            audio = getattr(session, "waveforms", {}).get(frame["audioSlice"])
                        packet = {"frame": frame}
                        if audio:
                            packet["sound"] = b64encode(audio).decode("ascii")
                    self.wfile.write(json.dumps(packet, separators=(",", ":")).encode() + b"\n")
                    self.wfile.flush()
                    due = max(due + interval, monotonic())
            except (BrokenPipeError, ConnectionResetError):
                stop.set()

        def do_POST(self) -> None:
            if self.path != "/control":
                self.send_error(HTTPStatus.NOT_FOUND)
                return
            if not self.authorized():
                return
            origin = self.headers.get("Origin")
            if origin and origin not in {f"http://{self.headers.get('Host')}", f"https://{self.headers.get('Host')}"}:
                self.send_error(HTTPStatus.FORBIDDEN)
                return
            try:
                length = int(self.headers.get("Content-Length", "0"))
                if not 0 < length <= 1024:
                    raise ValueError()
                payload = json.loads(self.rfile.read(length))
                op, revision = payload["op"], payload["revision"]
                if op not in {"step", "pause", "restart", "cue", "speak", "lamp", "rearrange",
                              "guide", "write", "body_case"} or type(revision) is not int:
                    raise ValueError()
                if op == "cue" and (not isinstance(session, ReferenceSession) or session.reporting or
                                    payload.get("cue") not in CUE_CONDITIONS):
                    raise ValueError()
                if op == "speak":
                    content = payload["speech"]
                    if not callable(getattr(session, "speak_to_ember", None)) or not isinstance(content, str):
                        raise ValueError()
                    content = " ".join(content.split())
                    if not content or not all(char.isprintable() for char in content) or len(content.encode()) > 60:
                        raise ValueError()
                if op in {"lamp", "rearrange"} and not getattr(session, "naming", False):
                    raise ValueError()
                if op == "lamp":
                    spool = payload["spool"]
                    if spool is not None and type(spool) is not int:
                        raise ValueError()
                if op == "guide":
                    spot = payload["spot"]
                    if not callable(getattr(session, "guide_light", None)) or (spot is not None and (
                        type(spot) is not list or len(spot) != 2 or any(type(value) is not int for value in spot)
                    )):
                        raise ValueError()
                if op == "write":
                    note = payload["note"]
                    if not callable(getattr(session, "write_to_ember", None)) or not isinstance(note, str):
                        raise ValueError()
                    note = " ".join(note.split())
                    if not note or not note.isprintable() or len(note.encode()) > 160:
                        raise ValueError()
                if op == "body_case":
                    case = payload["case"]
                    if not getattr(session, "body_lab", False) or not isinstance(case, str):
                        raise ValueError()
            except (TypeError, KeyError, ValueError):
                self.send_error(HTTPStatus.BAD_REQUEST)
                return
            with lock:
                # Repeated or racing browser requests return the latest tick.
                if op not in {"speak", "guide", "write"}:
                    stream_stop.set()
                if op == "pause":
                    self.state()
                    return
                if op in {"speak", "guide", "write"} or session.revision == revision:
                    if op == "step":
                        session.step()
                    elif op == "cue":
                        session.change_cue(payload["cue"])
                    elif op == "speak":
                        session.speak_to_ember(content)
                    elif op in {"guide", "write"}:
                        try:
                            if op == "guide":
                                session.guide_light(spot)
                            else:
                                session.write_to_ember(note)
                        except ValueError:
                            self.send_error(HTTPStatus.CONFLICT)
                            return
                    elif op in {"lamp", "rearrange"}:
                        try:
                            if op == "lamp":
                                session.show_spool(spool)
                            else:
                                session.rearrange_spools()
                        except ValueError:
                            self.send_error(HTTPStatus.CONFLICT)
                            return
                    elif op == "body_case":
                        try:
                            session.choose_body_case(case)
                        except ValueError:
                            self.send_error(HTTPStatus.BAD_REQUEST)
                            return
                    else:
                        session.restart()
                self.state()

        def log_message(self, format: str, *args: object) -> None:
            if args and self.path not in {"/state", "/control"}:
                super().log_message(format, *args)

    return Inspector


def recording(session: Session, destination: Path, ticks: int, *, until: Callable[[], bool] | None = None) -> None:
    frames = [session.frame()]
    for _ in range(ticks):
        session.step()
        frames.append(session.frame())
        if until and until():
            break
    export_recording(session, frames, destination)


def export_recording(session: Session, frames: list[dict], destination: Path) -> None:
    audio = {tick: b64encode(wav).decode("ascii") for tick, wav in getattr(session, "waveforms", {}).items()}
    data = json.dumps({"frames": frames, "info": session.info(), "audio": audio},
                      separators=(",", ":")).replace("<", "\\u003c")
    html = (ASSETS / "index.html").read_text()
    html = html.replace('<link rel="stylesheet" href="/app.css">', f"<style>{(ASSETS / 'app.css').read_text()}</style>")
    html = html.replace('<script defer src="/app.js"></script>', "")
    html = html.replace("</body>", '<script type="application/json" id="recording">' + data
                        + "</script>\n<script>" + (ASSETS / "app.js").read_text() + "</script>\n</body>")
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(html, encoding="utf-8")
    print(destination.resolve())


def serve(session: Session, host: IPv4Address, port: int) -> None:
    token = None if host.is_loopback else secrets.token_urlsafe(24)
    with ThreadingHTTPServer((str(host), port), handler(session, token)) as server:
        access = f"/#access={token}" if token else ""
        print(f"Hearth inspector http://{host}:{port}{access}", flush=True)
        server.serve_forever()


def parse() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path, nargs="?", default=Path("runs/embodied-optical/ember.pt"))
    parser.add_argument("--seed", type=int, default=712930)
    parser.add_argument("--access", choices=("shared", "ember", "partner", "mixed"), default="mixed")
    parser.add_argument("--life", type=int, help="Continue the body and memory of this saved life")
    english = parser.add_mutually_exclusive_group()
    english.add_argument("--speaker", type=Path, help="Run the trained English speaker in a fresh workshop")
    english.add_argument("--conversation", type=Path, help="Run a policy that learns when to use written English")
    english.add_argument("--auditory", type=Path, help="Run a policy that learned to act on the caregiver's sound")
    english.add_argument("--reference", type=Path, help="Run the pointing bench as a listener")
    english.add_argument("--indexical", type=Path, help="Run the pointing bench with a learned writer and listener")
    english.add_argument("--inventory", type=Path, help="Run the four-fitting rack")
    parser.add_argument("--listener", type=Path, help="Use a motor policy trained to act on heard English")
    parser.add_argument("--voice", type=Path, help="Render Ember's learned audio motor alongside the text channel")
    parser.add_argument("--recognizer", type=Path, help="Give the caregiver a wave-input whisper-cli ear")
    parser.add_argument("--recognizer-model", type=Path, help="Model file used by the caregiver's ear")
    parser.add_argument("--teacher-voice", help="eSpeak NG executable for a caregiver who speaks audibly")
    llm = parser.add_mutually_exclusive_group()
    llm.add_argument("--caregiver-llm", help="Local chat endpoint ending in /v1 for the caregiver's decisions")
    llm.add_argument("--caregiver-openai", action="store_true", help="Use the OpenAI Responses API for the caregiver")
    parser.add_argument("--caregiver-model", help="Model name for the caregiver")
    parser.add_argument("--openai-key-file", type=Path, help="Read the OpenAI API key from this file instead of the environment")
    parser.add_argument("--port", type=int, default=8791)
    parser.add_argument("--host", type=IPv4Address, default=IPv4Address("127.0.0.1"),
                        help="Bind a specific local address. Network access requires a generated link.")
    parser.add_argument("--record", type=Path, help="Export a self-contained playable recording")
    parser.add_argument("--ticks", type=int, default=180)
    args = parser.parse_args()
    if not 1 <= args.ticks <= 2000 or not 1 <= args.port <= 65535:
        parser.error("Choose 1–2000 recording ticks and a valid TCP port")
    if args.life is not None and any((args.speaker, args.conversation, args.auditory, args.reference, args.indexical,
                                     args.inventory)):
        parser.error("English checkpoints are evaluated in a fresh workshop")
    if args.listener is not None and args.speaker is None:
        parser.error("Supply the English speaker checkpoint alongside the listener")
    if args.voice is not None and not any((args.conversation, args.auditory, args.indexical, args.inventory)):
        parser.error("Supply a conversation checkpoint alongside the voice")
    if (args.auditory and not args.teacher_voice) or (
        args.teacher_voice and not any((args.auditory, args.reference, args.indexical, args.inventory))
    ):
        parser.error("Supply --teacher-voice with an auditory workshop checkpoint")
    if (args.recognizer is not None or args.recognizer_model is not None) and not (
        args.voice and args.recognizer and args.recognizer_model
    ):
        parser.error("The caregiver ear requires --voice, --recognizer, and --recognizer-model")
    if (args.caregiver_llm or args.caregiver_openai) and not all((args.indexical or args.inventory, args.voice,
                                                                args.teacher_voice, args.recognizer)):
        parser.error("An LLM caregiver needs a learned conversation checkpoint and both directions of the audio channel")
    if args.inventory and args.caregiver_llm:
        parser.error("Use --caregiver-openai for the four-fitting rack's LLM caregiver")
    if args.openai_key_file and not args.caregiver_openai:
        parser.error("--openai-key-file requires --caregiver-openai")
    if args.host.is_unspecified or args.host.is_multicast:
        parser.error("Choose a specific interface address")
    return args


def main() -> None:
    args = parse()
    torch.set_num_threads(2)
    if args.reference or args.indexical or args.inventory:
        ear = CaregiverEar(args.recognizer, args.recognizer_model) if args.recognizer else None
        caregiver = CaregiverVoice(args.teacher_voice) if args.teacher_voice else None
        model = None
        if args.caregiver_llm:
            model = LocalCaregiver(args.caregiver_llm, args.caregiver_model or "caregiver")
        elif args.caregiver_openai:
            provider = MaraCaregiver if args.inventory else OpenAICaregiver
            model = provider(args.caregiver_model or LUNA_MODEL, args.openai_key_file)
        session = ReferenceSession(args.reference or args.indexical or args.inventory, args.seed, args.access,
                                   reporting=args.indexical is not None, voice_path=args.voice,
                                   ear=ear, caregiver_voice=caregiver, llm_caregiver=model, inventory=args.inventory is not None)
    elif args.conversation or args.auditory:
        ear = CaregiverEar(args.recognizer, args.recognizer_model) if args.recognizer else None
        caregiver = CaregiverVoice(args.teacher_voice) if args.teacher_voice else None
        session = ConversationSession(args.auditory or args.conversation, args.seed, args.access, args.voice,
                                      ear, caregiver)
    elif args.speaker:
        session = EnglishSession(args.speaker, args.seed, args.access, args.listener)
    else:
        session = Session(args.checkpoint, args.seed, args.access, args.life)
    if args.record:
        recording(session, args.record, args.ticks)
    else:
        serve(session, args.host, args.port)


if __name__ == "__main__":
    main()
