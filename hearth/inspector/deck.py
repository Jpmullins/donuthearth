"""Serve the observation deck and mount existing Hearth sessions without resetting them."""

from __future__ import annotations

import argparse
from base64 import b64decode
from dataclasses import dataclass
from http import HTTPStatus
from http.client import HTTPConnection, HTTPException
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from ipaddress import IPv4Address
import json
from math import isfinite
from pathlib import Path
import re
import secrets
from urllib.parse import parse_qs, urlsplit

from ..minecraft_capture import INSPECTION, TRAINING, write_profile


STATIC = Path(__file__).with_name("static")
PROJECT = Path(__file__).resolve().parents[2]
BENCHES = ("town", "body", "workshop", "inside", "naming", "repair")
STATIC_ROUTES = {
    "/": ("deck.html", "text/html; charset=utf-8"),
    "/deck.css": ("deck.css", "text/css; charset=utf-8"),
    "/deck.js": ("deck.js", "text/javascript; charset=utf-8"),
}


@dataclass(frozen=True)
class Service:
    address: str
    port: int
    access: str

    @classmethod
    def from_link(cls, link):
        url = urlsplit(link)
        address = str(IPv4Address(url.hostname))
        if url.scheme != "http" or url.username or url.password or url.path not in ("", "/") or url.query:
            raise ValueError("Each service needs a local HTTP inspector link")
        access = parse_qs(url.fragment).get("access", [""])[0]
        return cls(address, url.port or 80, access)


def read_records(path):
    if not path.is_file():
        return []
    records = []
    for line in path.read_text().splitlines()[-100:]:
        try:
            records.append(json.loads(line))
        except json.JSONDecodeError:
            continue
    return records


def evidence(runs):
    outcomes = {}
    for name, path in (
        ("market", runs / "ember-town/counterfactual/metrics.json"),
        ("walking", runs / "ember-town/steady/metrics.json"),
        ("hearing", runs / "ember-town/hearing/best.json"),
        ("motor", runs / "ember-town/body-practice/metrics.json"),
        ("motor_spatial", runs / "ember-town/body-spatial/metrics.json"),
        ("acceptability", runs / "ember-language/assessment/expanded-blimp.json"),
        ("capture", runs / "minecraft-world/capture-benchmark.json"),
    ):
        try:
            outcomes[name] = json.loads(path.read_text())
        except (OSError, json.JSONDecodeError):
            pass
    return {"english": read_records(runs / "ember-language/expanded/learning.jsonl"), **outcomes}


def handler(services, access, runs):
    minecraft = runs / "minecraft-world/config/hearth"
    embodied = runs / "minecraft-client/config/hearth-agent"
    learner = runs / "ember-minecraft/status.json"

    class Deck(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def authorized(self):
            actual = self.headers.get("Authorization", "").encode()
            if secrets.compare_digest(actual, f"Bearer {access}".encode()):
                return True
            self.send_error(HTTPStatus.UNAUTHORIZED)
            return False

        def content(self, data, media, status=200):
            self.send_response(status)
            self.send_header("Content-Type", media)
            self.send_header("Content-Length", str(len(data)))
            self.send_header("Cache-Control", "no-store")
            self.send_header("Referrer-Policy", "no-referrer")
            self.send_header("X-Content-Type-Options", "nosniff")
            self.end_headers()
            self.wfile.write(data)

        def json(self, payload):
            self.content(json.dumps(payload).encode(), "application/json; charset=utf-8")

        def do_GET(self):
            if self.path in STATIC_ROUTES:
                name, media = STATIC_ROUTES[self.path]
                self.content((STATIC / name).read_bytes(), media)
            elif self.path == "/design":
                self.content((PROJECT / "hearth_world_architecture.html").read_bytes(), "text/html; charset=utf-8")
            elif self.path == "/api/deck":
                self.json({"benches": list(services), "minecraft": (minecraft / "observer.json").is_file()})
            elif self.path == "/api/learning":
                if self.authorized():
                    self.json(evidence(runs))
            elif self.path == "/api/minecraft":
                if self.authorized():
                    try:
                        world = json.loads((minecraft / "observer.json").read_text())
                        atlas = json.loads((minecraft / "atlas.json").read_text())
                        try:
                            latest = json.loads((embodied / "sense.json").read_text()) if world.get("ember") else {}
                        except (OSError, json.JSONDecodeError):
                            latest = {}
                        sensed = {key:latest[key] for key in ("body","frame","world_tick","text","heard_sequence") if key in latest}
                        stamina = None
                        if len(sensed.get("body", [])) >= 9:
                            fatigue = sensed["body"][8]
                            try:
                                fitness = embodied / "conditioning-v2.txt"
                                capacity = float((fitness if fitness.is_file() else embodied / "conditioning.txt").read_text())
                                if isfinite(capacity) and capacity > 0:
                                    stamina = {"capacity": capacity, "remaining": capacity * (1 - fatigue)}
                            except (OSError, ValueError):
                                pass
                        try:
                            capture = json.loads((embodied / "capture.json").read_text())
                        except (OSError, json.JSONDecodeError):
                            capture = INSPECTION
                        try:
                            learning = json.loads(learner.read_text())
                        except (OSError, json.JSONDecodeError):
                            learning = None
                        try:
                            review = json.loads((minecraft / "review.json").read_text())
                        except (OSError, json.JSONDecodeError):
                            review = None
                        try:
                            recognition = json.loads((learner.parent / "sound-reference-evaluation.json").read_text())
                        except (OSError, json.JSONDecodeError):
                            recognition = None
                        self.json({"state":world,"atlas":atlas,"senses":sensed,"capture":capture,"learner":learning,
                                   "vocal": (minecraft / "vocal.wav").is_file(), "stamina": stamina, "review": review,
                                   "recognition": recognition})
                    except (OSError, json.JSONDecodeError):
                        self.send_error(HTTPStatus.SERVICE_UNAVAILABLE, "The Hearth Minecraft observer is offline")
            elif self.path == "/api/minecraft/view":
                if self.authorized():
                    try:
                        self.content((embodied / "view.png").read_bytes(), "image/png")
                    except OSError:
                        self.send_error(HTTPStatus.NOT_FOUND, "Waiting for Minecraft's learner client")
            elif self.path == "/api/minecraft/hearing":
                if self.authorized():
                    try:
                        wave = json.loads((embodied / "sound.json").read_text())["wave"]
                        self.content(b64decode(wave, validate=True),"audio/wav")
                    except (OSError, ValueError, KeyError):
                        self.send_error(HTTPStatus.NOT_FOUND, "Ember has not received a speech recording")
            elif self.path == "/api/minecraft/perceived":
                if self.authorized():
                    sounds = learner.parent / "voice-mixed/perceived"
                    try:
                        latest = max(sounds.glob("*.wav"))
                        self.content(latest.read_bytes(), "audio/wav")
                    except (OSError, ValueError):
                        self.send_error(HTTPStatus.NOT_FOUND, "Waiting for a sound recorded by Ember")
            elif clip := re.fullmatch(r"/api/minecraft/hearing/([0-9]{1,9})", self.path):
                if self.authorized():
                    try:
                        source = embodied / "hearing" / f"{int(clip[1]):09d}.wav"
                        self.content(source.read_bytes(), "audio/wav")
                    except OSError:
                        self.send_error(HTTPStatus.NOT_FOUND, "That sound is no longer in the live buffer")
            elif self.path == "/api/minecraft/voice":
                if self.authorized():
                    try:
                        self.content((minecraft / "vocal.wav").read_bytes(), "audio/wav")
                    except OSError:
                        self.send_error(HTTPStatus.NOT_FOUND, "Ember has not vocalized yet")
            else:
                self.bench("GET")

        def do_POST(self):
            origin = self.headers.get("Origin")
            host = self.headers.get("Host")
            if origin and origin not in (f"http://{host}", f"https://{host}"):
                self.send_error(HTTPStatus.FORBIDDEN)
                return
            if self.path == "/api/minecraft/control":
                if self.authorized():
                    self.minecraft_control()
            else:
                self.bench("POST")

        def minecraft_control(self):
            try:
                length = int(self.headers.get("Content-Length", "0"))
                if not 0 < length < 512:
                    raise ValueError()
                payload = json.loads(self.rfile.read(length))
                mode = payload["operation"]
                rate = payload.get("rate", 20)
                training = payload.get("training")
                if mode == "capture":
                    if type(training) is not bool:
                        raise ValueError()
                elif mode not in ("pause", "play", "step", "rate") or type(rate) not in (float, int) or not 1 <= rate <= 80:
                    raise ValueError()
            except (ValueError, TypeError, KeyError):
                self.send_error(HTTPStatus.BAD_REQUEST)
                return
            try:
                if mode == "capture":
                    write_profile(embodied / "capture.json", TRAINING if training else INSPECTION)
                else:
                    stage = minecraft / "inbox" / f"clock-{secrets.token_hex(8)}.tmp"
                    stage.write_text(json.dumps({"operation":mode,"rate":rate}))
                    stage.replace(stage.with_suffix(".json"))
            except OSError:
                self.send_error(HTTPStatus.SERVICE_UNAVAILABLE, "The Hearth Minecraft observer is offline")
                return
            self.json({"queued": True})

        def bench(self, method):
            path = urlsplit(self.path)
            prefix = re.fullmatch(r"/bench/([a-z]+)/(.+)?", path.path)
            if not prefix or prefix[1] not in services:
                self.send_error(HTTPStatus.NOT_FOUND)
                return
            key = prefix[1]
            resource = "/" + (prefix[2] or "")
            inspector = key != "inside"
            script = {"app.css": "text/css; charset=utf-8", "app.js": "text/javascript; charset=utf-8"}
            if method == "GET" and inspector and resource[1:] in script:
                self.content((STATIC / resource[1:]).read_bytes(), script[resource[1:]])
                return
            if method == "GET" and inspector and resource == "/":
                template = (STATIC / "index.html").read_text()
                template = template.replace('href="/app.css"', 'href="app.css"').replace('src="/app.js"', 'src="app.js"')
                self.content(template.encode(), "text/html; charset=utf-8")
                return
            allowed = resource in ("/state", "/stream") or bool(re.fullmatch(r"/audio/\d{1,18}", resource))
            valid_get = inspector and allowed or not inspector and resource == "/"
            valid_post = resource == "/control" if inspector else resource in ("/probe", "/town/probe")
            if not (valid_get if method == "GET" else valid_post):
                self.send_error(HTTPStatus.NOT_FOUND)
                return
            if resource != "/" and not self.authorized():
                return
            body = None
            if method == "POST":
                try:
                    size = int(self.headers.get("Content-Length", "0"))
                    if not 0 < size <= 1200:
                        raise ValueError
                except ValueError:
                    self.send_error(HTTPStatus.BAD_REQUEST)
                    return
                body = self.rfile.read(size)
            target = resource + ("?" + path.query if resource == "/stream" and path.query else "")
            self.forward(services[key], method, target, body)

        def forward(self, service, method, target, body):
            upstream = HTTPConnection(service.address, service.port, timeout=35)
            headers = {"Authorization": f"Bearer {service.access}"} if service.access else {}
            if body is not None:
                headers["Content-Type"] = "application/json"
            begun = False
            try:
                upstream.request(method, target, body=body, headers=headers)
                response = upstream.getresponse()
                media = response.getheader("Content-Type", "application/octet-stream")
                if target.split("?", 1)[0] != "/stream" or response.status != 200:
                    data = response.read()
                    begun = True
                    self.content(data, media, response.status)
                    return
                self.send_response(response.status)
                self.send_header("Content-Type", media)
                self.send_header("Cache-Control", "no-store")
                self.send_header("Transfer-Encoding", "chunked")
                self.end_headers()
                begun = True
                while packet := response.readline():
                    self.wfile.write(f"{len(packet):x}\r\n".encode() + packet + b"\r\n")
                    self.wfile.flush()
                self.wfile.write(b"0\r\n\r\n")
            except (OSError, HTTPException):
                if not begun:
                    self.send_error(HTTPStatus.BAD_GATEWAY, "This Hearth session is unavailable")
                else:
                    self.close_connection = True
            finally:
                upstream.close()

    return Deck


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sessions", type=Path, required=True, help="JSON map of bench names to inspector links")
    parser.add_argument("--runs", type=Path, default=PROJECT / "runs")
    parser.add_argument("--access-file", type=Path, help="Reuse a stored deck access token")
    parser.add_argument("--host", type=IPv4Address, default=IPv4Address("127.0.0.1"))
    parser.add_argument("--port", type=int, default=8833)
    args = parser.parse_args()
    links = json.loads(args.sessions.read_text())
    if not {"town", "workshop", "inside"} <= links.keys() or links.keys() - set(BENCHES):
        parser.error("Provide town, workshop, and inside; body, naming, and repair are optional")
    services = {name: Service.from_link(links[name]) for name in BENCHES if name in links}
    access = args.access_file.read_text().strip() if args.access_file else secrets.token_urlsafe(24)
    if not re.fullmatch(r"[A-Za-z0-9_-]{24,128}", access):
        parser.error("The deck access file needs one URL-safe access token")
    with ThreadingHTTPServer((str(args.host), args.port), handler(services, access, args.runs)) as server:
        print(f"Hearth observation deck http://{args.host}:{args.port}/#access={access}", flush=True)
        server.serve_forever()


if __name__ == "__main__":
    main()
