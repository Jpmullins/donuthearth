"""Capture real Ember activations and serve an interactive architecture explainer."""

from __future__ import annotations

import argparse
from base64 import b64encode
from functools import lru_cache
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from ipaddress import IPv4Address
import json
from pathlib import Path
import secrets
from threading import Lock

import numpy as np
import torch

from hearth.embodied.world import FRAME_SIZE, RAYS
from hearth.english.hearing_stream import TICK_SECONDS, read_wave
from hearth.english.language import Language, Shape
from hearth.english.mara import MaraTurn
from hearth.english.voice import pcm
from hearth.town import Inscription, cell
from hearth.town_reading import public_count
from .delivery import DeliverySession
from .town import TownSession


class QuietPartner:
    name = "Mara"
    model = "Recorded exercise"

    def decide(self, view):
        return MaraTurn("", "stay", "keep", "none", "", "wait")


def compact(value: torch.Tensor, digits: int = 3) -> list:
    return value.detach().cpu().numpy().round(digits).tolist()


@torch.inference_mode()
def workshop_trace(args):
    room = DeliverySession(args, mara=QuietPartner())
    body_input = None

    def read_body(_, inputs):
        nonlocal body_input
        body_input = inputs[0][0, 0, FRAME_SIZE:].reshape(2, RAYS)

    room.motor.register_forward_pre_hook(read_body)
    captures = []
    turns = []
    request = "Please carry the small amber spool to the green tray."
    followup = "Which tray did it land in?"
    room.speak_to_ember(request)
    turns.append({"label": "Request", "text": request, "start": 1})
    landed = None
    spoken = None
    for _ in range(190):
        clock = room.world.clock
        if landed is not None and clock == landed + 13:
            room.speak_to_ember(followup)
            turns.append({"label": "Question", "text": followup, "start": clock + 1})
        pressure = torch.from_numpy(room.world.microphones[0].history.copy())[None]
        physical = room.frame()
        encoded = room.model.ear(pressure.transpose(1, 2))
        groups = room.model.local_groups(encoded).transpose(1, 2)
        _, logits, _ = room.mind.listen_to_groups(groups)
        positions = torch.arange(encoded.size(2), dtype=encoded.dtype)[None, None].expand(1, 1, -1)
        pooling = room.model.local_groups.weights(encoded)
        centers = room.model.local_groups.pool(positions, pooling)[0, 0] / encoded.size(2)
        energy = groups[0].square().mean(dim=1).sqrt()
        room.step()
        control = room.control
        result = room.frame()
        if result["observer"].get("deliveryResult") and landed is None:
            landed = result["tick"]
        ember = result.get("messages", {}).get("ember")
        if ember and spoken is None:
            spoken = result["tick"]
            turns.append({"label": "Reply", "text": ember["text"], "start": spoken + 1})
        captures.append({"tick": result["tick"], "camera": physical["camera"], "spectrum": physical["soundHistory"],
                         "groups": compact(torch.stack((centers, energy), dim=-1)),
                         "roles": compact(logits[0].softmax(0)), "aim": compact(body_input),
                         "stored": control.work.witnessed[0].tolist(),
                         "memory": compact(control.work.remembered[0, :, :18], 2),
                         "feet": result["ember"]["feet"], "load": result["ember"]["load"],
                         "sensation": result["ember"]["sensation"], "reserve": result["observer"]["reserve"],
                         "drives": room.drives[0].tolist(), "spools": result["canisters"], "trays": result["trays"],
                         "result": result["observer"].get("deliveryResult"),
                         "heard": result["observer"].get("caregiverHeard"), "words": ember["text"] if ember else ""})
        if spoken and not room.world.ember_voice[0].speaking and result["tick"] > spoken + 10:
            break
    for i, turn in enumerate(turns):
        start = turn["start"]
        end = turns[i + 1]["start"] - 1 if i + 1 < len(turns) else captures[-1]["tick"]
        sounds = [(tick, room.waveforms[tick]) for tick in range(start, end + 1) if tick in room.waveforms]
        if sounds:
            # Keep each recorded turn as one waveform, including any quiet intervals within it.
            by_tick = {tick: read_wave(wav) for tick, wav in sounds}
            silence = np.zeros(round(TICK_SECONDS * 16000), dtype=np.float32)
            samples = np.concatenate([by_tick.get(tick, silence) for tick in range(sounds[0][0], sounds[-1][0] + 1)])
            turn["wave"] = b64encode(pcm(samples)).decode()
    if not landed or not spoken:
        raise RuntimeError("The trace exercise needs both a physical placement and an audible reply")
    counts = {name: sum(x.numel() for x in model.parameters()) for name, model in
              (("Learner", room.model), ("Handover mind", room.mind), ("Body", room.motor), ("Voice", room.voice))}
    return {"frames": captures, "turns": turns, "parameters": counts, "seconds": TICK_SECONDS}


@torch.inference_mode()
def language_probe(model: Language, prompt: str):
    length = min(64, model.shape.context)
    raw = list(prompt.encode()[-length:]) or [10]
    entered = torch.tensor([raw])
    embedding = model.byte(entered)
    position = model.position[:len(raw)]
    hidden = embedding + position
    heads = []
    individual = []
    layers = []

    def vectors(values):
        return {"values": compact(values[..., :24], 4),
                "rms": compact(values.square().mean(-1).sqrt(), 4)}

    for layer in model.layers:
        projected = layer.query_key_value(layer.attention_norm(hidden))[0]
        query, key, _ = projected.reshape(len(raw), 3, layer.heads, -1).permute(1, 2, 0, 3).unbind()
        # These are the real, causally masked attention weights for this forward pass.
        attention = (query @ key.transpose(-1, -2) / query.size(-1)**0.5).tril()
        future = torch.ones(len(raw), len(raw), dtype=torch.bool).triu(1)
        weights = attention.masked_fill(future, -torch.inf).softmax(-1)
        heads.append(compact(weights.mean(0), 3))
        # Square root encoding retains small attention weights in the packed grids.
        encoded = (weights.sqrt() * 255).round().to(torch.uint8).cpu().numpy()
        individual.append(b64encode(encoded.tobytes()).decode())
        branch = {}

        def capture(name):
            def measure(_, inputs, output):
                branch[name] = vectors(output[0])
            return measure

        with layer.mix.register_forward_hook(capture("attention")), layer.feed.register_forward_hook(capture("feed")):
            hidden = layer(hidden)
        layers.append({**branch, "output": vectors(hidden[0])})
    logits = model(entered)[0]
    values, candidates = logits.softmax(-1).topk(6)
    return {"raw": raw, "weights": heads, "individual": individual,
            "encoding": {"byte": vectors(embedding[0]), "position": vectors(position)}, "layers": layers,
            "candidates": candidates.tolist(), "probabilities": compact(values),
            "completion": model.continue_writing(prompt, 90, torch.device("cpu"))}


@torch.inference_mode()
def town_probe(room: TownSession, sights: np.ndarray, note: str):
    steps = []

    def record(byte, logits):
        values, choices = logits.softmax(-1).topk(5)
        steps.append({"byte": byte, "choices": choices.tolist(), "probabilities": compact(values, 4)})

    raw = note.encode()
    answer = room.reader.reply(raw, sights, on_predict=record)
    representations = room.reader.look(torch.from_numpy(sights[None]))[0].reshape(2, 10, -1)
    samples = room.organ.express([answer])[0] if answer else None
    wave = pcm(samples) if samples is not None else None
    return {"input": list(raw), "reply": answer.decode(errors="replace"), "steps": steps,
            "width": representations.shape[-1], "patches": compact(representations[:, :, :32], 2),
            "wave": b64encode(wave).decode() if wave else None,
            "envelope": [round(float(np.abs(chunk).max()), 3) for chunk in np.array_split(samples, 80)]
            if samples is not None else [],
            "heard": room.listener.hear(wave).decode(errors="replace") if wave else None}


def town_trace(room):
    world = room.world
    note = "The latest ledger entry puts the red apples at 2. Is the entry correct?"

    def advance(ticks):
        for _ in range(ticks):
            room.step()

    def senses():
        return world.observe(room.neighbors.figures())

    def walking():
        observation = senses()
        scores = room.walker.scores(observation)
        return {"light": observation.light.tolist(), "glow": observation.glow.tolist(),
                "velocity": observation.body[:2].tolist(), "scores": compact(scores.softmax(-1), 4),
                "action": int(scores.argmax())}

    unlit = walking()
    room.guide_light((17, 9))
    lit = walking()
    for waypoint in ((17, 9), (18, 6), (19, 5), (21, 5), (23, 4), (24, 4)):
        room.guide_light(waypoint)
        advance(35)
    room.guide_light(None)

    position = tuple(map(int, cell(world.ember)))
    world.signs.append(Inscription(position, note))
    before = senses()
    trader = room.neighbors.residents[1]

    def direct(*, walk="stay", take="", down=False):
        room.neighbors.apply(trader, {"goal": "Bring three apples to the square", "walk": walk, "take": take,
                                     "put_down": down, "note": "", "lantern": "keep", "say": ""})

    for _ in range(3):
        direct(walk="Market")
        advance(105)
        direct(walk="red apple")
        advance(85)
        direct(walk="Square", take="red apple")
        if trader.held is None:
            raise RuntimeError("The town trace needs Iona to carry the market's apples away")
        advance(112)
        direct(down=True)
    after = senses()
    if note.encode() not in before.writing or note.encode() not in after.writing:
        raise RuntimeError("The ledger must be visible to Ember in both scenes")

    views = (np.stack((before.light, before.light)), np.stack((before.light, after.light)),
             np.zeros_like(np.stack((before.light, after.light))))
    counts = [public_count(before.light), public_count(after.light)]
    if counts != [5, 2]:
        raise RuntimeError(f"The ledger exercise expects five and two visible apples, found {counts}")
    variants = []
    for image, observation in zip(views, (before, after, after), strict=True):
        variants.append({"images": image.tolist(), "body": compact(torch.from_numpy(observation.body)),
                         "reply": town_probe(room, image, note)})
    models = {"Walker": room.walker, "Reader": room.reader, "Voice": room.organ}
    data = {"note": note, "counts": counts, "variants": variants, "walking": [unlit, lit],
            "parameters": {name: sum(p.numel() for p in model.parameters()) for name, model in models.items()}}
    return data, views


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("ear", "mind", "body", "voice", "language", "out"):
        parser.add_argument("--" + key, type=Path, required=True)
    parser.add_argument("--seed", type=int, default=6298552)
    parser.add_argument("--teacher-voice", default="runs/hearth-audio-runtime/espeak-ng")
    parser.add_argument("--runtime", type=Path, default=Path("runs/hearth-audio-runtime"))
    for key in ("town-walker", "town-reader", "town-voice"):
        parser.add_argument("--" + key, type=Path)
    parser.add_argument("--host", type=IPv4Address)
    parser.add_argument("--port", type=int, default=8826)
    args = parser.parse_args()
    torch.set_num_threads(2)
    town_paths = (args.town_walker, args.town_reader, args.town_voice)
    if any(town_paths) and not all(town_paths):
        parser.error("Supply all three town checkpoints to include the town")
    saved = torch.load(args.language, map_location="cpu", weights_only=True, mmap=True)
    model = Language(Shape(**saved["shape"])).eval()
    model.load_state_dict(saved["weights"])
    del saved["weights"], saved["optimizer"]
    examples = ("When the sun went down, the house", "The box held four blue stones and two red stones.",
                "Partner: Why does ice melt?\nReply:")
    data = {"workshop": workshop_trace(args), "language": {"updates": saved["updates"], "shape": saved["shape"],
            "bytes": saved["training_bytes"], "parameters": sum(x.numel() for x in model.parameters()),
            "examples": {prompt: language_probe(model, prompt) for prompt in examples}}}
    town_room = None
    if all(town_paths):
        town_room = TownSession(argparse.Namespace(walker=args.town_walker, reader=args.town_reader, voice=args.town_voice,
                                seed=935603, teacher_voice=args.teacher_voice, runtime=args.runtime), quiet=True)
        try:
            data["town"], views = town_trace(town_room)
        finally:
            town_room.neighbors.close()
            town_room.reader_worker.shutdown()
    template = Path(__file__).with_name("static").joinpath("explainer.html").read_text()
    payload = json.dumps(data, separators=(",", ":"), ensure_ascii=False).replace("<", "\\u003c")
    html = template.replace("<!-- EMBER_DATA -->", payload).encode()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_bytes(html)
    print(args.out.resolve(), flush=True)
    if args.host is None:
        return
    token = secrets.token_urlsafe(24)
    lock = Lock()
    probe = lru_cache(maxsize=24)(lambda prompt: language_probe(model, prompt))
    if town_room is not None:
        probe_town = lru_cache(maxsize=12)(lambda scene, prompt: town_probe(town_room, views[scene], prompt))

    class Explainer(BaseHTTPRequestHandler):
        def send_content(self, content, kind):
            self.send_response(200)
            self.send_header("Content-Type", kind)
            self.send_header("Content-Length", str(len(content)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(content)

        def do_GET(self):
            if self.path == "/":
                self.send_content(html, "text/html; charset=utf-8")
            else:
                self.send_error(404)

        def do_POST(self):
            town_request = self.path == "/town/probe" and town_room is not None
            if self.path != "/probe" and not town_request:
                self.send_error(404)
                return
            if not secrets.compare_digest(self.headers.get("Authorization", ""), f"Bearer {token}"):
                self.send_error(401)
                return
            try:
                size = int(self.headers.get("Content-Length", "0"))
                if not 0 < size <= 1200:
                    raise ValueError()
                request = json.loads(self.rfile.read(size))
                prompt = request["prompt"]
                limit = min(192, town_room.reader.language.shape.context - 87) if town_request else 192
                if not isinstance(prompt, str) or not 0 < len(prompt.encode()) <= limit:
                    raise ValueError()
                if town_request:
                    scene = request["scene"]
                    if type(scene) is not int or not 0 <= scene < len(views):
                        raise ValueError()
            except (ValueError, TypeError, KeyError):
                self.send_error(400)
                return
            with lock:
                result = probe_town(scene, prompt) if town_request else probe(prompt)
                answer = json.dumps(result, separators=(",", ":")).encode()
            self.send_content(answer, "application/json")

    with ThreadingHTTPServer((str(args.host), args.port), Explainer) as server:
        print(f"Ember explainer http://{args.host}:{args.port}/#access={token}", flush=True)
        server.serve_forever()


if __name__ == "__main__":
    main()
