"""Run Hearth's resident policies alongside the Minecraft server."""

from __future__ import annotations

import argparse
from base64 import b64encode
from collections import deque
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
from time import sleep
from uuid import uuid4

from .english.caregiver import OpenAICaregiver
from .english.speak import hear_caregiver
from .town_content import notices
from .town_people import PEOPLE


def read(path):
    return json.loads(path.read_text())


def write_atomic(path, value):
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(value, ensure_ascii=False) + "\n")
    temp.replace(path)


def submit(home, message, prefix="turn"):
    inbox = home / "inbox"
    if not inbox.is_dir():
        raise FileNotFoundError("The Hearth Minecraft mod is offline")
    write_atomic(inbox / f"{prefix}-{uuid4().hex}.json", message)


def decision(giver, actor, current, town, heard, prior, weather):
    known = sorted({place["name"] for place in town["places"]})
    objects = current.get("nearby_objects", [])[:18]
    nearby = current.get("nearby_people", [])
    properties = {
        "goal": {"type": "string", "maxLength": 100},
        "visit": {"type": "string", "enum": ["", *known]},
        "say": {"type": "string", "maxLength": 105},
        "lookAt": {"type": "string", "enum": ["", *objects]},
        "note": {"type": "string", "maxLength": 57},
        "carry": {"type": "string", "enum": ["", "pick up", "set down"] if actor.caregiver and "Ember" in nearby else [""]},
        "food": {"type": "string", "enum": ["", "take food", "eat", "set food down"] +
                 (["feed Ember"] if actor.caregiver and "Ember" in nearby else [])},
    }
    instruction = (
        f"You are {actor.name}, a resident of Hearth. {actor.personality} Your long-term aim is {actor.aim} "
        "You have lived in Hearth and know the public landmarks. Your agenda is a suggestion about your day. "
        "Keep commitments when you can. Change plans when another person asks for something or an event merits it. "
        "Remember what you personally saw and distinguish it from what someone told you. "
        "An empty visit means stay or keep walking toward your present destination. "
        "Speak to someone present and use an empty string for actions you do not choose. "
        "A note goes on a public board if you are near one."
        " You feel the effects of walking, weather, and eating. If you want to eat or share food, "
        "first get a portion from reachable stock, then eat it or set it down. "
        "Taking food only works near a container that actually has something to eat."
    )
    if actor.caregiver:
        instruction += (
            " You take care of Ember. When she asks to go somewhere or play, weigh her request and respond to it "
            "before settling on an agenda item. If she's close you may carry her to share a visit. "
            "Point to something actually in view and talk about it. Invite her to choose, compare, or try something. "
            "Her tone, pace, and gestures can tell you something, and you can ask a brief question if uncertain."
            " She is learning how to eat and get food on her own. Offer to feed her directly when she needs help "
            "and is within reach. A portion you put down gives her a chance to try on her own."
        )
    evidence = {"routine": current["plan"], "current_goal": current.get("goal"), "where_you_are": current.get("place"),
                "nearby_people": nearby, "nearby_objects": objects, "heard_here": list(heard),
                "recent_decisions": list(prior), "calendar": weather, "what_you_feel": current.get("felt"),
                "food_you_are_carrying": current.get("carrying_food")}
    schema = {"type": "object", "properties": properties, "required": list(properties), "additionalProperties": False}
    reply = giver.respond(instruction, json.dumps(evidence, ensure_ascii=False), schema)
    return {**reply, "resident": actor.name}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--server", type=Path, required=True, help="Directory containing the Minecraft server")
    parser.add_argument("--key", type=Path, required=True)
    parser.add_argument("--microphone", type=Path, help="Optional directory for the learner client's heard packets")
    parser.add_argument("--teacher-voice", default="runs/hearth-audio-runtime/espeak-ng")
    parser.add_argument("--turns", type=int, help="Stop after this many submitted resident turns")
    args = parser.parse_args()
    home = args.server / "config/hearth"
    atlas = read(home / "atlas.json")
    giver = OpenAICaregiver(key_file=args.key)
    roles = {person.name: person for person in PEOPLE}
    heard = {name: deque(maxlen=8) for name in roles}
    prior = {name: deque(maxlen=5) for name in roles}
    recent = {}
    pending = {}
    urgent = set()
    visited_events = set()
    completed = 0
    audio = 0
    if args.microphone:
        args.microphone.mkdir(parents=True, exist_ok=True)
    with ThreadPoolExecutor(max_workers=4, thread_name_prefix="minecraft-resident") as pool:
        while args.turns is None or completed < args.turns:
            try:
                state = read(home / "observer.json")
            except (OSError, json.JSONDecodeError):
                sleep(0.5)
                continue
            for event in state.get("events", []):
                identity = (event["tick"], event["who"], event["kind"], event["content"])
                if identity in visited_events or event["kind"] != "speech":
                    continue
                visited_events.add(identity)
                for listener in event["audience"]:
                    if listener in roles:
                        heard[listener].append((event["who"], event["content"]))
                        urgent.add(listener)
                if args.microphone and event["who"] in roles and "Ember" in event["audience"]:
                    encoded = hear_caregiver(args.teacher_voice, event["content"].encode())
                    audio += 1
                    write_atomic(args.microphone / "sound.json", {"sequence": audio, "wave": b64encode(encoded).decode()})
            tick = state["tick"]
            dated = {**notices_for(state), "phase": state["phase"], "season": state["season"]}
            for resident in state["residents"]:
                name = resident["name"]
                if name not in roles:
                    continue
                if name in pending:
                    if not pending[name].done():
                        continue
                    try:
                        turn = pending[name].result()
                        submit(home, turn)
                        prior[name].append({key: turn[key] for key in ("goal", "visit", "say")})
                        completed += 1
                        print(json.dumps({"tick":tick, **turn}, ensure_ascii=False), flush=True)
                    except (OSError, RuntimeError, KeyError, ValueError) as error:
                        print(f"{name}: {type(error).__name__}", flush=True)
                    finally:
                        del pending[name]
                if state["paused"] or (args.turns is not None and completed + len(pending) >= args.turns):
                    continue
                if name not in recent or tick - recent[name] >= 350 or name in urgent:
                    pending[name] = pool.submit(decision, giver, roles[name], resident, atlas, tuple(heard[name]),
                                                tuple(prior[name]), dated)
                    recent[name] = tick
                    urgent.discard(name)
            sleep(0.5)


def notices_for(state):
    date = {"dayIndex":state["day_index"], "day":state["day"], "season":state["season"]}
    return {"public_events": [notice for _, notice in notices(date)]}


if __name__ == "__main__":
    main()
