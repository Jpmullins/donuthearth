"""Run Hearth's resident policies alongside the Minecraft server."""

from __future__ import annotations

import argparse
from base64 import b64encode
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from hashlib import blake2b
from io import BytesIO
import json
import math
from pathlib import Path
import re
import subprocess
from tempfile import TemporaryDirectory
from time import sleep, time
from uuid import uuid4
import wave

import numpy as np
import torch
from websockets.exceptions import WebSocketException
from .english.caregiver import OpenAICaregiver
from .english.hearing_stream import read_wave
from .english.speak import hear_caregiver
from .english.voice import RATE
from .minecraft_review import diagnostic_windows, entries_since, outside_diagnostics
from .minecraft_voice import EAR_BLOCK, render_effort
from .minecraft_world import EAST_SHELTER, EAST_VISIT_TABLES, HALL_TABLE, PLAY_CUPBOARDS, PORTABLE_SUPPLIES, SERVING_TABLES
from .resident_voice import ResidentVoice
from .town_content import DAY_TICKS, notices
from .town_people import PEOPLE


PROP_PLACEMENTS = {"put down", "put on market counter", "put on serving tray"}
MARA_BID_PRIORITY = {"vocal": 3, "held attention": 2, "gesture": 1}
MARA_REPLY_WINDOW = 180
MARA_REPLY_SPACING = 150
COUNT_WORDS = ("zero", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine", "ten")
OFFERED_BY = "Offered by "


def recognize_vocalization(path: Path, program: Path, model: Path) -> str:
    """Give residents a tentative hearing of an emitted sound."""
    with TemporaryDirectory(prefix="hearth-ear-") as folder:
        output = Path(folder) / "heard"
        subprocess.run(
            [program, "-m", model, "-t", "2", "-np", "-nt", "-ojf", "-of", output, "-f", path],
            check=True, capture_output=True, timeout=12,
        )
        segments = read(output.with_suffix(".json"))["transcription"]
    phrases = []
    for segment in segments:
        text = " ".join(segment["text"].split())
        sounds = [token["p"] for token in segment["tokens"]
                  if not token["text"].startswith("<|") and any(letter.isalpha() for letter in token["text"])]
        if text and not text.startswith(("(", "[")) and sounds and min(sounds) >= 0.5 and sum(sounds) / len(sounds) >= 0.86:
            phrases.append(text)
    return " ".join(phrases)[:105]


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


def prepare_turn(teacher, folder, turn, workers=None):
    def record(line):
        try:
            spoken = teacher(turn["resident"], line)
            with wave.open(BytesIO(spoken), "rb") as recording:
                ticks = math.ceil(20 * recording.getnframes() / recording.getframerate())
        except (OSError, RuntimeError, ValueError, WebSocketException, wave.Error) as failure:
            print(f"Resident voice {turn['resident']}: {type(failure).__name__}", flush=True)
            return "", 0
        ticket = uuid4().hex
        (folder / f"{ticket}.wav").write_bytes(spoken)
        return ticket, ticks

    line = turn["say"].strip()
    invitation = turn.get("comparison_invitation", "").strip()
    if invitation and turn.get("ask_for"):
        invitation = "Look at these."
    reply = ""
    if turn.get("offer_prop") and (prop := turn.get("prop", "").strip()):
        reply = turn.get("received_say", "").strip() or f"You took the {prop.casefold()}!"
    lines = (line, invitation, reply) if line else ("", "", "")
    if workers:
        recordings = [workers.submit(record, phrase) if phrase else None for phrase in lines]
        (audio, ticks), (cue_audio, cue_ticks), (reply_audio, reply_ticks) = [
            recording.result() if recording else ("", 0) for recording in recordings]
    else:
        (audio, ticks), (cue_audio, cue_ticks), (reply_audio, reply_ticks) = [
            record(phrase) if phrase else ("", 0) for phrase in lines]
    if not audio:
        for ticket in (cue_audio, reply_audio):
            if ticket:
                (folder / f"{ticket}.wav").unlink(missing_ok=True)
        return {**turn, "say": "", "reference_hand": "", "compare_with": "", "show_display": "",
                "comparison_invitation": ""}
    if invitation:
        turn = {**turn, "comparison_invitation": invitation if cue_audio else "",
                "invitation_audio": cue_audio, "invitation_ticks": cue_ticks}
    if reply:
        turn = {**turn, "received_say": reply if reply_audio else "",
                "received_audio": reply_audio, "received_ticks": reply_ticks}
    return {**turn, "say": line, "audio": audio, "speech_ticks": ticks}


def spatial_audio(mono_wav, source, ear):
    """Simulate two ears using distance, head direction, and propagation delay."""
    sample = read_wave(mono_wav)
    x, y, z = (float(origin) - float(listener) for origin, listener in zip(source, ear[:3], strict=True))
    yaw = math.radians(ear[3])
    horizontal = math.hypot(x, z)
    pan = (-x * math.cos(yaw) - z * math.sin(yaw)) / max(horizontal, 0.001)
    pan = float(np.clip(pan, -1, 1))
    volume = 1 / (1 + 0.32 * math.sqrt(x*x + y*y + z*z))
    lag = round(abs(pan) * 0.00065 * RATE)
    waveform = np.zeros((len(sample) + lag, 2), dtype=np.float32)
    left, right = (lag, 0) if pan > 0 else (0, lag)
    waveform[left:left+len(sample), 0] = sample * volume * math.sqrt(0.5 - 0.42 * pan)
    waveform[right:right+len(sample), 1] = sample * volume * math.sqrt(0.5 + 0.42 * pan)
    target = BytesIO()
    with wave.open(target,"wb") as clip:
        clip.setparams((2,2,RATE,0,"NONE","not compressed"))
        clip.writeframes((np.clip(waveform,-1,1)*32767).astype("<i2").tobytes())
    return target.getvalue()


def audible_speech_ticks(recording):
    """Measure a delivered voice's audible span for the observer."""
    with wave.open(BytesIO(recording), "rb") as clip:
        samples = np.frombuffer(clip.readframes(clip.getnframes()), dtype="<i2").astype(np.float32) / 32768
    samples = samples.reshape(-1, 2)
    length = len(samples) // EAR_BLOCK
    blocks = samples[:length * EAR_BLOCK].reshape(length, EAR_BLOCK, 2)
    active = np.flatnonzero(np.square(blocks).mean(axis=(1, 2)) >= 0.004 ** 2)
    if not len(active):
        return None
    return tuple(int(block * EAR_BLOCK * 20 // RATE) for block in (active[0], active[-1]))


class HearthAir:
    """Carry sounds accepted by the world to the nearby ears that heard them."""

    def __init__(self, home: Path, microphone: Path | None, teacher, workers: ThreadPoolExecutor):
        self.home, self.microphone, self.teacher = home, microphone, teacher
        self.workers = workers
        self.synthesis = {}
        self.receipts = home / "audio-receipts.json"
        self.audio = 0
        self.old_tick = -1
        self.heard = deque(maxlen=256)
        if self.receipts.is_file():
            saved = read(self.receipts)
            self.heard.extend(saved["events"])
            self.old_tick = saved.get("through", -1)
        if microphone:
            (microphone / "hearing").mkdir(parents=True, exist_ok=True)
            try:
                last = read(microphone / "sound.json")
                self.audio = last["sequence"]
                if not self.receipts.exists():
                    self.old_tick = last["tick"]
            except (OSError, ValueError, KeyError):
                pass

    def deliver(self, event: dict) -> bool | None:
        voice = event["kind"] == "vocal"
        if event.get("ear") is None or (not self.microphone and not voice):
            return False
        key = blake2b(json.dumps(event, sort_keys=True).encode(), digest_size=16).hexdigest()
        if key in self.heard or event["tick"] <= self.old_tick:
            return False
        prepared = None
        if voice:
            name = event.get("voice", "")
            if not name or any(ch not in "0123456789-" for ch in name):
                return False
            folder = self.home / "voice"
            bands = folder / f"{name}.bands"
            emitted = folder / f"{name}.wav"
            if emitted.is_file():
                encoded = emitted.read_bytes()
            else:
                encoded = render_effort(bands.read_bytes())
                temporary = emitted.with_suffix(".tmp")
                temporary.write_bytes(encoded)
                temporary.replace(emitted)
            stage = self.home / "vocal.tmp"
            stage.write_bytes(encoded)
            stage.replace(self.home / "vocal.wav")
        elif ticket := event.get("voice"):
            if len(ticket) != 32 or any(ch not in "0123456789abcdef" for ch in ticket):
                return False
            prepared = self.home / "prepared" / f"{ticket}.wav"
            if not prepared.is_file():
                return False
            encoded = prepared.read_bytes()
        else:
            job = self.synthesis.get(key)
            if job is None:
                if len(self.synthesis) >= 64:
                    self.synthesis = {item: pending for item, pending in self.synthesis.items() if not pending.done()}
                self.synthesis[key] = self.workers.submit(self.teacher, event["who"], event["content"])
                return None
            if not job.done():
                return None
            del self.synthesis[key]
            try:
                encoded = job.result()
            except (OSError, RuntimeError, ValueError, WebSocketException) as failure:
                print(f"Resident voice {event['who']}: {type(failure).__name__}", flush=True)
                return False
        if self.microphone:
            self.send(encoded, event, voice)
        self.heard.append(key)
        write_atomic(self.receipts, {"through": self.old_tick, "events": list(self.heard)})
        if prepared is not None:
            prepared.unlink(missing_ok=True)
        if voice:
            bands.unlink(missing_ok=True)
        return True

    def send(self, encoded: bytes, event: dict, voice: bool) -> None:
        folder = self.microphone / "hearing"
        self.audio += 1
        heard_wave = spatial_audio(encoded, event["origin"], event["ear"])
        clip = folder / f"{self.audio:09d}.wav"
        temporary = clip.with_suffix(".tmp")
        temporary.write_bytes(heard_wave)
        clip.with_suffix(".tick").write_text(str(event["tick"]))
        if voice:
            clip.with_suffix(".self").touch()
        temporary.replace(clip)
        write_atomic(self.microphone / "sound.json", {"sequence": self.audio, "tick": event["tick"],
                                                     "wave": b64encode(heard_wave).decode()})
        if not voice and event.get("voice") and (bounds := audible_speech_ticks(heard_wave)) is not None:
            try:
                with (self.home / "speech-audio.jsonl").open("a", encoding="utf-8") as observer:
                    observer.write(json.dumps({"tick": event["tick"], "voice": event["voice"], "audible_ticks": bounds}) + "\n")
            except OSError as failure:
                print(f"Speech observer: {type(failure).__name__}", flush=True)
        if self.audio > 40:
            expired = folder / f"{self.audio - 40:09d}"
            expired.with_suffix(".wav").unlink(missing_ok=True)
            expired.with_suffix(".self").unlink(missing_ok=True)
            expired.with_suffix(".tick").unlink(missing_ok=True)


def shared_activity(events, name, tick):
    """Recall a resident's enacted demonstration and the responses they were present for."""
    cues = {event["tick"]: event for event in events
            if event["who"] == name and event["kind"] in ("showed", "showed display", "hand reference", "named handoff")}
    heard = {event["tick"] for event in events
             if event["who"] == name and event["kind"] == "speech" and event.get("ear") is not None}
    offers = [event for event in events if event["who"] == name and event["kind"] == "offered object"
              and event["tick"] in heard and tick - event["tick"] <= 900]
    for event in reversed(events):
        when = event["tick"]
        if tick - when > 480:
            break
        if event["who"] != name or event["kind"] != "speech" or when not in heard or when not in cues:
            continue
        replies = [reply["content"] for reply in events if reply["tick"] > when and reply["who"] == "Ember"
                   and reply["kind"] in ("attention", "held attention", "gesture", "vocal", "approach", "received object")
                   and name in reply["audience"]]
        target = cues[when]["content"]
        offered = any(offer["content"] == target for offer in offers)
        activity = {"object": target, "kind": cues[when]["kind"], "you_said": event["content"],
                    "seconds_ago": (tick - when) // 20, "already_offered": offered,
                    "ember_then_did": replies[-4:]}
        activity["times_on_this_object"] = sum(
            tick - cue_tick <= 900 and cue_tick in heard and cue["kind"] in ("showed", "showed display")
            and cue["content"] == target for cue_tick, cue in cues.items()
        )
        if any(action["who"] == name and action["tick"] >= when and (
                (action["kind"] == "put down" and action["content"] == target)
                or (action["kind"] == "food" and action["content"] == f"Set down {target}.")) for action in events):
            activity["set_down"] = True
        return activity
    return None


def named_encounters(events):
    """Recall names through enacted demonstrations the resident took part in."""
    cues = {}
    current_tick = None
    for event in events:
        if event["tick"] != current_tick:
            cues.clear()
            current_tick = event["tick"]
        if event["kind"] in ("showed", "showed display", "hand reference", "neighbor hand reference"):
            cues[event["who"]] = event["content"]
        if event["kind"] != "speech" or event.get("ear") is None:
            continue
        name = cues.get(event["who"])
        if name and words_in(name, event["content"]):
            yield event["who"], name.casefold(), event["tick"]


def witnessed_pickup(events, name, tick, held):
    if not held:
        return ""
    for event in reversed(events):
        if tick - event["tick"] > 120:
            break
        if name not in event.get("audience", ()):
            continue
        if event["who"] == "Ember" and event["kind"] in ("tray item", "cupboard item", "counter item"):
            return event["content"] if event["content"].startswith(f"Took {held} from ") else ""
        if event["who"] == "Ember" and event["kind"] in ("received object", "self meal"):
            return ""
    return ""


def witnessed_name(events, name, tick):
    """Recall a neighbor naming something in an encounter the resident witnessed."""
    heard = {}
    for event in reversed(events):
        if tick - event["tick"] > 240:
            break
        speaker = event["who"]
        if speaker == name or name not in event.get("audience", ()):
            continue
        key = (speaker, event["tick"])
        if event["kind"] == "speech" and event.get("ear") is not None:
            heard[key] = event["content"]
        elif event["kind"] in ("showed", "showed display", "hand reference", "neighbor hand reference", "named handoff") and key in heard:
            if words_in(event["content"], heard[key]):
                return {"speaker": speaker, "object": event["content"]}
    return None


def full_event_history(path, diagnostics):
    try:
        with path.open("rb") as stream:
            for line in stream:
                try:
                    event = json.loads(line)
                except (UnicodeError, ValueError):
                    continue
                if outside_diagnostics(event, diagnostics):
                    yield event
    except FileNotFoundError:
        return


def words_in(name, line):
    words = " ".join(re.findall(r"[^\W_]+", name.casefold()))
    said = " ".join(re.findall(r"[^\W_]+", line.casefold()))
    return bool(words) and f" {words} " in f" {said} "


def interpretation(words, sound, listener, events):
    """Keep a repeated phrase in the conversation without treating it as a fresh request."""
    tokens = re.findall(r"[^\W_]+", words.casefold())
    if tokens:
        phrase = " " + " ".join(tokens) + " "
        for event in reversed(events):
            age = sound["tick"] - event["tick"]
            if age > 420:
                break
            if age < 0 or event["kind"] != "speech" or "Ember" not in event["audience"]:
                continue
            if listener != event["who"] and listener not in event["audience"]:
                continue
            said = " " + " ".join(re.findall(r"[^\W_]+", event["content"].casefold())) + " "
            if (age <= 160 and phrase in said) or (len(tokens) <= 3 and phrase == said):
                return f"May be repeating something just heard: {words}"
        return f"May have said: {words}"
    return sound["content"]


def local_hearing(heard, tick, *, caregiver):
    """An older sound from Ember may be context, but it is no longer her current turn."""
    return tuple((speaker, content) for when, speaker, content in heard
                 if not caregiver or speaker != "Ember" or tick - when <= 180)


def mara_reply_due(bid, tick, last_reply, resident):
    return (bid is not None and bid["tick"] > last_reply
            and tick - bid["tick"] < MARA_REPLY_WINDOW - 45
            and tick - last_reply >= MARA_REPLY_SPACING
            and bid["kind"] in MARA_BID_PRIORITY and "Mara" in bid["audience"]
            and (bid["kind"] != "gesture" or bid["content"] == "Reached toward Mara.")
            and "Ember" in resident.get("nearby_people", ())
            and not resident.get("eating") and not resident.get("waiting_for_comparison_response"))


def notice_mara_bid(previous, event, perceived, last_reply):
    kind = event["kind"]
    if (event["tick"] <= last_reply or kind not in MARA_BID_PRIORITY
            or (kind == "gesture" and event["content"] != "Reached toward Mara.")):
        return previous
    if previous and previous["tick"] > last_reply:
        gap = event["tick"] - previous["tick"]
        if abs(gap) <= 45:
            if (MARA_BID_PRIORITY[kind], event["tick"]) < (MARA_BID_PRIORITY[previous["kind"]], previous["tick"]):
                return previous
        elif gap < 0:
            return previous
    return {**event, "perceived": perceived}


def reply_to_ember(giver, actor, bid, resident, activity, recent_replies=()):
    schema = {
        "type": "object", "properties": {"say": {"type": "string", "maxLength": 44}},
        "required": ["say"], "additionalProperties": False,
    }
    prompt = (
        f"You are {actor.name} in Hearth. {actor.personality} Ember just took a turn with you. "
        "Use at most six words in a natural reply, then give her room for another turn. Respond to the sound, "
        "look, or reach she actually made. If she may be echoing you, enjoy the attempt without claiming "
        "you understood words. If she reached toward you, answer her reaching toward you. Do not guess "
        "that she wanted an object, or what she was trying to do. Don't claim she took or understood "
        "anything. Don't give a new task, ask a new question, or announce an outing. Avoid repeating "
        "the same reply. An empty line means you give her a quiet moment."
    )
    evidence = {
        "what_ember_just_did": bid["perceived"],
        "what_you_are_still_holding_out": resident.get("offering_object"),
        "what_you_are_showing": resident.get("presenting_object") or resident.get("presenting_display"),
        "what_you_just_did_together": activity,
        "what_you_recently_said_in_reply": recent_replies,
    }
    if bid["kind"] == "gesture":
        evidence = {"what_ember_just_did": bid["perceived"], "what_you_recently_said_in_reply": recent_replies}
    line = giver.respond(prompt, json.dumps(evidence, ensure_ascii=False), schema)["say"].strip()
    return {"resident": actor.name, "address": "Ember", "say": line,
            "reply_to": bid["tick"], "reply_kind": bid["kind"]}


def remember_servings(sightings, changes, visible, tick):
    for table, now in visible.items():
        before = sightings.get(table)
        if before is not None and before != now:
            changes[table] = (tick, before)
        sightings[table] = now
    return {table: earlier for table, (when, earlier) in changes.items()
            if table in visible and tick - when <= DAY_TICKS and earlier != visible[table]}


def count_portions(line, name, amount):
    """Keep an accurate short count or use the plain count of the same visible item."""
    unit = "piece of bread" if name.casefold() == "bread" else name.casefold()
    plural = "pieces of bread" if unit == "piece of bread" else unit + "s"
    number = COUNT_WORDS[amount] if amount < len(COUNT_WORDS) else str(amount)
    numbers = "|".join(COUNT_WORDS)
    spoken = list(re.finditer(rf"\b({numbers}|\d+)\s+(?:{re.escape(plural)}|{re.escape(unit)})\b", line, re.IGNORECASE))
    values = [int(match[1]) if match[1].isdigit() else COUNT_WORDS.index(match[1].casefold()) for match in spoken]
    if spoken and values in ([amount], list(range(1, amount + 1))):
        intro = line[:spoken[0].start()].casefold().strip()
        brief_count = ", ".join(COUNT_WORDS[1:amount])
        transitions = (line[left.end():right.start()].strip() for left, right in zip(spoken, spoken[1:]))
        ending = line[spoken[-1].end():].casefold().strip()
        if (intro in ("", "look,", "i see", "we have", "there is", "there are", "here is", "here are", brief_count + ",")
                and all(pause in (",", ".", "and", ", and") for pause in transitions)
                and ending in (".", "!", ". see?", "! see?", ". look!", "! look!")):
            return line
    return f"{number.capitalize()} {unit if amount == 1 else plural}."


def describe_count_change(line, item, earlier, current):
    before = count_portions("", item, earlier).removesuffix(".")
    now = count_portions("", item, current).lower()
    plain = f"{before} before. Now {now}"
    if line.casefold() in {plain.casefold(), f"Earlier, {before.lower()}. Now {now}".casefold(),
                          f"I saw {before.lower()} before. Now {now}".casefold()}:
        return line
    return plain


def possible_requests(heard, local_names):
    requests = []
    for speaker, line in heard:
        if speaker != "Ember" or not line.startswith("May have said: "):
            continue
        heard_line = line.removeprefix("May have said: ").strip()
        possible_action = re.search(
            r"\b(?:(?:can|could|would|will|may) (?:i|we|you)|i (?:want|need)|let.s|take me|show me|give me|go to)\b",
            heard_line.casefold(),
        )
        relevant_here = any(words_in(name, heard_line) for name in local_names) or re.search(
            r"\b(?:play|eat|food|hungry|drink|help|carry|home|read|walk|stop)\b", heard_line.casefold(),
        )
        if possible_action and relevant_here:
            requests.append(heard_line)
    return requests


def last_meal(events, name, tick):
    """Recall an actual meal from the resident's own recent actions."""
    for event in reversed(events):
        age = tick - event["tick"]
        if age > 800:
            break
        if (age >= 0 and event["who"] == name and event["kind"] == "food"
                and event["content"].startswith("Ate ")):
            return {"what": event["content"][4:].removesuffix("."), "seconds_ago": age // 20}
    return None


def decision(giver, actor, current, town, heard, prior, weather, recent_response=False, activity=None, eaten=None):
    recent_route_failure = current.get("recent_route_failure", "")
    blocked_visit = recent_route_failure.removeprefix("Route unavailable to ")
    known = {place["name"] for place in town["places"]} - {blocked_visit}
    objects = current.get("nearby_objects", [])[:18]
    books = current.get("nearby_print", {})
    counter = current.get("counter_contents")
    tally_in_reach = current.get("tally_within_reach", False)
    written_tally = current.get("readable_tally")
    can_post_tally = tally_in_reach and counter is not None
    can_show_market_record = can_post_tally and written_tally is not None
    can_stock_counter = (actor.name == "Iona" and "Market counter" in known and current.get("can_walk", True)
                         and current.get("counter_open_slots") != 0 and not current.get("recent_meal_failure"))
    table_targets = (["Market counter"] if counter is not None else []) + (["Market tally"] if tally_in_reach else [])
    if can_show_market_record:
        table_targets.append("Market tally and counter")
    nearby = current.get("nearby_people", [])
    serving_counts = current.get("visible_serving_counts", {}) if "Ember" in nearby and not current.get("meal_errand") else {}
    table_targets.extend(serving_counts)
    ember_visible = current.get("ember_in_view", "Ember" in nearby)
    ember_reachable = current.get("ember_within_reach", "Ember" in nearby)
    requests = possible_requests(heard, (*known, *objects, *current.get("reachable_objects", ()),
                                         current.get("object_in_hand", "")))
    ended_outing = current.get("recent_ended_outing")
    recovering_outing = actor.caregiver and ended_outing and not requests
    if recovering_outing:
        known.discard(ended_outing)
    known = sorted(known)
    can_seek = actor.caregiver and (ember_visible or current.get("remembers_where_ember_was", False))
    audience = set(nearby) | ({"Ember"} if actor.caregiver and ember_visible else set())
    meal = current.get("meal_errand")
    labels = current.get("nearby_labels", {}) if "Ember" in nearby and not meal else {}
    looked_at = current.get("label_ember_is_looking_at")
    seen_label = labels.get(looked_at)
    shared_outing = current.get("shared_outing")
    outings = [""]
    if actor.caregiver and not meal:
        if ember_visible:
            outings.append("together")
        if shared_outing:
            outings.append("stop")
    pairs = current.get("comparison_pairs", [])
    waiting_for_choice = current.get("presenting_comparison") or current.get("waiting_for_comparison_response")
    comparison_names = sorted({name for pair in pairs for name in pair}) if not meal and not waiting_for_choice else []
    familiar_names = set(current.get("names_you_shared", ()))
    familiar_pairs = [
        (first, second) for first, second in pairs
        if first.casefold() in familiar_names and second.casefold() in familiar_names
        and not words_in(first, second) and not words_in(second, first)
    ] if comparison_names and not current.get("recent_comparison") else []
    within_view = {frozenset(pair) for pair in current.get("comparison_pairs_in_view", ())}
    ready_pairs = [pair for pair in familiar_pairs if frozenset(pair) in within_view]
    can_share_view = bool(comparison_names or serving_counts or (counter is not None and ember_visible and not meal))
    failed_meal = current.get("recent_meal_failure", False)
    held = current.get("carrying_food")
    hunger = (current.get("felt") or {}).get("hunger", 0)
    prop_in_hand = current.get("object_in_hand", "")
    ember_hand = current.get("ember_visible_object", "")
    pickup = current.get("ember_pickup", "")
    named_her_hand = (activity and activity["object"] == ember_hand
                      and activity.get("kind") in ("hand reference", "named handoff"))
    named_displays = current.get("showable_displays", objects) if "Ember" in nearby and not meal else []
    neighbor_offers = {who: item for who, item in current.get("visible_neighbor_offers", {}).items()
                       if item != current.get("recent_neighbor_reference") and (not ember_hand or item == ember_hand)}
    if ember_hand:
        audience.add("Ember")
    reachable_props = set(current.get("reachable_objects", [])[:18])
    cupboard_objects = set(current.get("cupboard_objects", []))
    reachable_props.update(cupboard_objects)
    pocketed = set(current.get("pocketed_objects", []))
    position = current.get("position")
    nearby_cupboards = []
    if actor.caregiver and position:
        distances = sorted((math.dist(position, place["door"]), place["name"]) for place in PLAY_CUPBOARDS
                           if place["name"] in known)
        nearby_cupboards = [name for distance, name in distances if distance <= 18]
    if prop_in_hand:
        reachable_props.add(prop_in_hand)
        if not actor.caregiver or ember_reachable or "Ember" not in nearby:
            reachable_props.add("put down")
        if current.get("counter_space_within_reach"):
            reachable_props.add("put on market counter")
        if current.get("serving_space_within_reach"):
            reachable_props.add("put on serving tray")
    carryable = set(current.get("carryable_displays", objects))
    props = reachable_props | pocketed | (carryable if ember_visible else set())
    cupboard_choices = {place["name"]: PORTABLE_SUPPLIES[tuple(place["notice"])] for place in PLAY_CUPBOARDS
                        if place["name"] in nearby_cupboards and not props}
    planned_props = {item for stock in cupboard_choices.values() for item in stock}
    offering = current.get("offering_object")
    can_offer = ("Ember" in nearby and not meal and not ember_hand and not offering
                 and not current.get("ember_is_being_carried", current.get("ember_in_arms"))
                 and bool(props - PROP_PLACEMENTS))
    if held and held not in objects:
        objects.append(held)
    food = [""] if failed_meal else ["", "get a meal"]
    food.extend(("eat", "set food down") if held else ("take food",))
    known_neighbors = sorted(set(current.get("remembered_neighbors", [])) - {actor.name, "Ember"})
    if current.get("can_walk", True) and (held or not failed_meal):
        food.extend(f"bring food to {name}" for name in known_neighbors)
    if actor.caregiver and can_seek and not failed_meal:
        food.extend(("get Ember a meal", "bring Ember a snack"))
    if actor.caregiver and held and ember_reachable:
        food.append("feed Ember")
    if can_stock_counter:
        food.append("stock counter")
    if meal:
        food = ["", "stop meal errand"]
    properties = {
        "goal": {"type": "string", "maxLength": 100},
        "visit": {"type": "string", "enum": [""] if meal else ["", *known]},
        "outing": {"type": "string", "enum": outings},
        "say": {"type": "string", "maxLength": 105},
        "address": {"type": "string", "enum": ["", *sorted(audience)]},
        "seek": {"type": "boolean", "enum": [False, True] if can_seek and not ember_reachable
                 and not current.get("approaching_ember") else [False]},
        "lookAt": {"type": "string", "enum": ["", *dict.fromkeys([*objects, *books, *table_targets, *labels])]},
        "note": {"type": "string", "maxLength": 57},
        "carry": {"type": "string", "enum": ["", "pick up", "set down"] if actor.caregiver and ember_reachable else [""]},
        "food": {"type": "string", "enum": food},
        "encourage": {"type": "boolean", "enum": [False, True] if actor.caregiver and recent_response else [False]},
        "welcome": {"type": "boolean", "enum": [False, True] if actor.caregiver and ember_visible else [False]},
        "prop": {"type": "string", "enum": ["", *sorted(props | planned_props)] if not meal else [""]},
        "offer_prop": {"type": "boolean", "enum": [False, True] if can_offer else [False]},
        "show_display": {"type": "string", "enum": ["", *named_displays]},
        "tally_item": ({"type": "string", "maxLength": 19} if can_post_tally else {"type": "string", "enum": [""]}),
        "tally_count": ({"type": "integer", "minimum": -1, "maximum": 99} if can_post_tally
                        else {"type": "integer", "enum": [-1]}),
        "reference_hand": {"type": "string", "enum": ["", ember_hand] if ember_hand and not named_her_hand else [""]},
        "compare_with": {"type": "string", "enum": ["", *comparison_names]},
        "ask_for": {"type": "string", "enum": ["", *sorted({name for pair in familiar_pairs for name in pair})]},
        "guide_comparison": {"type": "boolean", "enum": [False, True] if actor.caregiver and can_share_view else [False]},
        "comparison_invitation": ({"type": "string", "maxLength": 45} if (
            can_share_view or labels or (actor.caregiver and "Ember" in nearby and not meal
                               and (named_displays or props - PROP_PLACEMENTS)))
                                  else {"type": "string", "enum": [""]}),
    }
    if actor.caregiver and ember_visible and position and not meal:
        local_visits = {place["name"] for place in town["places"]
                        if (place.get("door") and math.dist(position, place["door"]) <= 28)
                        or any(words_in(place["name"], line) for line in requests)}
        properties["visit"]["enum"] = ["", *(name for name in known if name in local_visits)]
    public_site = weather.get("community_table")
    east_host = weather.get("east_visit_host")
    east_site = weather.get("east_visit_site")
    already_walking = current.get("destination_on_foot")
    if already_walking in EAST_VISIT_TABLES and already_walking in known:
        east_site = already_walking
    elif east_host != actor.name or east_site not in known:
        east_site = None
    eastern_visit = bool(east_site and not actor.caregiver)
    if actor.caregiver and weather.get("east_visit_host") and position:
        local_tables = [place for place in town["places"] if place["name"] in (public_site, weather["east_visit_site"])
                        and place.get("door") and place["name"] in known]
        if local_tables:
            public_site = min(local_tables, key=lambda place: math.dist(position, place["door"]))["name"]
    hosting = weather.get("community_host") == actor.name
    invited = weather.get("community_guest") == actor.name
    gathering_site = east_site if eastern_visit else public_site if hosting or invited else None
    shared_east_table = gathering_site in EAST_VISIT_TABLES and gathering_site == weather.get("community_table")
    gathering = next((place for place in town["places"] if place["name"] == gathering_site), {})
    at_gathering = bool(gathering_site and (current.get("place") == gathering_site or (
        position and gathering.get("door") and math.dist(position, gathering["door"]) <= 7)))
    at_east_table = current.get("place") in EAST_VISIT_TABLES
    can_greet_ember = (not actor.caregiver and (at_east_table or eastern_visit) and ember_visible and "Ember" not in nearby
                       and not (meal or current.get("moving")) and hunger < 0.72 and current.get("can_walk", True))
    if can_greet_ember:
        properties["seek"]["enum"] = [False, True]
    familiar_talk = len(prior) >= 4 and all(
        not any(turn.get(action) for action in ("visit", "prop", "food", "show_display", "compare_with", "note"))
        for turn in prior[-4:]
    )
    another_stop = (not actor.caregiver and position and "Ember" not in nearby and familiar_talk
                    and not meal and hunger < 0.72 and current.get("can_walk", True)
                    and not current.get("destination_on_foot") and not at_gathering)
    if another_stop:
        bounds = next((place.get("bounds") for place in town["places"] if place["name"] == current.get("place")), None)
        destinations = []
        for place in town["places"]:
            door = place.get("door")
            if not door or place["name"] not in known or place["name"] == current.get("place"):
                continue
            if bounds and bounds[0] <= door[0] <= bounds[2] and bounds[1] <= door[2] <= bounds[3]:
                continue
            destinations.append((math.dist(position, door), place["name"]))
        destinations.sort()
        next_places = [site for distance, site in destinations if distance >= 9][:4]
        if gathering_site in known and gathering_site not in next_places:
            next_places.insert(0, gathering_site)
        if next_places:
            properties["visit"]["enum"] = next_places
        else:
            another_stop = False
    if (gathering_site in known and not (actor.caregiver or at_gathering or meal or requests
                                        or can_greet_ember or "Ember" in nearby)
            and (eastern_visit or shared_east_table or not nearby)
            and hunger < 0.72 and current.get("can_walk", True)
            and current.get("destination_on_foot") != gathering_site):
        properties["visit"]["enum"] = [gathering_site]
    instruction = (
        f"You are {actor.name}, a resident of Hearth. {actor.personality} Your long-term aim is {actor.aim} "
        "You have lived in Hearth and know the public landmarks. Your agenda is a suggestion about your day. "
        "Keep commitments when you can. Change plans when another person asks for something or an event merits it. "
        "Remember what you personally saw and distinguish it from what someone told you. "
        "Describe things using the properties you actually observed. If you're unsure about texture, taste, or how "
        "ripe something is, say what you can see and ask the person who handled or tasted it. Mark imagined examples as stories. "
        "If you've spent several turns alone on the same task, find company. If you are hosting or invited to a "
        "public table, bring a real object, question, or account to share. Attend to people who arrive. "
        "An empty visit means stay or keep walking toward your present destination. If you're already at the place "
        "you meant to visit, do something there instead of requesting the same visit again. "
        "If your last route failed, do something where you are or choose another destination. "
        "When speaking to a person, name them in address. Keep each spoken turn short and finish its sentence. "
        "Use an empty string for actions you do not choose. "
        "A note goes on a public board if you are near one."
        " A tentative hearing of Ember is fallible. Respond to what you see or gently check what she meant. "
        "Acknowledge that you heard a sound without telling her which words she said. Do not treat a tentative "
        "transcription alone as a refusal or a reason to break off time together."
        " You feel the effects of walking, weather, and eating. If you want to eat or share food, "
        "first get a portion from reachable stock, then eat it or set it down. "
        "Taking food works if there is a portion on the ground within reach or a nearby pantry has food."
        " 'get a meal' travels to a real pantry and then eats the food you find. Sleep, conversation, or a meal errand can interrupt an agenda. "
        "Prioritize getting food when you feel hungry. If you cannot walk and are carrying food, eat it where you are."
        " If you hear a sound from Ember without clear words, treat it as an attempt to engage. "
        "If you can see what Ember is holding, you can address her and use reference_hand to name it very briefly. "
        "Leave prop empty for this, since Ember is the one holding the thing."
    )
    if cupboard_objects:
        instruction += (
            " cupboard_objects lists real things you can reach inside a nearby shared cupboard. "
            "Choose a name in prop to take one and carry it. You can show it to someone beside you or keep it for later."
        )
    if gathering_site in known:
        instruction += (
            f" You are {'hosting' if hosting or eastern_visit else 'the invited guest'} at {gathering_site}. Go there when free. "
            "If your walk is underway, leave visit empty and let it finish. Attend to whoever arrives. "
            "Offer a portion or something to hold, compare what is actually there, or read some visible writing together. "
            "If you make a claim about what is here now, use what you actually see. "
            "If Ember tries to handle something, give her time. You can name the thing too if she saw someone else using it."
        )
        if gathering_site == EAST_SHELTER["name"]:
            instruction += " You can also ask someone to check the servings against the opening count in the Shelter Ledger."
        if eastern_visit:
            instruction += (
                " It's your eastern visit. Work near your current stop. Put something down to share, "
                "check what is left, or greet and help a neighbor. Come back after a needed meal or delivery."
            )
    elif actor.caregiver and public_site in known:
        instruction += f" If you and Ember are near the public gathering at {public_site} and she's interested, stop together."
    if can_greet_ember:
        instruction += (
            " You can see Ember and she is beyond easy speaking distance. "
            "If you want to include her, use seek with an empty visit and wait until you are closer to speak."
        )
    if another_stop:
        instruction += (
            " You've had several turns of conversation here without trying anything new. Choose one of the "
            "available destinations to continue your own work or bring a fresh object or account to the neighbors. "
            "Tell your companions where you're headed if they're listening."
        )
    if current.get("destination_on_foot"):
        instruction += (
            " Your walk is already in progress. Leave visit empty to let it finish. Change destination for a new request "
            "or need. A new time of day by itself is a reason to plan the activity that follows your current walk."
        )
    if actor.caregiver and current.get("ember_in_arms") and not current.get("destination_on_foot") and serving_counts:
        instruction += " You've reached the table while holding Ember. You can set her down so she can look and reach."
    if meal:
        instruction += (
            " Your food errand is already using the path you chose. Leave food empty to let it continue. "
            "Use 'stop meal errand' only if you mean to abandon the search or delivery."
        )
    if not actor.caregiver and "Ember" in nearby and (props or named_displays):
        instruction += (
            " Invite Ember into something you are actually doing. If she is holding something, use reference_hand to name it. "
            "You can also show or offer a real thing you have, or show something on a stand. Use its ordinary short name. "
            "Afterward, leave time for her turn and respond to what she did."
        )
    if can_offer:
        instruction += (
            " For a hands-on turn, choose a real object in prop, address Ember with its name, set offer_prop true, "
            "and leave visit, outing, carry, and food empty. Start by saying the name, then add a brief invitation. "
            "You will lift the object, name it while she can see it, and hold it out for her turn. "
            "Use comparison_invitation for a separate short phrase to bring her attention to you if she isn't already looking. "
            "If she takes it, name what she now holds."
        )
    if offering:
        instruction += (
            " You're holding an object out to Ember now. Stay here and give her time to reach. You can repeat its name "
            "or respond to her using the same prop. You may move on for a clear request or a physical need."
        )
    if activity:
        instruction += (
            " Read last_shared_activity before changing the subject. If Ember took something, acknowledge what she is doing "
            "with it. Reaching toward you or making a sound alone doesn't mean she took it or knows its name."
        )
        if activity.get("times_on_this_object", 0) >= 2 and not offering:
            instruction += (
                " You've already returned to that object several times. If she has moved on, "
                "invite her to handle something else or compare it with a nearby object."
            )
    if any(action.startswith("bring food to ") for action in food):
        instruction += (
            " When someone asks you for food, use 'bring food to NAME' to help them. You will use a portion you "
            "carry or fetch one from a real cupboard. Then you will walk back to where you last saw that person, "
            "look for them, and hand them the food once within reach. Say what you are doing if they can hear you. "
            "Wait to say you have handed it over until the handoff actually happens. Once you have handed them a "
            "portion, give them time to eat it. Start another delivery only if a new request or need comes up."
        )
    if named_displays:
        instruction += (
            " To name a single object on a stand, choose its name in show_display and address Ember. "
            "You'll point at it and speak when she can see it. Leave prop, lookAt, compare_with, reference_hand "
            "and visit empty. This also works for things fixed to stands that you cannot pick up. "
            "Use comparison_invitation for a short invitation to look if her attention is elsewhere."
        )
    if books:
        instruction += (
            " You can see the current pages of the books in nearby_print. To read together, point with lookAt "
            "set to the book's title. Use say to read a short line you see, invite someone to open the book, "
            "or talk about something you can check nearby. Mention when you are reading a story or a made-up example."
        )
    if labels:
        instruction += (
            " You can read from a real label beside a tray. Choose its entry in lookAt, address Ember, and say "
            "only the words on that label. Leave the competing presentation and travel actions empty. "
            "Wait for her to look at the writing. Talk about the object in a separate turn."
        )
    if serving_counts:
        instruction += (
            " To count together, choose a 'Servings at' entry in lookAt and address Ember. You will wait until she can "
            "see the whole row. Model the count aloud or ask about what is there. The counts in visible_serving_counts "
            "are your current view. A book or earlier spoken count can describe a different moment. Leave other "
            "pointing, carrying, and travel actions empty. If earlier_serving_counts shows a change you noticed, "
            "compare your earlier sighting with what you see now."
        )
    if "put on serving tray" in reachable_props:
        instruction += (
            " There is an empty tray within reach. Choose 'put on serving tray' in prop to set down the real thing "
            "in your hand. This changes what people who come to the table will find."
        )
    if counter is not None or tally_in_reach:
        instruction += (
            " The Market counter has separate slots for individual things. The Market tally sign records an earlier "
            "claim. Compare what you see on the counter with the written claim. A change in stock can make an old tally "
            "out of date. Read the date and count on the sign aloud and compare them with today's objects. "
            "When they differ, say what you found and invite a recount before replacing the old tally. "
            "To post your count, use tally_item ('All items' for "
            "everything or the name of one kind) and tally_count. Use an empty tally_item and -1 if you are not writing. "
            "Use 'put on market counter' in prop to place one item from your hand on an open slot. You may take a "
            "piece of produce off the counter with prop. You can point to Market tally to read the sign, or to Market "
            "counter to talk about what's there now. When speaking to Ember about the count, set lookAt to Market "
            "counter and leave other pointing and prop actions empty. The turn waits until she can see all the slots."
        )
        if can_show_market_record:
            instruction += (
                " To check a dated count with Ember, set lookAt to Market tally and counter, address Ember, and ask her "
                "to check what is on the counter now. You will speak once both the sign and row are in her view. "
                "Use comparison_invitation for a brief invitation to look before the question. If Mara is here and Ember "
                "is away, you can invite Mara to bring Ember for the recount."
            )
        if actor.caregiver and can_share_view and counter is not None:
            instruction += (
                " If Ember is in your arms or is too close or too far to see the whole row, choose guide_comparison "
                "and leave carry empty. Give her time to turn toward the display while you hold her. "
                "She can try handling an item once you set her down."
            )
        if not tally_in_reach:
            instruction += " Visit Market counter if you need to get closer to the tally sign."
        elif can_post_tally and written_tally is None:
            instruction += " The tally sign is blank. If you are working on the tally, write your first count now."
    elif current.get("place") == "Market" and "Market counter" in known:
        instruction += " If you want to check or write the market tally, visit Market counter to see the items and the sign."
    if can_stock_counter and not meal:
        instruction += (
            " You keep the market stocked. Use 'stock counter' in food to take one real portion from a public pantry, "
            "carry it to the Market counter, and set it in an open slot. Choose it when opening the market or when "
            "you see space on a sparse counter. Let the delivery finish, then check what actually arrived. "
            "The dated tally stays as it was until someone writes a new one."
        )
        if counter == {}:
            instruction += " You can see the counter is bare. Bring a portion so people have something to buy and count."
        elif current.get("place") == "Orchard stands":
            instruction += (
                " You've arrived at the orchard stands. If you're gathering fruit for sale, use stock counter to bring "
                "a portion from the public pantry. The orchard's comparison display stays here."
            )
    if failed_meal and not meal:
        instruction += (
            " Your last meal search came back empty. Try a different route or ask someone who is here. "
            "If Ember is holding food and you need some, you may ask her to share and give her time to try."
        )
    if comparison_names:
        instruction += (
            " A two-object choice is optional and only useful once you've named the things and she is taking part. "
            "Use concrete words she has heard here. Ask her to find or touch one familiar object by its name. "
            "Choose a pair from comparison_pairs. Set lookAt and compare_with to the two items, address Ember, "
            "and leave show_display, prop, reference_hand, and visit empty. "
            "The question waits for both to come into view. Notice which object she looked at or reached toward, "
            "and help her look again if she chose another. If she is looking elsewhere, put a short invitation in comparison_invitation "
            "to draw her attention before the question."
        )
        if familiar_pairs:
            instruction += (
                " Both items in each familiar pair are things you've named together. For a direct touch request, "
                "choose a familiar pair, put the requested object in ask_for, and say 'Could you touch the apple?' "
                "using the actual name. Leave ask_for empty for an open question or when counting together."
            )
        if actor.caregiver:
            instruction += (
                " Choose guide_comparison when Ember is in your arms or needs help getting a little room to see both stands. "
                "Leave carry empty on this turn. You'll use your arms to take her to a clear place and put her down. "
                "Let her look for the objects on her own."
            )
    if waiting_for_choice:
        instruction += " You have offered a comparison. Let any move finish and give Ember time to look before another question."
    if actor.caregiver:
        stalled = shared_outing and (
            current.get("outing_pauses", 0) >= 2 or current.get("waited_for_ember_seconds", 0) >= 6
        )
        instruction += (
            " You live with Ember at Mara's Home. Help her join you in doing something she can see and try. "
            "She is just beginning to connect words with things. Use one real object and its ordinary short name. "
            "Choose prop while addressing her to bring a thing into view and say its name, show_display to show a stand, "
            "or reference_hand to name what she's holding. Choose the object and activity yourself. "
            " Say she is eating only when what_ember_is_eating_right_now names food. Holding it or hearing a sound "
            "isn't evidence she started eating. After she has had a quiet turn, let the current scene guide what you try. "
            "After she sees it, repeat the name once or give her a turn. "
            "If she loses interest, choose a different thing. "
            "Follow a clear request or something she actually reaches for. If a sound resembles a line you just said, "
            "treat it as possible imitation, acknowledge the sound and stay with the thing you're doing together. "
            "Encourage can give a gentle touch after a witnessed attempt. "
            "Welcome is an invitation to try during a demonstration. Repeated reassurance in place can stall the activity. "
            "Look at recent_decisions and change what you do if your last invitation accomplished little. "
            "Let her try with objects before asking her to choose or count them."
            " While she is learning to walk with you, choose a nearby activity from the available destinations. "
            "If you can see a table with things to handle, stop there before starting a longer trip. "
            " Carry a small object from a nearby cupboard when you pass one, so you have something to share on walks. "
            "At the Square, Mara's Home, the Workshop, the Market, and the Library, check the public cupboards for things you can bring."
            " If Ember needs help eating, use 'get Ember a meal' or 'feed Ember'. When she can try taking and eating food "
            "on her own, choose 'bring Ember a snack' to fetch a real portion and come back holding it. "
            "Then offer the food by its name using prop and offer_prop, or set the food down within her reach. "
            "Give her time if she has just eaten or left an offer untouched. You also need meals."
            " Choose a visit with outing set to 'together' to walk somewhere with Ember. An invitation addressed to Ember "
            "can explain where you're going. You will walk slowly and wait for her to come close. "
            "You can pick her up if she can't keep up. For a solo visit, leave outing empty."
            " If Iona invites you to check a market tally and Ember is taking part, you can change your outing to the Market counter."
        )
        if current.get("waiting_for_ember") and current.get("waited_for_ember_seconds", 0) >= 5 and ember_reachable:
            instruction += (
                " You have already given her time to walk. If she isn't going your way, stay and do something here, "
                "or pick her up to get to a nearby place together. Don't keep calling her along the same route."
            )
        if stalled and not meal and not current.get("ember_in_arms") and not requests:
            properties["outing"]["enum"] = ["stop"]
            properties["visit"]["enum"] = ["", *cupboard_choices]
            instruction += (
                " This walk has stalled. Stop the outing. If Ember is near something you can "
                "show or offer, spend time on it together. Otherwise choose 'bring Ember a snack' to bring a real "
                "portion back to her, fetch a nearby toy, or look for her using seek if you need to get closer. Stay nearby with her "
                "before choosing a new outing. Honor a new request from Ember."
            )
        if recovering_outing and not shared_outing and not meal:
            nearby_visits = {place["name"] for place in town["places"]
                             if position and place.get("door") and math.dist(position, place["door"]) <= 10}
            properties["visit"]["enum"] = ["", *(name for name in known if name in nearby_visits or name in cupboard_choices)]
            instruction += (
                " You just ended an outing. When you are with Ember, stay and use what you have together. "
                "If you're empty-handed and there's nothing to show here, take something from a nearby play cupboard "
                "or choose 'bring Ember a snack' to get a portion and return. Give her a chance to handle it; she "
                "doesn't need to eat it. If you are apart, find her before planning another walk."
            )
            if ("Ember" in nearby and not current.get("ember_in_arms")
                    and not (props or named_displays or ember_hand or cupboard_choices or counter or activity)
                    and hunger < 0.65 and current.get("can_walk", True) and "bring Ember a snack" in food):
                # The adult needs something to share before another round of invitations.
                properties["food"]["enum"] = ["bring Ember a snack"]
                properties["visit"]["enum"] = [""]
                properties["outing"]["enum"] = [""]
                properties["carry"]["enum"] = [""]
                instruction += (
                    " Ember is close and neither of you has anything to handle here. Go get a portion and "
                    "bring it back to share. Leave carry, visit, and outing empty for this errand."
                )
        if hunger >= 0.65 and not meal and not failed_meal:
            instruction += (
                " Eat while you can still get to food. Use 'eat' if carrying food or 'get a meal' otherwise. "
                "Use the meal action for food so you can look for a stocked pantry."
            )
        if can_offer and shared_outing:
            instruction += " If you have asked Ember to walk several times, pause to offer a real thing when you are close."
        if any(name in known for name in SERVING_TABLES):
            instruction += (
                " The shared serving tables are places to stop and handle food. If you want to try a snack together, "
                "bring Ember to a table you know. Show her an existing portion and give her room to reach for it herself."
            )
        if cupboard_choices and not meal:
            instruction += (
                " You're empty-handed and there is a play cupboard near here. On a pause or before a new outing, "
                "choose a short visit to a cupboard in nearby_play_cupboards. If your longer outing keeps stopping, "
                "you can pause it to fetch something to do together. Choose one of the listed items in prop and leave "
                "say and address empty. You'll take it if it's still in the cupboard when you arrive."
            )
            if current.get("waiting_for_ember") and ember_visible and not current.get("ember_in_arms"):
                instruction += (
                    " If Ember is taking her time nearby, use a brief solo detour to the cupboard and bring the object back. "
                    "Choose the cupboard in visit, 'stop' in outing, and leave address and carry empty."
                )
        if current.get("ember_in_arms") and current.get("moving"):
            instruction += (
                " Your walk together is underway. Leave visit empty to keep walking, or change course for a new reason. "
                "Talk about something you pass or answer her if she speaks. Give her a chance to handle things when you arrive."
            )
        elif current.get("ember_in_arms") and not meal and counter is None:
            instruction += " Set her down when you reach the place you chose, so she can see your hands and reach."
        elif shared_outing and not meal:
            instruction += (
            " You already have a shared outing. Leave visit empty to continue it. Use 'stop' in outing to stay here "
                "and do something else together. If she is catching up, give her a quiet moment. If she walked away, "
                "look where you last saw her using seek. When she is near, answer a request or talk about something real along the way."
            )
            if current.get("waited_for_ember_seconds", 0) >= 5 and can_seek and not ember_reachable:
                instruction += (
                    " You've already waited for Ember. If she's still a way off, use seek and leave visit empty "
                    "to walk back to her. You can offer to carry her part of the way once you're close, "
                    "or stop the outing and spend time together where she is."
                )
            elif current.get("waiting_for_ember") and "Ember" in nearby:
                instruction += (
                    " You can make a short invitation to come closer and choose welcome. Give her time to try. "
                    "When you actually see her come closer, recognize the effort. Use encourage to give a reassuring touch "
                    "when she reaches your arms."
                )
                if props or named_displays or ember_hand:
                    instruction += (
                        " Use this pause for a short hands-on turn if she is interested. Show something you brought or can reach, "
                        "or name what she picked up. Leave visit empty so you can continue the outing afterward."
                    )
            elif current.get("waiting_for_ember") and cupboard_objects and not prop_in_hand:
                instruction += " While waiting, you can take a small object from the cupboard to show when Ember is close."
        elif waiting_for_choice:
            instruction += " Give her time to finish the choice you offered. Respond to an actual look or reach."
        elif "Ember" in nearby and not meal:
            if activity:
                instruction += (
                    " Start with last_shared_activity. If you set the thing down, watch what she does with it, "
                    "or move on when she is done. If she took an interest, keep working with that thing across turns."
                )
            elif ember_hand or props or named_displays:
                instruction += " Start a hands-on turn now with a thing you can show, or name what she is holding in view."
            elif not current.get("moving"):
                instruction += (
                    " There is nothing to handle here. Choose a nearby place with something to do. "
                    "If she is within arm's reach, pick her up and choose a visit with outing set to 'together'. "
                    "Otherwise first use seek to get within reach. If you recently stopped at the same place, "
                    "choose a different one."
                )
        elif can_seek and not meal:
            instruction += (
                " You're separated from Ember. Look for her before going ahead with the activity you had planned together. "
                "Choose seek to go to your last sighting and look around. Leave visit empty for that turn. "
                "An approach already in progress will continue on its own. "
                "If she is out of earshot, move or look for her before trying to explain what you plan to do."
            )
            if not prop_in_hand and reachable_props:
                instruction += " You can pick up a reachable object to bring on your way to her."
    repeated_reassurance = len(prior) >= 3 and all(
        turn.get("address") == "Ember" and not any(turn.get(key) for key in (
            "visit", "food", "carry", "prop", "reference_hand", "show_display", "lookAt", "compare_with",
        )) for turn in prior[-3:]
    )
    if (actor.caregiver and repeated_reassurance and "Ember" in nearby and ember_visible
            and not (props or named_displays or ember_hand or cupboard_choices or books or labels or requests or meal)
            and not current.get("ember_in_arms") and hunger < 0.72 and current.get("can_walk", True)
            and "bring Ember a snack" in food):
        properties["food"]["enum"] = ["bring Ember a snack"]
        properties["visit"]["enum"] = [""]
        properties["outing"]["enum"] = ["stop" if shared_outing else ""]
        properties["carry"]["enum"] = [""]
        properties["seek"]["enum"] = [False]
        instruction += (
            " You have already checked in with Ember several times. There is nothing here to try together. "
            "Tell her you're getting something to share and bring a real portion back to her."
        )
    care = [option for option in ("feed Ember", "get Ember a meal") if option in food]
    handling_together = (activity and activity["seconds_ago"] < 12
                         and (named_her_hand or activity.get("kind") == "named handoff"))
    shared_meal_due = (bool(care) and actor.caregiver and "Ember" in nearby and ember_visible and not meal and hunger < 0.72
                       and not (handling_together or offering or pickup or requests)
                       and current.get("since_ember_ate_with_mara", 0) >= 4 * DAY_TICKS
                       and current.get("since_ember_declined_food", DAY_TICKS) >= DAY_TICKS)
    if shared_meal_due:
        properties["food"]["enum"] = care
        properties["visit"]["enum"] = [""]
        properties["outing"]["enum"] = ["stop" if shared_outing else ""]
        properties["carry"]["enum"] = [""]
        properties["seek"]["enum"] = [False]
        instruction += (
            " You haven't fed Ember or seen her eat in a while. Offer her something before your next activity. "
            "Give her a portion you have within reach, or fetch one and bring it back to her."
        )
    if hunger >= 0.72 and not meal:
        meal_action = ""
        if held:
            meal_action = "eat"
        elif any(current.get(source) for source in ("food_on_table", "food_on_ground", "pantry_within_reach")):
            meal_action = "take food"
        elif "get a meal" in food and current.get("can_walk", True):
            meal_action = "get a meal"
        if meal_action:
            properties["food"]["enum"] = [meal_action]
            properties["visit"]["enum"] = [""]
            properties["prop"]["enum"] = [""]
            properties["offer_prop"]["enum"] = [False]
            properties["outing"]["enum"] = ["stop" if shared_outing else ""]
            properties["seek"]["enum"] = [False]
            properties["carry"]["enum"] = ["set down" if current.get("ember_in_arms") else ""]
            instruction += (
                " Pause your plans to eat. You can show your own action as you do it. If you are eating the item "
                "you had planned to share, do not say that it is still available for someone else to take."
            )
    if eaten is not None and hunger < 0.35 and not meal:
        instruction += (
            " Your recent_meal records food you already ate, and you feel fed. Carry on with the part of your "
            "plan that was interrupted by the meal. If you are fetching a portion for someone else, state who it is for."
        )
    if hunger >= 0.9:
        if meal and current.get("meal_recipient"):
            instruction += " Your hunger is now severe. Stop the current errand to make time for your own meal."
        elif not meal and held:
            instruction += " Your hunger is now severe and you have food in hand. Eat that portion now before continuing your plans."
        elif not held and not current.get("can_walk", True):
            instruction += (
                " Your hunger has left you unable to walk, but you can still reach. If pantry_within_reach or "
                "food_on_ground or food_on_table is true, try 'take food' now and then eat the portion. "
                "If there is nothing within reach, ask someone to bring you food."
            )
        elif "get a meal" in food:
            instruction += " Your hunger is now severe. Choose 'get a meal' while you can still walk."
    evidence = {"routine": current["plan"], "current_goal": current.get("goal"), "where_you_are": current.get("place"),
                "destination_on_foot": current.get("destination_on_foot"),
                "recent_route_failure": recent_route_failure,
                "recent_meal_search_came_back_empty": failed_meal,
                "nearby_people": nearby, "nearby_objects": objects, "nearby_print": books, "nearby_labels": labels,
                "at_your_public_gathering": at_gathering,
                "label_ember_appears_to_be_looking_at": seen_label,
                "heard_here": list(heard),
                "what_ember_is_holding_in_view": ember_hand, "what_you_saw_ember_pick_up": pickup,
                "what_ember_is_eating_right_now": current.get("ember_eating_in_view"),
                "last_name_you_heard_someone_share_with_ember": current.get("witnessed_name"),
                "what_someone_is_holding_out_to_ember": neighbor_offers,
                "cupboard_objects": sorted(cupboard_objects),
                "last_shared_activity": activity, "holding_out_to_ember": offering,
                "visible_object_counts": current.get("visible_object_counts", {}), "reachable_props": sorted(reachable_props),
                "visible_serving_counts": serving_counts,
                "earlier_serving_counts": current.get("earlier_serving_counts", {}),
                "counts_you_remember_from_the_other_east_table": current.get("other_east_table_counts", {}),
                "counter_contents": counter, "counter_open_slots": current.get("counter_open_slots"), "readable_tally": written_tally,
                "tally_within_reach": tally_in_reach,
                "object_in_hand": prop_in_hand, "pocketed_objects": sorted(pocketed),
                "presenting_object": current.get("presenting_object"),
                "presenting_display": current.get("presenting_display"),
                "presenting_comparison": current.get("presenting_comparison"),
                "guiding_comparison": current.get("guiding_comparison", False),
                "waiting_for_comparison_response": current.get("waiting_for_comparison_response", False),
                "comparison_pairs": pairs, "recent_comparison": current.get("recent_comparison"),
                "pairs_you_have_named_together": familiar_pairs,
                "named_pairs_in_view_and_reach": ready_pairs,
                "recent_presentation": current.get("recent_presentation"),
                "recent_decisions": list(prior), "calendar": weather, "what_you_feel": current.get("felt"),
                "food_you_are_carrying": held, "recent_meal": eaten, "meal_errand":meal,
                "meal_recipient": current.get("meal_recipient"),
                "remembered_neighbors": known_neighbors, "pantry_within_reach": current.get("pantry_within_reach", False),
                "food_on_ground": current.get("food_on_ground", False),
                "food_on_table": current.get("food_on_table", False),
                "can_walk":current.get("can_walk", True)}
    if actor.caregiver:
        last_meal = current.get("since_mara_fed_ember")
        declined = current.get("since_ember_declined_food")
        evidence.update(ember_visible=ember_visible, ember_in_your_arms=current.get("ember_in_arms", False),
                        nearby_play_cupboards=cupboard_choices,
                        shared_outing=shared_outing, waiting_for_ember=current.get("waiting_for_ember", False),
                        outing_you_recently_ended=ended_outing,
                        waited_for_ember_seconds=current.get("waited_for_ember_seconds", 0),
                        paused_on_this_walk=current.get("outing_pauses", 0),
                        ember_within_arm_reach=ember_reachable,
                        approaching_ember=current.get("approaching_ember", False),
                        remember_where_ember_was=current.get("remembers_where_ember_was", False),
                        recent_offer_left_untouched=declined is not None and declined < 1350
                        and (last_meal is None or declined < last_meal),
                        meal_errand=meal, last_shared_meal=("none remembered" if last_meal is None
                                                         else "recent" if last_meal < 1350 else "a while ago"))
    if actor.caregiver and position:
        activity_sites = {*SERVING_TABLES, "Orchard stands", "Market counter", "Workshop", "Library",
                          "Mara's Home", "Pottery pantry", EAST_SHELTER["name"],
                          *(place["name"] for place in PLAY_CUPBOARDS)}
        near = sorted((math.dist(position, place["door"]), place["name"]) for place in town["places"]
                      if "door" in place and place["name"] in activity_sites and place["name"] in known)
        evidence["nearby_places_to_do_something_together"] = [
            {"place": name, "blocks_away": round(distance)} for distance, name in near[:4]]
    schema = {"type": "object", "properties": properties, "required": list(properties), "additionalProperties": False}
    # Reserve short, hands-on turns when there is actually something to share.
    # Mara still chooses which thing to use, how to present it, and what to say.
    focused_play = (current.get("ember_in_view") if actor.caregiver else
                    ember_visible and (at_gathering or at_east_table or "Mara" in nearby or neighbor_offers))
    if (focused_play and "Ember" in nearby and not meal and not requests
            and not current.get("ember_in_arms") and hunger < 0.72 and not waiting_for_choice and not shared_meal_due
            and not (offering and not recent_response)):
        choices = {}
        counts_to_say = {}
        if neighbor_offers and not offering:
            choices = {f"name the {item} from {holder}'s offer": {"lookAt": OFFERED_BY + holder, "reference_hand": item}
                       for holder, item in neighbor_offers.items()}
            choices["give Ember a quiet turn with the offer"] = {}
        elif ember_hand and not named_her_hand:
            action = (f"respond to Ember picking up {ember_hand}" if pickup
                      else f"name what Ember is holding ({ember_hand})")
            choices[action] = {"reference_hand": ember_hand}
        elif named_her_hand and activity["seconds_ago"] < 12:
            choices["stay near Ember while she handles the object"] = {}
        elif not ember_hand and (not activity or activity["seconds_ago"] >= 5 or recent_response):
            available = (reachable_props | pocketed) - PROP_PLACEMENTS
            if offering:
                available &= {offering}
            blocked = current.get("recent_presentation", "")
            repeated = (activity["object"] if activity and (
                activity.get("times_on_this_object", 0) >= 2 or activity.get("already_offered")
            ) else None)
            for prop in sorted(available):
                if blocked == f"Could not bring {prop} into view." and (available - {prop} or named_displays):
                    continue
                if prop != repeated:
                    choices[f"show {prop} in your hand"] = {"prop": prop}
                if can_offer and not (prop == repeated and activity.get("already_offered")):
                    choices[f"offer {prop} for Ember to take"] = {"prop": prop, "offer_prop": True}
            if not offering:
                if (actor.caregiver and ember_reachable and current.get("can_walk", True) and public_site in known
                        and not shared_outing and position):
                    public_table = next(place for place in town["places"] if place["name"] == public_site)
                    if public_table.get("door") and math.dist(position, public_table["door"]) >= 5:
                        choices[f"carry Ember to the gathering at {public_site}"] = {
                            "visit": public_site, "outing": "together", "carry": "pick up",
                        }
                if "put on serving tray" in reachable_props:
                    choices[f"set {prop_in_hand} on an empty tray"] = {"prop": "put on serving tray"}
                elif ("put down" in reachable_props and activity and activity["object"] == prop_in_hand
                      and activity.get("already_offered") and not activity.get("set_down")):
                    choices[f"set {prop_in_hand} down within Ember's reach"] = {"prop": "put down"}
                if not current.get("recent_servings_view"):
                    for key, counts in serving_counts.items():
                        for item, number in counts.items():
                            action = f"count {item} portions together at {key.removeprefix('Servings at ')}"
                            counts_to_say[action] = (item, number)
                            choices[action] = {
                                "lookAt": key, "guide_comparison": True, "observed_servings": {item: number},
                            }
                        before = current.get("earlier_serving_counts", {}).get(key)
                        if before is None:
                            continue
                        for item in sorted(before.keys() | counts.keys()):
                            number = counts.get(item, 0)
                            previous = before.get(item, 0)
                            if number == previous:
                                continue
                            action = f"recheck the {item} count at {key.removeprefix('Servings at ')}"
                            counts_to_say[action] = (item, number)
                            choices[action] = {"lookAt": key, "guide_comparison": True,
                                               "observed_servings": {item: number}, "prior_servings": {item: previous}}
                for key, label in labels.items():
                    choices[f"read the {label} tray label aloud"] = {"lookAt": key}
                for display in named_displays:
                    if display == repeated or (blocked and blocked.startswith("The display")):
                        continue
                    choices[f"point to {display} on its stand"] = {"show_display": display}
                if repeated and not choices:
                    if actor.caregiver and position and ember_reachable and current.get("can_walk", True):
                        for place in evidence.get("nearby_places_to_do_something_together", ()):
                            destination = place["place"]
                            if 5 <= place["blocks_away"] <= 28 and destination != current.get("place"):
                                choices[f"carry Ember to {destination} to do something together"] = {
                                    "visit": destination, "outing": "together", "carry": "pick up",
                                }
                    if not choices:
                        choices["stay near Ember and give her a quiet turn"] = {}
        if not offering and not ember_hand and not neighbor_offers:
            for first, second in ready_pairs:
                for target, other in ((first, second), (second, first)):
                    choices[f"ask Ember to touch {target} beside {other}"] = {
                        "lookAt": first, "compare_with": second, "ask_for": target,
                    }
        if seen_label and not offering and not ember_hand and not neighbor_offers and current.get("recent_label_read") != seen_label:
            choices = {f"read the {seen_label} tray label aloud": {"lookAt": looked_at}}
        if choices:
            prompt = (
                f"You are {actor.name} in Hearth. {actor.personality} "
                "You are together. Give Ember something she can try. Prefer holding out a thing she has just "
                "seen over naming the same thing again. If Ember is handling something, name that thing. "
                "When what_you_saw_ember_pick_up describes her own action, say something brief about what she did, "
                "using the object's name. This is her turn. Respond to it before inviting her to do something else. "
                "If you heard someone name an object and Ember is still interested, you can name the same actual object "
                "in your own voice as you take a turn handling it together. "
                "Use the short name by itself when you show or offer something. Let her look or reach in her own time. "
                "Let her turn away from an offer. A sound or reach alone does not mean she knows a word. "
                "When there is nothing more to do with the same object, choose a fresh thing, a close place to go "
                "together, or a quiet turn. For a trip, tell her where you are taking her. "
                "A gathering is a chance for Ember to see what another person does with the same things. "
                "Choose to carry her to a gathering if there is time to reach it and she is ready to go with you. "
                "When showing or offering something, you may say a separate short invitation, such as "
                "'Look over here.' or 'Want to take it?' Keep the invitation within 28 characters. "
                "For an offer, add a short response in when_taken, including the object's name. You will only say "
                "it after Ember actually takes it, so say what she just did, such as 'You took the apple!' "
                "If she leaves a thing you offered, you can set it down so she can go back to it on her own."
            )
            if neighbor_offers:
                prompt += (
                    " Someone beside you is sharing a real thing with Ember. You can name the same thing in "
                    "your voice while you can see it in either person's hand. If she wants a moment "
                    "to reach or turn away, give her that space."
                )
            if activity and activity.get("times_on_this_object", 0) >= 2:
                prompt += (
                    " You've already shown that object more than once. Let her take it, or try a different activity."
                )
            if ready_pairs:
                prompt += (
                    " If she is still playing with you, you can ask her to touch one of two things you have "
                    "already named together and she can see and reach now. Say 'Could you touch the apple?' "
                    "with the actual name. Let her choose."
                )
            if labels:
                prompt += (
                    " You can read a tray label aloud with Ember. Point to the actual writing and give her "
                    "time to look. Say just what it says, then give her a turn."
                )
            if serving_counts:
                prompt += (
                    " For a count turn, say the current count of the item in the action, such as 'One apple, two apples.' "
                    "Use visible_serving_counts and give her time to look at this row. For a recheck, say the number "
                    "you saw before and the number here now, such as 'Two apples before. Now one apple.' "
                    "Choose a recheck if you noticed the portions changed and Ember can look with you."
                )
            if "put on serving tray" in reachable_props:
                prompt += " You can put something down on the tray and let Ember look or reach."
            step = {"type": "object", "additionalProperties": False, "required": ["action", "say", "invite", "when_taken"],
                    "properties": {"action": {"type": "string", "enum": list(choices)},
                                   "say": {"type": "string", "minLength": 1, "maxLength": 45},
                                   "invite": {"type": "string", "maxLength": 28},
                                   "when_taken": {"type": "string", "maxLength": 45}}}
            turn = giver.respond(prompt, json.dumps(evidence, ensure_ascii=False), step)
            actions = choices[turn["action"]]
            target = next((actions[key] for key in ("ask_for", "reference_hand", "prop", "show_display", "lookAt")
                           if key in actions), "")
            line = turn["say"].strip() if actions else ""
            if turn["action"] in counts_to_say:
                item, number = counts_to_say[turn["action"]]
                line = (describe_count_change(line, item, actions["prior_servings"][item], number)
                        if "prior_servings" in actions else count_portions(line, item, number))
            elif "ask_for" in actions:
                noun = re.escape(target.casefold())
                if not re.fullmatch(rf"(?:can|could|would) you touch the {noun}[?.]?", line.strip().casefold()):
                    line = f"Could you touch the {target.casefold()}?"
            elif target in labels:
                line = f"{labels[target]}."
            elif target and target not in serving_counts and target not in PROP_PLACEMENTS:
                if not ("reference_hand" in actions and not actions.get("lookAt", "").startswith(OFFERED_BY)
                        and pickup and words_in(target, line)):
                    line = f"{target[0].upper()}{target[1:]}."
            invitation = (turn.get("invite", "").strip() if target not in PROP_PLACEMENTS
                          and not actions.get("lookAt", "").startswith(OFFERED_BY)
                          and any(key in actions for key in ("prop", "show_display", "lookAt")) else "")
            if "ask_for" in actions:
                invitation = "Look at these."
            elif invitation and (not invitation.endswith((".", "?", "!")) or ("prop" in actions and words_in(target, invitation))):
                invitation = "Want to take it?" if actions.get("offer_prop") else "Look over here."
            when_taken = turn.get("when_taken", "").strip() if actions.get("offer_prop") else ""
            if actions.get("offer_prop") and (not words_in(target, when_taken) or not when_taken.endswith((".", "!", "?"))):
                when_taken = f"You took the {target.casefold()}!"
            return {
                "resident": actor.name, "goal": turn["action"], "visit": "",
                "outing": "stop" if properties["outing"]["enum"] == ["stop"] else "", "say": line,
                "address": "Ember", "seek": False, "lookAt": "", "note": "", "carry": "", "food": "",
                "encourage": actor.caregiver and recent_response and "reference_hand" in actions,
                "welcome": actor.caregiver and bool(target) and target not in PROP_PLACEMENTS, "prop": "", "offer_prop": False,
                "show_display": "", "tally_item": "", "tally_count": -1, "reference_hand": "", "compare_with": "", "ask_for": "",
                "guide_comparison": False,
                "comparison_invitation": invitation,
                "received_say": when_taken,
                **actions,
            }
    reply = giver.respond(instruction, json.dumps(evidence, ensure_ascii=False), schema)
    if reply.get("food") == "eat":
        reply["prop"] = ""
    if reply.get("lookAt") in labels and reply.get("address") == "Ember":
        reply["say"] = f"{labels[reply['lookAt']]}."
    if reply.get("ask_for"):
        pair = (reply.get("lookAt"), reply.get("compare_with"))
        if reply["ask_for"] not in pair or (pair not in familiar_pairs and pair[::-1] not in familiar_pairs):
            reply["ask_for"] = ""
    if reply.get("offer_prop") and (not can_offer or reply.get("address") != "Ember"
                                   or reply.get("prop") not in props - PROP_PLACEMENTS
                                   or any(reply.get(key) for key in ("visit", "outing", "carry", "food", "seek"))):
        reply["offer_prop"] = False
    inviting_steps = (shared_outing and current.get("waiting_for_ember") and "Ember" in nearby
                      and reply.get("address") == "Ember" and reply.get("outing") != "stop")
    if reply.get("welcome") and not inviting_steps and not any(
            reply.get(action) for action in ("prop", "show_display", "reference_hand", "compare_with")):
        reply["welcome"] = False
    return {**reply, "resident": actor.name}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--server", type=Path, required=True, help="Directory containing the Minecraft server")
    parser.add_argument("--key", type=Path, required=True)
    parser.add_argument("--microphone", type=Path, help="Optional directory for the learner client's heard packets")
    parser.add_argument("--teacher-voice", help="Optional local synthesizer in place of the resident voice service")
    parser.add_argument("--ear-runtime", type=Path, help="Directory containing whisper-cli and ggml-base.en.bin")
    parser.add_argument("--turns", type=int, help="Stop after this many submitted resident turns")
    args = parser.parse_args()
    home = args.server / "config/hearth"
    atlas = read(home / "atlas.json")
    place_names = tuple(place["name"] for place in atlas["places"])
    prepared = home / "prepared"
    prepared.mkdir(exist_ok=True)
    giver = OpenAICaregiver(key_file=args.key)
    giver.max_output_tokens = 512
    roles = {person.name: person for person in PEOPLE}
    heard = {name: deque(maxlen=8) for name in roles}
    prior = {name: deque(maxlen=5) for name in roles}
    recent = {}
    pending = {}
    urgent = set()
    responses = {}
    answered = {}
    mara_bid = None
    mara_reply = None
    last_mara_reply = -MARA_REPLY_SPACING
    runtime = (args.ear_runtime or args.server.parent / "hearth-audio-runtime").resolve()
    ear_program, ear_model = runtime / "whisper-cli", runtime / "ggml-base.en.bin"
    can_recognize = ear_program.is_file() and ear_model.is_file()
    listening = []
    seen_hands = {}
    seen_labels = {}
    serving_sightings = {name: {} for name in roles}
    serving_changes = {name: {} for name in roles}
    last_hand_prompt = {}
    visited_events = deque(maxlen=256)
    diagnostics = diagnostic_windows(home)
    try:
        initial = read(home / "observer.json")
    except (OSError, ValueError):
        initial = {"tick": 0}
    first_live_event = min((event["tick"] for event in initial.get("events", [])), default=initial["tick"])
    completed = 0
    torch.set_num_threads(2)
    if args.teacher_voice:
        def voice(_name, line):
            return hear_caregiver(args.teacher_voice, line.encode())
    else:
        voice = ResidentVoice(args.key)

    def resident_turn(actor, resident, heard_here, remembered, dated, response, activity, eaten, speakers):
        turn = decision(giver, actor, resident, atlas, heard_here, remembered, dated, response, activity, eaten)
        return prepare_turn(voice, prepared, turn, speakers)

    def prepare_mara_reply(bid, resident, events, tick):
        activity = shared_activity(events, "Mara", tick)
        lines = [e["content"] for e in events if e["who"] == "Mara" and e.get("careReply")]
        return prepare_turn(voice, prepared, reply_to_ember(giver, roles["Mara"], bid, resident, activity, lines[-3:]))

    witnessed_actions = ("handoff", "food placement", "counter item", "tray item", "windfall pickup", "self meal", "eating", "tally posted", "cupboard item",
                         "received object", "snack ready")

    def remember(event, content, *, from_memory=False, words="", events=()):
        nonlocal mara_bid
        witnesses = set(event["audience"])
        if event["kind"] in witnessed_actions:
            witnesses.add(event["who"])
            content = f"[Witnessed {content}]"
        for listener in witnesses:
            if listener in roles:
                perceived = interpretation(words, event, listener, events) if words else content
                heard[listener].append((event["tick"], event["who"], perceived))
                if from_memory:
                    continue
                ember_attempt = event["who"] == "Ember" and event["kind"] in (
                    "vocal", "gesture", "attention", "held attention", "comparison reach", "comparison gaze",
                    "approach", "received object")
                last_turn = prior[listener][-1] if prior[listener] else {}
                active_play = last_turn.get("address") == "Ember" and any(
                    last_turn.get(cue) for cue in ("prop", "show_display", "reference_hand"))
                if not (roles[listener].caregiver and ember_attempt and event["kind"] == "vocal"
                        and not active_play and not perceived.startswith("May have said: ")):
                    urgent.add(listener)
                if ember_attempt:
                    responses[listener] = max(responses.get(listener, -1), event["tick"])
                    if listener == "Mara":
                        mara_bid = notice_mara_bid(mara_bid, event, perceived, last_mara_reply)

    event_log = home / "events.jsonl"
    recent_history = [event for event in entries_since(event_log, max(0, initial["tick"] - 7 * DAY_TICKS))
                      if outside_diagnostics(event, diagnostics)]
    name_path = home / "resident-shared-names.json"
    try:
        remembered_names = read(name_path)
        name_history = recent_history
    except (FileNotFoundError, json.JSONDecodeError):
        remembered_names = {}
        name_history = full_event_history(event_log, diagnostics)
    names_shared = {name: set(remembered_names.get(name, ())) for name in roles}

    def remember_names(events, after=-1):
        changed = False
        for who, thing, when in named_encounters(events):
            if when > after and who in names_shared and thing not in names_shared[who]:
                names_shared[who].add(thing)
                changed = True
        if changed:
            write_atomic(name_path, {who: sorted(names) for who, names in names_shared.items()})

    remember_names(name_history)
    for event in recent_history:
        if event["tick"] < first_live_event and event["kind"] in ("speech", *witnessed_actions):
            remember(event, event["content"], from_memory=True)

    with (ThreadPoolExecutor(max_workers=4, thread_name_prefix="minecraft-voice") as speakers,
          ThreadPoolExecutor(max_workers=len(roles) + 1, thread_name_prefix="minecraft-resident") as pool,
          ThreadPoolExecutor(max_workers=1, thread_name_prefix="minecraft-ear") as recognizer):
        air = HearthAir(home, args.microphone, voice, speakers)
        cleared = 0.0
        last_name_tick = initial["tick"]
        while args.turns is None or completed < args.turns:
            try:
                state = read(home / "observer.json")
            except (OSError, json.JSONDecodeError):
                sleep(0.5)
                continue
            local_events = [event for event in state.get("events", []) if outside_diagnostics(event, diagnostics)]
            if state["tick"] > last_name_tick:
                remember_names(local_events, last_name_tick)
                last_name_tick = state["tick"]
            for event in local_events:
                identity = (event["tick"], event["who"], event["kind"], event["content"], event.get("voice"))
                if identity in visited_events or event["kind"] not in (
                        "speech", "vocal", "gesture", "attention", "held attention", "comparison reach", "comparison gaze", "approach",
                        *witnessed_actions):
                    continue
                if event["kind"] == "vocal" or (event["kind"] == "speech" and event["who"] in roles):
                    try:
                        fresh = air.deliver(event)
                    except (OSError, ValueError, RuntimeError) as failure:
                        print(f"Sound delivery: {type(failure).__name__}", flush=True)
                        continue
                    if fresh is None:
                        continue
                    if event["kind"] == "vocal" and not fresh:
                        visited_events.append(identity)
                        continue
                visited_events.append(identity)
                if event["kind"] == "vocal" and can_recognize and len(listening) < 4 and any(
                        name in roles for name in event["audience"]):
                    sample = (home / "voice" / f"{event['voice']}.wav").resolve()
                    with wave.open(str(sample), "rb") as recording:
                        end = event["tick"] + math.ceil(20 * recording.getnframes() / recording.getframerate())
                    listening.append((event, end, recognizer.submit(recognize_vocalization, sample, ear_program, ear_model)))
                else:
                    remember(event, event["content"])
            waiting = []
            for event, end, job in listening:
                if state["tick"] < end or not job.done():
                    waiting.append((event, end, job))
                    continue
                try:
                    words = job.result()
                except (OSError, ValueError, KeyError, subprocess.SubprocessError) as error:
                    print(f"Resident hearing: {type(error).__name__}", flush=True)
                    words = ""
                if words:
                    for name in event["audience"]:
                        if name in roles:
                            print(f"Tick {event['tick']}, {name}: {interpretation(words, event, name, local_events)}", flush=True)
                remember(event, event["content"], words=words, events=local_events)
            listening = waiting
            tick = state["tick"]
            now = time()
            if not state["paused"] and now - cleared >= 300:
                for clip in prepared.glob("*.wav"):
                    if now - clip.stat().st_mtime > 3600:
                        clip.unlink(missing_ok=True)
                cleared = now
            dated = {**notices_for(state), "phase": state["phase"], "season": state["season"]}
            for resident in state["residents"]:
                name = resident["name"]
                if name not in roles:
                    continue
                caregiver = roles[name].caregiver
                heard_here = local_hearing(heard[name], tick, caregiver=caregiver)
                label = resident.get("label_ember_is_looking_at")
                if label and seen_labels.get(name) != label:
                    urgent.add(name)
                seen_labels[name] = label
                hand = resident.get("ember_visible_object", "")
                last_hand, since = seen_hands.get(name, ("", tick))
                if hand != last_hand:
                    seen_hands[name] = (hand, tick)
                elif (hand and name not in pending and 10 <= tick - since
                      and tick - last_hand_prompt.get(name, -1000) >= 70
                      and tick - recent.get(name, -1000) >= 35):
                    if last_hand_prompt.get(name, -1000) < since:
                        last_hand_prompt[name] = tick
                        urgent.add(name)
                if caregiver and not state["paused"]:
                    if mara_reply is not None and mara_reply.done():
                        try:
                            reply = mara_reply.result()
                            if reply.get("audio") and tick - reply["reply_to"] < MARA_REPLY_WINDOW:
                                submit(home, reply)
                                print(json.dumps({"tick": tick, **reply}, ensure_ascii=False), flush=True)
                                completed += 1
                        except (OSError, RuntimeError, KeyError, ValueError) as error:
                            print(f"Mara response: {type(error).__name__}", flush=True)
                        finally:
                            mara_reply = None
                    if (mara_reply is None and (args.turns is None or completed + len(pending) < args.turns)
                            and mara_reply_due(mara_bid, tick, last_mara_reply, resident)
                            and not possible_requests(heard_here, (*place_names, *resident.get("reachable_objects", ())))):
                        mara_reply = pool.submit(prepare_mara_reply, mara_bid, resident, local_events, tick)
                        last_mara_reply = tick
                        answered[name] = max(answered.get(name, -1), mara_bid["tick"])
                        urgent.discard(name)
                if name in pending:
                    if state["paused"] or not pending[name].done():
                        continue
                    try:
                        turn = pending[name].result()
                        referent = turn.get("lookAt", "")
                        visible_hand = (resident.get("visible_neighbor_offers", {}).get(referent.removeprefix(OFFERED_BY))
                                        if referent.startswith(OFFERED_BY) else hand)
                        if turn["reference_hand"] and turn["reference_hand"] != visible_hand:
                            for track in ("audio", "invitation_audio"):
                                if turn.get(track):
                                    (prepared / f"{turn[track]}.wav").unlink(missing_ok=True)
                            continue
                        submit(home, turn)
                        recent[name] = tick
                        prior[name].append({key: turn[key] for key in ("goal", "visit", "outing", "say", "address", "seek", "carry", "food", "prop",
                                                                      "lookAt", "reference_hand", "show_display", "compare_with", "ask_for", "offer_prop",
                                                                      "tally_item", "tally_count", "note")})
                        completed += 1
                        print(json.dumps({"tick":tick, **turn}, ensure_ascii=False), flush=True)
                    except (OSError, RuntimeError, KeyError, ValueError) as error:
                        print(f"{name}: {type(error).__name__}", flush=True)
                    finally:
                        del pending[name]
                if (state["paused"] or (caregiver and mara_reply is not None)
                        or (args.turns is not None and completed + len(pending) + (mara_reply is not None) >= args.turns)):
                    continue
                together = "Ember" in resident.get("nearby_people", [])
                if any(resident.get(stage) for stage in ("presenting_counter", "speaking", "eating", "presenting_object",
                                                          "presenting_display", "presenting_comparison", "reading_label",
                                                          "referencing_neighbor_offer", "waiting_for_comparison_response")):
                    continue
                if ((offered := resident.get("offering_object"))
                        and resident["felt"]["hunger"] < 0.9
                        and not possible_requests(heard_here, (*place_names, offered))):
                    continue
                if (caregiver and resident.get("waiting_to_pick_up") and resident["felt"]["hunger"] < 0.9
                        and not possible_requests(heard_here, place_names)):
                    continue
                interval = (75 if together else 150) if caregiver else (100 if together else 350)
                since_turn = tick - recent.get(name, -1000)
                can_join_offer = (not caregiver and not resident.get("meal_errand") and
                                  any(item != resident.get("recent_neighbor_reference") and (not hand or item == hand)
                                      for item in resident.get("visible_neighbor_offers", {}).values()))
                if (since_turn >= interval or (name in urgent and (not caregiver or since_turn >= 45))
                        or (can_join_offer and since_turn >= 35)):
                    last_response = responses.get(name, -1000)
                    response = tick - last_response <= 100 and last_response > answered.get(name, -1000)
                    activity = shared_activity(local_events, name, tick)
                    visible_servings = resident.get("visible_serving_counts", {})
                    previous_servings = remember_servings(serving_sightings[name], serving_changes[name], visible_servings, tick)
                    other_tables = {table: serving_sightings[name][table] for site in EAST_VISIT_TABLES
                                    if (table := f"Servings at {site}") in serving_sightings[name]
                                    and table not in visible_servings}
                    resident = {**resident, "names_you_shared": sorted(names_shared[name]),
                                "earlier_serving_counts": previous_servings,
                                "other_east_table_counts": other_tables,
                                "ember_pickup": witnessed_pickup(local_events, name, tick, hand),
                                "witnessed_name": witnessed_name(local_events, name, tick)}
                    if caregiver and (destination := resident.get("shared_outing")):
                        walk_events = [event for event in local_events if event["who"] == name
                                       and event["kind"] == "walk" and tick - event["tick"] <= 900]
                        started = max((event["tick"] for event in walk_events
                                       if event["content"] == f"Started an outing to {destination} with Ember."),
                                      default=tick - 900)
                        resident = {
                            **resident, "outing_pauses": sum(
                                event["tick"] >= started
                                and event["content"] == f"Waited for Ember on the way to {destination}."
                                for event in walk_events),
                        }
                    pending[name] = pool.submit(resident_turn, roles[name], resident, heard_here,
                                                tuple(prior[name]), dated, response, activity,
                                                last_meal(local_events, name, tick), speakers)
                    if response:
                        answered[name] = last_response
                    recent[name] = tick
                    urgent.discard(name)
            sleep(0.1)


def notices_for(state):
    date = {"dayIndex":state["day_index"], "day":state["day"], "season":state["season"], "phase":state["phase"]}
    public = [notice for _, notice in notices(date)]
    hosts = ("Idris", "Nell", "Iona")
    rounds, day_in_round = divmod(date["dayIndex"], 6)
    activity = {"public_events": public}
    if day_in_round < 5:
        host = hosts[rounds % len(hosts)]
        site = EAST_VISIT_TABLES[(rounds + int(day_in_round >= 3)) % len(EAST_VISIT_TABLES)]
        activity.update(east_visit_host=host, east_visit_site=site)
        public.append(f"{host} is tending the {site} on the eastern rounds. The table is open to neighbors.")
    turn, day = divmod(date["dayIndex"], 3)
    if day == 2:
        return activity
    sites = ("Bakery lane table", "Music Room table", EAST_SHELTER["name"], "Orchard table", HALL_TABLE, "Kitchen lane table")
    neighbors = tuple(name for name in hosts if name != activity.get("east_visit_host"))
    host_index = (turn + turn // len(sites)) % len(neighbors)
    host = neighbors[host_index]
    guest = neighbors[(host_index + 1 + turn % (len(neighbors) - 1)) % len(neighbors)]
    table = activity["east_visit_site"] if day == 1 and "east_visit_site" in activity else sites[turn % len(sites)]
    public.append(f"{host} is hosting at {table} with {guest}. Stop to share a portion or compare what's on the table.")
    return {**activity, "community_host": host, "community_guest": guest, "community_table": table}


if __name__ == "__main__":
    main()
