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
from .minecraft_voice import render_effort
from .resident_voice import ResidentVoice
from .town_content import DAY_TICKS, notices
from .town_people import PEOPLE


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


def prepare_turn(teacher, folder, turn):
    line = turn["say"].strip()
    if not line:
        return {**turn, "reference_hand": "", "compare_with": "", "show_display": ""}
    try:
        spoken = teacher(turn["resident"], line)
        with wave.open(BytesIO(spoken), "rb") as recording:
            speech_ticks = math.ceil(20 * recording.getnframes() / recording.getframerate())
    except (OSError, RuntimeError, ValueError, WebSocketException, wave.Error) as failure:
        print(f"Resident voice {turn['resident']}: {type(failure).__name__}", flush=True)
        return {**turn, "say": "", "reference_hand": "", "compare_with": "", "show_display": ""}
    ticket = uuid4().hex
    (folder / f"{ticket}.wav").write_bytes(spoken)
    return {**turn, "say": line, "audio": ticket, "speech_ticks": speech_ticks}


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
        if voice:
            clip.with_suffix(".self").touch()
        temporary.replace(clip)
        write_atomic(self.microphone / "sound.json", {"sequence": self.audio, "tick": event["tick"],
                                                     "wave": b64encode(heard_wave).decode()})
        if self.audio > 40:
            expired = folder / f"{self.audio - 40:09d}"
            expired.with_suffix(".wav").unlink(missing_ok=True)
            expired.with_suffix(".self").unlink(missing_ok=True)


def shared_activity(events, name, tick):
    """Recall a resident's enacted demonstration and the responses they were present for."""
    cues = {event["tick"]: event["content"] for event in events
            if event["who"] == name and event["kind"] in ("showed", "showed display", "hand reference")}
    for event in reversed(events):
        when = event["tick"]
        if tick - when > 300:
            break
        if event["who"] != name or event["kind"] != "speech" or not event.get("ear") or when not in cues:
            continue
        replies = [reply["content"] for reply in events if reply["tick"] > when and reply["who"] == "Ember"
                   and reply["kind"] in ("attention", "gesture", "vocal") and name in reply["audience"]]
        return {"object": cues[when], "you_said": event["content"], "seconds_ago": (tick - when) // 20,
                "ember_then_did": replies[-4:]}
    return None


def decision(giver, actor, current, town, heard, prior, weather, recent_response=False, activity=None):
    recent_route_failure = current.get("recent_route_failure", "")
    blocked_visit = recent_route_failure.removeprefix("Route unavailable to ")
    known = sorted({place["name"] for place in town["places"]} - {blocked_visit})
    objects = current.get("nearby_objects", [])[:18]
    books = current.get("nearby_print", {})
    counter = current.get("counter_contents")
    tally_in_reach = current.get("tally_within_reach", False)
    written_tally = current.get("readable_tally")
    can_post_tally = tally_in_reach and counter is not None
    table_targets = (["Market counter"] if counter is not None else []) + (["Market tally"] if tally_in_reach else [])
    nearby = current.get("nearby_people", [])
    ember_visible = current.get("ember_in_view", "Ember" in nearby)
    ember_reachable = current.get("ember_within_reach", "Ember" in nearby)
    can_seek = actor.caregiver and (ember_visible or current.get("remembers_where_ember_was", False))
    audience = set(nearby) | ({"Ember"} if actor.caregiver and ember_visible else set())
    meal = current.get("meal_errand")
    pairs = current.get("comparison_pairs", [])
    waiting_for_choice = current.get("presenting_comparison") or current.get("waiting_for_comparison_response")
    comparison_names = sorted({name for pair in pairs for name in pair}) if not meal and not waiting_for_choice else []
    failed_meal = current.get("recent_meal_failure", False)
    held = current.get("carrying_food")
    prop_in_hand = current.get("object_in_hand", "")
    ember_hand = current.get("ember_visible_object", "")
    named_displays = objects.copy() if "Ember" in nearby and not meal else []
    if ember_hand:
        audience.add("Ember")
    reachable_props = set(current.get("reachable_objects", [])[:18])
    pocketed = set(current.get("pocketed_objects", []))
    if prop_in_hand:
        reachable_props.update((prop_in_hand, "put down"))
        if current.get("counter_space_within_reach"):
            reachable_props.add("put on market counter")
    carryable = set(current.get("carryable_displays", objects))
    props = reachable_props | pocketed | (carryable if actor.caregiver and ember_visible else set())
    if held and held not in objects:
        objects.append(held)
    food = [""] if failed_meal else ["", "get a meal"]
    food.extend(("eat", "set food down") if held else ("take food",))
    known_neighbors = sorted(set(current.get("remembered_neighbors", [])) - {actor.name, "Ember"})
    if current.get("can_walk", True) and (held or not failed_meal):
        food.extend(f"bring food to {name}" for name in known_neighbors)
    if actor.caregiver and can_seek and not failed_meal:
        food.append("get Ember a meal")
    if actor.caregiver and held and ember_reachable:
        food.append("feed Ember")
    if meal:
        food = ["", "stop meal errand"]
    properties = {
        "goal": {"type": "string", "maxLength": 100},
        "visit": {"type": "string", "enum": [""] if meal else ["", *known]},
        "say": {"type": "string", "maxLength": 105},
        "address": {"type": "string", "enum": ["", *sorted(audience)]},
        "seek": {"type": "boolean", "enum": [False, True] if can_seek and not current.get("ember_in_arms") else [False]},
        "lookAt": {"type": "string", "enum": ["", *dict.fromkeys([*objects, *books, *table_targets])]},
        "note": {"type": "string", "maxLength": 57},
        "carry": {"type": "string", "enum": ["", "pick up", "set down"] if actor.caregiver and ember_reachable else [""]},
        "food": {"type": "string", "enum": food},
        "encourage": {"type": "boolean", "enum": [False, True] if actor.caregiver and recent_response else [False]},
        "welcome": {"type": "boolean", "enum": [False, True] if actor.caregiver and ember_visible else [False]},
        "prop": {"type": "string", "enum": ["", *sorted(props)] if not meal else [""]},
        "show_display": {"type": "string", "enum": ["", *named_displays]},
        "tally_item": ({"type": "string", "maxLength": 19} if can_post_tally else {"type": "string", "enum": [""]}),
        "tally_count": ({"type": "integer", "minimum": -1, "maximum": 99} if can_post_tally
                        else {"type": "integer", "enum": [-1]}),
        "reference_hand": {"type": "string", "enum": ["", ember_hand] if ember_hand else [""]},
        "compare_with": {"type": "string", "enum": ["", *comparison_names]},
        "guide_comparison": {"type": "boolean", "enum": [False, True] if actor.caregiver and comparison_names else [False]},
        "comparison_invitation": ({"type": "string", "maxLength": 45} if comparison_names
                                  else {"type": "string", "enum": [""]}),
    }
    instruction = (
        f"You are {actor.name}, a resident of Hearth. {actor.personality} Your long-term aim is {actor.aim} "
        "You have lived in Hearth and know the public landmarks. Your agenda is a suggestion about your day. "
        "Keep commitments when you can. Change plans when another person asks for something or an event merits it. "
        "Remember what you personally saw and distinguish it from what someone told you. "
        "An empty visit means stay or keep walking toward your present destination. If you're already at the place "
        "you meant to visit, do something there instead of requesting the same visit again. "
        "If your last route failed, do something where you are or choose another destination. "
        "When speaking to a person, name them in address. Keep each spoken turn short and finish its sentence. "
        "Use an empty string for actions you do not choose. "
        "A note goes on a public board if you are near one."
        " A tentative hearing of Ember is fallible. Ask what she meant or respond to the situation if you are unsure."
        " You feel the effects of walking, weather, and eating. If you want to eat or share food, "
        "first get a portion from reachable stock, then eat it or set it down. "
        "Taking food works if there is a portion on the ground within reach or a nearby pantry has food."
        " 'get a meal' travels to a real pantry and then eats the food you find. Sleep, conversation, or a meal errand can interrupt an agenda. "
        "Prioritize getting food when you feel hungry. If you cannot walk and are carrying food, eat it where you are."
        " If you hear a sound from Ember without clear words, treat it as an attempt to engage. "
        "If you can see what Ember is holding, you can address her and use reference_hand to name it very briefly. "
        "Leave prop empty for this, since Ember is the one holding the thing."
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
            "and visit empty. This also works for things fixed to stands that you cannot pick up."
        )
    if books:
        instruction += (
            " You can see the current pages of the books in nearby_print. To read together, point with lookAt "
            "set to the book's title. Use say to read a short line you see, invite someone to open the book, "
            "or talk about something you can check nearby. Mention when you are reading a story or a made-up example."
        )
    if counter is not None or tally_in_reach:
        instruction += (
            " The Market counter has separate slots for individual things. The Market tally sign records an earlier "
            "claim. Compare what you see on the counter with the written claim. A change in stock can make an old tally "
            "out of date. When they differ, say what you found and invite a recount before replacing the old tally. "
            "To post your count, use tally_item ('All items' for "
            "everything or the name of one kind) and tally_count. Use an empty tally_item and -1 if you are not writing. "
            "Use 'put on market counter' in prop to place one item from your hand on an open slot. You may take a "
            "piece of produce off the counter with prop. You can point to Market tally to read the sign, or to Market "
            "counter to talk about what's there now. When speaking to Ember about the count, set lookAt to Market "
            "counter and leave other pointing and prop actions empty. The turn waits until she can see all the slots."
        )
        if not tally_in_reach:
            instruction += " Visit Market counter if you need to get closer to the tally sign."
        elif can_post_tally and written_tally is None:
            instruction += " The tally sign is blank. If you are working on the tally, write your first count now."
    elif current.get("place") == "Market" and "Market counter" in known:
        instruction += " If you want to check or write the market tally, visit Market counter to see the items and the sign."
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
            "to draw her attention before the question. You can also count items on the stands together."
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
        instruction += (
            " You and Ember live together at Mara's Home. She can make only very short efforts and needs you nearby. "
            " Your main work together is hands-on. Ember is just beginning to connect sounds with what happens. "
            "Show one thing, say its ordinary name, and wait for her to look, reach or make a sound. "
            "Demonstrate again if she's still engaged. Then give her a chance to handle it or try the same action. "
            "Several turns can be about the very same object. When she looks away and moves on, follow her interest. "
            "Early on, demonstrations are more useful than questions. Vague requests like 'Which looks different?' "
            "leave her guessing what any of the words are about. Teach the names before asking her to choose. "
            "Stay together there for much of her early practice. Share your own meals and everyday activities with her. "
            "Bring her when you have an outing, carry her when she cannot keep up, and put her down near something she can try. "
            "When she asks to go somewhere or play, weigh her request before settling on an agenda item. "
            "When you are together, look for a shared activity before following the town agenda: show something, "
            "offer it for her to handle, name what she picks up, or help her do something with it. "
            "For hands-on play, choose a nearby object's name in prop, address Ember, and say its short name. "
            "If you meet Ember away from the displays, start with a toy you carry. Name it while showing it with prop. "
            "Once she has seen it, you can repeat its name or set it down when she is close enough to try reaching. "
            "Use prop to show food too, before choosing whether to offer it. You may need to walk to an object first. "
            "You will bring the actual object into view before the naming turn. "
            "If you are already bringing something into view, give that presentation time before starting another. "
            "Use 'put down' in prop to give Ember a chance to reach or move toward what you were holding. "
            "When your last presentation missed her view, try a quiet invitation or a different activity before naming it again. "
            "Say only its familiar name, such as 'Apple' for a real apple, or two or three words such as 'More apple'. "
            "Keep the object there and wait a few seconds for her to look, reach, move or make a sound. "
            "Choose welcome when inviting her to try, so you stay attentive and can gently respond to her next attempt. "
            "Repeat the word on later encounters with the same kind of thing. Use different objects and actions across the day. "
            "Talk normally with other adults and lengthen exchanges with Ember when her own responses become more definite. "
            "A little sound does not end the activity. You can acknowledge it with your face or a touch and continue "
            "with the thing you were looking at together. Choose a real action or a quiet pause after reassurance. "
            "If a tentative phrase sounds like something you just said, treat it as possible imitation. "
            "When she turns, approaches or reaches in response, acknowledge her. Choose encourage with a short reply "
            "when close enough to give her a gentle touch after a real attempt. When there is no response, pause or make it easier. "
            "Her tone, pace, and gestures can tell you something, and you can ask a brief question if uncertain."
            " If you lose sight of Ember, you are separated, even if your previous plan involved her. Search where "
            "you last saw her using seek when available, or visit a likely place to look. If Ember is visible but "
            "out of speaking or offering distance, approach with seek before trying to continue an outing with her. "
            "If you're already approaching her, keep moving instead of repeating that you're coming. "
            "Sometimes write just the word for something you are showing on a real local board and help her look at it. "
            "When she can find the objects herself, try a choice or a short count with real objects. "
            " She is learning how to eat and get food on her own. Offer to feed her directly when she needs help "
            "and is within arm's reach. Pay attention to whether she accepted or left food untouched. "
            "If she recently left food untouched, wait and switch to a book, the cloth ball, or another available activity. "
            " 'get Ember a meal' lets you go to a pantry, take a real portion, return to where you saw her, and offer it "
            "when you can reach her. Each errand handles one meal. If Ember has eaten recently and you're hungry, "
            "use 'get a meal' for yourself before another errand. "
            "The errand continues while you talk. Choose 'stop meal errand' if you need to abandon it. "
            "If she doesn't answer, offer something she can see or try and give her time. "
            "If you've just made the same offer and it got no response, change what you do. Move closer if you "
            "cannot reach, give her space to try, or start a different shared activity. "
            "A portion you put down gives her a chance to try on her own."
        )
        if "Market counter" in known:
            instruction += (
                " On a market outing, bring Ember to Market counter when she is interested in the produce. "
                "Set her down where she can see the row, then count a few real items together. Give her a turn "
                "to pick one up or put it back before counting again."
            )
        if not meal:
            if current.get("ember_in_arms") and current.get("moving"):
                instruction += (
                    " You are carrying Ember and already moving. Give the walk time to finish. "
                    "At your destination, put her down near something safe she can try. "
                    "Keep speaking in response to what happens along the way."
                )
            elif current.get("ember_in_arms"):
                instruction += (
                    " Ember is in your arms. For hands-on play, choose set down first so she can see your hands "
                    "and reach for the object. Then offer it from where she can see it. If your route just failed, "
                    "play where you are when the ground is safe."
                )
            elif waiting_for_choice:
                instruction += " Stay close and let Ember finish looking or reaching. A short pause is an action you can take."
            elif "Ember" in nearby and activity:
                instruction += (
                    " Use last_shared_activity to pick up where you left off. If she is still participating, "
                    "follow her action with another demonstration of that thing, or put it down so she can try it. "
                    "If she moved on, start with what she notices now."
                )
            elif "Ember" in nearby and (ember_hand or props or named_displays):
                instruction += (
                    " Ember is close enough to hear you now. Start with one real thing. "
                    "Use reference_hand if you follow what she is holding. You can also use show_display to name an item "
                    "on a stand, show a moveable object with prop, "
                    "or put down what you already showed so she can try it. Give a pending presentation time to finish. "
                    "Treat little sounds during the activity as participation. Respond naturally to an actual request."
                )
            elif "Ember" in nearby:
                instruction += (
                    " Ember is close enough to hear you, and there is nothing on hand to show here. "
                    "If you can reach her, you can pick her up and take her to Mara's Home or a nearby place with things "
                    "to do. Choose both carry and visit when you want to go together. Put her down somewhere she can try. "
                    "If you cannot reach her, approach. Don't ask her to name invisible things or keep repeating reassurance."
                )
            elif can_seek and not prop_in_hand and reachable_props - {"put down"}:
                instruction += (
                    " You are away from Ember and have a reachable object to bring back. If you are about to look for her, "
                    "you can pick up a nearby object on this turn by choosing prop with seek. Say its name once you can show it."
                )
        if any(action.startswith("bring food to ") for action in food):
            instruction += (
                " If someone you heard is too hungry to walk and their request is still outstanding, you can "
                "interrupt play or reading briefly to bring them food. Bring Ember along when she needs your arms, "
                "or resume your shared activity as soon as you find each other again."
            )
    hunger = (current.get("felt") or {}).get("hunger", 0)
    if hunger >= 0.9:
        if meal and current.get("meal_recipient"):
            instruction += " Your hunger is now severe. Stop the current errand to make time for your own meal."
        elif not meal and held:
            instruction += " Your hunger is now severe and you have food in hand. Eat that portion now before continuing your plans."
        elif not held and not current.get("can_walk", True):
            instruction += (
                " Your hunger has left you unable to walk, but you can still reach. If pantry_within_reach or "
                "food_on_ground is true, try 'take food' now and then eat the portion. "
                "If there is nothing within reach, ask someone to bring you food."
            )
        elif "get a meal" in food:
            instruction += " Your hunger is now severe. Choose 'get a meal' while you can still walk."
    evidence = {"routine": current["plan"], "current_goal": current.get("goal"), "where_you_are": current.get("place"),
                "recent_route_failure": recent_route_failure,
                "recent_meal_search_came_back_empty": failed_meal,
                "nearby_people": nearby, "nearby_objects": objects, "nearby_print": books, "heard_here": list(heard),
                "what_ember_is_holding_in_view": ember_hand,
                "visible_object_counts": current.get("visible_object_counts", {}), "reachable_props": sorted(reachable_props),
                "counter_contents": counter, "readable_tally": written_tally,
                "tally_within_reach": tally_in_reach,
                "object_in_hand": prop_in_hand, "pocketed_objects": sorted(pocketed),
                "presenting_object": current.get("presenting_object"),
                "presenting_display": current.get("presenting_display"),
                "presenting_comparison": current.get("presenting_comparison"),
                "guiding_comparison": current.get("guiding_comparison", False),
                "waiting_for_comparison_response": current.get("waiting_for_comparison_response", False),
                "comparison_pairs": pairs, "recent_comparison": current.get("recent_comparison"),
                "recent_presentation": current.get("recent_presentation"),
                "recent_decisions": list(prior), "calendar": weather, "what_you_feel": current.get("felt"),
                "food_you_are_carrying": held, "meal_errand":meal, "meal_recipient": current.get("meal_recipient"),
                "remembered_neighbors": known_neighbors, "pantry_within_reach": current.get("pantry_within_reach", False),
                "food_on_ground": current.get("food_on_ground", False),
                "can_walk":current.get("can_walk", True)}
    if actor.caregiver:
        last_meal = current.get("since_mara_fed_ember")
        declined = current.get("since_ember_declined_food")
        evidence.update(ember_visible=ember_visible, ember_in_your_arms=current.get("ember_in_arms", False),
                        last_shared_activity=activity,
                        ember_within_arm_reach=ember_reachable,
                        approaching_ember=current.get("approaching_ember", False),
                        remember_where_ember_was=current.get("remembers_where_ember_was", False),
                        recent_offer_left_untouched=declined is not None and declined < 1350
                        and (last_meal is None or declined < last_meal),
                        meal_errand=meal, last_shared_meal=("none remembered" if last_meal is None
                                                         else "recent" if last_meal < 1350 else "a while ago"))
    schema = {"type": "object", "properties": properties, "required": list(properties), "additionalProperties": False}
    reply = giver.respond(instruction, json.dumps(evidence, ensure_ascii=False), schema)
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
    runtime = (args.ear_runtime or args.server.parent / "hearth-audio-runtime").resolve()
    ear_program, ear_model = runtime / "whisper-cli", runtime / "ggml-base.en.bin"
    can_recognize = ear_program.is_file() and ear_model.is_file()
    listening = []
    seen_hands = {}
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

    def resident_turn(actor, resident, heard_here, remembered, dated, response, activity):
        turn = decision(giver, actor, resident, atlas, heard_here, remembered, dated, response, activity)
        return prepare_turn(voice, prepared, turn)

    witnessed_actions = ("handoff", "counter item", "tally posted")

    def remember(event, content, *, from_memory=False):
        witnesses = set(event["audience"])
        if event["kind"] in witnessed_actions:
            witnesses.add(event["who"])
            content = f"[Witnessed {content}]"
        for listener in witnesses:
            if listener in roles:
                heard[listener].append((event["who"], content))
                if from_memory:
                    continue
                urgent.add(listener)
                if event["who"] == "Ember" and event["kind"] in ("vocal", "gesture", "attention", "comparison reach", "comparison gaze"):
                    responses[listener] = max(responses.get(listener, -1), event["tick"])

    for event in entries_since(home / "events.jsonl", max(0, initial["tick"] - 7 * DAY_TICKS)):
        if (event["tick"] < first_live_event and event["kind"] in ("speech", *witnessed_actions)
                and outside_diagnostics(event, diagnostics)):
            remember(event, event["content"], from_memory=True)

    with (ThreadPoolExecutor(max_workers=4, thread_name_prefix="minecraft-resident") as pool,
          ThreadPoolExecutor(max_workers=4, thread_name_prefix="minecraft-voice") as speakers,
          ThreadPoolExecutor(max_workers=1, thread_name_prefix="minecraft-ear") as recognizer):
        air = HearthAir(home, args.microphone, voice, speakers)
        cleared = 0.0
        while args.turns is None or completed < args.turns:
            try:
                state = read(home / "observer.json")
            except (OSError, json.JSONDecodeError):
                sleep(0.5)
                continue
            for event in state.get("events", []):
                if diagnostics and not outside_diagnostics(event, diagnostics):
                    continue
                identity = (event["tick"], event["who"], event["kind"], event["content"], event.get("voice"))
                if identity in visited_events or event["kind"] not in (
                        "speech", "vocal", "gesture", "attention", "comparison reach", "comparison gaze", "handoff",
                        "counter item", "tally posted"):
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
                    print(f"Tick {event['tick']}, tentative hearing by {', '.join(event['audience'])}: {words}", flush=True)
                remember(event, f"May have said: {words}" if words else event["content"])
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
                hand = resident.get("ember_visible_object", "")
                last_hand, since = seen_hands.get(name, ("", tick))
                if hand != last_hand:
                    seen_hands[name] = (hand, tick)
                elif (roles[name].caregiver and hand and name not in pending and 10 <= tick - since
                      and tick - last_hand_prompt.get(name, -1000) >= 70
                      and tick - recent.get(name, -1000) >= 35):
                    if last_hand_prompt.get(name, -1000) < since:
                        last_hand_prompt[name] = tick
                        urgent.add(name)
                if name in pending:
                    if state["paused"] or not pending[name].done():
                        continue
                    try:
                        turn = pending[name].result()
                        submit(home, turn)
                        prior[name].append({key: turn[key] for key in ("goal", "visit", "say", "food", "prop",
                                                                      "lookAt", "reference_hand", "show_display", "compare_with",
                                                                      "tally_item", "tally_count")})
                        completed += 1
                        print(json.dumps({"tick":tick, **turn}, ensure_ascii=False), flush=True)
                    except (OSError, RuntimeError, KeyError, ValueError) as error:
                        print(f"{name}: {type(error).__name__}", flush=True)
                    finally:
                        del pending[name]
                if state["paused"] or (args.turns is not None and completed + len(pending) >= args.turns):
                    continue
                together = roles[name].caregiver and "Ember" in resident.get("nearby_people", [])
                caregiver = roles[name].caregiver
                if caregiver and (resident.get("speaking") or resident.get("presenting_object")
                                  or resident.get("presenting_display")):
                    continue
                interval = 100 if together else 150 if caregiver else 350
                since_turn = tick - recent.get(name, -1000)
                if since_turn >= interval or (name in urgent and (not caregiver or since_turn >= 45)):
                    response = tick - responses.get(name, -1000) <= 100
                    activity = shared_activity(state.get("events", []), name, tick) if caregiver else None
                    pending[name] = pool.submit(resident_turn, roles[name], resident, tuple(heard[name]),
                                                tuple(prior[name]), dated, response, activity)
                    recent[name] = tick
                    urgent.discard(name)
            sleep(0.5)


def notices_for(state):
    date = {"dayIndex":state["day_index"], "day":state["day"], "season":state["season"]}
    return {"public_events": [notice for _, notice in notices(date)]}


if __name__ == "__main__":
    main()
