"""Periodically review an embodied Hearth run from the observer's side."""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from datetime import datetime, timezone
import json
from pathlib import Path
from time import sleep, time


def read_object(path: Path) -> dict:
    try:
        return json.loads(path.read_text())
    except (OSError, ValueError):
        return {}


def diagnostic_windows(home: Path) -> list[list[int]]:
    return read_object(home / "diagnostic-windows.json").get("windows", [])


def outside_diagnostics(event: dict, windows: list[list[int]]) -> bool:
    return not any(first <= event["tick"] <= last for first, last in windows)


def entries_since(path: Path, tick: int) -> list[dict]:
    try:
        with path.open("rb") as stream:
            stream.seek(0, 2)
            start = max(0, stream.tell() - 262_144)
            stream.seek(start)
            if start:
                stream.readline()
            events = []
            for line in stream:
                try:
                    event = json.loads(line)
                except (UnicodeError, ValueError):
                    continue
                if event.get("tick", -1) > tick:
                    events.append(event)
            return events
    except OSError:
        return []


def sample(runs: Path) -> dict:
    observer = runs / "minecraft-world/config/hearth/observer.json"
    try:
        age = time() - observer.stat().st_mtime
    except OSError:
        age = None
    return {"world": read_object(observer), "sense": read_object(runs / "minecraft-client/config/hearth-agent/sense.json"),
            "learner": read_object(runs / "ember-minecraft/status.json"),
            "observer_age": age, "diagnostics": diagnostic_windows(observer.parent)}


def review(previous: dict, current: dict, events: list[dict], turns: list[dict], *,
           recent: list[dict] | None = None, delivered_speech: set[str] | None = None,
           delivered_spans: dict[str, list[int]] | None = None) -> dict:
    world = current["world"]
    tick = world.get("tick", 0)
    prior_tick = previous["world"].get("tick", tick)
    learner = current["learner"]
    baseline = previous["learner"]
    diagnostics = current.get("diagnostics", [])
    if diagnostics:
        events = [event for event in events if outside_diagnostics(event, diagnostics)]
        if recent is not None:
            recent = [event for event in recent if outside_diagnostics(event, diagnostics)]
    delta = {name: max(0, learner.get(name, 0) - baseline.get(name, 0))
             for name in ("frames", "updates", "heard", "heard_self", "pages")}
    voice = learner.get("voice", {})
    if "perceived" in voice:
        delta["perceived"] = max(0, voice["perceived"] - baseline.get("voice", {}).get("perceived", 0))
    kinds = Counter((event.get("who"), event.get("kind")) for event in events)
    audible_residents = Counter(event["who"] for event in events
                                if event["kind"] == "speech" and event.get("voice") in (delivered_speech or ()))
    attempts = Counter(turn.get("resident") for turn in turns if "reply_to" not in turn)
    audible = {event["tick"] for event in events if event.get("who") == "Mara" and event.get("kind") == "speech"
               and event.get("ear") is not None}
    pointed = {event["tick"] for event in events if event.get("who") == "Mara" and event.get("kind") == "point"}
    presented = {event["tick"] for event in events if event.get("who") == "Mara" and event.get("kind") == "showed"}
    shown_displays = {event["tick"] for event in events if event.get("who") == "Mara" and event.get("kind") == "showed display"}
    compared = {(event["who"], event["tick"]) for event in events if event.get("kind") == "compared"}
    heard_comparisons = {(event["who"], event["tick"]) for event in events if event.get("kind") == "speech"
                         and event.get("ear") is not None} & compared
    counter_views = {(event["who"], event["tick"]) for event in events if event.get("kind") == "counter view"}
    heard_market = {(event["who"], event["tick"]) for event in events if event.get("kind") == "speech"
                    and event.get("ear") is not None} & counter_views
    counted_portions = {(event["who"], event["tick"]) for event in events if event.get("kind") == "counted portions"}
    rechecked_counts = {(event["who"], event["tick"]) for event in events if event.get("kind") == "rechecked count"}
    serving_views = counted_portions | {(event["who"], event["tick"])
                                        for event in events if event.get("kind") == "servings view"}
    heard_servings = {(event["who"], event["tick"]) for event in events if event.get("kind") == "speech"
                      and event.get("ear") is not None} & serving_views
    referred_to_hand = {event["tick"] for event in events
                        if event.get("who") == "Mara" and event.get("kind") == "hand reference"}
    neighbor_references = {(event["who"], event["tick"]) for event in events
                           if event.get("kind") == "neighbor hand reference"}
    named_handoffs = {event["tick"] for event in events
                      if event.get("who") == "Mara" and event.get("kind") == "named handoff"} & audible
    read_labels = {event["tick"] for event in events
                   if event.get("who") == "Mara" and event.get("kind") == "read label"} & audible
    mara_grounded = (presented | shown_displays | referred_to_hand | named_handoffs
                     | {when for who, when in heard_comparisons | heard_market | heard_servings | neighbor_references
                        if who == "Mara"}) & audible
    mara_invitations = {event["tick"] for event in events
                        if event.get("who") == "Mara" and event.get("kind") == "look invitation"} & audible
    heard_here = {(event["who"], event["tick"]) for event in events if event.get("kind") == "speech"
                  and event.get("ear") is not None}
    offered = {(event["who"], event["tick"]) for event in events if event.get("kind") == "offered object"} & heard_here
    mara_shows = Counter(event["content"] for event in events if event["who"] == "Mara"
                         and event["kind"] == "showed" and event["tick"] in audible)
    mara_offers = {event["content"] for event in events if event["who"] == "Mara"
                   and event["kind"] == "offered object" and ("Mara", event["tick"]) in offered}
    object_cues = {"showed", "showed display", "hand reference", "neighbor hand reference", "offered object", "named handoff"}
    teaching_history = events if recent is None else recent
    count_views = []
    for event in teaching_history:
        if event["kind"] != "count observation" or not (look := event.get("countLook")):
            continue
        span = (delivered_spans or {}).get(look["voice"])
        if not span or not outside_diagnostics({"tick": look["saidAt"]}, diagnostics):
            continue
        first, last = span
        visible = look["visibility"][first:last + 1]
        count_views.append({"tick": event["tick"], "said_at": look["saidAt"], "speaker": event["who"],
                            "table": event["content"], "clear": visible.count(True),
                            "observed": len(visible) - visible.count(None), "audible": last - first + 1})
    mara_replies = [
        {"tick": event["tick"], "said": event["content"], **event["careReply"]}
        for event in teaching_history
        if event["who"] == "Mara" and event["kind"] == "speech" and event.get("careReply")
        and event.get("voice") in (delivered_speech or ())
        and outside_diagnostics({"tick": event["careReply"]["bidTick"]}, diagnostics)
    ]
    cues = {(event["who"], event["tick"]): event for event in teaching_history
            if event.get("kind") in object_cues | {"compared", "counter view", "servings view", "counted portions",
                                                   "rechecked count", "read label"} or (event.get("who") == "Mara"
               and event.get("kind") in ("point", "put down"))}
    exchanges = [{"tick": event["tick"], "speaker": event["who"], "said": event.get("content", ""),
                  "cue": cues[key]["kind"], "object": cues[key]["content"]}
                 for event in teaching_history if event.get("kind") == "speech" and event.get("ear") is not None
                 and (key := (event["who"], event["tick"])) in cues]
    speakers_by_object = defaultdict(set)
    presentations_by_object = Counter()
    for exchange in exchanges:
        if exchange["cue"] in object_cues:
            name = exchange["object"].casefold()
            speakers_by_object[name].add(exchange["speaker"])
            presentations_by_object[name] += 1
    shared_objects = {name: sorted(speakers) for name, speakers in sorted(speakers_by_object.items()) if len(speakers) > 1}
    trials = [{**event["referenceTrial"], "speaker": event["who"], "tick": event["tick"]}
              for event in teaching_history if event.get("kind") == "reference trial" and event.get("referenceTrial")
              and outside_diagnostics({"tick": event["referenceTrial"]["askedAt"]}, diagnostics)]
    for trial in trials:
        if trial.get("visibleChecks") == 0 and trial["outcome"] != "interrupted":
            trial["outcome"] = "no shared view"
    trial_outcomes = Counter(trial["outcome"] for trial in trials)
    trials_by_side = {
        side: dict(Counter(trial["outcome"] for trial in trials if trial["targetSide"] == side))
        for side in ("left", "right", "aligned")
    }
    warmth = sum(event.get("who") == "Mara" and "reassuring touch" in event.get("content", "") for event in events)
    approach_touches = sum(event.get("who") == "Mara" and event.get("kind") == "care"
                           and event.get("content") == "Gave Ember a reassuring touch after she walked closer."
                           for event in events)
    handoffs = [event for event in events if event.get("kind") == "handoff"]
    meals_eaten = sum(event.get("kind") == "food" and event.get("content", "").startswith("Ate ") for event in events)
    ember_servings = [event for event in events if event.get("who") == "Ember" and event.get("kind") == "tray item"
                      and event.get("content", "").startswith("Took ")]
    serving_placements = [event for event in events if event.get("kind") == "tray item"
                          and event.get("who") != "Ember" and event.get("content", "").startswith("Put ")]
    ember_cupboard_takes = sum(event.get("who") == "Ember" and event.get("kind") == "cupboard item"
                              and event.get("content", "").startswith("Took ") for event in events)
    ember_meals = [event for event in events if event.get("who") == "Ember" and event.get("kind") == "self meal"]
    assisted_meals = [event["content"] for event in events if event.get("who") == "Mara" and event.get("kind") == "feeding"]
    windfalls = [event for event in events if event.get("who") == "Ember" and event.get("kind") == "windfall pickup"]
    stalled_paths = Counter(event.get("who") for event in events if event.get("kind") == "walk"
                            and event.get("content", "").startswith("Route unavailable"))
    residents = {actor["name"]: {"place": actor.get("place"), "can_walk": actor.get("can_walk"),
                                 "hunger": actor.get("felt", {}).get("hunger"), "turns": attempts[actor["name"]],
                                 "spoken": kinds[actor["name"], "speech"], "failed_routes": stalled_paths[actor["name"]]}
                 for actor in world.get("residents", [])}
    flags = []
    age = current["observer_age"]
    if age is None or age > 6:
        flags.append("Hearth observer is offline or stale.")
    elif not world.get("paused", False):
        if not world.get("ember"):
            flags.append("Ember’s Minecraft body is disconnected.")
        elif world.get("ember_resources", {}).get("health") == 0:
            flags.append("Ember’s Minecraft body is waiting to recover.")
        if prior_tick == tick and previous["world"]:
            flags.append("The running clock did not advance in this review window.")
        if tick - prior_tick >= 350:
            sense_tick = current["sense"].get("world_tick", 0)
            if tick - sense_tick > 50:
                flags.append("First-person observations are behind the world clock.")
            if not delta["frames"]:
                flags.append("No new acknowledged learning transitions were saved.")
            if not audible:
                flags.append("Mara’s speech did not reach Ember in this window.")
            elif not mara_grounded:
                flags.append("Mara spoke within earshot without a confirmed shared view of an object or a reference to Ember’s hand.")
            if kinds["Mara", "offer ended"] and not any(
                event["who"] == "Ember" and event["kind"] == "received object" and "Mara" in event.get("audience", ())
                for event in events
            ):
                flags.append("Mara lowered an offered object before Ember took it.")
            for item, count in mara_shows.items():
                if count >= 3 and item not in mara_offers:
                    flags.append(f"Mara showed {item} {count} times without holding it out for Ember to take.")
            for name, actor in residents.items():
                if actor["can_walk"] is False:
                    flags.append(f"{name} cannot walk and may need food.")
                elif actor["failed_routes"] >= 2:
                    flags.append(f"{name} had repeated navigation failures.")
                if not actor["turns"]:
                    flags.append(f"No new decision from {name} was recorded.")
    return {"at": datetime.now(timezone.utc).isoformat(), "from_tick": prior_tick, "tick": tick,
            "paused": world.get("paused"), "learner": delta, "residents": residents, "flags": flags,
            "heard_residents": dict(audible_residents) if delivered_speech is not None else None,
            "food": {"handoffs": len(handoffs), "meals_eaten": meals_eaten,
                     "ember_servings": len(ember_servings), "ember_meals": [event["content"] for event in ember_meals],
                     "ember_assisted_meals": assisted_meals,
                     "ember_windfalls": [event["content"] for event in windfalls],
                     "recent_handoffs": [{"who": event["who"], "content": event["content"]} for event in handoffs[-3:]]},
            "mara": {"heard_by_ember": len(audible), "showed_and_spoke": len(pointed & audible),
                     "grounded_turns": len(mara_grounded),
                     "held_attention_touches": sum(event.get("who") == "Mara" and event.get("kind") == "care"
                                                    and event.get("content") == "Gave Ember a reassuring touch after she looked steadily at the object."
                                                    for event in events),
                     "labels_read_aloud": len(read_labels), "labels_missed": kinds["Mara", "label missed"],
                     "look_invitations": len(mara_invitations),
                     "display_in_view": len(shown_displays & audible),
                     "held_in_view": len(presented & audible), "missed_presentations": kinds["Mara", "show missed"],
                     "offers_ended": kinds["Mara", "offer ended"],
                     "named_handoffs": len(named_handoffs),
                     "referred_to_ember_hand": len(referred_to_hand & audible),
                     "missed_hand_references": kinds["Mara", "hand reference missed"],
                     "reassurance": warmth, "exchanges": exchanges[-4:],
                     "heard_replies": sum(reply["tick"] > prior_tick for reply in mara_replies),
                     "replies": mara_replies[-4:]},
            "shared_objects": {"offers_heard": dict(Counter(name for name, _ in offered)),
                               "neighbors_named_offers": sum(
                                   (event["who"], event["tick"]) in neighbor_references
                                   for event in events if event["kind"] == "speech"
                                   and event.get("voice") in (delivered_speech or ())),
                               "objects_ember_took": kinds["Ember", "received object"],
                               "ember_cupboard_takes": ember_cupboard_takes,
                               "object_variety": len(presentations_by_object),
                               "presentations_by_object": dict(presentations_by_object.most_common(6)),
                               "seen_with_multiple_speakers": shared_objects},
            "comparisons": {"heard": len(heard_comparisons),
                            "missed": sum(count for (_, kind), count in kinds.items() if kind == "comparison missed"),
                            "looks": kinds["Ember", "comparison gaze"],
                            "reaches": kinds["Ember", "comparison reach"],
                            "reference_trials": {"total": len(trials), "outcomes": dict(trial_outcomes),
                                                 "by_side": trials_by_side, "recent": trials[-3:]}},
            "market_checks": {"heard": len(heard_market),
                              "missed": sum(count for (_, kind), count in kinds.items() if kind == "counter missed")},
            "serving_checks": {"heard": len(heard_servings),
                               "heard_counts": sum((event["who"], event["tick"]) in counted_portions
                                                   for event in events if event["kind"] == "speech"
                                                   and event.get("voice") in (delivered_speech or ())),
                               "clear_counts": sum(view["tick"] > prior_tick and view["clear"] == view["audible"]
                                                   for view in count_views),
                               "heard_rechecks": sum((event["who"], event["tick"]) in rechecked_counts
                                                     for event in events if event["kind"] == "speech"
                                                     and event.get("voice") in (delivered_speech or ())),
                               "views": count_views[-3:],
                               "changed": sum(count for (_, kind), count in kinds.items() if kind == "servings changed"),
                               "placements": [{"who": event["who"], "content": event["content"]}
                                              for event in serving_placements[-3:]],
                               "missed": sum(count for (_, kind), count in kinds.items() if kind == "servings missed")},
            "outings": {"approaches": kinds["Ember", "approach"], "approach_touches": approach_touches,
                        "got_down": kinds["Ember", "got down"],
                        "arrivals": sum(event["who"] == "Mara" and event["kind"] == "walk"
                                        and event["content"].startswith("Arrived at ")
                                        and event["content"].endswith(" with Ember.") for event in events)},
            "ember_attempts": {kind: kinds["Ember", kind] for kind in
                               ("attention", "held attention", "gesture", "vocal", "comparison reach", "comparison gaze")}}


def most_recent_meal(events: list[dict], previous: dict | None, tick: int, diagnostics: list[list[int]]) -> dict | None:
    candidates = [event for event in events if event.get("who") == "Ember" and event.get("kind") == "self meal"]
    if previous:
        candidates.append(previous)
    latest = max((event for event in candidates if event["tick"] <= tick and outside_diagnostics(event, diagnostics)),
                 key=lambda event: event["tick"], default=None)
    return {"tick": latest["tick"], "content": latest["content"]} if latest is not None else None


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", type=Path, default=Path("runs"))
    parser.add_argument("--resident-log", type=Path, required=True)
    parser.add_argument("--interval", type=int, default=60, help="Seconds between reviews")
    parser.add_argument("--windows", type=int, help="Stop after this many reviews")
    args = parser.parse_args()
    if args.interval <= 0 or (args.windows is not None and args.windows <= 0):
        parser.error("The interval and review count must be positive")
    home = args.runs / "minecraft-world/config/hearth"
    previous = sample(args.runs)
    last_meal = read_object(home / "review.json").get("food", {}).get("latest_ember_meal")
    completed = 0
    while args.windows is None or completed < args.windows:
        sleep(args.interval)
        if not home.is_dir():
            continue
        current = sample(args.runs)
        after = previous["world"].get("tick", 0)
        if current["world"].get("tick", 0) < after:
            previous = current
            after = 0
        recent = entries_since(home / "events.jsonl", max(0, after - 3600) if completed else 0)
        receipts = entries_since(home / "speech-audio.jsonl", max(0, after - 3600))
        windows = review(previous, current, [event for event in recent if event["tick"] > after],
                         entries_since(args.resident_log, after),
                         recent=[event for event in recent if event["tick"] > after - 3600],
                         delivered_speech={receipt["voice"] for receipt in receipts if receipt.get("voice")},
                         delivered_spans={receipt["voice"]: receipt["audible_ticks"] for receipt in receipts
                                          if receipt.get("voice") and receipt.get("audible_ticks")})
        last_meal = most_recent_meal(recent, last_meal, windows["tick"], current.get("diagnostics", []))
        windows["food"]["latest_ember_meal"] = last_meal
        report = json.dumps(windows)
        stage = home / "review.tmp"
        stage.write_text(report + "\n")
        stage.replace(home / "review.json")
        with (home / "reviews.jsonl").open("a") as history:
            history.write(report + "\n")
        print(report, flush=True)
        completed += 1
        previous = current


if __name__ == "__main__":
    main()
