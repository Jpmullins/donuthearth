"""Frozen-policy tests. Research state is used to score encounters after acting."""

from __future__ import annotations

from collections import Counter
from random import Random
from statistics import median

import torch

from .learning import Ember, ablate, batch_frames
from .workshop import Action, JobResult, Layout, Workshop


def summarize(results: list[JobResult]) -> dict:
    counts = Counter(result.outcome for result in results)
    completed = [result.elapsed for result in results if result.outcome == "handoff"]
    return {
        "jobs": len(results),
        "handoffs": counts["handoff"],
        "spills": counts["spill"],
        "missed": counts["missed"],
        "median_ticks_per_handoff": median(completed) if completed else None,
    }


@torch.inference_mode()
def evaluation(model: Ember, jobs_per_seed: int, seeds: tuple[int, ...], *, controls: bool = True) -> dict:
    model.eval()
    device = next(model.parameters()).device
    conditions = ["full"]
    if controls:
        conditions.extend(("words_collapsed", "no_incoming_text", "no_touch", "no_memory", "random"))
    result = {"held_out_seeds": seeds, "jobs_per_seed": jobs_per_seed, "conditions": {}}
    for condition in conditions:
        worlds = [Workshop(seed, held_out=True) for seed in seeds]
        random_generators = [Random(seed + 1) for seed in seeds]
        observations = [world.observe() for world in worlds]
        previous = [-1] * len(worlds)
        memories = model.initial_memory(len(worlds))
        jobs: list[list[JobResult]] = [[] for _ in worlds]
        while any(len(history) < jobs_per_seed for history in jobs):
            if condition == "random":
                choices = [rng.randrange(len(Action)) for rng in random_generators]
            else:
                frames = batch_frames([ablate(ob, condition) for ob in observations], previous, device)
                if condition == "no_memory":
                    memories = model.initial_memory(len(worlds))
                logits, _, _, memories = model(frames.unsqueeze(0), memories)
                choices = logits[0].argmax(-1).tolist()
            for index, world in enumerate(worlds):
                if len(jobs[index]) == jobs_per_seed:
                    continue
                previous[index] = choices[index]
                observations[index] = world.step(Action(choices[index]))
                if world.last_result is not None:
                    jobs[index].append(world.last_result)
        outcomes = [job for life in jobs for job in life]
        result["conditions"][condition] = {
            "all": summarize(outcomes),
            "ember_carries": summarize([job for job in outcomes if job.layout.ember_carries]),
            "ember_receives": summarize([job for job in outcomes if not job.layout.ember_carries]),
            "screened": summarize([job for job in outcomes if job.layout.screened]),
            "cross_call": summarize([job for job in outcomes if job.layout.cross_call]),
            "premature_reports": summarize([
                job for job in outcomes if job.layout.ember_carries and job.layout.premature_report
            ]),
        }
    if controls:
        result.update(context_probes(model))
    return result


@torch.inference_mode()
def context_probes(model: Ember) -> dict:
    device = next(model.parameters()).device

    def choice(opening: Layout, engineered_actions: list[Action]) -> str:
        world = Workshop(0, held_out=True, opening=opening)
        memory = model.initial_memory(1)
        previous = -1
        # Replay the same observable preparations before asking the frozen model to act.
        for action in engineered_actions:
            frames = batch_frames([world.observe()], [previous], device)
            _, _, _, memory = model(frames.unsqueeze(0), memory)
            world.step(action)
            previous = int(action)
        frames = batch_frames([world.observe()], [previous], device)
        logits, _, _, _ = model(frames.unsqueeze(0), memory)
        return Action(logits.flatten().argmax().item()).name

    directions, words, roles, pressure = [], [], [], []
    for facing in (-1, 1):
        for lane in (-2, 2):
            expected = "LEFT" if lane * facing < 0 else "RIGHT"
            here = choice(Layout(0, lane, facing, True, True, 5, False), [])
            across = choice(Layout(0, -lane, facing, True, True, 5, False, True), [])
            directions.append({"facing": facing, "speaker_lane": lane, "action": here, "correct": here == expected})
            words.append({
                "facing": facing, "speaker_lane": lane, "here_action": here, "across_action": across,
                "correct": here == expected and across in ("LEFT", "RIGHT") and across != expected,
            })
        move = Action.RIGHT if facing == 1 else Action.LEFT
        for carries in (False, True):
            sequence = [move, *([Action.WAIT] * 5 if carries else [Action.GRIP])]
            action = choice(Layout(0, 1, facing, carries, True, 5, False), sequence)
            expected = "RELEASE" if carries else "SPEAK"
            roles.append({"facing": facing, "role": "giver" if carries else "receiver", "action": action,
                          "correct": action == expected})
        for delay in (2, 8):
            sequence = [move, Action.WAIT, Action.WAIT, Action.WAIT]
            opening = Layout(0, 1, facing, True, True, delay, True)
            action = choice(opening, sequence)
            supported = delay == 2
            pressure.append({"facing": facing, "partner_supports_load": supported, "action": action,
                             "release_matches_support": (action == "RELEASE") == supported})
    return {
        "same_words_different_bearing": directions,
        "same_bearing_different_words": words,
        "same_words_different_grip_history": roles,
        "same_report_different_pressure": pressure,
    }
