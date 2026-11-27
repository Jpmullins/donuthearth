"""Frozen behavior and interventions at Hearth's sensory and social boundary."""

from __future__ import annotations

from dataclasses import replace

import numpy as np
import torch

from .model import Ember, muscle_drives
from .world import EMBER_SEES, PARTNER_SEES, Conditions, Workshop


def counts(log: dict[str, np.ndarray]) -> dict:
    count = len(log["finished"])
    teller = log["access"] == EMBER_SEES
    listener = log["access"] == PARTNER_SEES
    success = log["finished"]
    loose = success & (log["fault"] == 0)
    jammed = success & (log["fault"] == 1)
    return {
        "jobs": count,
        "finished": int(np.count_nonzero(success)),
        "ember_informs_jobs": int(np.count_nonzero(teller)),
        "ember_informs_finished": int(np.count_nonzero(teller & success)),
        "first_reports_attempted": int(np.count_nonzero(teller & (log["report"] >= 0))),
        "first_reports_correct": int(np.count_nonzero(teller & (log["report"] == 1))),
        "ember_listens_jobs": int(np.count_nonzero(listener)),
        "ember_listens_finished": int(np.count_nonzero(listener & success)),
        "first_listener_grips_correct": int(np.count_nonzero(listener & (log["grip"] == 1))),
        "corrected_reports": int(np.count_nonzero(log["repair"])),
        "corrected_and_finished": int(np.count_nonzero(log["repair"] & success)),
        "jobs_starting_out_of_reach": int(np.count_nonzero(log["walk"])),
        "out_of_reach_jobs_finished": int(np.count_nonzero(log["walk"] & success)),
        "mean_pressure_leaking": round(float(np.mean(log["jaw"][loose])), 3) if loose.any() else None,
        "mean_pressure_jammed": round(float(np.mean(log["jaw"][jammed])), 3) if jammed.any() else None,
        "mean_ticks_when_finished": round(float(np.mean(log["age"][success])), 2) if success.any() else None,
    }


@torch.inference_mode()
def evaluate(model: Ember, language: int, device: torch.device, *, seed: int, worlds: int = 96,
             jobs: int = 4, full: bool = True, development_conditions: Conditions | None = None) -> dict:
    model.eval()
    ordinary = Conditions(spacing=0.87, timeout=60, held_pair=True)
    cases = {"usual": development_conditions or ordinary}
    if full:
        cases.update({
            "ember_informs": replace(ordinary, access="ember"),
            "ember_listens": replace(ordinary, access="partner"),
            "voice_cannot_reach_partner": replace(ordinary, access="ember", mute_ember=True),
            "partner_voice_masked": replace(ordinary, access="partner", mask_partner_voice=True),
            "same_work_report_swapped": replace(ordinary, access="ember", swap_report=True),
            "partner_starts_with_wrong_belief": replace(ordinary, access="ember", stale=True),
            "first_report_is_garbled": replace(ordinary, access="ember", garble_first=True),
            "new_object_condition_pair": replace(ordinary, held_pair=False, novel_pair=True),
            "new_pair_ember_informs": replace(ordinary, access="ember", held_pair=False, novel_pair=True),
            "same_report_used_for_inspection": replace(ordinary, access="ember", novel_tool_use=True),
            "changed_body": replace(ordinary, friction=0.67, jaw_gain=0.74),
            "changed_body_and_voice": replace(ordinary, friction=0.67, jaw_gain=0.74, voice_shift=1),
            "slow_memory_cleared": ordinary,
        })
    results = {}
    for title, conditions in cases.items():
        world = Workshop(worlds, seed, language)
        world.configure(conditions, opening=True)
        memory = model.start(worlds)
        previous = torch.full((worlds, 5), -1, device=device, dtype=torch.long)
        observations = world.observe()
        per_life = np.zeros(worlds, np.int64)
        log = {key: [] for key in ("finished", "access", "report", "grip", "repair", "age", "walk", "fault", "jaw")}
        while (per_life < jobs).any():
            senses = torch.as_tensor(observations, device=device)
            if title == "slow_memory_cleared":
                memory = memory[0], torch.zeros_like(memory[1])
            motor, _, _, memory = model(senses[None], previous[None], memory)
            previous = muscle_drives(motor[0].argmax(-1))
            observations, _, audit = world.step(previous.cpu().numpy())
            include = audit["done"] & (per_life < jobs)
            per_life[include] += 1
            for key, history in log.items():
                history.extend(audit[key][include].tolist())
        results[title] = counts({key: np.asarray(values) for key, values in log.items()})
    return {"seed": seed, "workshops": worlds, "jobs_per_workshop": jobs, "conditions": results}
