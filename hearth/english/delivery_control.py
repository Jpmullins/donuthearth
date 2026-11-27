"""Drive the learned mind and muscles through the ordinary sensory stream."""

from __future__ import annotations

import torch
from torch import Tensor

from hearth.embodied.world import HEARING_END, LIGHT_END
from .delivery_mind import ASK_SPOOL, ASK_TRAY, SharedWork, SPEECH


class DeliveryControl:
    def __init__(self, learner, mind, body, beginning: Tensor) -> None:
        self.learner = learner
        self.mind = mind
        self.body = body
        self.history = beginning[:, None].expand(-1, 3, -1).clone()
        self.work = SharedWork.start(beginning, mind.width)
        self.body_memory = body.start(len(beginning))
        self.question = torch.zeros(len(beginning), dtype=torch.long, device=beginning.device)
        self.recent_voice = torch.zeros_like(self.question) if mind.public_witness else None
        self.drives = torch.full((len(beginning), 5), -1, dtype=torch.long, device=beginning.device)

    def prepare_direction(self, heard: Tensor, intended: Tensor, logits: Tensor, finished: Tensor):
        return intended, logits, finished.new_zeros(len(finished))

    def focus(self, appearance: Tensor) -> Tensor:
        return self.work.focus(self.mind, appearance)

    @torch.inference_mode()
    def act(self, physical: Tensor, heard: Tensor, speaking: Tensor | None = None):
        self.history = torch.cat((self.history[:, 1:], physical[:, None]), dim=1)
        appearance = self.mind.see(self.history)
        groups = self.mind.sound_groups(self.learner, heard)
        intended, logits, event = self.mind.listen_to_groups(groups)
        contact = physical[:, LIGHT_END + 5] > 0.45
        clink = physical[:, HEARING_END] >= 1
        expired = physical[:, HEARING_END + 2] >= 1
        self.work.experience(self.mind.witness_view(self.history, appearance), contact, clink,
                             remember_pickup=self.mind.public_witness)
        heard_question = None
        if self.mind.questions is not None:
            if self.mind.public_witness:
                question_logits, event = self.mind.question_impression(groups, event)
            else:
                question_logits = self.mind.spoken_questions(groups, event)
            certainty, question = question_logits.softmax(-1).max(-1)
            question = torch.where(certainty >= 0.74, question, 0)
            opening = (question != self.question) & (question > 0)
            heard_question = torch.where(opening, question + ASK_SPOOL - 1, 0)
            self.question = question
            conversational = logits.new_full(logits.shape, -12)
            conversational[:, SPEECH] = 12
            logits = torch.where((question > 0)[:, None], conversational, logits)
        intended, logits, preoccupied = self.prepare_direction(heard, intended, logits, clink | expired)
        turn = self.work.interpret(intended, logits, clink | expired)
        if heard_question is None:
            heard_question = turn
        aim = self.focus(appearance)
        self.drives, self.body_memory = self.body.carry(physical, aim, self.drives, self.body_memory)
        answers = [b""] * len(physical)
        if speaking is not None:
            remembered = ((heard_question == ASK_SPOOL) & self.work.witnessed[:, 0]) | ((heard_question == ASK_TRAY) & self.work.witnessed[:, 1])
            responding = remembered & ~speaking & ~preoccupied
            if self.recent_voice is not None:
                self.recent_voice = torch.where(speaking, 5, (self.recent_voice - 1).clamp_min(0))
                responding &= self.work.witnessed[:, 1] & (self.recent_voice == 0)
            if bool(responding.any()):
                public, hidden = self.mind.compose(self.work.remembered[responding], event[responding])
                phrases = self.learner.write(public, hidden)
                for i, phrase in zip(responding.nonzero().flatten().tolist(), phrases, strict=True):
                    answers[i] = phrase
        return self.drives, answers, turn, aim
