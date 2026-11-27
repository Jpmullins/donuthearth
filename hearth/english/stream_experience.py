"""Ember's attention over a continuous history of sound."""

from copy import deepcopy
from pathlib import Path

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from hearth.embodied.world import LIGHT_END, RAYS
from .experience import Experience, WIDTH
from .followup_memory import FollowUpMemory
from .hearing_stream import BANDS, HISTORY_TICKS, SLICES
from .survey_navigation import SurveyNavigation


class StreamExperience(Experience):
    def __init__(self) -> None:
        super().__init__()
        self.ear = nn.Sequential(nn.Conv1d(BANDS, WIDTH, 9, stride=2, padding=4), nn.GELU(),
                                 nn.Conv1d(WIDTH, WIDTH, 9, stride=SLICES // 2, padding=4), nn.GELU(),
                                 nn.Conv1d(WIDTH, WIDTH, 5, padding=2))
        self.acoustic_order = nn.Parameter(torch.randn(HISTORY_TICKS, WIDTH) * 0.035)
        self.confidence = nn.Linear(WIDTH, 1)

    def _hear(self, sounds: Tensor) -> tuple[Tensor, Tensor]:
        encoded = self.ear(sounds.transpose(1, 2)).transpose(1, 2)
        contextual = encoded + self.sense[2] + self.acoustic_order[-encoded.size(1):]
        return contextual, sounds.new_zeros(contextual.shape[:2], dtype=torch.bool)

    def remember_for_answer(self, physical: Tensor, hearing: Tensor) -> tuple[Tensor, Tensor]:
        return self.remember(physical, hearing)

    def ready(self, memory: Tensor) -> Tensor:
        return self.confidence(memory[:, 0]).squeeze(-1)

    def look_ahead(self, physical: Tensor, hearing: Tensor) -> tuple[Tensor, Tensor]:
        light, trust, _ = self.consider(physical, hearing)
        return light, trust

    def consider(self, physical: Tensor, hearing: Tensor) -> tuple[Tensor, Tensor, Tensor]:
        latest = physical[:, None]
        memory, _ = self.remember(latest, hearing)
        light, _ = self.anticipate(memory, latest)
        trust = self.ready(memory).sigmoid()
        features = torch.cat((memory[:, 0], physical[:, LIGHT_END:], trust[:, None]), dim=1)
        return light.clamp(0, 1), trust, features


class DialogueExperience(StreamExperience):
    def __init__(self) -> None:
        super().__init__()
        self.dialogue_ear = deepcopy(self.ear)
        self.dialogue_order = nn.Parameter(self.acoustic_order.detach().clone())

    def remember_for_answer(self, physical: Tensor, hearing: Tensor) -> tuple[Tensor, Tensor]:
        learned = self.dialogue_ear(hearing.transpose(1, 2)).transpose(1, 2)
        sound = learned + self.sense[2] + self.dialogue_order[-learned.size(1):]
        mask = hearing.new_zeros(sound.shape[:2], dtype=torch.bool)
        return self._combine(physical, (sound, mask))


class SoundGroups(nn.Module):
    """Summarize nearby sensory samples around overlapping clock positions."""

    def __init__(self, stride: int, radius: int, *, adaptive: bool) -> None:
        super().__init__()
        self.stride, self.radius, self.adaptive = stride, radius, adaptive
        self.focus = nn.Conv1d(WIDTH, 2, 3, padding=1)
        nn.init.zeros_(self.focus.weight)
        nn.init.zeros_(self.focus.bias)

    def weights(self, sound: Tensor) -> Tensor:
        ticks = torch.arange(0, sound.size(-1), self.stride, device=sound.device)
        offsets = torch.arange(-self.radius, self.radius + 1, device=sound.device)
        positions = ticks[:, None] + offsets
        outside = (positions < 0) | (positions >= sound.size(-1))
        if self.adaptive:
            shift, spread = self.focus(sound)[..., ::self.stride].unbind(1)
            center = 0.75 * self.radius * shift.tanh()[..., None]
            width = self.radius * (0.25 + 0.70 * spread.sigmoid()[..., None])
        else:
            center, width = 0, 0.60 * self.radius
        distance = (offsets - center) / width
        return (-0.5 * distance.square()).masked_fill(outside, -torch.inf).softmax(-1)

    def pool(self, sound: Tensor, weights: Tensor) -> Tensor:
        windows = F.pad(sound, (self.radius, self.radius)).unfold(-1, 2 * self.radius + 1, self.stride)
        return (windows * weights.unsqueeze(-3)).sum(-1)

    def forward(self, sound: Tensor) -> Tensor:
        return self.pool(sound, self.weights(sound))


class GroupedExperience(StreamExperience):
    """Learn to collect changing spans of sound before joining them with sight and touch."""

    def __init__(self, *, adaptive: bool = True, with_request_intent: bool = False, with_survey_focus: bool = False,
                 with_survey_navigation: bool = False, with_followup: bool = False) -> None:
        super().__init__()
        self.ear = nn.Sequential(nn.Conv1d(BANDS, WIDTH, 7, stride=3, padding=3), nn.GELU(),
                                 nn.Conv1d(WIDTH, WIDTH, 3, padding=1), nn.GELU())
        self.local_groups = SoundGroups(4, 4, adaptive=adaptive)
        self.broad_groups = SoundGroups(3, 3, adaptive=adaptive)
        self.local_sound = nn.Sequential(nn.Conv1d(WIDTH, WIDTH, 3, padding=1), nn.GELU())
        self.event_order = nn.Parameter(torch.randn(HISTORY_TICKS, WIDTH) * 0.035)
        self.sound_detail = nn.Linear(WIDTH, BANDS)
        self.register_parameter("request_intent", None)
        if with_request_intent:
            self.add_request_intent()
        self.survey_focus = None
        if with_survey_focus:
            self.add_survey_focus()
        self.survey_navigation = None
        if with_survey_navigation:
            self.add_survey_navigation()
        self.followup = None
        if with_followup:
            self.add_followup()

    def add_followup(self) -> None:
        if self.followup is None:
            self.followup = FollowUpMemory(WIDTH).to(self.summary.device)

    def followup_listen(self, hearing: Tensor) -> tuple[Tensor, Tensor]:
        short = self.local_groups(self.ear(hearing.transpose(1, 2))).transpose(1, 2)
        return self.followup.perceive(short)

    def followup_view(self, physical: Tensor, hearing: Tensor) -> tuple[Tensor, Tensor]:
        memory, _ = self.remember(physical, hearing)
        anchor = self.where_to_look(memory, physical.size(1))[:, :, 0].softmax(-1)
        attended, neighbor = self.survey_navigation.attended_view(physical, hearing, anchor)
        return attended, torch.stack((anchor.argmax(-1), neighbor.argmax(-1)), dim=-1)

    def add_request_intent(self) -> None:
        if self.request_intent is None:
            self.request_intent = nn.Parameter(torch.randn_like(self.summary) * 0.035)

    def intend_to_ask(self, memory: Tensor) -> Tensor:
        if self.request_intent is None:
            return memory
        return memory + 4 * self.request_intent

    def add_survey_focus(self) -> None:
        if self.survey_focus is None:
            self.survey_focus = nn.Linear(WIDTH, 2).to(self.summary.device)

    def where_to_look(self, memory: Tensor, moments: int) -> Tensor:
        return self.survey_focus(memory[:, 1 + 2 * moments:1 + 2 * moments + RAYS])

    def add_survey_navigation(self) -> None:
        if self.survey_navigation is None:
            self.survey_navigation = SurveyNavigation(WIDTH).to(self.summary.device)

    def remember_for_answer(self, physical: Tensor, hearing: Tensor) -> tuple[Tensor, Tensor]:
        memory, mask = self.remember(physical, hearing)
        if self.survey_navigation is not None:
            anchor = self.where_to_look(memory, physical.size(1))[:, :, 0].softmax(-1)
            return self.survey_navigation.focus(physical, hearing, memory, mask, anchor)
        return memory, mask

    def group_sound(self, sounds: Tensor) -> tuple[Tensor, Tensor]:
        short = self.local_groups(self.ear(sounds.transpose(1, 2)))
        long = self.broad_groups(self.local_sound(short))
        return short.transpose(1, 2), long.transpose(1, 2)

    def pooling_spans(self, sounds: Tensor) -> tuple[Tensor, Tensor]:
        """Show the center and spread of the two levels of temporal weighting for inspection."""
        encoded = self.ear(sounds.transpose(1, 2))
        time = torch.arange(encoded.size(-1), device=sounds.device, dtype=sounds.dtype) * 3 / sounds.size(1)
        moments = torch.stack((time, time.square())).expand(len(sounds), -1, -1)
        local = self.local_groups.weights(encoded)
        fine = self.local_groups.pool(moments, local)
        broad = self.broad_groups.weights(self.local_sound(self.local_groups.pool(encoded, local)))
        coarse = self.broad_groups.pool(fine, broad)

        def center_and_spread(group: Tensor) -> Tensor:
            center, second = group.unbind(-2)
            return torch.stack((center, (second - center.square()).clamp_min(0).sqrt()), dim=-1)

        return center_and_spread(fine), center_and_spread(coarse)

    def _hear(self, sounds: Tensor) -> tuple[Tensor, Tensor]:
        short, long = self.group_sound(sounds)
        short = short + self.acoustic_order[-short.size(1):] + self.sense[2]
        long = long + self.event_order[-long.size(1):] + self.sense[2]
        hearing = torch.cat((short, long), dim=1)
        return hearing, sounds.new_zeros(hearing.shape[:2], dtype=torch.bool)

    def fill_sound(self, hearing: Tensor, masked: Tensor) -> Tensor:
        """Recover an omitted patch from its surrounding sound, using no language labels."""
        short, _ = self.group_sound(hearing)
        return self.sound_detail(short[torch.arange(len(short), device=short.device), masked])


def load_stream(path: Path, device: torch.device) -> tuple[StreamExperience, dict]:
    saved = torch.load(path, map_location="cpu", weights_only=True)
    models = {"hearth-stream-v1": StreamExperience, "hearth-dialogue-v1": DialogueExperience,
              "hearth-grouped-stream-v1": GroupedExperience}
    kind = models.get(saved.get("format"))
    if kind is None:
        raise ValueError("Expected an Ember checkpoint trained on continuous sound")
    options = {"adaptive": saved.get("adaptive", True), "with_request_intent": saved.get("with_request_intent", False),
               "with_survey_focus": saved.get("with_survey_focus", False),
               "with_survey_navigation": saved.get("with_survey_navigation", False),
               "with_followup": saved.get("with_followup", False)
               } if kind is GroupedExperience else {}
    actor = kind(**options).to(device)
    actor.load_state_dict(saved["weights"])
    return actor.eval(), saved
