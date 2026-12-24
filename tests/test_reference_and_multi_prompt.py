"""Reference images, and steps that hold several prompts or tiles per side.

torch and Forge are not installed in the test environment, so both are
replaced by small stand-ins: a tensor that keeps one number per batch row and
one label per frame, and a model with a single block. That is enough to run
``_hareskip_forward_body`` as a whole. Whether the result equals Forge's own
forward can only be checked with the real code.
"""

from __future__ import annotations

import copy
import sys
import types

import pytest

from hareskip import patcher
from hareskip.constants import MODE_HARESKIP, MODE_MANUAL, MODE_TEACACHE
from hareskip.state import (
    RESREFINE_FORMULA_REUSE,
    STATE,
    TEA_PROFILE_IDENTITY,
    TEA_SOURCE_TIMESTEP_EMBEDDING,
)

MODES = [MODE_HARESKIP, MODE_TEACACHE, MODE_MANUAL]
STEPS = 6
REASON = "several_prompts_or_tiles"


class FakeTensor:
    dtype = "float32"
    device = "cpu"
    ndim = 5

    def __init__(self, rows, frames=("image",)):
        self.rows = [float(value) for value in rows]
        self.frames = list(frames)

    @property
    def shape(self):
        return (len(self.rows), 16, len(self.frames), 8, 8)

    def to(self, *args, **kwargs):
        return self

    detach = unsqueeze = to

    def abs(self):
        return FakeTensor([abs(value) for value in self.rows], self.frames)

    def mean(self):
        return FakeTensor([sum(self.rows) / len(self.rows)])

    def item(self):
        return self.rows[0]

    def __getitem__(self, key):
        if isinstance(key, tuple):  # the crop back to the input's own frames
            return FakeTensor(self.rows, self.frames[key[2]])
        return FakeTensor(self.rows[key], self.frames)

    def __setitem__(self, key, value):
        self.rows[key] = value.rows

    def _binary(self, other, op):
        if not isinstance(other, FakeTensor):
            other = FakeTensor([other] * len(self.rows))
        assert len(other.rows) == len(self.rows)
        return FakeTensor([op(a, b) for a, b in zip(self.rows, other.rows)], self.frames)

    def __add__(self, other):
        return self._binary(other, lambda a, b: a + b)

    def __sub__(self, other):
        return self._binary(other, lambda a, b: a - b)

    def __truediv__(self, other):
        return self._binary(other, lambda a, b: a / b)


def _cat(tensors, dim):
    first, *rest = tensors
    for other in rest:
        if dim == 0:
            assert other.frames == first.frames
            first = FakeTensor(first.rows + other.rows, first.frames)
        else:
            assert dim == 2
            if len(other.rows) != len(first.rows):
                raise RuntimeError("Sizes of tensors must match except in dimension 2")
            first = FakeTensor(first.rows, first.frames + other.frames)
    return first


@pytest.fixture(autouse=True)
def forge(monkeypatch):
    """Stand-ins for torch and Forge; returns the fake ``backend.nn.anima``."""
    torch = types.ModuleType("torch")
    torch.cat = _cat
    torch.device = str
    torch.float16 = "float16"

    anima = types.ModuleType("backend.nn.anima")
    anima.dynamic_args = types.SimpleNamespace(ref_latents=[])
    nn = types.ModuleType("backend.nn")
    nn.anima = anima
    utils = types.ModuleType("backend.utils")
    utils.pad_to_patch_size = lambda x, patch_size: x
    for name, module in {
        "torch": torch,
        "backend": types.ModuleType("backend"),
        "backend.nn": nn,
        "backend.nn.anima": anima,
        "backend.utils": utils,
    }.items():
        monkeypatch.setitem(sys.modules, name, module)
    return anima


@pytest.fixture(autouse=True)
def _restore_state():
    saved = {name: copy.copy(value) for name, value in vars(STATE).items()}
    yield
    vars(STATE).update(saved)


# ---------------------------------------------------------------------------
# Reference images
# ---------------------------------------------------------------------------


def test_references_follow_the_image_in_order(forge):
    forge.dynamic_args.ref_latents = [FakeTensor([1], ["a"]), FakeTensor([1], ["b"])]
    out = patcher._append_reference_latents(FakeTensor([1]))
    assert out.frames == ["image", "a", "b"]
    assert len(out.rows) == 1


def test_reference_is_doubled_for_a_batched_cond_and_uncond(forge):
    forge.dynamic_args.ref_latents = [FakeTensor([1], ["a"])]
    out = patcher._append_reference_latents(FakeTensor([1, 1]))
    assert out.frames == ["image", "a"]
    assert len(out.rows) == 2


def test_no_reference_leaves_the_input_alone():
    x = FakeTensor([1, 1])
    assert patcher._append_reference_latents(x) is x


@pytest.mark.parametrize("enabled, frames", [(False, ["image"]), (True, ["image", "a"])])
def test_setting_is_respected_where_forge_checks_it_in_the_model(forge, enabled, frames):
    forge.opts = types.SimpleNamespace(anima_do_reference=enabled)
    forge.dynamic_args.ref_latents = [FakeTensor([1], ["a"])]
    assert patcher._append_reference_latents(FakeTensor([1])).frames == frames


def test_batch_size_forge_rejects_is_rejected_too(forge):
    forge.dynamic_args.ref_latents = [FakeTensor([1], ["a"])]
    with pytest.raises(RuntimeError, match="Sizes of tensors must match"):
        patcher._append_reference_latents(FakeTensor([1, 1, 1, 1]))


# ---------------------------------------------------------------------------
# Detecting several prompts or tiles per side
# ---------------------------------------------------------------------------

# One step each: a list of model calls as (cond_or_uncond, rows, images).
ORDINARY = {
    "batched": [([1, 0], 2, 1)],
    "split": [([1], 1, 1), ([0], 1, 1)],
    "batch_size_2": [([1, 0], 4, 2)],
    "cfg_1": [([0], 1, 1)],
}
SEVERAL = {
    "and_batched": [([1, 0, 0], 3, 1)],
    "and_split": [([1], 1, 1), ([0], 1, 1), ([0], 1, 1)],
    "tiles_one_by_one": [([1, 0], 2, 1), ([1, 0], 2, 1)],
    "two_tiles_per_call": [([1, 0], 4, 1)],
    "two_tiles_per_call_split": [([1], 2, 1), ([0], 2, 1)],
}


def _detect(cache, step_index, calls):
    return [
        patcher._several_entries_per_side(cache, step_index, *call) for call in calls
    ]


@pytest.mark.parametrize("calls", ORDINARY.values(), ids=ORDINARY)
def test_ordinary_steps_are_not_refused(calls):
    STATE.hareskip_unavailable_reason = None
    cache = {}
    for step_index in range(3):
        assert not any(_detect(cache, step_index, calls))
    assert STATE.hareskip_unavailable_reason is None


@pytest.mark.parametrize("calls", SEVERAL.values(), ids=SEVERAL)
def test_several_entries_are_refused_from_the_first_step_on(monkeypatch, calls):
    warnings = []
    monkeypatch.setattr(patcher, "warning", warnings.append)
    cache = {}
    assert _detect(cache, 0, calls)[-1]
    assert STATE.hareskip_unavailable_reason == REASON
    assert all(_detect(cache, 1, ORDINARY["batched"]))
    assert len(warnings) == 1 and REASON in warnings[0]


def test_unknown_image_count_still_detects_a_repeated_side():
    cache = {}
    assert _detect(cache, 0, [([1, 0], 4, None)]) == [False]
    assert _detect(cache, 1, [([1], 1, None), ([0], 1, None), ([0], 1, None)]) == [
        False,
        False,
        True,
    ]


# ---------------------------------------------------------------------------
# Through the whole forward body
# ---------------------------------------------------------------------------


class FakeModel:
    def __init__(self):
        self.block_calls = 0
        self.seen_frames = []
        self.blocks = [self._block]
        self.t_embedder = [lambda t: t, lambda t: (t, None)]

    def t_embedding_norm(self, t):
        return t

    def prepare_embedded_sequence(self, x, padding_mask=None):
        self.seen_frames.append(x.frames)
        return x, FakeTensor([0]), None

    def _block(self, x, t_embedding, context, **kwargs):
        self.block_calls += 1
        return x + 1.0

    def final_layer(self, x, t_embedding, adaln_lora_B_T_3D=None):
        return x

    def unpatchify(self, x):
        return x


def _generate(model, mode, calls, *, with_sigmas=True):
    """Run one sampling pass that wants to skip every step but the first."""
    STATE.reset_generation("test")
    STATE.hareskip_mode = mode
    STATE.generation_steps = STEPS
    STATE.resrefine_formula = RESREFINE_FORMULA_REUSE
    STATE.hareskip_dry_run = False
    STATE.debug_log_enabled = False
    STATE.hareskip_pattern = types.SimpleNamespace(skip=[False] + [True] * (STEPS - 1))
    STATE.manual_skip_parsed = list(range(2, STEPS + 1))
    STATE.tea_coefficient_profile = TEA_PROFILE_IDENTITY
    STATE.tea_threshold = 10.0
    STATE.tea_start_percent, STATE.tea_end_percent = 0.0, 1.0
    STATE.tea_force_full_interval = STATE.tea_max_skip_streak = 0
    STATE.tea_modulated_source = TEA_SOURCE_TIMESTEP_EMBEDDING

    outputs = []
    for step_index in range(STEPS):
        STATE.mark_step_start()
        t_now = 1.0 - step_index / STEPS
        for cond_or_uncond, rows, images in calls:
            options = {"cond_or_uncond": cond_or_uncond}
            if with_sigmas:
                options["sigmas"] = [t_now] * images
            outputs.append(
                patcher._hareskip_forward_body(
                    model,
                    FakeTensor([1] * rows),
                    FakeTensor([t_now] * rows),
                    FakeTensor([0] * rows),
                    transformer_options=options,
                )
            )
    return outputs


@pytest.mark.parametrize("mode", MODES)
@pytest.mark.parametrize("calls", ORDINARY.values(), ids=ORDINARY)
@pytest.mark.parametrize("with_sigmas", [True, False])
def test_ordinary_generation_skips(mode, calls, with_sigmas):
    model = FakeModel()
    _generate(model, mode, calls, with_sigmas=with_sigmas)
    assert STATE.hareskip_skipped_steps == list(range(1, STEPS))
    assert model.block_calls == len(calls)


@pytest.mark.parametrize("mode", MODES)
@pytest.mark.parametrize("calls", SEVERAL.values(), ids=SEVERAL)
def test_several_entries_compute_every_step_of_that_generation_only(mode, calls):
    model = FakeModel()
    _generate(model, mode, calls)
    assert STATE.hareskip_skipped_steps == []
    assert model.block_calls == STEPS * len(calls)
    assert STATE.hareskip_unavailable_reason == REASON

    _generate(model, mode, ORDINARY["batched"])
    assert STATE.hareskip_skipped_steps == list(range(1, STEPS))
    assert STATE.hareskip_unavailable_reason is None


@pytest.mark.parametrize("mode", MODES)
def test_references_reach_the_model_and_are_cropped_from_the_output(forge, mode):
    forge.dynamic_args.ref_latents = [FakeTensor([1], ["a"])]
    model = FakeModel()
    outputs = _generate(model, mode, ORDINARY["batched"])
    assert model.seen_frames == [["image", "a"]] * STEPS
    assert [out.frames for out in outputs] == [["image"]] * STEPS
    assert STATE.hareskip_skipped_steps == list(range(1, STEPS))
