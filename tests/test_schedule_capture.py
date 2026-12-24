"""Tests for the sigma-schedule and image-seed capture of HareSkip mode.

Everything runs on plain fakes, without torch or Forge. They place the schedule
where Forge neo's source code puts it (``model_options["transformer_options"]
["sampling_sigmas"]`` of the UNet). Whether a real Forge build does the same
cannot be checked here; only a run on real hardware can confirm it.
"""

from __future__ import annotations

import copy
from types import SimpleNamespace

import pytest

from conftest import import_hareskip_script

script = import_hareskip_script()

from hareskip import calibration_capture, callbacks, patcher
from hareskip.constants import MODE_HARESKIP
from hareskip.forge_introspection import sampling_schedule_t_now
from hareskip.reference_schedule import REFERENCE_T_NOW
from hareskip.state import STATE

# Beta 30 steps as Forge stores it: the first value is exactly 1.0 and the
# closing 0.0 has no model call.
MODEL_CALL_SIGMAS = [1.0, *REFERENCE_T_NOW[1:]]
STORED_SIGMAS = [*MODEL_CALL_SIGMAS, 0.0]


@pytest.fixture(autouse=True)
def hareskip_generation():
    """A fresh HareSkip-mode generation; STATE is restored afterwards."""
    saved = copy.deepcopy(vars(STATE))
    STATE.hareskip_enabled = True
    STATE.hareskip_mode = MODE_HARESKIP
    STATE.reset_generation("test")
    yield
    vars(STATE).clear()
    vars(STATE).update(saved)


@pytest.fixture
def warnings(monkeypatch):
    messages: list[str] = []
    monkeypatch.setattr(patcher, "warning", messages.append)
    return messages


def _params(
    sigmas=STORED_SIGMAS,
    sigma=1.0,
    *,
    name="Euler",
    funcname="sample_euler",
    options=None,
):
    transformer_options = {}
    if sigmas is not None:
        # Forge stores a tensor; tolist() is all the reader needs from it.
        transformer_options["sampling_sigmas"] = SimpleNamespace(
            tolist=lambda: list(sigmas)
        )
    unet = SimpleNamespace(model_options={"transformer_options": transformer_options})
    sd_model = SimpleNamespace(forge_objects=SimpleNamespace(unet=unet))
    return SimpleNamespace(
        sigma=sigma,
        denoiser=SimpleNamespace(
            p=SimpleNamespace(sd_model=sd_model),
            sampler=SimpleNamespace(
                funcname=funcname,
                config=SimpleNamespace(name=name, options=options or {}),
            ),
        ),
    )


# --- Successful capture ------------------------------------------------------


def test_schedule_starting_at_one_is_captured_and_steps_are_skipped(warnings):
    STATE.hareskip_image_seed = 12345

    callbacks.on_cfg_denoiser(_params())

    assert STATE.hareskip_schedule_t_now == MODEL_CALL_SIGMAS
    assert STATE.hareskip_schedule_error is None
    skipped = [
        step + 1 for step in range(30) if not patcher._hareskip_should_calc(step)
    ]
    assert STATE.hareskip_pattern.num_steps == 30
    assert skipped == STATE.hareskip_pattern.skipped_steps
    assert skipped
    assert warnings == []


def test_er_sde_shifted_first_sigma_starts_at_the_first_entry():
    # ER SDE samples from about 0.99997 while the stored schedule keeps 1.0.
    params = _params(sigma=0.9999667, name="ER SDE", funcname="sample_er_sde")

    assert sampling_schedule_t_now(params) == MODEL_CALL_SIGMAS


def test_partway_start_keeps_only_the_remaining_steps():
    # img2img and Hires. fix enter the stored schedule partway.
    params = _params(sigma=MODEL_CALL_SIGMAS[14])

    assert sampling_schedule_t_now(params) == MODEL_CALL_SIGMAS[14:]


def test_function_object_as_funcname_is_accepted():
    # UniPC is registered with the function itself instead of its name.
    params = _params(name="UniPC", funcname=lambda model, x, sigmas: x)

    assert sampling_schedule_t_now(params) == MODEL_CALL_SIGMAS


def test_rounding_above_one_is_tolerated():
    sigmas = [1.0 + 5e-7, 0.5, 0.0]

    assert sampling_schedule_t_now(_params(sigmas)) == [1.0 + 5e-7, 0.5]


# --- Failures keep their reason and fall back to full compute ----------------


def _without_model_options():
    params = _params()
    del params.denoiser.p.sd_model.forge_objects.unet.model_options
    return params


@pytest.mark.parametrize(
    ("params", "reason"),
    [
        (_params(sigmas=None), "schedule_not_found"),
        (_without_model_options(), "schedule_not_found"),
        (SimpleNamespace(sigma=1.0), "schedule_not_found"),
        (_params([14.6, 0.5, 0.0], sigma=14.6), "schedule_out_of_range value=14.6"),
        (_params(sigma=None), "current_sigma_unavailable"),
        (_params(sigma=float("nan")), "current_sigma_unavailable"),
        (
            _params(name="Heun", funcname="sample_heun", options={"second_order": True}),
            "unsupported_sampler sampler=Heun",
        ),
        (
            _params(
                name="Restart",
                funcname=lambda model, x, sigmas: x,
                options={"second_order": True},
            ),
            "unsupported_sampler sampler=Restart",
        ),
        (
            _params(name="DPM++ 2s a RF", funcname="sample_dpmpp_2s_ancestral_RF"),
            "unsupported_sampler sampler=DPM++ 2s a RF",
        ),
        (
            _params(name="Kohaku LoNyu Yog", funcname="sample_Kohaku_LoNyu_Yog"),
            "unsupported_sampler sampler=Kohaku LoNyu Yog",
        ),
    ],
)
def test_failure_reason_is_logged_once_and_every_step_is_computed(
    params, reason, warnings
):
    STATE.hareskip_image_seed = 12345

    callbacks.on_cfg_denoiser(params)

    assert STATE.hareskip_schedule_t_now is None
    assert STATE.hareskip_schedule_error == reason
    assert all(patcher._hareskip_should_calc(step) for step in range(30))
    assert warnings == [
        f"hareskip_schedule_unavailable reason={reason}; falling back to full compute"
    ]


def test_exception_without_a_message_is_stored_by_type(monkeypatch):
    def fail(params):
        raise RuntimeError

    monkeypatch.setattr(callbacks, "sampling_schedule_t_now", fail)

    callbacks.on_cfg_denoiser(_params())

    assert STATE.hareskip_schedule_error == "RuntimeError"
    assert STATE.error_message is None  # contained before the outer handler


def test_missing_seed_is_reported_as_such(warnings):
    callbacks.on_cfg_denoiser(_params())

    assert patcher._hareskip_should_calc(5) is True
    assert warnings == [
        "hareskip_schedule_unavailable reason=no_image_seed; "
        "falling back to full compute"
    ]


def test_schedule_never_captured_is_reported_as_such(warnings):
    STATE.hareskip_image_seed = 12345

    assert patcher._hareskip_should_calc(5) is True
    assert warnings == [
        "hareskip_schedule_unavailable reason=schedule_not_captured; "
        "falling back to full compute"
    ]


# --- When the schedule is read -----------------------------------------------


def test_only_the_first_call_of_a_generation_reads_the_schedule():
    callbacks.on_cfg_denoiser(_params(sigmas=None))
    callbacks.on_cfg_denoiser(_params(sigma=MODEL_CALL_SIGMAS[1]))

    # A late read would start at step 2, so the first failure has to stand.
    assert STATE.denoiser_calls == 2
    assert STATE.hareskip_schedule_t_now is None
    assert STATE.hareskip_schedule_error == "schedule_not_found"


def test_next_generation_reads_its_own_schedule():
    callbacks.on_cfg_denoiser(_params(sigmas=None))
    STATE.reset_generation("test")
    assert STATE.hareskip_schedule_error is None

    callbacks.on_cfg_denoiser(_params())
    assert STATE.hareskip_schedule_t_now == MODEL_CALL_SIGMAS

    STATE.reset_generation("test")
    callbacks.on_cfg_denoiser(_params([0.8, 0.4, 0.0], sigma=0.8))
    assert STATE.hareskip_schedule_t_now == [0.8, 0.4]


# --- Image seed --------------------------------------------------------------


@pytest.mark.parametrize(
    ("p", "expected"),
    [
        # Second batch-count iteration: its own seed, not the job's first one.
        (SimpleNamespace(seeds=[101], all_seeds=[100, 101], seed=100), 101),
        (SimpleNamespace(seeds=None, all_seeds=[100, 101], seed=7), 7),
        (SimpleNamespace(seeds=[-1], seed=-1), None),
    ],
)
def test_image_seed_comes_from_the_current_iteration(p, expected):
    script._capture_hareskip_image_seed(p)

    assert STATE.hareskip_image_seed == expected


def test_calibration_header_seed_comes_from_the_current_iteration():
    p = SimpleNamespace(seeds=[101], all_seeds=[100, 101], seed=100)

    assert calibration_capture._first_seed(p) == 101
