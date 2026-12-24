# Agent Handoff

This repository is a Forge Neo extension named `HareSkip`, forked from `UjiCache`.

Use this file as the short orientation. The current behavior is specified in `docs/SPEC-alpha.md` (in Japanese); `docs/HareSkip-design.md` is the frozen original design.

## Current State

- Package: `hareskip`
- Forge entrypoint: `scripts/hareskip.py`
- Version: `0.1.0`
- UI prefix / setting keys: `hareskip-*` / `hareskip_*` (extension identity), `tea-*` / `tea_*` (TeaCache-mode skip decision), `hare-*` / `hareskip_*` (HareSkip-mode skip decision), `resrefine-*` / `resrefine_*` (shared residual prediction)
- Console prefix: `[HareSkip]` (logger name `HareSkip`, see `hareskip/logging.py`)
- Settings section: `("hareskip", "HareSkip")`

Implemented runtime patch:

- `hareskip` (patches `backend.nn.anima.Anima.forward`; the patcher looks for `_forward` first, but neither `b6164214` nor `8b582a82` has it)

Retained UI:

- Top-level accordion: `HareSkip` (`elem_id="hareskip-panel"`)
- `Enable HareSkip` checkbox — overall gate, retained from the predecessor extension's equivalent enable checkbox
- Mode selector: `gr.Radio(["HareSkip", "TeaCache", "Manual Skip"], elem_id="hareskip-mode")`, default `HareSkip`, exclusive
- HareSkip-mode group (`hare-*` controls): aggressiveness slider, skip seed offset, expected-skip estimate, and the dual-thumb Skip window (`hare-skip-window`) / Zone boundaries (`hare-zone-boundaries`) `gradio_rangeslider.RangeSlider` controls (plain start/end/low/high `gr.Slider` fallback when RangeSlider is unavailable)
- TeaCache-mode group (`tea-*` controls): preset, threshold, coefficient profile, `p_Anima(x)` display, start/end percent, max skip streak, force full interval, Auto Tea mode sub-accordion
- Manual Skip-mode group (`hareskip/manual_skip.py`): a single `Manual skip steps` text box (one comma-separated list of 1-based step numbers per line, one image per line); parsed/validated against the run's `p.steps` in `before_process`, raising `RuntimeError` on bad input, which Forge logs and then carries on without skips
- ResRefine section (`resrefine-*` controls, always visible regardless of mode): formula, prediction strength, Taylor2 curve strength, slope/curve EMA smoothing, use-prediction-after-progress, apply-prediction-from-skip, cache device
- Sub-accordion: `Debug log mode`

Removed from the public extension surface (inherited from the predecessor extension, unchanged):

- Attention backend override
- Standalone TeaCache experiment UI (the historical PredLab one, not this extension's TeaCache mode)
- Spectrum experiment
- 2D sparse attention
- Cond/uncond optimization
- Low-bit and torch.compile experiments
- Identity patch test

Also removed in this fork: the legacy metadata clearer helper and its call site (no longer needed; infotext keys are cleanly re-prefixed instead).

## Important Rules

- Preserve baseline behavior when `Enable HareSkip` is off.
- The first model call must always be full calculation, in all modes.
- Do not allow cache/prediction use when `previous_residual` is missing, in any mode.
- Restore monkey patches on disable, unsupported model, unload, and degraded paths.
- Do not silently fail. Log degraded or fallback reasons with the `[HareSkip]` prefix.
- All user-visible step numbering in logs and infotext is 1-based, matching Forge's `Sampling steps` count (e.g. `step=10/30`). Internal step indices are stored 0-based and converted (`+1`) only at output time — never change the stored representation to fix a display.
- Forge Neo can pass unused kwargs such as `control` into `Anima.forward`; HareSkip should ignore unused kwargs and consume only the values it needs, especially `transformer_options`.
- `Modulated source` (`hareskip.state.TEA_SOURCE_FIRST_BLOCK_SHIFT` etc.) is not a UI control in TeaCache mode; it is derived from `Coefficient profile`. Do not reintroduce a Modulated source dropdown.
- `TEA_PRESET_REGISTRY` in `state.py` is the single source of truth for both TeaCache coefficient profiles and their recommended Start/End windows. Add presets there; coefficients and the `p_Anima(x)` display follow automatically.
- **TeaCache-mode numerics must not change.** The TeaCache decision path (`_tea_update_slot`, `_tea_force_full_reason`, `_cache_poly1d`, the accumulator/threshold logic) is renamed from the predecessor extension but must stay bit-identical in behavior. Mode dispatch must never alter Tea-mode numerics.
- Naming discipline: use only `skip_probability` / `skip_density` style names for HareSkip's probability concepts. Never introduce `skip_score`, `fatal_score`, or `top_k` — these were explicitly rejected in the design spec because they imply a deterministic top-K schedule, which this method deliberately avoids. Top-K selection must not be implemented anywhere in `skip_pattern.py` or `probability_models.py`.
- Do not confuse `hareskip_mode` (the skip-strategy selector, values `MODE_HARESKIP` / `MODE_TEACACHE` / `MODE_MANUAL`) with `hareskip_debug_mode` (the diagnostics-log mode key). They are separate settings keys.

## 3-Point UI Argument Sync Rule

The UI arguments produced by `hareskip/script.py` `ui()` must stay in lockstep across three places:

1. the return list of `Script.ui()` (order and count),
2. the positional signature of `RuntimeState.apply_options` in `hareskip/state.py` (order and count),
3. `hareskip/constants.py` `UI_ARG_ORDER` (canonical ordered name list) and `EXPECTED_UI_ARG_COUNT` (`len(UI_ARG_ORDER)`).

If any of the three drifts out of sync, generation options are silently applied to the wrong slots — this is the single highest-risk failure mode in this codebase. `script.py` sets `_EXPECTED_UI_ARG_COUNT` from `constants.EXPECTED_UI_ARG_COUNT`. Currently there are **39 arguments** (the original 26 pre-fork arguments keep their positions; `hareskip_mode`, `hareskip_aggressiveness`, `hareskip_skip_seed_offset`, then the four skip-window / zone-boundary scalars `hareskip_window_start`, `hareskip_window_end`, `hareskip_zone_low`, `hareskip_zone_high`, then `manual_skip_steps` (34th), and finally the five HareSkip v0.2 arguments `hareskip_streak_danger`, `hareskip_streak_middle`, `hareskip_streak_safe`, `hareskip_exact_target`, `hareskip_probability_model` are appended at the end, added 2026-09-01 — all earlier positions are unchanged).

**Backward compatibility for pre-v0.2 payloads**: `script._apply_ui_args` accepts a payload of length `[constants.LEGACY_MIN_UI_ARG_COUNT, EXPECTED_UI_ARG_COUNT)` (34 to 38) by calling `apply_options` with only the entries it received — the missing trailing arguments fall back to `apply_options`' own keyword defaults: streak limits 1/2/3 and exact target off, as before, but the *current* default probability model (`monotone_saturate_v0.1`; it was `sigmoid_band_v0.1` in the 34-argument era). A warning is logged once per session. Anything shorter than `LEGACY_MIN_UI_ARG_COUNT` still falls back to `STATE.refresh_settings()` as before. This exists so already-completed experiment campaigns' fixed 34-argument API payloads (`experiment-HareSkip/tools/Invoke-*.py`) keep working unmodified.

`tests/test_arg_sync.py` enforces this statically and without importing gradio or Forge:

- `test_expected_count_matches_order_length` — `EXPECTED_UI_ARG_COUNT == len(UI_ARG_ORDER)`.
- `test_no_duplicate_arg_names` — no name appears twice in `UI_ARG_ORDER`.
- `test_apply_options_signature_matches_order` — `inspect.signature(RuntimeState.apply_options)` parameters (minus `self`) equal `UI_ARG_ORDER` exactly, in order.
- `test_ui_return_list_matches_order` — parses the `return [...]` list at the end of `Script.ui()` from source text and checks it equals `UI_ARG_ORDER` exactly, in order.

When adding/removing a UI control wired to settings, update all three (the `ui()` return list, `apply_options`'s signature, and `UI_ARG_ORDER`) together, then run `pytest tests/test_arg_sync.py` to confirm.

## Mode Dispatch Seam

`hareskip/patcher.py` `_hareskip_forward_body` is the single seam where the three skip-decision strategies diverge; everything else (reference latents, embed, t_embedder, blocks loop, final_layer, unpatchify, ResRefine residual application) is shared.

- **Several prompts or tiles per side are refused before the mode branch.** There is one residual slot per side (cond / uncond), so `AND` prompts and MultiDiffusion tiles would reuse each other's residuals. `_several_entries_per_side` detects them and forces full calculation for the rest of the sampling pass, in every mode, with reason `several_prompts_or_tiles`. It counts the model calls within a step, so it must run on every call, whatever the mode decides.
- **Shared force-full checks first.** `_shared_force_full_reason` (`first_call` / `missing_residual`) is evaluated *before* the mode's own decision logic in HareSkip and Manual Skip; TeaCache makes the same checks in `_tea_force_full_reason`. So a skip can never be applied before a residual exists for that slot.
- **TeaCache path is bit-identical.** When `STATE.hareskip_mode == MODE_TEACACHE`, the original accumulator/threshold/`_tea_force_full_reason` path runs unchanged (renamed only).
- **HareSkip path dispatches through `STATE.hareskip_pattern`.** When `STATE.hareskip_mode == MODE_HARESKIP`, `_hareskip_should_calc(step_index)` consults the per-generation `SkipPattern` (see below) instead of the accumulator. HareSkip mode does not consult Tea-only force-full reasons (`outside_progress` / `force_full_interval` / `max_skip_streak`) — streak and window logic belong to the pattern itself.
- **Manual Skip path is a fixed set membership.** When `STATE.hareskip_mode == MODE_MANUAL`, a step is skipped iff its 1-based index is in the validated `STATE.manual_skip_parsed` list — no pattern, window, zone, streak, or probability machinery. The shared force-full checks still run first (`first_call` / `missing_residual`).
- **Exceptions must never propagate out of `_hareskip_should_calc`.** The whole body is wrapped in try/except and returns `True` (full calculation) on any error, logging `hareskip_should_calc_failed` within the budget of 12 lines per sampling pass that it shares with other per-call logs. This is required because the outer patched forward (`hareskip_forward`) itself falls back to the original unpatched `Anima.forward` on any exception escaping `_hareskip_forward_body` — HareSkip decision logic must never trigger that outer fallback path; it should degrade internally instead.
- HareSkip and Manual Skip also skip the modulated-input + rel_l1 computation entirely (they don't need it), except when calibration capture is active (a Tea-oriented debug feature that still needs rel_l1 and forces full compute every step in every mode).

## Schedule Acquisition

The stochastic pattern needs `t_now` for every step up front (the max-streak constraint needs the whole picture), but `Anima.forward` cannot see the `p` (`StableDiffusionProcessing`) object. The schedule is captured earlier, via the `on_cfg_denoiser` callback:

- `hareskip/forge_introspection.py` `sampling_schedule_t_now(params)` reads the full sigma schedule from `params.denoiser.p.sd_model.forge_objects.unet.model_options["transformer_options"]["sampling_sigmas"]`, where Forge Neo's k-diffusion samplers store it just before sampling (same place in `b6164214` and `8b582a82`), and returns it as a plain list of `t_now` floats. In Forge Neo's Anima setup the predictor is `PredictionDiscreteFlow` with `multiplier == 1.0`, so `timestep(sigma) == sigma` and each sigma value IS the flow time `t` in `(0, 1]` — no separate sigma-to-t conversion is needed. A trailing boundary `sigma ≈ 0` (which has no corresponding model call) is dropped.
- **The list starts at the current sigma, so it is read only on the first model call of each sampling pass.** img2img and Hires. fix store the full schedule but enter it partway, so everything before the entry nearest `params.sigma` is cut off. "Nearest" rather than "equal" because ER SDE lowers a first sigma of 1.0 by about 3e-5 without updating the stored schedule. `callbacks._capture_hareskip_schedule` therefore reads only when `STATE.denoiser_calls == 1` (`step_start()` has already counted the call by then); a later read would shift the whole pattern.
- **Samplers that call the model more than once per step are refused** (`unsupported_sampler`), because the pattern has one entry per schedule step but is indexed by model call. They are recognised by Forge's `second_order` sampler option, plus two sampler function names that lack that flag.
- All values used must be finite and satisfy `0 < t <= 1` (with a `1e-6` margin for rounding). Exactly 1.0 is the normal first value for Beta and Simple, so do not tighten this to `t < 1`; `logsnr_proxy_from_t_now` clamps it.
- **Every failure has a reason.** `sampling_schedule_t_now` raises `ValueError` with the reason as its message, the callback stores it in `STATE.hareskip_schedule_error`, and the patcher logs it. Nothing raised by the capture may escape the callback.
- The image seed is `p.seeds[0]`, the seed of the current batch-count iteration. Do not use `p.all_seeds[0]`: it belongs to the first image of the whole job.
- `hareskip/patcher.py` `_hareskip_ensure_pattern()` builds the `SkipPattern` once per generation from `STATE.hareskip_schedule_t_now` and `STATE.hareskip_image_seed`, caching it on `STATE.hareskip_pattern`.
- **Degrade to full-calc when unavailable.** If the schedule or image seed is missing, `_hareskip_ensure_pattern()` returns `None`, and `_hareskip_should_calc` treats that as "compute fully," logging `hareskip_schedule_unavailable reason=...` once. The reason is `no_image_seed`, the stored capture error, or `schedule_not_captured`. HareSkip must never crash or skip the wrong steps because a schedule failed to plumb through — it degrades to the safe default (full computation every step) instead.
- `tests/test_schedule_capture.py` covers the capture with fakes that put the schedule in the location above. It cannot detect Forge moving the schedule elsewhere; only a run on real hardware can.

## Pure Modules

`hareskip/skip_pattern.py`, `hareskip/probability_models.py`, and `hareskip/constants.py` are stdlib-only (`math` / `random` / `hashlib` / `dataclasses` for `skip_pattern.py`; `math` for `probability_models.py`; no imports at all for `constants.py`). None of the three import Forge, torch, or gradio, so they are fully unit-tested without a Forge install — see `tests/test_skip_pattern.py` and `tests/test_probability_models.py`. Keep it that way: if a change to these files needs Forge or torch, it belongs in `patcher.py` instead.

### Registering a new probability model

The design spec's formula (`sigmoid_band_v0.1` in `probability_models.py`) is expected to change substantially as research continues. To add a new one without touching pattern generation, streak constraints, or guards:

1. Define an object (module, class, or instance) exposing two callables:
   - `params_from_aggressiveness(a: float) -> dict` — map the aggressiveness slider to a parameter dict.
   - `skip_probability(z: float, params: dict) -> float` — map trajectory coordinate `z` and the params dict to a probability clamped to `[0, 1]`.
2. Register it: `probability_models.register("my_model_vX", MyModel())`.
3. Pass `probability_model="my_model_vX"` to `generate_skip_pattern(...)` (currently wired from `STATE.hareskip_probability_model`).

Nothing in `skip_pattern.py` needs to change — `generate_skip_pattern` looks the model up by name via `probability_models.get_model`.

## Useful Files

- `hareskip/script.py`: Gradio UI and generation-time patch selection.
- `hareskip/state.py`: settings snapshot, `RuntimeState`, `TEA_PRESET_REGISTRY`, `apply_options`.
- `hareskip/patcher.py`: HareSkip monkey patch implementation, mode dispatch, and restore logic.
- `hareskip/skip_pattern.py`: pure stochastic pattern generation (skip window, zones, streak constraint, seed derivation).
- `hareskip/probability_models.py`: pure skip-probability model registry (default `monotone_saturate_v0.1`).
- `hareskip/manual_skip.py`: pure Manual Skip step-list parsing/validation (`parse_manual_steps` / `validate_manual_steps`, `ManualSkipError`).
- `hareskip/resrefine.py`: residual prediction/validation/EMA, extracted from the patcher.
- `hareskip/forge_introspection.py`: sigma-schedule and model-structure introspection helpers.
- `hareskip/diagnostics.py`: console snapshots and summaries.
- `hareskip/calibration_capture.py`: calibration-pair JSONL capture for TeaCache coefficient re-fitting.
- `hareskip/auto_teacache.py`: Auto Tea mode CSV parsing and row application (renamed from the predecessor's equivalent auto mode).
- `docs/HareSkip-design.md`: original stochastic skip-density design and acceptance criteria.

## Forge Neo Gotcha

Forge Neo can preserve old Gradio component ranges/defaults in `ui-config.json`, keyed by `elem_id`. This extension's `elem_id`s were fully renamed relative to the predecessor extension (`hareskip-*` / `hare-*` / `tea-*` / `resrefine-*`), so a clean install picks up fresh defaults automatically. If upgrading in place over an old `ui-config.json` and a UI change does not appear, check that file and restart Forge Neo.
