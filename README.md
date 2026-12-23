# HareSkip

HareSkip is a Forge Neo extension for stochastic skip-density step-skip acceleration on Anima T2I inference. It is a fork of its predecessor extension (which itself split out of the broader `Nz-Anima-PredLab` experiment set); this repository renames and reorganizes that codebase around a new default skip strategy while keeping the legacy strategy available as a secondary mode.

HareSkip works by monkey-patching `Anima.forward` so selected DiT blocks-loop passes can be skipped and replaced with a predicted residual, instead of being fully recomputed every step.

## Three Modes

The extension offers three mutually exclusive skip-decision strategies, selected with a Radio control (`Enable HareSkip` must also be on):

- **HareSkip (default)** — a *stochastic* pattern generated once per generation from a skip-probability density over a trajectory coordinate `z` (a logSNR proxy computed from `t_now`: `z = 2*ln((1-t)/t)`). `p_skip(z; a)` is a function of `z` and the aggressiveness slider `a`; the full step pattern is drawn up front (not decided step-by-step) because the max-skip-streak constraint needs the whole picture. Skips are pruned per rough trajectory zone (`danger` / `middle` / `safe`, 3 zones as of 2026-07-10 — see `docs/SPEC-alpha.md`) so no run of consecutive skips exceeds its zone's allowance, and only steps whose progress falls inside the user-configurable **skip window** (default `0.05–0.95`, which reproduces the former first/last-~5% guards for 30 steps) are eligible for skipping. End-of-generation moderation is handled by the skip window, not a separate zone.
- **TeaCache (legacy)** — the original accumulator-based decision: a per-step relative-L1 distance between successive modulated inputs is mapped through a calibrated polynomial (`p_Anima(x)`) and accumulated; a step is skipped while the accumulator stays under a threshold. Includes coefficient profile presets, start/end progress windows, force-full interval, and max skip streak. This mode's numerics are unchanged from the predecessor extension — only names were renamed.
- **Manual Skip** — a WYSIWYG experiment mode: type comma-separated 1-based step numbers to skip (e.g. `10, 12`) into a text box, one list per line; each line produces one image with exactly those steps skipped — no window, zone, streak, or probability machinery. The list is parsed and validated against the run's actual step count *before* generation starts; non-numeric tokens, out-of-range steps, and step `1` (physically unskippable — no prior residual) raise an error, but Forge catches it and carries on: you get an image with no skips and an empty `Manual skipped_steps`, exactly like an empty box, and the console shows `manual_skip_error`. An empty box skips nothing (a valid baseline). Independent of the stochastic pattern machinery and sigma-schedule capture, so it also doubles as a diagnostic for whether HareSkip-mode problems stem from schedule capture. Console step logs (`hareskip_call=`, `hareskip_step=`, etc.) use 1-based `step=n/total` numbering matching this input's convention. Realized skips are recorded in the `Manual skipped_steps` infotext. Built for the recalibration experiments in `docs/archive/HANDOFF-next-session.md` §4.5; see `docs/ManualSkip-spec.md`. Verified on real hardware (2026-07-13): skipping the same steps as the legacy UjiCache extension produces a bit-identical image (LPIPS/SSIM/PSNR via Nz DoppelPix Judge), confirming the skip-execution machinery is fully equivalent between the two.

All three modes share the same `first_call` / `missing_residual` safety checks (a skip is never applied before a residual exists) and the same exception-safe fallback: any error inside the skip-decision logic degrades to a full calculation rather than propagating out and losing the whole generation.

## ResRefine (shared residual prediction)

Whichever mode decides *that* a step is skipped, **ResRefine** decides what value to substitute for the block-loop's output on that step. It is a residual-prediction/reuse layer shared by all three modes:

- `Reuse` — reuse the most recent full-step residual unchanged (the historical "TeaCache (residual only)" behavior, renamed).
- `Linear` — linear extrapolation of the residual from recent full steps.
- `Taylor2` — second-order (curvature-aware) extrapolation.

Linear/Taylor2 predictions are smoothed with EMA (`resrefine_slope_ema_smoothing` / `resrefine_curve_ema_smoothing`), gated by a "use prediction after progress" threshold and an "apply prediction from skip #" threshold, and validated against a max-norm-ratio guard before being applied; on any failure ResRefine falls back to plain reuse.

A **"Load recommended settings"** button sits directly above the formula dropdown. It reads the host UI's current sampler/scheduler/step count for the active tab and, on a calibrated match, rewrites the formula dropdown and slider values to that pair's recommended settings; on no match it applies `Reuse (residual only)` (the safe default) and leaves the sliders alone. This is a one-shot, fully WYSIWYG UI convenience — nothing is resolved automatically at generation time, and the extension does not notice if you change the sampler/scheduler afterwards (click the button again to re-resolve). See [`docs/RECOMMENDED-SETTINGS.md`](docs/RECOMMENDED-SETTINGS.md) for the calibrated table, calibration sources, and known limitations.

## Aggressiveness Slider and Skip Seed Offset

In HareSkip mode, `a` (0.0–1.0, default 0.5) controls how much of the trajectory is skip-eligible and how high the skip probability rises there — it is *not* a direct skip-count dial. Because the pattern is stochastic, the same `a` and the same image seed can still draw a different pattern via the **skip seed offset**: a small reproducible "gacha re-roll" integer. The skip sampler seed is derived deterministically as `sha256(f"{image_seed}|hareskip|{offset}") mod 2**63` (never the builtin `hash()`, which is per-process salted and would break reproducibility). Same image seed + same offset always reproduces the same skip pattern; changing the offset re-rolls a new one without touching the image seed.

## Skip Window and Zone Boundaries

Two dual-thumb range controls further shape the pattern in HareSkip mode. **Skip window (progress)** (default `(0.05, 0.95)`, range `0.0–1.0`) sets which fraction of the trajectory is eligible for skipping: a step at progress `idx/(steps-1)` is skip-eligible only inside the window, and steps outside are forced to full computation. The default reproduces the former ~5% end guards, but the control is WYSIWYG — setting it to `(0.0, 1.0)` makes *every* step (including the last) eligible, with no hidden last-step safety net (the first step still runs full in practice as an inference necessity, independent of this window). **Zone boundaries (logSNR proxy)** (default `(-4.0, 0.0)`, range `-8.0–+8.0`) sets the `(low, high)` `z` cutoffs for the danger/middle/safe max-skip-streak zones, so you can retune how aggressively consecutive skips are pruned per trajectory region. Both use `gradio_rangeslider`'s dual-thumb slider when available and degrade to plain start/end (and low/high) sliders when it is not — see the Install requirements note below.

## Max Skip Streak Sliders

Each of the three trajectory zones (danger/middle/safe) has its own slider, right below the zone boundaries, for how many consecutive steps in that zone may be skipped in a row before one is forced back to full computation. Defaults are `1`/`2`/`3`; the range goes up to `10`. Setting a zone's slider to `0` means that zone is never skipped at all — every step there runs full, regardless of the skip probability. The extension deliberately does not fence these in further: you can push them into territory that clearly hurts image quality if you want to explore it.

## Estimated Skip Count

The Markdown line under the HareSkip controls previews roughly how many steps your current settings (aggressiveness, skip window, zone boundaries, streak limits, probability model, exact target) would skip, against a frozen 30-step reference schedule — it updates live as you adjust the sliders. This number is a **preview only**: it is computed against a fixed reference trajectory, not your actual sampler/scheduler/shift/step count, so treat it as a ballpark rather than a guarantee for your own run.

## Debug Accordion: Exact Skip Target and Probability Model

Two more HareSkip-mode controls live in the Debug accordion (which also holds the diagnostics-log settings): **Exact skip target** (default `0` = off) forces the generated pattern to hit an exact skip count instead of a probabilistic one — the generator re-rolls internally until it lands on that count, or (if the target is unreachable given your other settings) falls back to the closest count it found, without ever erroring out. **Probability model** lets you pick which skip-probability formula drives the pattern, including switching back to the extension's original formula.

## Infotext Key Scheme

PNG infotext / metadata keys are namespaced by which layer produced them:

- `HareSkip enabled`, `HareSkip mode` — extension on/off and the active mode.
- `Hare ...` — HareSkip-mode-only fields (method, method_version, probability_model, aggressiveness, skip_window, zone_boundaries, zone_streaks, params, skipped_steps, skip_count, skip_seed, skip_seed_offset, and `exact_target` when the Debug exact-target control is enabled). Present only when HareSkip mode is active.
- `Tea ...` — TeaCache-mode-only fields (threshold, coefficient_profile, start/end percent, max_skip_streak, force_full_interval, etc). Present only when TeaCache mode is active.
- `Manual skipped_steps` — Manual-Skip-mode-only field: the realized skipped steps (1-based, space-joined). Present only when Manual Skip mode is active.
- `ResRefine ...` — residual-prediction fields, present regardless of mode.

## Install

Standard Forge Neo extension install: in the WebUI's Extensions tab, install from the git URL of this repository, or clone it directly into Forge Neo's `extensions/` directory. Restart Forge Neo after install.

The only dependency (`requirements.txt`) is `gradio_rangeslider==0.0.8`, used for the dual-thumb Skip window / Zone boundaries controls. Forge Neo core already ships this package, so the requirement is normally already satisfied; if it is ever absent the UI degrades automatically to plain start/end sliders (the extension never fails to load over it).

### ui-config.json gotcha

Forge Neo can cache Gradio UI component defaults (slider ranges, default values, etc.) per `elem_id` in `ui-config.json`. Every control in this extension uses a fresh `elem_id` (the `hareskip-*` / `hare-*` / `tea-*` / `resrefine-*` prefixes are new relative to the predecessor extension's IDs), so a clean install should pick up current defaults automatically. If you are upgrading in place over an old `ui-config.json` and a slider or default still looks stale, clear the relevant entries (or the whole file) and restart Forge Neo.

## Status

**Alpha.** The default stochastic skip-density formula (`monotone_saturate_v0.1`) reflects a stage-4 recalibration against real generations (see `docs/SPEC-alpha.md` §4.2). `sigmoid_band_v0.1`, the design spec's original parameterization, and its recalibrated sibling `sigmoid_band_v0.2` remain registered and selectable from the Debug accordion. Real-machine verification of new UI controls (streak sliders, estimated skip count, exact target, model selector) against a working Forge Neo + GPU setup is still pending as changes land — check `CHANGELOG.md` for what has and hasn't been confirmed on real hardware. See `docs/HareSkip-design.md` for the full design rationale and `hareskip/skip_pattern.py` / `hareskip/probability_models.py` for the implementation.

## Compatibility

- Target: StabilityMatrix Forge Neo / SD WebUI Forge Neo
- Primary workflow: txt2img with Anima / Cosmos-Predict2 T2I models
- Not guaranteed: A1111 mainline, Forge classic, ComfyUI, multi-GPU, heavily modified pipelines
- Verified versions: the calibration experiments and on-device checks up to extension commit `7424841` were run on Forge neo [`b6164214`](https://github.com/Haoming02/sd-webui-forge-classic/tree/b61642140acb7c2f1c65c5d0f2ab961b7366c02e) (upstream [`Haoming02/sd-webui-forge-classic`](https://github.com/Haoming02/sd-webui-forge-classic), branch `neo`, commit-pinned link). The fixed HareSkip mode (`eed39b6`, see below) was checked on [`8b582a82`](https://github.com/Haoming02/sd-webui-forge-classic/tree/8b582a826d7e8e8f44b668c76305222a9268abf8). It has not been re-checked on `b6164214`.
- Fixed issue: before `eed39b6`, HareSkip mode skipped nothing on either build. If your install is older, update it. TeaCache and Manual Skip were not affected. If HareSkip mode still skips nothing, look for the console line `hareskip_schedule_unavailable`; its `reason=` says why.
- Samplers that call the model more than once per step (DPM++ SDE, DPM++ 2s a RF, Heun, DPM2, Restart, Kohaku LoNyu Yog): HareSkip mode computes every step in full and logs `unsupported_sampler`.
- DDIM and PLMS are not supported, because Forge neo's formulas for them do not fit Anima.
- With Hires. fix, the skip pattern recorded in the image metadata is that of the second pass only.
- Known issues: after Reload UI, restart Forge neo; until then the extension does not skip correctly (HareSkip and Manual Skip compute every step, Manual Skip without any warning). Reference images ("[Anima] Enable Reference") are ignored while the extension is enabled. With `AND` prompts or MultiDiffusion, skipped steps can reuse the wrong values.

## Documentation

- [Current specification](docs/SPEC-alpha.md) (in Japanese)
- [HareSkip design spec](docs/HareSkip-design.md) — original stochastic skip-density design (imported from the pre-study archive)
- [ResRefine EMA notes](docs/ResRefine-EMA-notes.md)
- [Recommended settings table](docs/RECOMMENDED-SETTINGS.md) ("Load recommended settings" button, ResRefine)
- [Coefficient profile presets](docs/PRESET-COEFFICIENTS.md) (TeaCache mode)
- [Calibration results](docs/archive/CALIBRATION-RESULTS.md) (TeaCache mode, archived historical material)
- Archived pre-fork specs: [`docs/archive/`](docs/archive/)

## License and Credit

This project is licensed under the [Apache License 2.0](LICENSE).

Credit to `Rootport` or `Rootport-AI` is mandatory. Redistributions and derivative works must preserve the attribution in [NOTICE](NOTICE), as required by Apache License 2.0 Section 4(d).

HareSkip is forked from UjiCache.
