from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from .constants import MODE_HARESKIP, MODE_MANUAL, MODE_TEACACHE
from .logging import info, warning
from .skip_pattern import derive_skip_seed, generate_skip_pattern
from .state import (
    STATE,
    RESREFINE_CACHE_DEVICE_CPU,
    TEA_SOURCE_FIRST_BLOCK_SHIFT,
    tea_coefficients_for_profile,
)
from .resrefine import (
    _resrefine_record_residual,
    _resrefine_residual_for_slot,
)


@dataclass
class PatchResult:
    ok: bool
    kind: str
    message: str


def apply_patch(kind: str, context: Any = None) -> PatchResult:
    if kind == "hareskip":
        return _apply_hareskip_patch()
    return PatchResult(False, kind, f"unknown patch kind: {kind}")


def remove_patch(kind: str) -> PatchResult:
    patch = STATE.patches.pop(kind, None)
    if patch is None:
        return PatchResult(True, kind, "not patched")
    restore = patch.get("restore") if isinstance(patch, dict) else None
    # Guarded restore: only restore the original attribute if OUR wrapper is
    # still the one installed. Another extension patching the same
    # Anima.forward may have overwritten our wrapper after we applied it;
    # calling restore() then would clobber that extension's patch (and any
    # further chain) with our stale saved original — a second act of
    # destruction disguised as cleanup. In that case just drop our registry
    # entry and warn.
    cls = patch.get("cls") if isinstance(patch, dict) else None
    attr = patch.get("attr") if isinstance(patch, dict) else None
    wrapper = patch.get("wrapper") if isinstance(patch, dict) else None
    if cls is not None and attr is not None and wrapper is not None:
        current = getattr(cls, attr, None)
        if current is not wrapper:
            warning(
                f"hareskip_patch_not_ours kind={kind}; skipping restore "
                "(another extension appears to have overwritten Anima.forward)"
            )
            return PatchResult(True, kind, "skipped restore (not ours)")
    if callable(restore):
        restore()
    info(f"removed patch kind={kind}")
    return PatchResult(True, kind, "removed")


def remove_all_patches() -> PatchResult:
    ok = True
    messages: list[str] = []
    for kind in list(STATE.patches):
        result = remove_patch(kind)
        ok = ok and result.ok
        messages.append(f"{kind}:{result.message}")
    return PatchResult(ok, "all", ",".join(messages) if messages else "none")


def is_patched(kind: str) -> bool:
    return kind in STATE.patches


def is_patch_installed(kind: str) -> bool:
    """True iff our registered wrapper is STILL the installed attribute.

    Stronger than ``is_patched`` (registry membership): verifies our wrapper
    identity against the live class attribute using the fields stored at apply
    time, so it detects a foreign clobber. Cheap — no Forge import; reads only
    the already-captured ``cls``/``attr``/``wrapper`` references. Falls back to
    registry membership when those fields are absent (older/partial entries).
    """
    patch = STATE.patches.get(kind)
    if not isinstance(patch, dict):
        return False
    cls = patch.get("cls")
    attr = patch.get("attr")
    wrapper = patch.get("wrapper")
    if cls is None or attr is None or wrapper is None:
        return True
    return getattr(cls, attr, None) is wrapper


def _apply_hareskip_patch() -> PatchResult:
    kind = "hareskip"
    if is_patched(kind):
        # Integrity check: verify OUR wrapper is still installed. Another
        # extension patching the same Anima.forward may have overwritten
        # (clobbered) our wrapper after we applied it — is_patched() only
        # consults our own registry and cannot see that. If clobbered,
        # self-heal by reinstalling our wrapper over the current attribute;
        # the previously saved original_forward remains valid.
        patch = STATE.patches.get(kind)
        cls = patch.get("cls") if isinstance(patch, dict) else None
        attr = patch.get("attr") if isinstance(patch, dict) else None
        wrapper = patch.get("wrapper") if isinstance(patch, dict) else None
        if cls is not None and attr is not None and wrapper is not None:
            if getattr(cls, attr, None) is wrapper:
                return PatchResult(True, kind, "already patched")
            warning(
                f"hareskip_patch_clobbered detected kind={kind}; reapplying "
                "(another extension appears to have overwritten Anima.forward)"
            )
            setattr(cls, attr, wrapper)
            return PatchResult(True, kind, "reapplied")
        return PatchResult(True, kind, "already patched")

    try:
        from backend.nn import anima
    except Exception as exc:
        return PatchResult(False, kind, f"import failed: {exc}")

    anima_cls = getattr(anima, "Anima", None)
    if anima_cls is None:
        return PatchResult(False, kind, "Anima class not found")

    target_name = "_forward"
    original_forward = getattr(anima_cls, target_name, None)
    if original_forward is None or not callable(original_forward):
        target_name = "forward"
        original_forward = getattr(anima_cls, target_name, None)
    if original_forward is None or not callable(original_forward):
        return PatchResult(False, kind, "Anima._forward/forward not found")

    def hareskip_forward(self, x, timesteps, context, *args, **kwargs):
        if not _should_hareskip_patch():
            return original_forward(self, x, timesteps, context, *args, **kwargs)
        try:
            fps, padding_mask, body_kwargs = _parse_forward_args(target_name, args, kwargs)
            return _hareskip_forward_body(
                self,
                x,
                timesteps,
                context,
                fps=fps,
                padding_mask=padding_mask,
                **body_kwargs,
            )
        except Exception as exc:
            STATE.hareskip_errors += 1
            STATE.hareskip_fallbacks += 1
            STATE.hareskip_unavailable_reason = _short_error(exc)
            if STATE.hareskip_logged_calls < 12:
                STATE.hareskip_logged_calls += 1
                warning(
                    f"hareskip_fallback=reason={_short_error(exc)} "
                    f"route=original_Anima.{target_name}"
                )
            return original_forward(self, x, timesteps, context, *args, **kwargs)

    setattr(anima_cls, target_name, hareskip_forward)

    def restore() -> None:
        setattr(anima_cls, target_name, original_forward)

    STATE.patches[kind] = {
        "restore": restore,
        "wrapper": hareskip_forward,
        "cls": anima_cls,
        "attr": target_name,
    }
    # kind/target/mode + ResRefine fields (mode-independent) are always
    # emitted. TeaCache-only fields (threshold / progress / source) are emitted
    # only in TeaCache mode, mirroring the mode-selected infotext split in
    # script.py._apply_infotext_metadata — they are meaningless in HareSkip /
    # Manual Skip modes and were misleadingly logged there before.
    message = (
        "applied experimental patch kind=hareskip "
        f"target=backend.nn.anima.Anima.{target_name} "
        f"mode={STATE.hareskip_mode} "
        f"formula={STATE.resrefine_formula} "
    )
    if STATE.hareskip_mode == MODE_TEACACHE:
        message += (
            f"threshold={STATE.tea_threshold:.4f} "
            f"progress={STATE.tea_start_percent:.2f}..{STATE.tea_end_percent:.2f} "
        )
    message += (
        f"use_prediction_after={STATE.resrefine_use_prediction_after_progress:.2f} "
        f"apply_from_skip={STATE.resrefine_apply_prediction_from_skip} "
        f"prediction_strength={STATE.resrefine_prediction_strength:.2f} "
        f"taylor2_curve_strength={STATE.resrefine_taylor2_curve_strength:.2f} "
        f"slope_ema_smoothing={STATE.resrefine_slope_ema_smoothing:.2f} "
        f"curve_ema_smoothing={STATE.resrefine_curve_ema_smoothing:.2f} "
        f"cache_device={STATE.resrefine_cache_device}"
    )
    if STATE.hareskip_mode == MODE_TEACACHE:
        message += f" source={STATE.tea_modulated_source}"
    info(message)
    return PatchResult(True, kind, "applied")


def _parse_forward_args(
    target_name: str,
    args: tuple[Any, ...],
    kwargs: dict[str, Any],
) -> tuple[Any, Any, dict[str, Any]]:
    body_kwargs = dict(kwargs)
    fps = body_kwargs.pop("fps", None)
    padding_mask = body_kwargs.pop("padding_mask", None)
    if target_name == "_forward":
        if len(args) > 0:
            fps = args[0]
        if len(args) > 1:
            padding_mask = args[1]
        if len(args) > 2:
            raise RuntimeError("Anima._forward extra positional arguments are unsupported by HareSkip")
    else:
        if len(args) > 0:
            padding_mask = args[0]
        if len(args) > 1:
            raise RuntimeError("Anima.forward extra positional arguments are unsupported by HareSkip")
    return fps, padding_mask, body_kwargs


def _should_hareskip_patch() -> bool:
    return STATE.active() and STATE.hareskip_enabled


def _hareskip_forward_body(
    model: Any,
    x: Any,
    timesteps: Any,
    context: Any,
    fps: Any = None,
    padding_mask: Any = None,
    **kwargs,
):
    import torch

    transformer_options = kwargs.get("transformer_options", {}) or {}
    cond_or_uncond = _cond_or_uncond(transformer_options.get("cond_or_uncond"))
    if not cond_or_uncond:
        raise RuntimeError("transformer_options.cond_or_uncond is missing")

    STATE.hareskip_model_calls += 1
    _ensure_hareskip_num_blocks(model)

    orig_shape = list(x.shape)
    x = _append_reference_latents(x)
    x = _pad_to_patch_size_5d(
        x,
        (
            int(getattr(model, "patch_temporal", 1)),
            int(getattr(model, "patch_spatial", 1)),
            int(getattr(model, "patch_spatial", 1)),
        ),
    )
    x_B_C_T_H_W = x
    timesteps_B_T = timesteps
    crossattn_emb = context

    x_B_T_H_W_D, rope_emb_L_1_1_D, extra_pos_emb = _prepare_embedded_sequence(
        model,
        x_B_C_T_H_W,
        fps,
        padding_mask,
    )

    if timesteps_B_T.ndim == 1:
        timesteps_B_T = timesteps_B_T.unsqueeze(1)

    t_embedding_B_T_D, adaln_lora_B_T_3D = model.t_embedder[1](
        model.t_embedder[0](timesteps_B_T).to(x_B_T_H_W_D.dtype)
    )
    t_embedding_B_T_D = model.t_embedding_norm(t_embedding_B_T_D)

    cache_device = _resrefine_cache_device(x_B_T_H_W_D)
    cache = _hareskip_state_for_model(model)
    batch_per_slot = _batch_per_slot(x_B_T_H_W_D, cond_or_uncond)
    step_index = max(0, STATE.denoiser_calls - 1)
    progress = _progress(step_index)

    # HareSkip and Manual Skip modes skip the modulated-input + rel_l1
    # computation entirely unless calibration capture (a tea-oriented debug
    # feature) forces a full calc every step and needs rel_l1. TeaCache mode
    # always computes it.
    hareskip_mode = STATE.hareskip_mode == MODE_HARESKIP
    manual_mode = STATE.hareskip_mode == MODE_MANUAL
    tea_mode = not (hareskip_mode or manual_mode)
    compute_rel_l1 = tea_mode or STATE.calibration_capture_active()

    rels: dict[Any, float | None] = {}
    if compute_rel_l1:
        modulated_inp = _tea_modulated_input(
            model,
            t_embedding_B_T_D,
            adaln_lora_B_T_3D,
            cache_device,
        )
        slot_should_calc: dict[Any, bool] = {}
        for slot_index, key in enumerate(cond_or_uncond):
            key = int(key)
            item = _hareskip_slot(cache, key)
            modulated_slice = modulated_inp[
                slot_index * batch_per_slot : (slot_index + 1) * batch_per_slot
            ]
            rels[key] = _tea_update_slot(item, modulated_slice)
            slot_should_calc[key] = bool(item["should_calc"])

    # Evaluated on every call, whatever the mode: it counts the calls of a step.
    sigmas = transformer_options.get("sigmas")
    if _several_entries_per_side(
        cache,
        step_index,
        cond_or_uncond,
        int(x.shape[0]),
        None if sigmas is None else len(sigmas),
    ):
        should_calc = True
        force_full_reason = "several_prompts_or_tiles"
    elif hareskip_mode:
        # Shared force-full (first_call / missing_residual) is evaluated FIRST
        # so a skip can never be applied before residuals exist.
        shared_force = _shared_force_full_reason(cache, cond_or_uncond)
        if STATE.calibration_capture_active():
            # Capture forces full calc every step and warns once that it is a
            # tea-oriented feature while in HareSkip mode.
            _warn_calibration_capture_hareskip()
            should_calc = True
            force_full_reason = shared_force or "calibration_capture"
        else:
            should_calc = (shared_force is not None) or _hareskip_should_calc(
                step_index
            )
            force_full_reason = shared_force
    elif manual_mode:
        # Manual Skip: WYSIWYG. Skip exactly the user-listed 1-based steps
        # (validated pre-generation in before_process). No window / zone /
        # streak / probability machinery and no sigma-schedule dependency, so
        # Manual Skip works even when schedule capture is unavailable. The only
        # override is the shared force-full (first_call / missing_residual),
        # evaluated FIRST — the same technical necessity as the other modes.
        shared_force = _shared_force_full_reason(cache, cond_or_uncond)
        if STATE.calibration_capture_active():
            _warn_calibration_capture_hareskip()
            should_calc = True
            force_full_reason = shared_force or "calibration_capture"
        else:
            should_calc = (shared_force is not None) or _manual_should_calc(
                step_index
            )
            force_full_reason = shared_force
    else:
        force_full_reason = _tea_force_full_reason(
            cache,
            step_index,
            progress,
            cond_or_uncond,
        )
        should_calc = force_full_reason is not None or any(slot_should_calc.values())
        if STATE.calibration_capture_active() and not should_calc:
            should_calc = True
            force_full_reason = "calibration_capture"

    if STATE.hareskip_dry_run and not should_calc:
        STATE.hareskip_dry_run_predictions += 1
        should_calc = True
        force_full_reason = "dry_run"

    block_kwargs = {
        "rope_emb_L_1_1_D": rope_emb_L_1_1_D.unsqueeze(1).unsqueeze(0),
        "adaln_lora_B_T_3D": adaln_lora_B_T_3D,
        "extra_per_block_pos_emb": extra_pos_emb,
        "transformer_options": transformer_options,
    }

    if x_B_T_H_W_D.dtype == torch.float16:
        x_B_T_H_W_D = x_B_T_H_W_D.float()

    # Log reason when no force-full reason applies. TeaCache has no tag: its log
    # falls back to "threshold", the rel_l1 test that decides there.
    mode_tag = "hareskip" if hareskip_mode else "manual" if manual_mode else None

    if should_calc:
        ori_x = x_B_T_H_W_D.to(cache_device)
        for block in model.blocks:
            x_B_T_H_W_D = block(
                x_B_T_H_W_D,
                t_embedding_B_T_D,
                crossattn_emb,
                **block_kwargs,
            )
        residual = x_B_T_H_W_D.to(cache_device) - ori_x
        _dump_resrefine_residual(
            residual,
            cond_or_uncond,
            batch_per_slot,
            step_index,
            timesteps_B_T,
            cache_device,
        )
        for slot_index, key in enumerate(cond_or_uncond):
            item = _hareskip_slot(cache, int(key))
            start = slot_index * batch_per_slot
            end = (slot_index + 1) * batch_per_slot
            residual_slice = residual[start:end]
            _capture_calibration_pair(
                item,
                int(key),
                step_index,
                rels.get(int(key)),
                residual_slice,
                timesteps_B_T,
                start,
                end,
            )
            item["previous_residual"] = residual_slice
            _resrefine_record_residual(
                item,
                step_index,
                residual_slice,
                _capture_timestep_value(timesteps_B_T, start, end),
            )
            item["accumulated_rel_l1_distance"] = 0.0
            item["should_calc"] = True
        cache["skip_streak"] = 0
        STATE.hareskip_full_calcs += 1
        if STATE.hareskip_model_calls == 1:
            STATE.hareskip_first_full_calcs += 1
        if force_full_reason:
            STATE.hareskip_forced_full_calcs += 1
        _hareskip_log_call(
            "full",
            step_index,
            progress,
            rels,
            reason=force_full_reason or (f"{mode_tag}_full" if mode_tag else None),
            late_phase=False,
            skip_streak=0,
            slot_actions={},
            slot_reasons={},
            slot_notes={},
            slot_ema_info={},
        )
    else:
        slot_actions, slot_reasons, slot_notes, slot_ema_info, late_phase, skip_streak = (
            _resrefine_apply_residual(
                x_B_T_H_W_D,
                cache,
                cond_or_uncond,
                batch_per_slot,
                step_index,
                progress,
                timesteps_B_T,
            )
        )
        cache["skip_streak"] = skip_streak
        STATE.hareskip_skips += 1
        if not STATE.hareskip_skipped_steps or STATE.hareskip_skipped_steps[-1] != step_index:
            STATE.hareskip_skipped_steps.append(int(step_index))
        if any(action == "prediction" for action in slot_actions.values()):
            STATE.resrefine_prediction_used += 1
            decision = "prediction"
        else:
            STATE.hareskip_fallback_used += 1
            decision = "fallback"
        for reason in slot_reasons.values():
            if reason:
                STATE.hareskip_fallback_reasons[reason] = (
                    STATE.hareskip_fallback_reasons.get(reason, 0) + 1
                )
        _hareskip_log_call(
            decision,
            step_index,
            progress,
            rels,
            reason=mode_tag,
            late_phase=late_phase,
            skip_streak=skip_streak,
            slot_actions=slot_actions,
            slot_reasons=slot_reasons,
            slot_notes=slot_notes,
            slot_ema_info=slot_ema_info,
        )

    x_B_T_H_W_O = model.final_layer(
        x_B_T_H_W_D.to(crossattn_emb.dtype),
        t_embedding_B_T_D,
        adaln_lora_B_T_3D=adaln_lora_B_T_3D,
    )
    return model.unpatchify(x_B_T_H_W_O)[
        :, :, : orig_shape[-3], : orig_shape[-2], : orig_shape[-1]
    ]


def _ensure_hareskip_num_blocks(model: Any) -> None:
    if STATE.hareskip_num_blocks is not None:
        return
    blocks = getattr(model, "blocks", None)
    try:
        STATE.hareskip_num_blocks = len(blocks)
    except Exception:
        STATE.hareskip_num_blocks = _runtime_num_blocks()


def _prepare_embedded_sequence(model: Any, x: Any, fps: Any, padding_mask: Any):
    if fps is not None:
        try:
            return model.prepare_embedded_sequence(
                x,
                fps=fps,
                padding_mask=padding_mask,
            )
        except TypeError:
            pass
    return model.prepare_embedded_sequence(x, padding_mask=padding_mask)


def _append_reference_latents(x: Any):
    """Append Forge's reference images along the frame axis, as its forward does."""
    import torch
    from backend.nn import anima

    # Only builds that check the setting in this module import opts here; newer
    # ones leave ref_latents empty when it is off.
    opts = getattr(anima, "opts", None)
    if opts is not None and not opts.anima_do_reference:
        return x
    for ref in anima.dynamic_args.ref_latents:
        if x.shape[0] == 2:
            ref = torch.cat((ref, ref), dim=0)
        x = torch.cat((x, ref.to(x)), dim=2)
    return x


def _pad_to_patch_size_5d(x: Any, patch_size: tuple[int, int, int]):
    if len(getattr(x, "shape", ())) != 5:
        raise RuntimeError(f"expected 5D latent tensor, got shape={_shape(x)}")
    try:
        from backend.utils import pad_to_patch_size
    except Exception:
        pad_to_patch_size = None
    if pad_to_patch_size is not None:
        return pad_to_patch_size(x, patch_size)

    import torch
    import torch.nn.functional as functional

    padding_mode = "reflect" if (torch.jit.is_tracing() or torch.jit.is_scripting()) else "circular"
    pad = ()
    for i in range(x.ndim - 2):
        size = max(1, int(patch_size[i]))
        pad = (0, (size - int(x.shape[i + 2]) % size) % size) + pad
    return functional.pad(x, pad, mode=padding_mode)


def _resrefine_cache_device(x: Any):
    import torch

    if STATE.resrefine_cache_device == RESREFINE_CACHE_DEVICE_CPU:
        return torch.device("cpu")
    return getattr(x, "device", torch.device("cpu"))


def _tea_modulated_input(model: Any, t_embedding: Any, adaln_lora: Any, cache_device: Any):
    return _cache_modulated_input(
        model,
        t_embedding,
        adaln_lora,
        cache_device,
        STATE.tea_modulated_source,
    )


def _cache_modulated_input(
    model: Any,
    t_embedding: Any,
    adaln_lora: Any,
    cache_device: Any,
    source: str,
):
    if source != TEA_SOURCE_FIRST_BLOCK_SHIFT:
        return t_embedding.to(cache_device)
    blocks = getattr(model, "blocks", None)
    if not blocks:
        raise RuntimeError("Anima blocks are unavailable")
    first_block = blocks[0]
    adaln = getattr(first_block, "adaln_modulation_self_attn", None)
    if not callable(adaln):
        raise RuntimeError("first block adaln_modulation_self_attn is unavailable")
    modulated = adaln(t_embedding)
    if adaln_lora is not None and bool(getattr(model, "use_adaln_lora", False)):
        modulated = modulated + adaln_lora
    return modulated.chunk(3, dim=-1)[0].to(cache_device)


def _hareskip_state_for_model(model: Any) -> dict[str, Any]:
    cache = getattr(model, "_hareskip_state", None)
    if not isinstance(cache, dict) or cache.get("generation_index") != STATE.generation_index:
        cache = {
            "generation_index": STATE.generation_index,
            "skip_streak": 0,
            "slots": {},
        }
        setattr(model, "_hareskip_state", cache)
    return cache


def _hareskip_slot(cache: dict[str, Any], key: int) -> dict[str, Any]:
    slots = cache.setdefault("slots", {})
    if key not in slots:
        slots[key] = {
            "should_calc": True,
            "accumulated_rel_l1_distance": 0.0,
            "previous_modulated_input": None,
            "previous_residual": None,
            "residual_history": [],
            "previous_velocity": None,
            "previous_velocity_time": None,
            "velocity_ema": None,
            "acceleration_ema": None,
            "capture_prev_t": None,
        }
    return slots[key]


def _cond_or_uncond(value: Any) -> list[int]:
    if value is None:
        return []
    if hasattr(value, "tolist"):
        value = value.tolist()
    try:
        return [int(item) for item in value]
    except Exception:
        return []


def _batch_per_slot(x: Any, cond_or_uncond: Any) -> int:
    total = int(x.shape[0])
    slots = len(cond_or_uncond)
    if slots <= 0 or total % slots != 0:
        raise RuntimeError(f"invalid cond_or_uncond={cond_or_uncond} for batch={total}")
    return total // slots


def _several_entries_per_side(
    cache: dict[str, Any],
    step_index: int,
    cond_or_uncond: list[int],
    rows: int,
    images: int | None,
) -> bool:
    """True once a side (cond or uncond) has held several prompts or tiles.

    There is one residual slot per side, so ``AND`` prompts and MultiDiffusion
    tiles would overwrite each other's residuals. They show up as a side that
    repeats within one step, or as a call without exactly ``images`` rows per
    side (not checked when ``images`` is None, i.e. Forge did not report it).
    The result then stays True for the rest of the sampling pass.
    """
    if cache.get("seen_step") != step_index:
        cache["seen_step"] = step_index
        cache["seen_keys"] = []
    seen = cache["seen_keys"]
    seen += cond_or_uncond
    if not cache.get("refused") and (
        len(set(seen)) < len(seen)
        or (images is not None and rows != images * len(cond_or_uncond))
    ):
        cache["refused"] = True
        STATE.hareskip_unavailable_reason = "several_prompts_or_tiles"
        warning(
            "hareskip_unsupported reason=several_prompts_or_tiles; "
            "computing every step"
        )
    return bool(cache.get("refused"))


def _tea_update_slot(slot: dict[str, Any], modulated_slice: Any) -> float | None:
    return _tea_cache_update_slot(
        slot,
        modulated_slice,
        STATE.tea_threshold,
        _tea_coefficients(),
        "Tea",
    )


def _tea_cache_update_slot(
    slot: dict[str, Any],
    modulated_slice: Any,
    threshold: float,
    coefficients: list[float],
    label: str,
) -> float | None:
    import math

    previous = slot.get("previous_modulated_input")
    rel: float | None = None
    if previous is None:
        slot["should_calc"] = True
    else:
        try:
            denom = previous.abs().mean()
            if float(denom.item()) <= 0.0:
                raise RuntimeError("previous_modulated_input mean is zero")
            rel_tensor = (modulated_slice - previous).abs().mean() / denom
            rel = float(rel_tensor.item())
            if not math.isfinite(rel):
                raise RuntimeError(f"non-finite {label} rel_l1: {rel}")
            estimate = _cache_poly1d(rel, coefficients)
            if not math.isfinite(estimate) or estimate < 0.0:
                raise RuntimeError(f"invalid {label} estimate: {estimate}")
            accumulated = float(slot.get("accumulated_rel_l1_distance", 0.0)) + estimate
            if accumulated < threshold:
                slot["should_calc"] = False
                slot["accumulated_rel_l1_distance"] = accumulated
            else:
                slot["should_calc"] = True
                slot["accumulated_rel_l1_distance"] = 0.0
        except Exception:
            slot["should_calc"] = True
            slot["accumulated_rel_l1_distance"] = 0.0
    slot["previous_modulated_input"] = modulated_slice.detach()
    return rel


def _cache_poly1d(value: float, coefficients: list[float]) -> float:
    result = 0.0
    for coefficient in coefficients:
        result = result * value + float(coefficient)
    return result


def _tea_coefficients() -> list[float]:
    return tea_coefficients_for_profile(STATE.tea_coefficient_profile)


def _fmt_step_display(step_index: int) -> str:
    """Render a 0-based internal step index for user-visible logs, 1-based.

    Returns ``{step_index+1}/{total}`` when the generation's total step count is
    known (``STATE.generation_steps``, captured at generation start), else the
    ``{step_index+1}`` form alone. All user-visible step numbering in logs and
    infotext is 1-based to match the Forge "Sampling steps" count; internal
    storage stays 0-based.
    """
    steps = STATE.generation_steps
    if steps and steps > 0:
        return f"{step_index + 1}/{steps}"
    return f"{step_index + 1}"


def _progress(step_index: int) -> float:
    steps = STATE.generation_steps
    if not steps or steps <= 1:
        return 0.0
    return max(0.0, min(1.0, step_index / float(steps - 1)))


def _tea_force_full_reason(
    cache: dict[str, Any],
    step_index: int,
    progress: float,
    cond_or_uncond: Any,
) -> str | None:
    if STATE.hareskip_model_calls == 1:
        return "first_call"
    for key in cond_or_uncond:
        if _hareskip_slot(cache, int(key)).get("previous_residual") is None:
            return "missing_residual"
    if progress < STATE.tea_start_percent or progress > STATE.tea_end_percent:
        return "outside_progress"
    interval = STATE.tea_force_full_interval
    if interval > 0 and step_index > 0 and step_index % interval == 0:
        return "force_full_interval"
    max_skip_streak = STATE.tea_max_skip_streak
    if max_skip_streak > 0 and int(cache.get("skip_streak", 0)) >= max_skip_streak:
        return "max_skip_streak"
    return None


def _shared_force_full_reason(
    cache: dict[str, Any],
    cond_or_uncond: Any,
) -> str | None:
    """Force-full reasons shared by both modes, evaluated before any skip.

    These mirror the first_call / missing_residual checks at the top of
    ``_tea_force_full_reason`` exactly so HareSkip mode inherits the same
    safety guarantees (a skip is never applied before residuals exist). Tea
    mode keeps using its own combined ``_tea_force_full_reason`` so its
    numerics stay textually unchanged.
    """
    if STATE.hareskip_model_calls == 1:
        return "first_call"
    for key in cond_or_uncond:
        if _hareskip_slot(cache, int(key)).get("previous_residual") is None:
            return "missing_residual"
    return None


def _hareskip_ensure_pattern() -> Any:
    """Return the per-generation SkipPattern, generating it once on demand.

    Returns None when the schedule or image seed is unavailable (the caller
    then degrades to full compute and logs which one, with the reason stored
    by the schedule capture). Any exception here is the caller's
    responsibility to contain — this helper is only ever invoked from within
    ``_hareskip_should_calc``, which wraps the whole thing in try/except.
    """
    if STATE.hareskip_pattern is not None:
        return STATE.hareskip_pattern
    t_now_list = STATE.hareskip_schedule_t_now
    if not t_now_list or STATE.hareskip_image_seed is None:
        return None
    skip_seed = derive_skip_seed(
        STATE.hareskip_image_seed,
        STATE.hareskip_skip_seed_offset,
    )
    pattern = generate_skip_pattern(
        t_now_list,
        STATE.hareskip_aggressiveness,
        skip_seed,
        **STATE.hareskip_pattern_kwargs(),
    )
    STATE.hareskip_pattern = pattern
    streaks = STATE.hareskip_zone_max_streak()
    exact_target_note = (
        f" exact_target={STATE.hareskip_exact_target}"
        if STATE.hareskip_exact_target > 0
        else ""
    )
    info(
        "hareskip_pattern="
        f"model={pattern.probability_model} "
        f"aggressiveness={pattern.aggressiveness:.3f} "
        f"num_steps={pattern.num_steps} "
        f"skip_count={pattern.skip_count} "
        f"skipped_steps={pattern.skipped_steps} "
        f"skip_seed={pattern.skip_seed} "
        f"skip_window={pattern.skip_window[0]:.3f}..{pattern.skip_window[1]:.3f} "
        f"zone_boundaries={pattern.zone_boundaries[0]:.2f}/{pattern.zone_boundaries[1]:.2f} "
        f"guarded_steps={pattern.guarded_steps} "
        f"expected_skips={pattern.expected_skips_before_streak:.3f} "
        f"zone_max_streak={streaks['danger']}/{streaks['middle']}/{streaks['safe']}"
        + exact_target_note
    )
    return pattern


def _hareskip_should_calc(step_index: int) -> bool:
    """HareSkip per-step decision: True to compute fully, False to skip.

    The whole body is wrapped in try/except and returns True on any error,
    logged within the 12-line budget shared with the per-call logs. It MUST NOT
    propagate — the outer patched forward falls back to the original Anima
    forward on any exception, and HareSkip decision logic must never trigger
    that path.

    Without a pattern every step is computed in full and
    ``hareskip_schedule_unavailable`` is logged once, with ``no_image_seed``,
    the stored capture error, or ``schedule_not_captured`` as the reason.
    """
    try:
        pattern = _hareskip_ensure_pattern()
        if pattern is None:
            if not STATE.hareskip_schedule_warned:
                STATE.hareskip_schedule_warned = True
                if STATE.hareskip_image_seed is None:
                    reason = "no_image_seed"
                else:
                    reason = STATE.hareskip_schedule_error or "schedule_not_captured"
                warning(
                    "hareskip_schedule_unavailable "
                    f"reason={reason}; falling back to full compute"
                )
            return True
        skip = pattern.skip
        if step_index < 0 or step_index >= len(skip):
            return True
        if STATE.hareskip_verbose_trace:
            info(
                "hareskip_step="
                f"step={_fmt_step_display(step_index)} z={pattern.z_by_step[step_index]:.4f} "
                f"p={pattern.p_by_step[step_index]:.4f} "
                f"skip={bool(skip[step_index])}"
            )
        return not skip[step_index]
    except Exception as exc:
        STATE.hareskip_errors += 1
        if STATE.hareskip_logged_calls < 12:
            STATE.hareskip_logged_calls += 1
            warning(f"hareskip_should_calc_failed reason={_short_error(exc)}")
        return True


def _manual_should_calc(step_index: int) -> bool:
    """Manual Skip per-step decision: True to compute fully, False to skip.

    Reads the validated 1-based skip list on STATE (set in before_process).
    ``step_index`` is 0-based, so a step is skipped when ``step_index + 1`` is
    in the list. Errors are handled and logged as in ``_hareskip_should_calc``
    and MUST NOT propagate. No pattern / probability / schedule dependency.
    """
    try:
        parsed = STATE.manual_skip_parsed
        if not parsed:
            return True
        return (step_index + 1) not in parsed
    except Exception as exc:
        STATE.hareskip_errors += 1
        if STATE.hareskip_logged_calls < 12:
            STATE.hareskip_logged_calls += 1
            warning(f"manual_should_calc_failed reason={_short_error(exc)}")
        return True


def _warn_calibration_capture_hareskip() -> None:
    """Warn once that calibration capture is a tea-oriented debug feature.

    Mirrors the existing requires-enable warning style; the capture path still
    works (it forces full compute every step) but is not meaningful for the
    HareSkip stochastic decision.
    """
    if "calibration_capture_hareskip_mode" in STATE.calibration_capture_warned_reasons:
        return
    STATE.calibration_capture_warned_reasons.add("calibration_capture_hareskip_mode")
    warning(
        "calibration_capture_tea_oriented "
        "reason=hareskip_mode; forcing full compute every step for capture"
    )


def _resrefine_apply_residual(
    x: Any,
    cache: dict[str, Any],
    cond_or_uncond: Any,
    batch_per_slot: int,
    step_index: int,
    progress: float,
    timesteps: Any = None,
) -> tuple[
    dict[int, str],
    dict[int, str | None],
    dict[int, str | None],
    dict[int, dict[str, Any]],
    bool,
    int,
]:
    skip_streak = int(cache.get("skip_streak", 0)) + 1
    late_phase = progress > STATE.resrefine_use_prediction_after_progress
    slot_actions: dict[int, str] = {}
    slot_reasons: dict[int, str | None] = {}
    slot_notes: dict[int, str | None] = {}
    slot_ema_info: dict[int, dict[str, Any]] = {}
    for slot_index, key in enumerate(cond_or_uncond):
        key = int(key)
        start = slot_index * batch_per_slot
        end = (slot_index + 1) * batch_per_slot
        target_slice = x[start:end]
        residual, action, reason, note, ema_info = _resrefine_residual_for_slot(
            _hareskip_slot(cache, key),
            target_slice,
            step_index,
            skip_streak,
            late_phase,
            # This step's flow time, read from the same tensor the recording
            # path uses, so predictor and history share one time axis.
            _capture_timestep_value(timesteps, start, end),
        )
        x[start:end] = target_slice + residual.to(x.device)
        slot_actions[key] = action
        slot_reasons[key] = reason
        slot_notes[key] = note
        slot_ema_info[key] = ema_info
    return slot_actions, slot_reasons, slot_notes, slot_ema_info, late_phase, skip_streak


def _capture_calibration_pair(
    slot: dict[str, Any],
    slot_key: int,
    step_index: int,
    rel_l1: float | None,
    residual_slice: Any,
    timesteps: Any,
    start: int,
    end: int,
) -> None:
    if not STATE.calibration_capture_active():
        return
    import math

    from .calibration_capture import capture_pair

    t_now = _capture_timestep_value(timesteps, start, end)
    t_prev = slot.get("capture_prev_t")
    out_rel: float | None = None
    estimate: float | None = None
    try:
        if rel_l1 is not None and math.isfinite(float(rel_l1)):
            candidate = _cache_poly1d(float(rel_l1), _tea_coefficients())
            if math.isfinite(candidate):
                estimate = candidate
        previous = slot.get("previous_residual")
        if previous is not None and rel_l1 is not None:
            if getattr(previous, "shape", None) == getattr(residual_slice, "shape", None):
                prev_f32 = previous.detach().float()
                denom = prev_f32.abs().mean()
                if float(denom.item()) > 0.0:
                    out_tensor = (
                        (residual_slice.detach().float() - prev_f32).abs().mean() / denom
                    )
                    value = float(out_tensor.item())
                    if math.isfinite(value):
                        out_rel = value
    except Exception as exc:
        STATE.calibration_capture_errors += 1
        if STATE.hareskip_logged_calls < 12:
            STATE.hareskip_logged_calls += 1
            warning(f"calibration_capture_pair_failed reason={_short_error(exc)}")
    finally:
        slot["capture_prev_t"] = t_now
    capture_pair(slot_key, step_index, rel_l1, out_rel, estimate, t_now, t_prev)


def _capture_timestep_value(timesteps: Any, start: int, end: int) -> float | None:
    """This slot's flow time t_now, or None when it cannot be read.

    Besides calibration capture this now feeds ResRefine's extrapolation time
    axis (see ``hareskip/resrefine.py``), so it runs on every model call.
    Returning None is safe: ResRefine then falls back to plain residual reuse
    instead of extrapolating against an unknown time.
    """
    try:
        value = timesteps
        if hasattr(value, "ndim") and getattr(value, "ndim", 0) >= 1:
            sliced = value[start:end]
            if hasattr(sliced, "numel") and sliced.numel() > 0:
                value = sliced
        if hasattr(value, "detach"):
            return float(value.detach().flatten()[0].item())
        return float(value)
    except Exception:
        return None


def _dump_resrefine_residual(
    residual: Any,
    cond_or_uncond: list[int],
    batch_per_slot: int,
    step_index: int,
    timestep: Any,
    cache_device: Any,
) -> None:
    if not (
        STATE.tensor_dump_active()
        and STATE.dump_resrefine_residual
        and STATE.hareskip_enabled
    ):
        return
    from .tensor_dump import dump_tensor

    for slot_index, key in enumerate(cond_or_uncond):
        start = slot_index * batch_per_slot
        end = start + batch_per_slot
        local_call_index = STATE.tensor_dump_hareskip_local_call_index
        STATE.tensor_dump_hareskip_local_call_index += 1
        dump_tensor(
            "resrefine_residual",
            residual[start:end],
            logical_step_index=step_index,
            local_call_index=local_call_index,
            call_index=local_call_index,
            slot=int(key),
            decision="full",
            timestep_value=timestep,
            extra={
                "cache_device": str(cache_device),
                "hareskip_model_call": STATE.hareskip_model_calls,
                "formula": STATE.resrefine_formula,
                "slope_ema_smoothing": STATE.resrefine_slope_ema_smoothing,
                "curve_ema_smoothing": STATE.resrefine_curve_ema_smoothing,
            },
        )


def _hareskip_log_call(
    decision: str,
    step_index: int,
    progress: float,
    rels: dict[Any, float | None],
    reason: str | None,
    late_phase: bool,
    skip_streak: int,
    slot_actions: dict[int, str],
    slot_reasons: dict[int, str | None],
    slot_notes: dict[int, str | None],
    slot_ema_info: dict[int, dict[str, Any]],
) -> None:
    if not STATE.hareskip_verbose_trace and STATE.hareskip_logged_calls >= 12:
        return
    STATE.hareskip_logged_calls += 1
    rel_text = ",".join(
        f"{key}:{'None' if value is None else f'{value:.6f}'}"
        for key, value in sorted(rels.items())
    )
    action_text = ",".join(
        f"{key}:{slot_actions[key]}" for key in sorted(slot_actions)
    ) or "None"
    # An explicit reason (mode tag or force-full reason) goes first, so the
    # per-slot resrefine reasons cannot hide it (Reuse always fills them with
    # "formula"). Only TeaCache may pass none: its log then shows the slot
    # reasons alone, or "threshold" if those are empty too.
    slot_reason_text = ",".join(
        f"{key}:{slot_reasons[key]}" for key in sorted(slot_reasons) if slot_reasons[key]
    )
    if reason:
        reason_text = f"{reason},{slot_reason_text}" if slot_reason_text else reason
    else:
        reason_text = slot_reason_text or "threshold"
    note_text = ",".join(
        f"{key}:{slot_notes[key]}" for key in sorted(slot_notes) if slot_notes[key]
    ) or "None"
    velocity_ready_text = ",".join(
        f"{key}:{bool(slot_ema_info[key].get('velocity_ready'))}"
        for key in sorted(slot_ema_info)
    ) or "None"
    acceleration_ready_text = ",".join(
        f"{key}:{bool(slot_ema_info[key].get('acceleration_ready'))}"
        for key in sorted(slot_ema_info)
    ) or "None"
    dt_pred_parts = []
    for key in sorted(slot_ema_info):
        value = slot_ema_info[key].get("dt_pred")
        dt_pred_parts.append(
            f"{key}:None" if value is None else f"{key}:{float(value):.3f}"
        )
    dt_pred_text = ",".join(dt_pred_parts) or "None"
    info(
        "hareskip_call="
        f"call={STATE.hareskip_model_calls} step={_fmt_step_display(step_index)} "
        f"progress={progress:.3f} late={late_phase} streak={skip_streak} "
        f"decision={decision} reason={reason_text} "
        f"formula={STATE.resrefine_formula} action={action_text} rel_l1={rel_text} "
        f"threshold={STATE.tea_threshold:.4f} "
        f"use_prediction_after={STATE.resrefine_use_prediction_after_progress:.2f} "
        f"apply_from_skip={STATE.resrefine_apply_prediction_from_skip} "
        f"prediction_strength={STATE.resrefine_prediction_strength:.2f} "
        f"taylor2_curve_strength={STATE.resrefine_taylor2_curve_strength:.2f} "
        f"slope_ema_smoothing={STATE.resrefine_slope_ema_smoothing:.2f} "
        f"curve_ema_smoothing={STATE.resrefine_curve_ema_smoothing:.2f} "
        f"prediction_note={note_text} "
        f"ema_velocity_ready={velocity_ready_text} "
        f"ema_acceleration_ready={acceleration_ready_text} "
        f"dt_pred={dt_pred_text} "
        f"dry_run={STATE.hareskip_dry_run}"
    )


def _runtime_num_blocks() -> int | None:
    blocks = _runtime_blocks()
    if blocks is None:
        return None
    try:
        return len(blocks)
    except Exception:
        return None


def _runtime_blocks() -> Any | None:
    try:
        from modules import shared

        sd_model = getattr(shared, "sd_model", None)
        forge_objects = getattr(sd_model, "forge_objects", None)
        if isinstance(forge_objects, dict):
            unet = forge_objects.get("unet")
        else:
            unet = getattr(forge_objects, "unet", None)
        model = getattr(unet, "model", None)
        diffusion_model = getattr(model, "diffusion_model", model)
        blocks = getattr(diffusion_model, "blocks", None)
        if blocks is None:
            return None
        return blocks
    except Exception:
        return None


def _shape(value: Any) -> str:
    shape = getattr(value, "shape", None)
    if shape is None:
        return ""
    try:
        return "x".join(str(part) for part in shape)
    except Exception:
        return str(shape)


def _short_error(exc: Exception) -> str:
    text = str(exc).replace("\n", " ")
    if len(text) > 160:
        return text[:157] + "..."
    return text
