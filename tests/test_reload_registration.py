"""Callback registration across Forge's Reload UI.

Runs ``scripts/hareskip.py`` the way Forge does, against a fake
``modules.script_callbacks`` that only records registrations. The ``hareskip``
package stays in ``sys.modules`` between runs, as it does in Forge.
"""

from __future__ import annotations

import importlib.util
import sys
import types
from pathlib import Path
from unittest import mock

import pytest

import conftest
import hareskip
from hareskip import callbacks

SCRIPT_PATH = Path(__file__).resolve().parents[1] / "scripts" / "hareskip.py"

EXPECTED = [
    "on_after_component",
    "on_before_reload",
    "on_cfg_after_cfg",
    "on_cfg_denoiser",
    "on_model_loaded",
    "on_script_unloaded",
    "on_ui_settings",
]


class _FakeScriptCallbacks(types.ModuleType):
    def __init__(self):
        super().__init__("modules.script_callbacks")
        self.registered: list[tuple[str, object]] = []

    def __getattr__(self, name):
        if name not in EXPECTED:
            raise AttributeError(name)
        return lambda callback, **kwargs: self.registered.append((name, callback))

    def names(self) -> list[str]:
        return sorted(name for name, _callback in self.registered)


@pytest.fixture
def forge(monkeypatch):
    """A freshly started Forge: nothing registered, script.py not imported yet."""
    conftest._install_gradio_stub()
    conftest._install_modules_scripts_stub()
    fake = _FakeScriptCallbacks()
    monkeypatch.setitem(sys.modules, "modules.script_callbacks", fake)
    monkeypatch.setattr(sys.modules["modules"], "script_callbacks", fake, raising=False)
    monkeypatch.delitem(sys.modules, "hareskip.script", raising=False)
    monkeypatch.delattr(hareskip, "script", raising=False)
    monkeypatch.setattr(callbacks, "_registered", False)
    with mock.patch.dict(callbacks.CORE_COMPONENTS):
        yield fake


def _run_script() -> None:
    spec = importlib.util.spec_from_file_location(SCRIPT_PATH.name, SCRIPT_PATH)
    spec.loader.exec_module(importlib.util.module_from_spec(spec))


def _reload_ui(forge: _FakeScriptCallbacks) -> None:
    for name, callback in list(forge.registered):
        if name == "on_before_reload":
            callback()
    forge.registered.clear()
    _run_script()


def test_first_load_registers_every_callback_once(forge):
    _run_script()

    assert forge.names() == EXPECTED


def test_every_reload_ui_registers_the_callbacks_again(forge):
    _run_script()
    assert forge.names() == EXPECTED

    for _ in range(2):
        _reload_ui(forge)
        assert forge.names() == EXPECTED


def test_rerun_without_clearing_does_not_register_twice(forge):
    # Forge's "Reload custom script bodies" button.
    _run_script()
    _run_script()

    assert forge.names() == EXPECTED
