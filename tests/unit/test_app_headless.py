"""The desktop-app parts that work without a graphical toolkit.

The widget tests in ``test_app.py`` need tkinter and a display; these do not: the option
catalogue, the no-toolkit error path, the lazy attribute protocol and the ``__main__``
module can be checked on any machine.
"""

from __future__ import annotations

import builtins
import importlib
import types
from collections.abc import Callable
from dataclasses import is_dataclass
from pathlib import Path
from typing import Any, Union, get_args, get_origin, get_type_hints

import pytest

from autoclip.app.fields import KINDS, OPTIONS, SECTIONS, option_paths
from autoclip.core.config import FileConfig


def config_paths(cls: Any = FileConfig, prefix: str = "") -> set[str]:
    """Every option path of the config dataclasses (``clips.short.count`` and so on)."""
    paths: set[str] = set()
    for name, hint in get_type_hints(cls).items():
        path = f"{prefix}{name}"
        origin = get_origin(hint)
        if origin in (Union, types.UnionType):
            args = [a for a in get_args(hint) if a is not type(None)]
            if len(args) == 1 and is_dataclass(args[0]):
                paths |= config_paths(args[0], f"{path}.")
                continue
        if is_dataclass(hint) and isinstance(hint, type):
            paths |= config_paths(hint, f"{path}.")
        else:
            paths.add(path)
    return paths


def test_every_config_option_is_in_the_app() -> None:
    """No option of the config file may be missing from the desktop app."""
    assert set(option_paths()) == config_paths()


def test_every_option_is_explained() -> None:
    """Every option says what it does, why you would change it and when."""
    for path, option in OPTIONS.items():
        assert option.label.strip(), path
        assert option.what.strip(), path
        assert option.why.strip(), path
        assert option.when.strip(), path
        assert option.kind in KINDS, path


def test_the_options_reference_is_current() -> None:
    """The generated reference must match the option catalogue."""
    import importlib.util

    spec = importlib.util.spec_from_file_location("export_options", "tools/export_options.py")
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    assert Path("docs/options-reference.md").read_text(encoding="utf-8") == module.render()


def test_the_sections_cover_every_option_exactly_once() -> None:
    """An option appears in one section only, and every section has options."""
    paths = option_paths()
    assert len(paths) == len(set(paths))
    for section in SECTIONS:
        assert section.options, section.key
        assert section.title.strip() and section.subtitle.strip(), section.key


def test_the_choices_are_the_ones_the_config_accepts() -> None:
    """A choice must offer exactly the values the config accepts for that option."""
    from autoclip.core.config import FileClipsCfg

    expected = {"clips.preset": FileClipsCfg.__dataclass_fields__["preset"].default}
    for path, default in expected.items():
        assert default in OPTIONS[path].choices, path
    assert OPTIONS["clips.preset"].choices == ("both", "shorts", "long", "raw")


def _without_tkinter(monkeypatch: pytest.MonkeyPatch) -> None:
    """Make ``import tkinter`` fail exactly as it does on a machine without the toolkit."""
    original: Callable[..., Any] = builtins.__import__

    def fake_import(name: str, *args: Any, **kwargs: Any) -> Any:
        if name == "tkinter":
            raise ImportError("no tkinter")
        return original(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", fake_import)


def test_launch_without_tkinter_reports_a_visible_error(monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]) -> None:
    """A missing toolkit is reported on stderr (before any console is hidden) and returns 2."""
    from autoclip import app

    _without_tkinter(monkeypatch)
    assert app.launch() == 2
    assert "needs tkinter" in capsys.readouterr().err


def test_the_package_getattr_rejects_unknown_names() -> None:
    """Only AutoclipApp is lazy; anything else is a normal AttributeError."""
    from autoclip import app

    with pytest.raises(AttributeError, match="has no attribute"):
        _ = app.not_a_real_name


def test_the_app_main_module_imports_without_starting_the_window() -> None:
    """Importing ``__main__`` runs its imports but not the window (the guard is false)."""
    module = importlib.import_module("autoclip.app.__main__")
    assert module.launch is not None
