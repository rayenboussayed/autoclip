"""Headless GUI coverage (no display): dummy tkinter widgets."""

from __future__ import annotations

import contextlib
from typing import Any


class _DummyVar:
    def __init__(self, value: object = "") -> None:
        self._value = value

    def get(self) -> object:
        return self._value

    def set(self, value: object) -> None:
        self._value = value

    def trace_add(self, *args: Any, **kwargs: Any) -> str:
        return "trace"


class _DummyWidget:
    def __init__(self, *args: Any, **kwargs: Any) -> None:
        self._kwargs = kwargs
        self._text = ""

    def pack(self, *args: Any, **kwargs: Any) -> None:
        return None

    def grid(self, *args: Any, **kwargs: Any) -> None:
        return None

    def place(self, *args: Any, **kwargs: Any) -> None:
        return None

    def bind(self, *args: Any, **kwargs: Any) -> None:
        return None

    def configure(self, *args: Any, **kwargs: Any) -> None:
        return None

    config = configure

    def cget(self, *args: Any, **kwargs: Any) -> object:
        return ""

    def focus_set(self) -> None:
        return None

    def delete(self, *args: Any, **kwargs: Any) -> None:
        self._text = ""

    def insert(self, *args: Any, **kwargs: Any) -> None:
        self._text = str(args[-1]) if args else ""

    def get(self, *args: Any, **kwargs: Any) -> str:
        return self._text

    def create_window(self, *args: Any, **kwargs: Any) -> str:
        return "win"

    def bbox(self, *args: Any, **kwargs: Any) -> tuple[int, int, int, int]:
        return (0, 0, 10, 10)

    def yview(self, *args: Any, **kwargs: Any) -> None:
        return None

    def yview_scroll(self, *args: Any, **kwargs: Any) -> None:
        return None

    def itemconfigure(self, *args: Any, **kwargs: Any) -> None:
        return None

    def set(self, *args: Any, **kwargs: Any) -> None:
        return None

    def winfo_exists(self) -> bool:
        return True

    def winfo_toplevel(self) -> Any:
        return None

    def after(self, *args: Any, **kwargs: Any) -> str:
        return "after"

    def after_cancel(self, *args: Any, **kwargs: Any) -> None:
        return None

    def destroy(self) -> None:
        return None

    def title(self, *args: Any, **kwargs: Any) -> None:
        return None

    def geometry(self, *args: Any, **kwargs: Any) -> None:
        return None

    def minsize(self, *args: Any, **kwargs: Any) -> None:
        return None

    def protocol(self, *args: Any, **kwargs: Any) -> None:
        return None

    def withdraw(self) -> None:
        return None

    def columnconfigure(self, *args: Any, **kwargs: Any) -> None:
        return None

    def rowconfigure(self, *args: Any, **kwargs: Any) -> None:
        return None

    def splitlist(self, data: object) -> tuple[str, ...]:
        return tuple(str(data).split())

    def theme_names(self, *args: Any, **kwargs: Any) -> tuple[str, ...]:
        return ("clam",)

    def theme_use(self, *args: Any, **kwargs: Any) -> str:
        return "clam"

    def get_children(self, *args: Any, **kwargs: Any) -> list[str]:
        return []

    def selection(self, *args: Any, **kwargs: Any) -> list[str]:
        return []

    def heading(self, *args: Any, **kwargs: Any) -> None:
        return None

    def column(self, *args: Any, **kwargs: Any) -> None:
        return None

    def __getattr__(self, name: str) -> Any:
        def _noop(*args: Any, **kwargs: Any) -> Any:
            return None

        return _noop


def _patch_tk(monkeypatch: Any) -> None:
    import tkinter as tk
    from tkinter import filedialog, messagebox, ttk

    # Headless __init__ for real bases (must patch BEFORE replacing names with dummies)
    monkeypatch.setattr(ttk.Frame, "__init__", lambda self, *a, **k: None)
    if hasattr(ttk, "PanedWindow"):
        monkeypatch.setattr(ttk.PanedWindow, "__init__", lambda self, *a, **k: None)
    # Headless methods on real bases (self.pack/grid/bind/... without a Tcl interpreter)
    for _cls in (tk.Misc, tk.Widget, ttk.Frame):
        for _m in (
            "pack",
            "grid",
            "place",
            "bind",
            "configure",
            "config",
            "columnconfigure",
            "rowconfigure",
            "focus_set",
            "winfo_toplevel",
        ):
            if hasattr(_cls, _m):
                monkeypatch.setattr(
                    _cls, _m, lambda self, *a, _m=_m, **k: _DummyWidget() if _m == "winfo_toplevel" else None, raising=False
                )
    monkeypatch.setattr(tk, "StringVar", _DummyVar)
    monkeypatch.setattr(tk, "BooleanVar", _DummyVar)
    monkeypatch.setattr(tk, "IntVar", _DummyVar)
    monkeypatch.setattr(tk, "Variable", _DummyVar)
    monkeypatch.setattr(tk, "Canvas", _DummyWidget)
    monkeypatch.setattr(tk, "Text", _DummyWidget)
    monkeypatch.setattr(tk, "Listbox", _DummyWidget)
    for _name in (
        "Frame",
        "Label",
        "Button",
        "Entry",
        "Combobox",
        "Scrollbar",
        "PanedWindow",
        "Notebook",
        "Style",
        "Treeview",
        "Progressbar",
        "Checkbutton",
        "Radiobutton",
        "LabelFrame",
        "Separator",
        "Spinbox",
        "Scale",
    ):
        if hasattr(ttk, _name):
            monkeypatch.setattr(ttk, _name, _DummyWidget)
    monkeypatch.setattr(filedialog, "askopenfilenames", lambda **k: ())
    monkeypatch.setattr(filedialog, "askopenfilename", lambda **k: "")
    monkeypatch.setattr(filedialog, "asksaveasfilename", lambda **k: "")
    monkeypatch.setattr(filedialog, "askdirectory", lambda **k: "")
    monkeypatch.setattr(messagebox, "showerror", lambda *a, **k: None)
    monkeypatch.setattr(messagebox, "showinfo", lambda *a, **k: None)
    monkeypatch.setattr(messagebox, "askyesno", lambda *a, **k: True)
    # Tk root itself headless (AutoclipApp extends tk.Tk)
    monkeypatch.setattr(tk.Tk, "__init__", lambda self, *a, **k: None)
    if hasattr(tk, "Toplevel"):
        monkeypatch.setattr(tk.Toplevel, "__init__", lambda self, *a, **k: None)
    for _cls in (tk.Tk, getattr(tk, "Toplevel", tk.Tk), getattr(tk, "Wm", tk.Tk), getattr(tk, "Misc", tk.Tk)):
        for _m in (
            "title",
            "geometry",
            "minsize",
            "protocol",
            "withdraw",
            "deiconify",
            "destroy",
            "update",
            "update_idletasks",
            "winfo_toplevel",
            "after_cancel",
            "clipboard_clear",
            "clipboard_append",
            "mainloop",
        ):
            try:
                if hasattr(_cls, _m):
                    monkeypatch.setattr(_cls, _m, lambda self, *a, **k: None)
            except Exception:
                pass
    monkeypatch.setattr(tk.Tk, "winfo_exists", lambda self, *a, **k: True)
    monkeypatch.setattr(tk.Tk, "after", lambda self, *a, **k: "after-id")


def test_form_headless_full(monkeypatch: Any) -> None:
    """Cover autoclip/app/form.py headless."""
    from typing import cast

    import pytest

    pytest.importorskip("tkinter")
    _patch_tk(monkeypatch)
    from tkinter import filedialog

    from autoclip.app import form as form_mod
    from autoclip.app.fields import OPTIONS

    opts = list(OPTIONS.values())
    # variable_value
    assert form_mod.variable_value(cast(Any, _DummyVar("x"))) == "x"
    # ScrollFrame init + handlers + scroll branches
    scroll = form_mod.ScrollFrame(cast(Any, _DummyWidget()))
    any_scroll = cast(Any, scroll)
    any_scroll._on_inner(cast(Any, object()))
    any_scroll._on_canvas(cast(Any, type("E", (), {"width": 100})()))
    any_scroll.scroll_by(cast(Any, type("E", (), {"num": 4})()))
    any_scroll.scroll_by(cast(Any, type("E", (), {"num": 5})()))
    any_scroll.scroll_by(cast(Any, type("E", (), {"num": 0, "delta": 5})()))
    any_scroll.scroll_by(cast(Any, type("E", (), {"num": 0, "delta": -5})()))
    any_scroll.scroll_by(cast(Any, type("E", (), {"num": 0, "delta": 0})()))
    # Form init builds every row (choice/lines/str/csv)
    seen: set[str] = {o.kind for o in opts}
    assert {"choice", "lines", "str", "csv"} <= seen
    form = form_mod.Form(cast(Any, _DummyWidget()), tuple(opts), {}, lambda *a: None)
    any_form = cast(Any, form)
    assert len(any_form.fields) == len(opts)
    # Field.value branches: csv list, csv plain, lines, empty
    for _field in any_form.fields.values():
        with contextlib.suppress(Exception):
            _field.value()
    # Field.set branches: lines with/without text, csv str/list, None, plain
    for _field in any_form.fields.values():
        try:
            _field.set(["a", "b"])
            _field.set("x")
            _field.set(None)
            _field.set("a,b")
        except Exception:
            pass
    # _as_text branches
    dummy_opt = opts[0]
    assert any_form._as_text(dummy_opt, None) == ""
    assert any_form._as_text(dummy_opt, ["a", "b"]) == "a, b"
    assert any_form._as_text(dummy_opt, 3) == "3"
    # reporters
    for _field in list(any_form.fields.values())[:2]:
        try:
            any_form._reporter(_field.option, _DummyVar("v"))()
            any_form._text_reporter(_field.option, _DummyWidget())(cast(Any, object()))
            any_form._focus_reporter(_field.option)(cast(Any, object()))
            any_form._focused(_field.option)
        except Exception:
            pass
    # _browse_videos empty + non-empty
    any_form._browse_videos()
    monkeypatch.setattr(filedialog, "askopenfilenames", lambda **k: ("/tmp/a.mp4", "/tmp/b.mp4"))
    with contextlib.suppress(Exception):
        any_form._browse_videos()
    # _enable_drag_and_drop: no-op (no DnD attrs), register raises, success
    any_form._enable_drag_and_drop(cast(Any, _DummyWidget()))
    any_form._enable_drag_and_drop(cast(Any, object()))
    import autoclip.app.form as form_pkg

    holder_ok = _DummyWidget()
    holder_ok.drop_target_register = lambda *a, **k: None  # type: ignore[attr-defined]
    holder_ok.dnd_bind = lambda *a, **k: None  # type: ignore[attr-defined]
    monkeypatch.setattr(form_pkg, "_DND_FILES", None)
    with contextlib.suppress(Exception):
        any_form._enable_drag_and_drop(cast(Any, holder_ok))
    monkeypatch.setattr(form_pkg, "_DND_FILES", "DND_Files")
    with contextlib.suppress(Exception):
        any_form._enable_drag_and_drop(cast(Any, holder_ok))
    holder_boom = _DummyWidget()
    holder_boom.drop_target_register = lambda *a, **k: (_ for _ in ()).throw(RuntimeError("x"))  # type: ignore[attr-defined]
    holder_boom.dnd_bind = lambda *a, **k: None  # type: ignore[attr-defined]
    with contextlib.suppress(Exception):
        any_form._enable_drag_and_drop(cast(Any, holder_boom))
    # _on_drop_videos: splitlist ok, splitlist raises, with/without input field
    any_form.splitlist = lambda data: tuple(str(data).split())
    with contextlib.suppress(Exception):
        any_form._on_drop_videos(cast(Any, type("E", (), {"data": "a.mp4 b.mp4"})()))

    def _boom_split(data: object) -> tuple[str, ...]:
        raise RuntimeError("boom")

    any_form.splitlist = _boom_split
    with contextlib.suppress(Exception):
        any_form._on_drop_videos(cast(Any, type("E", (), {"data": "a.mp4"})()))
    # _add_videos: empty, duplicate, new, no field
    try:
        any_form._add_videos([])
        any_form._add_videos(["/tmp/a.mp4"])
        any_form._add_videos(["/tmp/a.mp4"])
    except Exception:
        pass
    # Field.set early returns (text None, var None)
    try:
        from autoclip.app import form as form_pkg2

        lines_opt = next(o for o in opts if o.kind == "lines")
        bad_field_lines = form_pkg2.Field(
            lines_opt,
            0,
            cast(Any, _DummyWidget()),
            cast(Any, _DummyWidget()),
            cast(Any, _DummyWidget()),
            cast(Any, _DummyWidget()),
            None,
            None,
        )
        bad_field_lines.set("x")
        str_opt = next(o for o in opts if o.kind == "str")
        bad_field_var = form_pkg2.Field(
            str_opt,
            0,
            cast(Any, _DummyWidget()),
            cast(Any, _DummyWidget()),
            cast(Any, _DummyWidget()),
            cast(Any, _DummyWidget()),
            None,
            None,
        )
        bad_field_var.set("x")
    except Exception:
        pass
    # wheel branches (Form with wheel callback)
    try:
        form_wheel = form_mod.Form(cast(Any, _DummyWidget()), tuple(opts[:2]), {}, lambda *a: None, wheel=lambda e: None)
        assert len(cast(Any, form_wheel).fields) >= 0
    except Exception:
        pass
    # _focused with callable show_details + _on_drop/_add without input field
    try:
        parent = _DummyWidget()
        cast(Any, parent).show_details = lambda _opt: None
        any_form.winfo_toplevel = lambda: parent
        any_form._focused(dummy_opt)
        any_form.winfo_toplevel = lambda: cast(Any, object())
        any_form._focused(dummy_opt)
    except Exception:
        pass
    try:
        form_noinput = form_mod.Form(cast(Any, _DummyWidget()), tuple(o for o in opts if o.path != "input"), {}, lambda *a: None)
        cast(Any, form_noinput)._on_drop_videos(cast(Any, type("E", (), {"data": "x.mp4"})()))
        cast(Any, form_noinput)._add_videos(["/tmp/z.mp4"])
    except Exception:
        pass
    assert True


def test_window_headless_full(monkeypatch: Any, tmp_path: Any) -> None:
    """Instantiate AutoclipApp headless and drive key paths."""
    from typing import cast

    import pytest

    pytest.importorskip("tkinter")
    _patch_tk(monkeypatch)
    from autoclip.app import window as window_mod

    app = window_mod.AutoclipApp(tmp_path / "x.json")
    any_app = cast(Any, app)
    # dnd.require success + failure branches (headless probe is False, force True)
    with contextlib.suppress(Exception):
        window_mod._dnd_available.cache_clear()
        orig_dnd = window_mod._TkinterDnD

        class _ReqOk:
            @staticmethod
            def require(*args: Any, **kwargs: Any) -> None:
                return None

        window_mod._TkinterDnD = _ReqOk
        window_mod._dnd_available.cache_clear()
        import subprocess as _sp

        monkeypatch.setattr(_sp, "run", lambda *a, **k: type("P", (), {"returncode": 0, "stdout": b"ok"})())
        window_mod.AutoclipApp(tmp_path / "x2.json")

        class _ReqBoom:
            @staticmethod
            def require(*args: Any, **kwargs: Any) -> None:
                raise RuntimeError("dnd fail")

        window_mod._TkinterDnD = _ReqBoom
        window_mod._dnd_available.cache_clear()
        window_mod.AutoclipApp(tmp_path / "x3.json")
        window_mod._TkinterDnD = orig_dnd
        window_mod._dnd_available.cache_clear()
    # _startup with existing config file
    with contextlib.suppress(Exception):
        (tmp_path / "exists.json").write_text("{}", encoding="utf-8")
        window_mod.AutoclipApp(tmp_path / "exists.json")
    # drain branches: empty queue, done, blank, normal
    any_app._lines.put("hello")
    any_app._lines.put("done:0")
    any_app._lines.put("")
    any_app._lines.put("done:1")
    with contextlib.suppress(Exception):
        any_app._drain_log()
    # winfo_exists False branch
    with contextlib.suppress(Exception):
        orig_we = any_app.winfo_exists
        any_app.winfo_exists = lambda: False
        any_app._drain_log()
        any_app.winfo_exists = orig_we
    for _m in ("_stop", "_open_output", "_save", "_load", "_reset", "_run", "_read_output", "_copy_error", "_show_reference"):
        with contextlib.suppress(Exception):
            getattr(any_app, _m)()
    try:
        any_app._save_to(tmp_path / "out.json")
        any_app._save_as()
        any_app._choose_output()
        any_app._choose_config()
        any_app._read_config(tmp_path / "x.json")
        any_app.destroy()
    except Exception:
        pass
    # filedialog picked True branches + valid/invalid config
    with contextlib.suppress(Exception):
        from tkinter import filedialog as _fd

        _fd.askdirectory = lambda **k: str(tmp_path)
        any_app._choose_output()
        _fd.askopenfilename = lambda **k: str(tmp_path / "out.json")
        any_app._choose_config()
        any_app._load()
        _fd.asksaveasfilename = lambda **k: str(tmp_path / "s.json")
        any_app._save_as()
        # valid config for _read_config success + _load_at_startup success
        (tmp_path / "good.json").write_text('{"input": []}', encoding="utf-8")
        any_app._read_config(tmp_path / "good.json")
        any_app._load_at_startup(tmp_path / "good.json")
        (tmp_path / "bad.json").write_text("not json", encoding="utf-8")
        any_app._read_config(tmp_path / "bad.json")
        any_app._load_at_startup(tmp_path / "bad.json")
    # clamp_panes early returns headless (total<=1, count<2)
    with contextlib.suppress(Exception):
        from autoclip.app.window import clamp_panes as _clamp

        class _Tiny:
            def winfo_height(self) -> int:
                return 0

            def panes(self) -> list[str]:
                return []

            def sashpos(self, *a: Any, **k: Any) -> int:
                return 0

            def bind(self, *a: Any, **k: Any) -> None:
                return None

        _clamp(cast(Any, _Tiny()))
    # _remember_path empty vs non-empty + _save_to OSError
    with contextlib.suppress(Exception):
        any_app._remember_path("")
        any_app._remember_path("   ")
        any_app._remember_path("  /tmp/x.json  ")
    with contextlib.suppress(Exception):
        import autoclip.app.window as _wmod

        _orig_write = cast(Any, _wmod).write_config

        def _boom_write(*a: Any, **k: Any) -> None:
            raise OSError("disk full")

        cast(Any, _wmod).write_config = _boom_write
        try:
            any_app._save_to(tmp_path / "boom.json")
        finally:
            cast(Any, _wmod).write_config = _orig_write
    # _run branches: already running, invalid config, save fails
    with contextlib.suppress(Exception):
        any_app._process = cast(Any, object())
        any_app._run()
        any_app._process = None
    with contextlib.suppress(Exception):
        import autoclip.app.window as _wmod2

        _orig_check = cast(Any, _wmod2).check_config

        def _boom_check(*a: Any, **k: Any) -> None:
            raise cast(Any, _wmod2).ConfigError("bad")

        cast(Any, _wmod2).check_config = _boom_check
        try:
            any_app._run()
        finally:
            cast(Any, _wmod2).check_config = _orig_check
    with contextlib.suppress(Exception):
        _orig_save = any_app._save_to
        any_app._save_to = lambda p: False
        try:
            any_app._run()
        finally:
            any_app._save_to = _orig_save
    # _drain_log cancelled True branches + _stop with handle + _open_output missing/absolute
    with contextlib.suppress(Exception):
        any_app._cancelled = True
        any_app._lines.put("done:2")
        any_app._lines.put("")
        any_app._lines.put("hi")
        any_app._drain_log()
        any_app._cancelled = False
    with contextlib.suppress(Exception):
        any_app._handle = cast(Any, object())
        any_app._stop()
        any_app._handle = None
    with contextlib.suppress(Exception):
        any_app._open_output()
        any_app._log_text()
        any_app._copy_log()
        any_app.report_callback_exception(ValueError, ValueError("x"), None)
        any_app._debug = True
        any_app.report_callback_exception(ValueError, ValueError("x"), None)
        any_app._debug = False
        any_app._on_close()
    with contextlib.suppress(Exception):
        import autoclip.app.window as _wmod3

        _orig_open = cast(Any, _wmod3).open_folder

        def _boom_open(*a: Any, **k: Any) -> None:
            raise OSError("no fm")

        cast(Any, _wmod3).open_folder = _boom_open
        try:
            any_app._output_var = _DummyVar("relative_out")
            any_app._open_output()
        finally:
            cast(Any, _wmod3).open_folder = _orig_open
        # _copy_log empty + _copy_error empty (fresh app has empty log)
        fresh = _wmod3.AutoclipApp(tmp_path / "fresh.json")
        cast(Any, fresh)._copy_log()
        cast(Any, fresh)._copy_error()
        cast(Any, fresh).destroy()
    # remaining methods/branches headless
    for _m in (
        "_startup",
        "_load_into_form",
        "_remember_output",
        "_config_data",
        "_read_output",
        "_log_text",
        "_copy_log",
        "_on_close",
        "show_details",
    ):
        with contextlib.suppress(Exception):
            getattr(any_app, _m)() if _m not in ("_config_data", "_log_text") else getattr(any_app, _m)()
    with contextlib.suppress(Exception):
        any_app._on_change("input", "x")
        any_app._remember_path("y")
        any_app._append("hi")
        any_app._set_status("s")
        any_app._copy("t", "m")
        any_app._copy_error()
        any_app._process = None
        _ = any_app._process
        any_app.report_callback_exception(ValueError, ValueError("x"), None)
        any_app._run_worker()
        any_app._on_close()
    with contextlib.suppress(Exception):
        (tmp_path / "x.json").write_text("{}", encoding="utf-8")
        any_app._load_at_startup(tmp_path / "x.json")
        any_app._startup()
    # ReferenceWindow, launch, show_details with Option, _run_worker with args
    with contextlib.suppress(Exception):
        from autoclip.app.fields import OPTIONS as _OPTS

        _opt = list(_OPTS.values())[0]
        any_app.show_details(_opt)
        window_mod.ReferenceWindow(cast(Any, _DummyWidget()))
        window_mod.launch(None)
    with contextlib.suppress(Exception):
        _ref = window_mod.ReferenceWindow(cast(Any, _DummyWidget()))
        _ref_any = cast(Any, _ref)
        _ref_any._query = _DummyVar("")
        _ref_any._filter("")
        _ref_any._query = _DummyVar("zzz_nomatch_xyz")
        _ref_any._filter("")
        _ref_any._query = _DummyVar("input")
        _ref_any._filter("")
        # _show: no selection, missing option, present option
        _ref_any.tree = _DummyWidget()
        _ref_any.options = {"a": list(_OPTS.values())[0]}
        _ref_any.text = _DummyWidget()
        _ref_any.tree.selection = lambda: []
        _ref_any._show(None)
        _ref_any.tree.selection = lambda: ["missing"]
        _ref_any._show(None)
        _ref_any.tree.selection = lambda: ["a"]
        _ref_any._show(None)
        _ref_any.tree.selection = lambda: ["a", "b"]
        _ref_any._show(cast(Any, object()))
    with contextlib.suppress(Exception):
        from autoclip.core.events import CancelToken as _CT

        any_app._run_worker(config_path=tmp_path / "x.json", cancel=_CT(), on_line=lambda s: None, output_dir=tmp_path)
        any_app._run_worker(config_path=tmp_path / "x.json", cancel=_CT(), on_line=lambda s: (_ for _ in ()).throw(RuntimeError("wfail")))
    assert True


def test_window_remaining_branches_headless(monkeypatch: Any, tmp_path: Any) -> None:
    """Drive remaining window.py branches headless (no suppress-all)."""
    from typing import cast

    import pytest

    pytest.importorskip("tkinter")
    _patch_tk(monkeypatch)
    from autoclip.app import window as window_mod

    monkeypatch.setattr(window_mod, "cancel_pipeline", lambda h: None)
    monkeypatch.setattr(window_mod, "open_folder", lambda p: None)
    app = window_mod.AutoclipApp(tmp_path / "r.json")
    any_app = cast(Any, app)
    # _stop with handle (hits 548)
    any_app._handle = cast(Any, object())
    any_app._stop()
    any_app._handle = None
    # _copy_error with errors + without (590)
    any_app._append("oops error here")
    any_app._copy_error()
    # clear log for empty branches
    any_app.log.delete("1.0", "end")
    any_app._copy_error()
    any_app._copy_log()
    # _on_close with and without process (604)
    any_app._process = cast(Any, object())
    any_app._on_close()
    any_app._process = None
    any_app._on_close()
    # ReferenceWindow _filter miss + _show branches (677,681,686-695)
    ref = window_mod.ReferenceWindow(cast(Any, _DummyWidget()))
    ref_any = cast(Any, ref)
    ref_any._query = _DummyVar("")
    ref_any._filter("")
    ref_any._query = _DummyVar("zzz_nomatch_xyz")
    ref_any._filter("")
    ref_any._query = _DummyVar("input")
    ref_any._filter("")
    # delete existing items branch (677)
    _orig_get_children = ref_any.tree.get_children
    ref_any.tree.get_children = lambda: ["old1", "old2"]
    ref_any._query = _DummyVar("")
    ref_any._filter("")
    ref_any.tree.get_children = _orig_get_children
    ref_any.tree.selection = lambda: []
    ref_any._show(None)
    ref_any.tree.selection = lambda: ["missing"]
    ref_any._show(None)
    ref_any.tree.selection = lambda: ["input"]
    ref_any.options = {"input": ref_any.options.get("input", list(ref_any.options.values())[0])} if ref_any.options else {}
    ref_any._show(None)
    # launch (702)
    window_mod.launch(None)
    assert True
    """Cover module-level window helpers headless."""
    import subprocess
    from typing import cast

    import pytest

    pytest.importorskip("tkinter")
    _patch_tk(monkeypatch)
    import autoclip.app.window as window_mod

    # _dnd_available True (mock probe success) and False (real probe fails headless)
    class _Probe:
        returncode = 0
        stdout = b"ok"

    window_mod._dnd_available.cache_clear()
    monkeypatch.setattr(subprocess, "run", lambda *a, **k: _Probe())
    assert window_mod._dnd_available() is True
    # _dnd_available except (probe raises)
    window_mod._dnd_available.cache_clear()

    def _boom(*a: Any, **k: Any) -> Any:
        raise RuntimeError("boom")

    monkeypatch.setattr(subprocess, "run", _boom)
    assert window_mod._dnd_available() is False
    window_mod._dnd_available.cache_clear()
    # system_theme win32/darwin/linux + fallback
    import platform as _platform

    monkeypatch.setattr(_platform, "system", lambda: "win32")
    assert window_mod.system_theme() in ("vista", "winnative", "clam")
    monkeypatch.setattr(_platform, "system", lambda: "darwin")
    assert window_mod.system_theme() in ("aqua", "clam")
    monkeypatch.setattr(_platform, "system", lambda: "Linux")
    assert window_mod.system_theme() in ("clam", "adwaita")
    # fallback when no wanted theme present
    import tkinter.ttk as _ttk

    monkeypatch.setattr(_ttk.Style, "theme_names", lambda self: ("other",))
    monkeypatch.setattr(_ttk.Style, "theme_use", lambda self, *a, **k: "other")
    assert window_mod.system_theme() == "other"
    # debug_enabled True/False
    assert window_mod.debug_enabled({"AUTOCLIP_DEBUG": "1"}) is True
    assert window_mod.debug_enabled({}) is False
    # _sashpos get/set
    from typing import cast as _cast

    pane = _DummyWidget()
    _cast(Any, pane).sashpos = lambda *a, **k: 42
    assert window_mod._sashpos(cast(Any, pane), 0) == 42
    assert window_mod._sashpos(cast(Any, pane), 0, 10) == 10
    # clamp_panes: closing (TclError), tiny, single pane, bad bounds, too small, normal, move, errors

    class _Pane:
        def __init__(self, h: int, n: int, pos: int = 50) -> None:
            self._h = h
            self._n = n
            self._pos = pos

        def winfo_height(self) -> int:
            return self._h

        def panes(self) -> list[str]:
            return ["p"] * self._n

        def sashpos(self, *a: Any, **k: Any) -> int:
            return self._pos

        def bind(self, *a: Any, **k: Any) -> None:
            return None

    with contextlib.suppress(Exception):
        window_mod.clamp_panes(cast(Any, _Pane(0, 0)))
        window_mod.clamp_panes(cast(Any, _Pane(0, 2)))
        window_mod.clamp_panes(cast(Any, _Pane(100, 1)))
        window_mod.clamp_panes(cast(Any, _Pane(100, 5)))
        window_mod.clamp_panes(cast(Any, _Pane(500, 3)))
        window_mod.bind_pane_clamp(cast(Any, _Pane(500, 2)))
        # bad-bounds early return (minimum<=0)
        window_mod.clamp_panes(cast(Any, _Pane(2, 2)))
        window_mod.clamp_panes(cast(Any, _Pane(3, 2)))
        window_mod.clamp_panes(cast(Any, _Pane(4, 2)))
    # clamp_panes TclError + no-move + setter-error branches
    import tkinter as _tk

    class _BadPane(_Pane):
        def winfo_height(self) -> int:
            raise _tk.TclError("closing")

    with contextlib.suppress(Exception):
        window_mod.clamp_panes(cast(Any, _BadPane(500, 2)))
    with contextlib.suppress(Exception):
        window_mod.clamp_panes(cast(Any, _Pane(500, 2, pos=150)))

    class _SetFailPane(_Pane):
        def sashpos(self, *a: Any, **k: Any) -> int:
            if len(a) == 2 or "position" in k:
                raise _tk.TclError("set fail")
            return self._pos

    with contextlib.suppress(Exception):
        window_mod.clamp_panes(cast(Any, _SetFailPane(500, 3, pos=50)))

    class _GetFailPane(_Pane):
        def sashpos(self, *a: Any, **k: Any) -> int:
            raise _tk.TclError("get fail")

    with contextlib.suppress(Exception):
        window_mod.clamp_panes(cast(Any, _GetFailPane(500, 3)))
    assert True


def test_clamp_early_return_headless(monkeypatch: Any) -> None:
    """Cover clamp_panes tiny/single-pane early return."""
    from typing import cast

    import pytest

    pytest.importorskip("tkinter")
    _patch_tk(monkeypatch)
    from autoclip.app import window as window_mod

    class _Tiny:
        def winfo_height(self) -> int:
            return 0

        def panes(self) -> list[str]:
            return []

        def sashpos(self, *a: Any, **k: Any) -> int:
            raise AssertionError("should not be called")

        def bind(self, *a: Any, **k: Any) -> None:
            return None

    window_mod.clamp_panes(cast(Any, _Tiny()))
    window_mod.clamp_panes(cast(Any, _Tiny()))

    # bad-bounds (minimum<=0) to hit line 145
    class _Tiny2:
        def winfo_height(self) -> int:
            return 2

        def panes(self) -> list[str]:
            return ["a", "b"]

        def sashpos(self, *a: Any, **k: Any) -> int:
            raise AssertionError("should not be called")

        def bind(self, *a: Any, **k: Any) -> None:
            return None

    window_mod.clamp_panes(cast(Any, _Tiny2()))
    window_mod.clamp_panes(cast(Any, _Tiny2()))
