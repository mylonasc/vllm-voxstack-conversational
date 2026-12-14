"""Exercise keyboard dispatch and rendering without a real daemon or terminal."""

from unittest.mock import Mock

import pytest

from factory.tui import app
from factory.tui.compose_client import StackService
from factory.tui.store import EngineRow, Store


@pytest.fixture
def console(monkeypatch, tmp_path):
    screen = Mock()
    screen.getmaxyx.return_value = (24, 80)
    for name in ("curs_set", "doupdate", "newwin"):
        monkeypatch.setattr(app.curses, name, Mock())
    monkeypatch.setattr(app.curses, "has_colors", lambda: False)
    store = Store(state_path=tmp_path / "desired.json")
    store.engines = [EngineRow(
        "kyutai-stt", "engines/kyutai-stt", 8022, False, "down", None, None,
        image_present=False,
    ), EngineRow(
        "pocket-tts", "engines/pocket-tts", 8016, True, "ok", True,
        "kyutai/pocket-tts", image_present=True,
    )]
    store.stack = [
        StackService("agent", "a", (), "running", "a-agent", "id-a"),
        StackService("agent", "b", (), "exited", "b-agent", "id-b"),
    ]
    return app.Tui(screen, store)


def test_config_reads_its_own_cursor(console):
    console._handle_key(ord("4"))
    console._handle_key(ord("j"))
    console._handle_key(ord("j"))
    console._handle_key(ord("\n"))
    assert console.popup.title == "LLM model"
    console._draw()
    console.popup_text = "gpt-4o-mini"
    console._handle_key(ord("\n"))
    assert console.store.selection.llm_model == "gpt-4o-mini"
    console._handle_key(ord("j"))
    console._handle_key(ord(" "))
    assert console.store.selection.stt_device == "cpu"


def test_harness_build_start_and_role_dispatch(console, monkeypatch):
    worker = Mock()
    monkeypatch.setattr(console, "_run_worker", worker)
    console._draw()
    console._handle_key(ord("s"))
    assert "Build and start kyutai-stt" in console.popup.title
    console._draw()
    console._handle_key(ord("y"))
    assert worker.call_args.args[1:] == (
        console.store.build_and_start_engine, "kyutai-stt", "auto", None,
    )
    console._handle_key(ord("2"))
    console._draw()
    console._handle_key(ord("s"))
    assert "already running" in console.store.last_message
    console._handle_key(ord("r"))
    assert console.popup.title == "restart pocket-tts?"
    console._handle_key(27)
    console._handle_key(ord("l"))
    assert worker.call_args.args[1:] == (console.store.engine_logs, "pocket-tts")


def test_stack_confirmation_preserves_exact_row(console, monkeypatch):
    worker = Mock()
    monkeypatch.setattr(console, "_run_worker", worker)
    selected = console.store.stack[1]
    console._handle_key(ord("3"))
    console._handle_key(ord("j"))
    console._draw()
    console._handle_key(ord("x"))
    assert console.popup.title == "stop b-agent?"
    console.store.stack.reverse()
    console._draw()
    console._handle_key(ord("y"))
    assert worker.call_args.args[1:] == (console.store.stack_op, selected, "stop")
    console._handle_key(ord("D"))
    assert "project b" in console.popup.title
    console._handle_key(ord("n"))


def test_qwen_tts_controls_select_exact_compose_container(console, monkeypatch):
    worker = Mock()
    monkeypatch.setattr(console, "_run_worker", worker)
    targets = [StackService("vllm-tts", project, (), "exited", f"{project}-qwen", project,
                            device="cuda") for project in ("a", "b")]
    console.store.engines.extend(console.store._compose_engines(targets))
    console._handle_key(ord("2"))
    console._handle_key(app.curses.KEY_NPAGE)
    console._draw()
    console.store.engines.reverse()
    console._handle_key(ord("\n"))
    assert console.popup.title == "Qwen3-TTS"
    details = " ".join(console.popup.lines)
    assert "b/vllm-tts / b-qwen" in details and "vllm-omni | Device: cuda" in details
    console._handle_key(27)
    console._handle_key(ord("s"))
    assert worker.call_args.args[1:] == (console.store.stack_op, targets[1], "up")
    console._handle_key(ord("x"))
    assert console.popup.title == "stop b-qwen?"
    console._handle_key(ord("y"))
    assert worker.call_args.args[1:] == (console.store.stack_op, targets[1], "stop")
    console._handle_key(ord("l"))
    assert worker.call_args.args[1:] == (console.store.stack_logs, targets[1])


def test_help_opens_from_each_tab_and_can_scroll(console):
    for tab in "1234":
        console._handle_key(ord(tab))
        console._handle_key(ord("h" if tab == "1" else "?"))
        assert console.popup.title == "VoxStack Help"
        text = " ".join(console.popup.lines)
        assert all(token in text for token in ("Docker Compose", "OPENAI_API_KEY", "voxstack-tui"))
        console._handle_key(app.curses.KEY_NPAGE)
        console._draw()
        assert console.popup.scroll > 0
        console._handle_key(ord("q"))
        assert console.popup is None and console.tab == int(tab) - 1


def test_config_disable_and_review_before_apply(console, monkeypatch):
    worker = Mock()
    monkeypatch.setattr(console, "_run_worker", worker)
    console._handle_key(ord("4"))
    console._handle_key(ord("\n"))
    console.popup_cursor = len(console.popup.options) - 1
    assert console.popup.options[-1] == "(disabled)"
    console._handle_key(ord("\n"))
    assert console.store.selection.stt_id is None
    console.cursor[3] = 9
    console._handle_key(ord("\n"))
    assert console.popup.title == "Apply deployment?"
    assert "TTS (cuda)" in " ".join(console.popup.lines)
    console._draw()
    worker.assert_not_called()
    console._handle_key(ord("n"))
    assert console.popup is None
    console._handle_key(ord("\n"))
    console._handle_key(ord("y"))
    assert worker.call_args.args[1] == console.store.apply_configuration
    assert set(worker.call_args.args[2].expected) == {"qwen3-tts"}
    console.store.set_device("tts", "cpu")
    console._handle_key(ord("\n"))
    assert console.popup.title == "Invalid deployment"


def test_action_error_visible_in_popup(console):
    def fail():
        return {"ok": False, "error": "container name already in use"}

    console._run_worker("start", fail)
    console.worker.join(timeout=1)
    assert console.refresh_event.is_set()
    console._show_result()
    assert console.popup.title == "start failed"
    assert console.popup.lines == ["container name already in use"]
    console._draw()
    console._handle_key(ord("q"))
    assert console.popup is None


def test_config_model_picker_save_plan_and_export(console, monkeypatch, tmp_path):
    worker = Mock()
    monkeypatch.setattr(console, "_run_worker", worker)
    console._handle_key(ord("4"))
    console._handle_key(ord("\n"))
    assert console.popup.options
    console._draw()
    console._handle_key(ord("j"))
    console._handle_key(ord("k"))
    model = console.popup.options[0]
    console._handle_key(ord("\n"))
    assert console.store.selection.stt_id == model
    console._handle_key(ord("j"))
    console._handle_key(ord("\n"))
    assert console.popup.title == "TTS model"
    console._handle_key(27)
    console.cursor[3] = 6
    console._handle_key(ord("\n"))
    assert worker.call_args.args[1] == console.store.save_selection
    console.cursor[3] = 7
    console._handle_key(ord("\n"))
    assert console.popup.title == "plan preview"
    console._handle_key(27)
    console.cursor[3] = 8
    console.store.set_slot("stt", "kyutai/stt-1b-en_fr-trfs")
    console.store.set_device("stt", "cpu")
    console._handle_key(ord("\n"))
    console._handle_key(app.curses.KEY_BACKSPACE)
    console._handle_key(ord("x"))
    assert console.popup_text.endswith("x")
    override = tmp_path / "override.yaml"
    console.popup_text = str(override)
    console._handle_key(ord("\n"))
    assert "kyutai-stt:" in override.read_text()


def test_engine_configuration_and_controls(console, monkeypatch):
    worker = Mock()
    monkeypatch.setattr(console, "_run_worker", worker)
    console._handle_key(ord("d"))
    assert console.store.engines[0].pending_device == "cpu"
    console._handle_key(ord("m"))
    console._handle_key(ord("j"))
    expected = console.popup.options[1]
    console._handle_key(ord("\n"))
    assert console.store.engines[0].pending_model == expected
    console._handle_key(ord("b"))
    console._handle_key(ord("y"))
    assert worker.call_args.args[1:] == (console.store.build_engine, "kyutai-stt")
    console._handle_key(ord("o"))
    assert "no build log" in console.popup.lines[0]
    console._handle_key(27)
    console.store.engines[0].image_present = True
    console._handle_key(ord("s"))
    assert worker.call_args.args[1:] == (
        console.store.start_engine, "kyutai-stt", "cpu", expected,
    )
    console._handle_key(ord("x"))
    console._handle_key(ord("y"))
    assert worker.call_args.args[1:] == (console.store.stop_engine, "kyutai-stt")
    console._handle_key(ord("w"))
    worker.call_args.args[1]()
    assert "ready:" in console.store.last_message


def test_missing_stack_service_requires_confirmation(console, monkeypatch):
    worker = Mock()
    monkeypatch.setattr(console, "_run_worker", worker)
    missing = StackService("agent", "b", ())
    console.store.stack = [missing]
    console._handle_key(ord("3"))
    console._handle_key(ord("u"))
    worker.assert_not_called()
    assert "b/agent" in console.popup.title
    console._handle_key(ord("y"))
    assert worker.call_args.args[1:] == (console.store.stack_op, missing, "up")
    console._handle_key(ord("l"))
    assert worker.call_args.args[1:] == (console.store.stack_logs, missing)


def test_lifecycle_renders_while_refresh_is_blocked(console, monkeypatch):
    import threading

    started, unblock = threading.Event(), threading.Event()

    def refresh(lock):
        started.set()
        unblock.wait(timeout=2)

    def key():
        assert started.wait(timeout=1)
        assert not unblock.is_set()
        return ord("q")

    monkeypatch.setattr(console.store, "refresh", refresh)
    console.stdscr.getch.side_effect = key
    try:
        console.run()
        assert console.stop_event.is_set()
        console.stdscr.noutrefresh.assert_called()
    finally:
        unblock.set()
        console.refresher.join(timeout=2)


def test_log_view_navigation_and_small_terminal(console):
    console._open_logs("logs", "\n".join(map(str, range(100))))
    console._handle_key(app.curses.KEY_NPAGE)
    console._handle_key(app.curses.KEY_DOWN)
    console._handle_key(app.curses.KEY_UP)
    assert console.popup.scroll == 20
    console._draw()
    console._handle_key(app.curses.KEY_PPAGE)
    assert console.popup.scroll == 0
    console.stdscr.getmaxyx.return_value = (6, 20)
    console._draw()
    console.stdscr.refresh.assert_called()


def test_main_terminal_checks_and_wiring(monkeypatch, tmp_path, capsys):
    monkeypatch.setattr(app.sys.stdin, "isatty", lambda: False)
    assert app.main([]) == 2
    assert "interactive terminal" in capsys.readouterr().err
    for stream in (app.sys.stdin, app.sys.stdout):
        monkeypatch.setattr(stream, "isatty", lambda: True)
    tui = Mock()
    monkeypatch.setattr(app, "Tui", tui)
    monkeypatch.setattr(app.curses, "wrapper", lambda callback: callback("screen"))
    assert app.main(["--state-path", str(tmp_path / "state.json"), "--refresh", "3"]) == 0
    assert tui.call_args.args[0] == "screen"
    assert tui.call_args.args[-1] == 3
    tui.return_value.run.assert_called_once()
