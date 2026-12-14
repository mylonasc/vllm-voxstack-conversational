"""VoxStack service console (curses TUI).

Four tabs over the existing control planes (no new protocols):

* **STT / TTS** — Compose engines and standalone harnesses, split by role.
* **Stack** — Compose services from this checkout: state/health,
  start/stop/restart, project teardown, and logs.
* **Config** — STT/TTS/LLM selection + devices, saved to the
  desired-state file; preview/apply a managed deployment or export an override.

Long operations run in worker threads; a refresher thread rebuilds the
snapshot every few seconds. Docker discovery failures appear in the
console; launching without an interactive terminal returns 2.
"""

from __future__ import annotations

import argparse
import curses
import sys
import textwrap
import threading
import time
from contextlib import suppress
from dataclasses import dataclass
from pathlib import Path
from queue import Empty, SimpleQueue

from ..services.docker import DockerServiceManager
from .store import EngineRow, Store

HELP = """GETTING STARTED
From the VoxStack checkout, run: python3 -m factory tui
Use an interactive terminal with curses, a running Docker daemon you can access, and Docker Compose 2.24.4+.
CUDA models need an NVIDIA driver, NVIDIA Container Toolkit and free VRAM. CPU-capable harnesses don't need CUDA. Allow disk space and time for first-run image and weight downloads; gated models also need HF_TOKEN and accepted terms.

DEPLOY A GATEWAY STACK
Press 4 for Config. Pick a model and device for each speech slot, or choose (disabled) for one slot. For example: Kyutai STT / cpu + Qwen3-TTS 0.6B / cuda. Save stores your choices; it does not start anything.
Preview the deployment, then select Apply deployment and confirm with y. This starts the gateway and selected engines in voxstack-tui. The gateway is at http://127.0.0.1:8100. Existing Compose project names and volumes stay intact.
For the voice agent, set OPENAI_API_KEY in deploy/.env (restart the TUI if exporting it in the shell), choose an LLM model in Config, and deploy both speech slots. In Stack, select the voxstack-tui Voice agent and press u. Open http://127.0.0.1:8103.

MONITOR AND CONTROL
1 STT / 2 TTS: see runtime and device, container state, model readiness, and gateway binding separately. Enter shows details and the exact target. s starts, x stops, r restarts, l opens logs. These actions affect only the selected container for existing Compose rows.
Standalone harness only: d chooses the start device, m the model, b builds, o shows the build log, w waits for readiness. A standalone start doesn't wire the harness to the gateway; use Config for that.
3 Stack: u starts or creates the selected service, x stops, r restarts, l shows logs. D removes the selected project's containers but keeps its volumes. To apply a changed recipe, use D on voxstack-tui first.

IF SOMETHING DOESN'T START
Check logs with l. Confirm Docker access with docker info and docker compose version. Check that port 8100 is free and that CUDA has enough free VRAM; do not start a competing engine while one is loading. For the agent also check port 8103 and its LLM credentials.
If the gateway is stopped, unreachable, or the target is ambiguous, binding may show ?. A started container isn't necessarily serving a model yet. Config can export an override for manual Compose use.

KEYS
1-4 or Tab switch tabs; arrows or j/k move; Page Up/Down scroll; R refresh; ?/h help; q quit. In this guide, q or Esc closes Help."""

SERVICE_NAMES = {"vllm": "Voxtral STT", "vllm-tts": "Qwen3-TTS", "api": "Gateway",
                 "admin": "Admin", "agent": "Voice agent"}


# -- small reusable popup results --------------------------------------
@dataclass
class _PopupResult:
    kind: str  # "pick" | "text" | "confirm" | "logs" | "review"
    title: str
    options: list[str] | None = None
    selected: int = 0
    text: str = ""
    lines: list[str] | None = None
    scroll: int = 0


class Tui:
    """Curses frontend; all docker work goes through :class:`Store`."""

    def __init__(self, stdscr, store: Store, refresh_secs: float = 5.0) -> None:
        self.stdscr = stdscr
        self.store = store
        self.refresh_secs = max(1.0, refresh_secs)
        self.lock = threading.RLock()
        self.tab = 0
        self.tabs = ("STT", "TTS", "Stack", "Config")
        self.cursor = [0, 0, 0, 0]
        self.scroll = [0, 0, 0, 0]
        self.stack_selection: tuple[str, str, str | None] | None = None
        self.engine_selection: list[tuple | None] = [None, None]
        self.popup: _PopupResult | None = None
        self.popup_cursor = 0
        self.popup_text = ""
        self.worker: threading.Thread | None = None
        self.worker_label = ""
        self.stop_event = threading.Event()
        self.refresh_event = threading.Event()
        self.results: SimpleQueue[tuple[str, object]] = SimpleQueue()
        self.refresher = threading.Thread(target=self._refresh_loop, daemon=True)
        curses.curs_set(0)
        self.stdscr.nodelay(True)
        self.stdscr.keypad(True)
        if curses.has_colors():
            curses.start_color()
            curses.use_default_colors()
            curses.init_pair(1, curses.COLOR_GREEN, -1)
            curses.init_pair(2, curses.COLOR_RED, -1)
            curses.init_pair(3, curses.COLOR_YELLOW, -1)
            curses.init_pair(4, curses.COLOR_CYAN, -1)

    # -- colors ---------------------------------------------------------
    def _color(self, name: str) -> int:
        if not curses.has_colors():
            return curses.A_NORMAL
        return {
            "green": curses.color_pair(1),
            "red": curses.color_pair(2),
            "yellow": curses.color_pair(3),
            "cyan": curses.color_pair(4),
        }.get(name, curses.A_NORMAL)

    # -- background work ------------------------------------------------
    def _refresh_loop(self) -> None:
        while not self.stop_event.is_set():
            self.refresh_event.clear()
            self.store.refresh(self.lock)
            self.refresh_event.wait(self.refresh_secs)

    def _run_worker(self, label: str, func, *args):  # type: ignore[no-untyped-def]
        if self.worker is not None and self.worker.is_alive():
            with self.lock:
                self.store.note("busy: wait for the running action")
            return

        def _target() -> None:
            try:
                result = func(*args)
                self.results.put((label, result))
            except Exception as exc:
                self.results.put((label, {"ok": False, "error": str(exc)}))
            finally:
                self.refresh_event.set()

        self.worker_label = label
        self.worker = threading.Thread(target=_target, daemon=True)
        self.worker.start()

    def _busy(self) -> bool:
        return self.worker is not None and self.worker.is_alive()

    # -- main loop ------------------------------------------------------
    def run(self) -> None:
        self.refresher.start()
        try:
            while True:
                with self.lock:
                    self._show_result()
                    self._draw()
                    key = self.stdscr.getch()
                    if key != -1 and self._handle_key(key):
                        break
                if key == -1:
                    time.sleep(0.05)
        finally:
            self.stop_event.set()
            self.refresh_event.set()

    def _show_result(self) -> None:
        if self.popup is not None:
            return
        try:
            label, result = self.results.get_nowait()
        except Empty:
            return
        if isinstance(result, str):
            self._open_logs(label, result)
        elif isinstance(result, dict) and not result.get("ok"):
            self._open_logs(f"{label} failed", str(result.get("error") or result.get("errors")))

    def _handle_key(self, key: int) -> bool:
        """Return True to quit."""
        if self.popup is not None:
            return self._popup_key(key)
        if key in (ord("?"), ord("h")):
            self._open_logs("VoxStack Help", HELP, wrap=True)
            return False
        if key in (ord("q"), 27):
            return True
        if key in (ord("1"), ord("2"), ord("3"), ord("4")):
            self.tab = key - ord("1")
            return False
        if key == ord("\t"):
            self.tab = (self.tab + 1) % len(self.tabs)
            return False
        if key in (curses.KEY_UP, ord("k")):
            self._move(-1)
            return False
        if key in (curses.KEY_DOWN, ord("j")):
            self._move(1)
            return False
        if key in (curses.KEY_PPAGE,):
            self._move(-10)
            return False
        if key in (curses.KEY_NPAGE,):
            self._move(10)
            return False
        if key == ord("R"):
            self.refresh_event.set()
            return False
        if self.tab in (0, 1):
            self._engines_key(key)
        elif self.tab == 2:
            self._stack_key(key)
        else:
            self._config_key(key)
        return False

    def _rows(self) -> list:
        if self.tab == 0:
            return self.store.engines_for("stt")
        if self.tab == 1:
            return self.store.engines_for("tts")
        if self.tab == 2:
            return self.store.stack
        return self._config_rows()

    def _move(self, delta: int) -> None:
        rows = self._rows()
        if not rows:
            return
        cur = self._engine_index(rows) if self.tab < 2 else self.cursor[self.tab]
        cur = max(0, min(len(rows) - 1, cur + delta))
        self.cursor[self.tab] = cur
        if self.tab < 2:
            self.engine_selection[self.tab] = rows[cur].key
        elif self.tab == 2:
            row = self.store.stack[cur]
            self.stack_selection = (row.project, row.service, row.container)

    # -- tab actions ----------------------------------------------------
    def _engine_index(self, rows: list[EngineRow]) -> int:
        key = self.engine_selection[self.tab]
        fallback = min(self.cursor[self.tab], max(0, len(rows) - 1))
        return next((i for i, row in enumerate(rows) if row.key == key), fallback)

    def _current_engine(self) -> EngineRow | None:
        rows = self._rows()
        return rows[self._engine_index(rows)] if rows else None

    def _current_stack(self):  # type: ignore[no-untyped-def]
        rows = self.store.stack
        if not rows:
            return None
        return rows[max(0, min(self.cursor[self.tab], len(rows) - 1))]

    def _engines_key(self, key: int) -> None:
        row = self._current_engine()
        if row is None:
            return
        if key in (ord("\n"), curses.KEY_ENTER):
            self._open_logs(self._engine_name(row), self._engine_details(row), wrap=True)
            return
        if target := row.compose_row:
            if key == ord("s"):
                if not target.container_id:
                    self.store.note("No container yet; choose and apply a model in Config")
                elif not row.running:
                    self._run_worker(f"start {target.target}", self.store.stack_op, target, "up")
            elif key in (ord("x"), ord("r")) and target.container_id:
                self._confirm_stack_op(target, "stop" if key == ord("x") else "restart")
            elif key == ord("l"):
                self._run_worker(f"logs {target.target}", self.store.stack_logs, target)
            return
        if key == ord("d") and row is not None:
            order = ("auto", "cpu", "cuda")
            nxt = order[(order.index(row.pending_device) + 1) % len(order)] \
                if row.pending_device in order else "auto"
            row.pending_device = nxt
            with self.lock:
                self.store.note(f"{row.family} start device -> {nxt}")
        elif key == ord("m") and row is not None:
            variants = self.store.variants(row.family)
            if variants:
                self._open_pick(f"model for {row.family}", variants,
                                lambda i: self._set_pending_model(row, variants[i]))
            else:
                with self.lock:
                    self.store.note(f"no catalog models for {row.family}")
        elif key == ord("s") and row is not None:
            fam, dev, mid = row.family, row.pending_device, row.pending_model
            if row.running:
                self.store.note(f"{fam} already running; use r to restart")
            elif row.image_present is False:
                self._open_confirm(
                    f"Build and start {fam}? (may take minutes)",
                    lambda: self._run_worker(f"build and start {fam}",
                                             self.store.build_and_start_engine, fam, dev, mid))
            else:
                self._run_worker(f"start {fam}", self.store.start_engine, fam, dev, mid)
        elif key == ord("b") and row is not None:
            fam = row.family
            self._open_confirm(f"build {fam} image? (minutes)",
                               lambda: self._run_worker(
                                   f"build {fam}", self.store.build_engine, fam))
        elif key == ord("o") and row is not None:
            text = self.store.build_logs.get(row.family, "")
            self._open_logs(f"build {row.family}",
                            text if text else "(no build log yet — press b)")
        elif key == ord("r") and row is not None:
            fam = row.family
            self._open_confirm(f"restart {fam}?",
                               lambda: self._run_worker(
                                   f"restart {fam}", self.store.restart_engine,
                                   fam, row.pending_device, row.pending_model))
        elif key == ord("x") and row is not None:
            fam = row.family
            self._open_confirm(f"stop {fam}?", lambda: self._run_worker(
                f"stop {fam}", self.store.stop_engine, fam))
        elif key == ord("l") and row is not None:
            self._run_worker(f"logs {row.family}", self.store.engine_logs, row.family)
        elif key == ord("w") and row is not None:
            fam = row.family
            self._run_worker(f"wait {fam} ready",
                             lambda: self._wait_and_note(fam))

    def _set_pending_model(self, row, model_id: str) -> None:  # type: ignore[no-untyped-def]
        with self.lock:
            for current in self.store.engines:
                if current.key == row.key:
                    current.pending_model = model_id
            self.store.note(f"{row.family} start model -> {model_id}")

    def _wait_and_note(self, family: str) -> None:
        ok = self.store.wait_engine_ready(family, timeout=300.0)
        with self.lock:
            self.store.note(f"{family} ready: {'yes' if ok else 'timeout'}")

    def _stack_key(self, key: int) -> None:
        row = self._current_stack()
        if row is None:
            return
        if key == ord("u"):
            def start() -> None:
                self._run_worker(f"up {row.target}", self.store.stack_op, row, "up")

            if row.container_id:
                start()
            else:
                self._open_confirm(f"Create {row.target} and dependencies?", start)
        elif key in (ord("x"), ord("r")) and row.container_id:
            self._confirm_stack_op(row, "stop" if key == ord("x") else "restart")
        elif key == ord("D"):
            self._open_confirm(f"Remove containers for project {row.project}?",
                               lambda: self._run_worker("down", self.store.stack_down, row))
        elif key == ord("l"):
            self._run_worker(f"logs {row.target}", self.store.stack_logs, row)

    def _confirm_stack_op(self, row, op: str) -> None:
        self._open_confirm(f"{op} {row.container}?", lambda: self._run_worker(
            f"{op} {row.target}", self.store.stack_op, row, op))

    # -- config tab -----------------------------------------------------
    def _config_rows(self) -> list[tuple[str, str]]:
        sel = self.store.selection
        return [
            ("stt model", sel.stt_id or "(none)"),
            ("tts model", sel.tts_id or "(none)"),
            ("llm model", sel.llm_model),
            ("stt device", sel.stt_device),
            ("tts device", sel.tts_device),
            ("state file", str(self.store.state_path)),
            ("-- save selection --", ""),
            ("-- plan preview --", ""),
            ("-- write compose override --", ""),
            ("-- apply deployment --", ""),
        ]

    def _config_key(self, key: int) -> None:
        idx = self.cursor[3]
        sel = self.store.selection
        if key in (ord(" "), ord("\n"), curses.KEY_ENTER):
            if idx in (0, 1):
                role = ("stt", "tts")[idx]
                models = self.store.role_models(role)
                self._open_pick(f"{role.upper()} model", [*models, "(disabled)"],
                                lambda i: self._apply_set_slot(role, models[i] if i < len(models) else None))
            elif idx == 2:
                self._open_text("LLM model", sel.llm_model,
                                lambda v: self.store.set_llm(v))
            elif idx == 3:
                self._cycle_device("stt")
            elif idx == 4:
                self._cycle_device("tts")
            elif idx == 6:
                self._run_worker("save", self.store.save_selection)
            elif idx in (7, 9):
                try:
                    deployment = self.store.prepare_deployment()
                except ValueError as exc:
                    self._open_logs("Invalid deployment", str(exc), wrap=True)
                    return
                text = "\n".join(self.store.deployment_preview(deployment))
                self._open_logs("plan preview" if idx == 7 else "Apply deployment?", text, wrap=True)
                if idx == 9:
                    self.popup.kind = "review"
                    self._popup_on_yes = lambda: self._run_worker(
                        "apply deployment", self.store.apply_configuration, deployment)
            elif idx == 8:
                self._open_text("override path", "compose.factory.yaml",
                                lambda v: self._write_override_and_note(v))

    def _apply_set_slot(self, slot: str, model_id: str | None) -> None:
        with self.lock:
            result = self.store.set_slot(slot, model_id)
            if not result.get("ok"):
                self.store.note(str(result.get("error")))

    def _cycle_device(self, role: str) -> None:
        order = ("auto", "cpu", "cuda")
        sel = self.store.selection
        cur = sel.stt_device if role == "stt" else sel.tts_device
        nxt = order[(order.index(cur) + 1) % len(order)] if cur in order else "auto"
        with self.lock:
            self.store.set_device(role, nxt)
            self.store.note(f"{role} device -> {nxt}")

    def _write_override_and_note(self, path: str) -> None:
        with self.lock:
            result = self.store.write_override(path or "compose.factory.yaml")
            if not result.get("ok"):
                self.store.note(str(result.get("error") or result.get("errors")))

    # -- popups ---------------------------------------------------------
    def _open_pick(self, title: str, options: list[str], on_pick) -> None:  # type: ignore[no-untyped-def]
        self.popup = _PopupResult(kind="pick", title=title, options=options)
        self.popup_cursor = 0
        self._popup_on_pick = on_pick

    def _open_text(self, title: str, initial: str, on_done) -> None:  # type: ignore[no-untyped-def]
        self.popup = _PopupResult(kind="text", title=title)
        self.popup_text = initial
        self._popup_on_text = on_done

    def _open_confirm(self, title: str, on_yes) -> None:  # type: ignore[no-untyped-def]
        self.popup = _PopupResult(kind="confirm", title=title)
        self._popup_on_yes = on_yes

    def _open_logs(self, title: str, text: str, *, wrap: bool = False) -> None:
        width = min(self.stdscr.getmaxyx()[1] - 7, 113)
        lines = str(text or "(empty)").splitlines()
        if wrap and width > 0:
            lines = [part for line in lines for part in textwrap.wrap(line, width) or [""]]
        self.popup = _PopupResult(kind="logs", title=title,
                                  lines=lines)

    def _popup_key(self, key: int) -> bool:
        popup = self.popup
        assert popup is not None
        if key == 27:  # Esc closes any popup
            self.popup = None
            return False
        if popup.kind == "pick":
            options = popup.options or []
            if key in (curses.KEY_UP, ord("k")):
                self.popup_cursor = max(0, self.popup_cursor - 1)
            elif key in (curses.KEY_DOWN, ord("j")):
                self.popup_cursor = min(len(options) - 1, self.popup_cursor + 1)
            elif key in (ord("\n"), curses.KEY_ENTER):
                callback = getattr(self, "_popup_on_pick", None)
                self.popup = None
                if callback is not None and options:
                    callback(self.popup_cursor)
        elif popup.kind == "text":
            if key in (ord("\n"), curses.KEY_ENTER):
                callback = getattr(self, "_popup_on_text", None)
                text = self.popup_text
                self.popup = None
                if callback is not None:
                    callback(text)
            elif key in (curses.KEY_BACKSPACE, 127, 8):
                self.popup_text = self.popup_text[:-1]
            elif 32 <= key <= 126:
                self.popup_text += chr(key)
        elif popup.kind == "confirm":
            if key in (ord("y"), ord("Y")):
                callback = getattr(self, "_popup_on_yes", None)
                self.popup = None
                if callback is not None:
                    callback()
            elif key in (ord("n"), ord("N")):
                self.popup = None
        elif popup.kind in ("logs", "review"):
            lines = popup.lines or []
            if key in (curses.KEY_UP, ord("k")):
                popup.scroll = max(0, popup.scroll - 1)
            elif key in (curses.KEY_DOWN, ord("j")):
                popup.scroll = min(max(0, len(lines) - 1), popup.scroll + 1)
            elif key == curses.KEY_PPAGE:
                popup.scroll = max(0, popup.scroll - 20)
            elif key == curses.KEY_NPAGE:
                popup.scroll = min(max(0, len(lines) - 1), popup.scroll + 20)
            elif key == ord("q") or (popup.kind == "review" and key in (ord("n"), ord("N"))):
                self.popup = None
            elif popup.kind == "review" and key in (ord("y"), ord("Y")):
                self.popup = None
                self._popup_on_yes()
        return False

    # -- drawing --------------------------------------------------------
    def _draw(self) -> None:
        self.stdscr.erase()
        height, width = self.stdscr.getmaxyx()
        if height < 10 or width < 60:
            with suppress(curses.error):
                self.stdscr.addstr(0, 0, "terminal too small (need 60x10)"[:width - 1])
            self.stdscr.refresh()
            return
        self._draw_header(width)
        self._draw_tabs(width)
        if self.tab in (0, 1):
            self._draw_engines(height, width,
                               self.store.engines_for("stt" if self.tab == 0 else "tts"))
        elif self.tab == 2:
            self._draw_stack(height, width)
        else:
            self._draw_config(height, width)
        self._draw_status(height, width)
        self._draw_footer(height, width)
        self.stdscr.noutrefresh()
        if self.popup is not None:
            self._draw_popup(height, width)
        curses.doupdate()

    def _draw_header(self, width: int) -> None:
        gpu = self.store.gpu.text
        running = sum(1 for r in self.store.engines if r.running)
        stack_up = sum(1 for r in self.store.stack
                       if getattr(r, "state", "") == "running")
        stack = "unknown" if self.store.stack_error else f"{stack_up}/{len(self.store.stack)}"
        title = (f" voxstack console | engines {running}/{len(self.store.engines)} "
                 f"| stack {stack} | {gpu}")
        if self._busy():
            title += f" | …{self.worker_label}"
        self.stdscr.addstr(0, 0, title[: max(0, width - 1)], self._color("cyan"))

    def _draw_tabs(self, width: int) -> None:
        parts = []
        for index, name in enumerate(self.tabs):
            marker = f"[{index + 1} {name}]" if index == self.tab else f" {index + 1} {name} "
            parts.append(marker)
        self.stdscr.addstr(1, 0, " ".join(parts)[: max(0, width - 1)], curses.A_BOLD)

    def _table(self, top: int, height: int, width: int,
               headers: list[str], rows: list[list[tuple[str, str]]], *,
               shrink_first: tuple[int, ...] = ()) -> None:
        """Draw rows of (text, color) cells; honors cursor + scroll."""
        col_widths = [len(h) for h in headers]
        for cells in rows:
            for i, (text, _c) in enumerate(cells):
                if i < len(col_widths):
                    col_widths[i] = max(col_widths[i], min(len(text), 48))
        budget = width - 1 - 3 * (len(headers) - 1)
        for index in shrink_first:
            col_widths[index] = max(len(headers[index]), col_widths[index] - max(0, sum(col_widths) - budget))
        while sum(col_widths) > budget:
            index = max(range(len(col_widths) - 1), key=col_widths.__getitem__)
            if col_widths[index] <= 6:
                index = col_widths.index(max(col_widths))
            col_widths[index] -= 1
        header_line = " | ".join(h[:col_widths[i]].ljust(col_widths[i])
                                 for i, h in enumerate(headers))[: max(0, width - 1)]
        self.stdscr.addstr(top, 0, header_line, curses.A_UNDERLINE)
        per_page = max(1, height - top - 4)
        cur = self.cursor[self.tab] = min(self.cursor[self.tab], max(0, len(rows) - 1))
        if cur < self.scroll[self.tab]:
            self.scroll[self.tab] = cur
        if cur >= self.scroll[self.tab] + per_page:
            self.scroll[self.tab] = cur - per_page + 1
        start = self.scroll[self.tab]
        for offset, cells in enumerate(rows[start: start + per_page]):
            line = " | ".join(text[: col_widths[i]].ljust(col_widths[i])
                              for i, (text, _c) in enumerate(cells))[: max(0, width - 1)]
            attr = curses.A_REVERSE if start + offset == cur else curses.A_NORMAL
            with suppress(curses.error):
                self.stdscr.addstr(top + 1 + offset, 0, line, attr)
            if start + offset == cur:
                for i, (_text, color) in enumerate(cells):
                    x = sum(col_widths[:i]) + 3 * i
                    cell = _text[: col_widths[i]]
                    with suppress(curses.error):
                        self.stdscr.addstr(top + 1 + offset, x, cell,
                                           attr | self._color(color))

    @staticmethod
    def _engine_name(row: EngineRow) -> str:
        return SERVICE_NAMES.get(row.compose_row.service, row.family) if row.compose_row else row.family

    @staticmethod
    def _engine_details(row: EngineRow) -> str:
        target = row.compose_row
        state = target.state if target else "running" if row.running else "down"
        return "\n".join([
            f"Target: {target.target} / {target.container or '(not created)'}" if target else
            f"Target: standalone voxstack-{row.family} (port {row.port or '-'})",
            f"Runtime: {row.runtime} | Device: {row.device or 'unknown'}",
            f"Container: {state} ({row.health})",
            f"Model ready: {row.ready if row.ready is not None else 'unknown'}",
            f"Gateway binding: {row.binding}",
            f"Observed model: {row.model or 'unknown'}",
            f"Configured model: {row.configured_model or 'unknown'}",
            f"Image: {row.image or 'unknown'} (present: {row.image_present})",
            *([] if target else [f"Next start: {row.pending_device} / {row.pending_model or 'default model'}"]),
        ])

    def _draw_engines(self, height: int, width: int, rows: list[EngineRow]) -> None:
        table = []
        self.cursor[self.tab] = self._engine_index(rows)
        if rows:
            self.engine_selection[self.tab] = rows[self.cursor[self.tab]].key
        for row in rows:
            target = row.compose_row
            model = row.model or row.configured_model or row.pending_model or "-"
            device = row.device or ("?" if row.running else row.pending_device)
            table.append([
                (self._engine_name(row), "cyan"),
                (target.project if target else "standalone", ""),
                (f"{row.runtime}/{device}", ""),
                ("up", "green") if row.running else ("down", "red"),
                ("yes", "green") if row.ready is True else ("no", "yellow") if row.ready is False else ("?", ""),
                ("?" if row.binding == "unknown" else row.binding, ""),
                (model.split("/", 1)[-1], ""),
            ])
        self._table(2, height, width,
                    ["ENGINE", "PROJECT", "RUNTIME/DEV", "CTR", "RDY", "BIND", "MODEL"], table,
                    shrink_first=(6, 1))

    def _draw_stack(self, height: int, width: int) -> None:
        rows = []
        selection = self.stack_selection
        for index, row in enumerate(self.store.stack):
            if selection == (row.project, row.service, row.container):
                self.cursor[2] = index
            state, health = row.state, row.health
            if state == "running" and health == "healthy":
                st = ("● healthy", "green")
            elif state == "running":
                st = (f"● {health if health != 'unknown' else 'running'}", "yellow")
            elif state == "missing":
                st = ("○ down", "red")
            else:
                st = (f"○ {state}", "yellow")
            rows.append([
                (SERVICE_NAMES.get(row.service, row.service), "cyan"),
                (row.container or "-", ""),
                (row.project, ""),
                st,
            ])
        self._table(2, height, width, ["SERVICE", "CONTAINER", "PROJECT", "STATE"], rows)
        if row := self._current_stack():
            self.stack_selection = (row.project, row.service, row.container)

    def _draw_config(self, height: int, width: int) -> None:
        rows = [[(name, "cyan"), (value[: max(0, width - 24)], "")] for
                name, value in self._config_rows()]
        self._table(2, height, width, ["SETTING", "VALUE"], rows)

    def _draw_status(self, height: int, width: int) -> None:
        # Called with the store lock held by run(); plain read is safe.
        message = self.store.last_message
        if self.tab in (0, 1, 2) and self.store.stack_error:
            message = self.store.stack_error
        elif not self.store.refreshed_at:
            message = "Discovering Docker services…"
        if self._busy():
            message = f"Working: {self.worker_label}…"
        self.stdscr.addstr(height - 2, 0, message[: max(0, width - 1)],
                           self._color("yellow"))

    def _draw_footer(self, height: int, width: int) -> None:
        if self.tab in (0, 1):
            hints = "↑↓ move · Enter details · s start · x stop · r restart · l logs · q quit"
        elif self.tab == 2:
            hints = "↑↓ move · u up · x stop · r restart · D down · l logs · R refresh · tab switch · q quit"
        else:
            hints = "↑↓ move · space/enter edit · R refresh · tab switch · q quit"
        with suppress(curses.error):
            self.stdscr.addstr(height - 1, 0, ("? Help · " + hints)[: max(0, width - 1)], curses.A_DIM)

    def _draw_popup(self, height: int, width: int) -> None:
        popup = self.popup
        assert popup is not None
        if popup.kind in ("logs", "review"):
            lines = popup.lines or []
            box_h = min(height - 4, max(8, len(lines) + 2))
            box_w = min(width - 4, 120)
        elif popup.kind == "pick":
            options = popup.options or []
            box_h = min(height - 4, len(options) + 4)
            box_w = min(width - 4, max([len(popup.title)] + [len(o) for o in options] + [20]) + 4)
        else:
            box_h, box_w = 7, min(width - 4, max(len(popup.title) + 16, 40))
        top = max(0, (height - box_h) // 2)
        left = max(0, (width - box_w) // 2)
        win = curses.newwin(box_h, box_w, top, left)
        win.box()
        win.addstr(0, 2, f" {popup.title[: box_w - 6]} ", curses.A_BOLD)
        inner_h, inner_w = box_h - 2, box_w - 2
        if popup.kind == "pick":
            options = popup.options or []
            start = max(0, min(self.popup_cursor - (inner_h - 1) + 1,
                               max(0, len(options) - (inner_h - 1))))
            for i, option in enumerate(options[start: start + inner_h - 1]):
                attr = curses.A_REVERSE if start + i == self.popup_cursor else curses.A_NORMAL
                with suppress(curses.error):
                    win.addstr(1 + i, 1, option[: inner_w - 1].ljust(inner_w - 1), attr)
        elif popup.kind == "text":
            with suppress(curses.error):
                win.addstr(2, 1, self.popup_text[-(inner_w - 1):].ljust(inner_w - 1),
                           curses.A_UNDERLINE)
                win.addstr(4, 1, "enter=ok esc=cancel"[: inner_w - 1], curses.A_DIM)
        elif popup.kind == "confirm":
            with suppress(curses.error):
                win.addstr(2, 1, "y=yes  n=no  esc=cancel"[: inner_w - 1])
        elif popup.kind in ("logs", "review"):
            lines = popup.lines or []
            per = inner_h - 1
            popup.scroll = max(0, min(popup.scroll, max(0, len(lines) - per)))
            for i, line in enumerate(lines[popup.scroll: popup.scroll + per]):
                with suppress(curses.error):
                    win.addstr(1 + i, 1, line[: inner_w - 1])
            with suppress(curses.error):
                win.addstr(box_h - 1, 2,
                           (" y=apply  n/esc=cancel " if popup.kind == "review" else
                            f" {popup.scroll + 1}-{min(popup.scroll + per, len(lines))}/{len(lines)} q/esc=close "),
                           curses.A_DIM)
        win.noutrefresh()


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="factory-tui", description="VoxStack service console")
    parser.add_argument("--state-path", default=None, help="desired-state JSON path")
    parser.add_argument("--refresh", type=float, default=5.0, help="snapshot refresh seconds")
    return parser


def create_store(state_path: str | Path | None = None) -> Store:
    """Build the live store: real docker control, file desired-state."""
    return Store(manager=DockerServiceManager(), state_path=state_path)


def main(argv: list[str] | None = None) -> int:
    """Launch the console; return 2 when no terminal is usable."""
    args = _build_parser().parse_args(argv if argv is not None else sys.argv[1:])
    if not sys.stdin.isatty() or not sys.stdout.isatty():
        print("error: factory tui needs an interactive terminal", file=sys.stderr)
        return 2
    try:
        import curses as _curses  # noqa: F401 - validated at runtime for non-tty-safe import
        _ = _curses.COLOR_BLACK
    except Exception as exc:
        print(f"error: curses unavailable: {exc}", file=sys.stderr)
        return 2
    store = create_store(state_path=args.state_path)

    def _enter(stdscr) -> None:
        Tui(stdscr, store, args.refresh).run()

    try:
        curses.wrapper(_enter)
    except curses.error as exc:
        print(f"error: terminal failure: {exc}", file=sys.stderr)
        return 2
    except KeyboardInterrupt:
        pass
    return 0


__all__ = ["Tui", "main"]
