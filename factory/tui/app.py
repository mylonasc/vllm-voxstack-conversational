"""VoxStack service console (curses TUI).

Four tabs over the existing control planes (no new protocols):

* **STT / TTS** — custom-harness families split by role
  (``DockerServiceManager``): live running/health/ready/model plus image
  presence, start (device + model variant), stop, restart, build,
  logs, wait-ready.
* **Stack** — compose services (``vllm``, ``vllm-tts``, ``api``,
  ``admin``, ``agent``) in any project: state/health, up/stop/
  restart/down, logs.
* **Config** — STT/TTS/LLM selection + devices, saved to the
  desired-state file; plan preview, compose-override writer.

Long operations run in worker threads; a refresher thread rebuilds the
snapshot every few seconds. ``main()`` never raises for missing docker
or a missing terminal — those return 2 with a message on stderr.
"""

from __future__ import annotations

import argparse
import curses
import curses.textpad
import sys
import threading
import time
from contextlib import suppress
from dataclasses import dataclass
from pathlib import Path

from ..services.docker import DockerServiceManager
from .store import Store


# -- small reusable popup results --------------------------------------
@dataclass
class _PopupResult:
    kind: str  # "pick" | "text" | "confirm" | "logs" | "message"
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
        self.lock = threading.Lock()
        self.tab = 0
        self.tabs = ("STT", "TTS", "Stack", "Config")
        self.cursor = [0, 0, 0, 0]
        self.scroll = [0, 0, 0, 0]
        self.popup: _PopupResult | None = None
        self.popup_cursor = 0
        self.popup_text = ""
        self.worker: threading.Thread | None = None
        self.worker_label = ""
        self.stop_event = threading.Event()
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
            try:
                with self.lock:
                    self.store.refresh()
            except Exception:
                pass
            self.stop_event.wait(self.refresh_secs)

    def _run_worker(self, label: str, func, *args):  # type: ignore[no-untyped-def]
        if self.worker is not None and self.worker.is_alive():
            with self.lock:
                self.store.note("busy: wait for the running action")
            return

        def _target() -> None:
            try:
                func(*args)
            except Exception as exc:  # pragma: no cover - defensive
                with self.lock:
                    self.store.note(f"{label} failed: {exc}")
            finally:
                with self.lock:
                    self.store.refresh()

        self.worker_label = label
        self.worker = threading.Thread(target=_target, daemon=True)
        self.worker.start()

    def _busy(self) -> bool:
        return self.worker is not None and self.worker.is_alive()

    # -- main loop ------------------------------------------------------
    def run(self) -> None:
        with self.lock:
            self.store.refresh()
        self.refresher.start()
        while True:
            with self.lock:
                self._draw()
            try:
                key = self.stdscr.getch()
            except curses.error:
                key = -1
            if key == -1:
                time.sleep(0.05)
                continue
            if self._handle_key(key):
                break
        self.stop_event.set()

    def _handle_key(self, key: int) -> bool:
        """Return True to quit."""
        if self.popup is not None:
            return self._popup_key(key)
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
            self._run_worker("refresh", lambda: None)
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
        cur = self.cursor[self.tab]
        cur = max(0, min(len(rows) - 1, cur + delta))
        self.cursor[self.tab] = cur

    # -- tab actions ----------------------------------------------------
    def _current_engine(self):  # type: ignore[no-untyped-def]
        rows = self.store.engines_for("stt" if self.tab == 0 else "tts")
        if not rows:
            return None
        return rows[max(0, min(self.cursor[self.tab], len(rows) - 1))]

    def _current_stack(self):  # type: ignore[no-untyped-def]
        rows = self.store.stack
        if not rows:
            return None
        return rows[max(0, min(self.cursor[self.tab], len(rows) - 1))]

    def _engines_key(self, key: int) -> None:
        row = self._current_engine()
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
            if row.image_present is False:
                self._open_confirm(
                    f"{fam} image missing — build first? (slow)",
                    lambda: self._run_worker(f"build {fam}", self.store.build_engine, fam))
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
            text = self.store.engine_logs(row.family)
            self._open_logs(f"logs {row.family}", text)
        elif key == ord("w") and row is not None:
            fam = row.family
            self._run_worker(f"wait {fam} ready",
                             lambda: self._wait_and_note(fam))

    def _set_pending_model(self, row, model_id: str) -> None:  # type: ignore[no-untyped-def]
        row.pending_model = model_id
        with self.lock:
            self.store.note(f"{row.family} start model -> {model_id}")

    def _wait_and_note(self, family: str) -> None:
        ok = self.store.wait_engine_ready(family, timeout=300.0)
        with self.lock:
            self.store.note(f"{family} ready: {'yes' if ok else 'timeout'}")

    def _stack_key(self, key: int) -> None:
        row = self._current_stack()
        if key == ord("u"):
            if row is not None:
                self._run_worker(f"up {row.service}", self.store.stack_up, [row.service])
            else:
                self._run_worker("up stack", self.store.stack_up, None)
        elif key == ord("x") and row is not None:
            svc = row.service
            self._open_confirm(f"stop {svc}?", lambda: self._run_worker(
                f"stop {svc}", self.store.stack_op, svc, "stop"))
        elif key == ord("r") and row is not None:
            svc = row.service
            self._open_confirm(f"restart {svc}?", lambda: self._run_worker(
                f"restart {svc}", self.store.stack_op, svc, "restart"))
        elif key == ord("D"):
            self._open_confirm("compose down (remove stack)?",
                              lambda: self._run_worker("down", self.store.stack_down))
        elif key == ord("l") and row is not None:
            text = self.store.stack_logs(row.service)
            self._open_logs(f"logs {row.service}", text)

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
        ]

    def _config_key(self, key: int) -> None:
        idx = self.cursor[2]
        sel = self.store.selection
        if key in (ord(" "), ord("\n"), curses.KEY_ENTER):
            if idx == 0:
                models = self.store.role_models("stt")
                if models:
                    self._open_pick("STT model", models,
                                    lambda i: self._apply_set_slot("stt", models[i]))
            elif idx == 1:
                models = self.store.role_models("tts")
                if models:
                    self._open_pick("TTS model", models,
                                    lambda i: self._apply_set_slot("tts", models[i]))
            elif idx == 2:
                self._open_text("LLM model", sel.llm_model,
                                lambda v: self.store.set_llm(v))
            elif idx == 3:
                self._cycle_device("stt")
            elif idx == 4:
                self._cycle_device("tts")
            elif idx == 6:
                self._run_worker("save", self.store.save_selection)
            elif idx == 7:
                preview = self.store.plan_preview()
                if preview.get("ok"):
                    lines = [f"{a['kind']} {a['detail']}"
                             for a in preview["actions"]] or ["(no actions)"]
                else:
                    lines = [f"{e.get('code')}: {e.get('message')}"
                             for e in preview.get("errors", [])]
                self._open_logs("plan preview", "\n".join(lines))
            elif idx == 8:
                self._open_text("override path", "compose.factory.yaml",
                                lambda v: self._write_override_and_note(v))

    def _apply_set_slot(self, slot: str, model_id: str) -> None:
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

    def _open_logs(self, title: str, text: str) -> None:
        self.popup = _PopupResult(kind="logs", title=title,
                                  lines=str(text or "(empty)").splitlines())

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
        elif popup.kind == "logs":
            lines = popup.lines or []
            if key in (curses.KEY_UP, ord("k")):
                popup.scroll = max(0, popup.scroll - 1)
            elif key in (curses.KEY_DOWN, ord("j")):
                popup.scroll = min(max(0, len(lines) - 1), popup.scroll + 1)
            elif key == curses.KEY_PPAGE:
                popup.scroll = max(0, popup.scroll - 20)
            elif key == curses.KEY_NPAGE:
                popup.scroll = min(max(0, len(lines) - 1), popup.scroll + 20)
            elif key in (ord("q"),):
                self.popup = None
        return False

    # -- drawing --------------------------------------------------------
    def _draw(self) -> None:
        self.stdscr.erase()
        height, width = self.stdscr.getmaxyx()
        if height < 10 or width < 60:
            self.stdscr.addstr(0, 0, "terminal too small (need 60x10)")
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
        if self.popup is not None:
            self._draw_popup(height, width)
        self.stdscr.refresh()

    def _draw_header(self, width: int) -> None:
        gpu = self.store.gpu.text
        running = sum(1 for r in self.store.engines if r.running)
        stack_up = sum(1 for r in self.store.stack
                       if getattr(r, "state", "") == "running")
        title = (f" voxstack console | engines {running}/{len(self.store.engines)} "
                 f"| stack {stack_up}/{len(self.store.stack)} | {gpu}")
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
               headers: list[str], rows: list[list[tuple[str, str]]]) -> None:
        """Draw rows of (text, color) cells; honors cursor + scroll."""
        col_widths = [len(h) for h in headers]
        for cells in rows:
            for i, (text, _c) in enumerate(cells):
                if i < len(col_widths):
                    col_widths[i] = max(col_widths[i], min(len(text), 48))
        total = sum(col_widths) + 3 * (len(headers) - 1)
        if total > width - 1:
            scale = (width - 1) / total if total else 1
            col_widths = [max(6, int(w * scale)) for w in col_widths]
        header_line = " | ".join(h.ljust(col_widths[i])
                                 for i, h in enumerate(headers))[: max(0, width - 1)]
        self.stdscr.addstr(top, 0, header_line, curses.A_UNDERLINE)
        per_page = max(1, height - top - 3)
        cur = self.cursor[self.tab]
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
    def _dot(running: bool) -> tuple[str, str]:
        return ("● UP", "green") if running else ("○ down", "red")

    def _draw_engines(self, height: int, width: int, rows: list) -> None:  # type: ignore[type-arg]
        table = []
        for row in rows:
            dot, color = self._dot(row.running)
            if row.running:
                if row.ready is True:
                    state = (f"● ready {row.model or ''}".rstrip(), "green")
                elif row.ready is False:
                    state = ("● not-ready", "yellow")
                else:
                    state = (f"{dot} {row.health}", "yellow")
            else:
                state = (dot, color)
            model = row.pending_model or row.model or row.image
            img = ("ok", "green") if row.image_present else \
                ("--", "red") if row.image_present is False else ("?", "")
            table.append([
                (row.family, "cyan"),
                (model[:40], ""),
                (str(row.port or "-"), ""),
                (row.pending_device, ""),
                img,
                state,
            ])
        self._table(2, height, width,
                    ["ENGINE", "MODEL", "PORT", "DEV", "IMG", "STATE"], table)

    def _draw_stack(self, height: int, width: int) -> None:
        rows = []
        for row in self.store.stack:
            state = getattr(row, "state", "?")
            health = getattr(row, "health", "?")
            if state == "running" and health == "healthy":
                st = ("● healthy", "green")
            elif state == "running":
                st = (f"● {health}", "yellow")
            elif state == "missing":
                st = ("○ down", "red")
            else:
                st = (f"○ {state}", "yellow")
            rows.append([
                (getattr(row, "service", "?"), "cyan"),
                (getattr(row, "container", None) or "-", ""),
                (getattr(row, "project", None) or "-", ""),
                st,
            ])
        self._table(2, height, width, ["SERVICE", "CONTAINER", "PROJECT", "STATE"], rows)

    def _draw_config(self, height: int, width: int) -> None:
        rows = [[(name, "cyan"), (value[: max(0, width - 24)], "")] for
                name, value in self._config_rows()]
        self._table(2, height, width, ["SETTING", "VALUE"], rows)

    def _draw_status(self, height: int, width: int) -> None:
        # Called with the store lock held by run(); plain read is safe.
        message = self.store.last_message
        self.stdscr.addstr(height - 2, 0, message[: max(0, width - 1)],
                           self._color("yellow"))

    def _draw_footer(self, height: int, width: int) -> None:
        if self.tab in (0, 1):
            hints = "↑↓ move · s start · x stop · r restart · d device · m model · b build · o build-log · l logs · w wait-ready · R refresh · q quit"
        elif self.tab == 2:
            hints = "↑↓ move · u up · x stop · r restart · D down · l logs · R refresh · tab switch · q quit"
        else:
            hints = "↑↓ move · space/enter edit · R refresh · tab switch · q quit"
        with suppress(curses.error):
            self.stdscr.addstr(height - 1, 0, hints[: max(0, width - 1)], curses.A_DIM)

    def _draw_popup(self, height: int, width: int) -> None:
        popup = self.popup
        assert popup is not None
        if popup.kind == "logs":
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
        elif popup.kind == "logs":
            lines = popup.lines or []
            per = inner_h - 1
            popup.scroll = max(0, min(popup.scroll, max(0, len(lines) - per)))
            for i, line in enumerate(lines[popup.scroll: popup.scroll + per]):
                with suppress(curses.error):
                    win.addstr(1 + i, 1, line[: inner_w - 1])
            with suppress(curses.error):
                win.addstr(box_h - 1, 2,
                           f" {popup.scroll + 1}-{popup.scroll + per}/{len(lines)} q/esc=close ",
                           curses.A_DIM)
        win.refresh()


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="factory-tui", description="VoxStack service console")
    parser.add_argument("--state-path", default=None, help="desired-state JSON path")
    parser.add_argument("--refresh", type=float, default=5.0, help="snapshot refresh seconds")
    return parser


def create_store(state_path: str | Path | None = None) -> Store:
    """Build the live store: real docker control, file desired-state."""
    return Store(manager=DockerServiceManager(), state_path=state_path)


def main(argv: list[str] | None = None) -> int:
    """Launch the console; return 2 when no terminal/docker is usable."""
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
