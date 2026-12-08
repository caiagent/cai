"""Live attach view: a full-screen, read-only mirror of another agent's
conversation.

The caller (tui._attach_agent) owns all wire traffic; this module is pure
presentation. It receives `view` - the already-rendered conversation
(tui._AttachView, the same write(text, kind=, block=) surface Screen offers,
so the shared renderers paint into it) - plus `watch`, the socket carrying
the watched agent's EVENT broadcast, and `drain_fn`, called whenever that
socket is readable (it decodes and appends to the view; False means EOF -
the agent tore down). Nothing here ever writes to the socket, so the watched
agent cannot be driven from this view - read-only by construction.

Keys: j/k scroll (wheel too), gg/G jump (G re-follows the tail), Ctrl-U/D
half-page, PgUp/PgDn page, Tab toggles the watched agent's status panel (the
next key closes it), Ctrl-K kills the watched agent, Ctrl-L hands off to the messages
overlay (returns 'messages'; the caller opens it and may re-enter), Ctrl-R
likewise to the requests overlay (returns 'requests'), ESC/q
detaches (it runs on)."""

import select
import sys
import time

from ..ansi import (
    ALT_ENTER,
    CUR_HIDE,
    ERASE_SCREEN,
    SGR_AZURE_ON_DGRAY, SGR_RESET,
    SYNC_START, SYNC_END,
    KEY_ESC, KEY_CTRL_C, KEY_CTRL_D, KEY_CTRL_K, KEY_CTRL_L, KEY_CTRL_R, KEY_CTRL_U,
    KEY_UP, KEY_DOWN, KEY_PGUP, KEY_PGDN, KEY_TAB,
    ansi_strip, display_width,
)
from ..input import read_key, parse_mouse
from .frame import OverlayFrame

# minimum time between streaming repaints, so a fast event burst does not
# repaint the whole viewport once per chunk.
_PAINT_INTERVAL = 0.03

# how often the status panel re-reads the watched agent while it is open.
_STATUS_REFRESH = 1.0


def prompt_attach_overlay(screen, view, *, title, watch=None, drain_fn=None,
                          kill_fn=None, ctx_fn=None, status_fn=None):
    """full-screen read-only viewport over `view`, following its tail while
    drain_fn appends. watch is the socket select()ed next to the tty (None
    for an agent that already finished: pure scrollback); kill_fn()
    interrupts the watched agent on Ctrl-K; ctx_fn() is the watched agent's
    context readout ('ctx 12% (...)') for the status row; status_fn(max_rows,
    max_cols) gives the watched agent's status panel as lines of one width
    (or nothing when it cannot be read) - Tab hovers it over the middle of
    the conversation, refreshed while open, and the next key closes it (Tab
    and Esc only close it, any other key closes it and still does its job).
    returns None on
    ESC/q, 'requests' on Ctrl-R, or 'messages' on Ctrl-L -
    the caller opens the messages overlay
    (the two overlays each own the terminal, so they cannot nest) and may
    re-enter."""
    alive = watch is not None and drain_fn is not None
    follow = True
    offset = 0
    prev_key = ''
    painted = None       # the (version, offset, rows, cols, alive) last drawn
    status_open = False
    status_lines = []    # the panel as last read from status_fn
    status_read = 0.0    # when it was read

    def _read_status():
        nonlocal status_lines, status_read
        content_rows = max(1, screen._rows - 1)
        lines = status_fn(content_rows, screen._cols)
        # an agent that stopped answering keeps its last panel on screen.
        if lines is not None:
            status_lines = list(lines)
        status_read = time.monotonic()

    def _status_cells(content_rows, cols):
        """the open panel as cursor-addressed writes, centred over the
        conversation rows."""
        if not status_open or not status_lines:
            return []
        shown = status_lines[:content_rows]
        top = max(0, (content_rows - len(shown)) // 2)
        width = display_width(ansi_strip(shown[0]))
        left = max(0, (cols - width) // 2)
        cells = []
        for i, line in enumerate(shown):
            cells.append(f'\033[{top + i + 1};{left + 1}H{line}{SGR_RESET}')
        return cells

    def _ctx():
        if ctx_fn is None:
            return ''
        return ctx_fn()

    def _status_row():
        state = 'finished'
        hints = 'j/k:scroll G:tail ^L:messages ^R:requests ESC:back '
        if status_fn is not None:
            hints = 'j/k:scroll G:tail Tab:status ^L:messages ^R:requests ESC:back '
        if alive:
            state = 'running'
            hints = 'j/k:scroll G:tail ^K:kill ^L:messages ^R:requests ESC:back '
            if status_fn is not None:
                hints = 'j/k:scroll G:tail Tab:status ^K:kill ^L:messages ^R:requests ESC:back '
        left = f' {title} · read-only · {state}'
        ctx = _ctx()
        if ctx:
            left += f' · {ctx}'
        pad = max(1, screen._cols - len(left) - len(hints))
        bar = (left + ' ' * pad + hints)[:screen._cols]
        return f'{SGR_AZURE_ON_DGRAY}{bar}{SGR_RESET}'

    def _redraw():
        nonlocal offset, painted
        rows = screen._rows
        cols = screen._cols
        content_rows = max(1, rows - 1)
        total = view.line_count()
        max_offset = max(0, total - content_rows)
        if follow:
            offset = max_offset
        offset = min(max_offset, max(0, offset))
        lines = view.get_lines(offset, content_rows)
        out = [SYNC_START]
        for i in range(content_rows):
            line = ''
            if i < len(lines):
                line = lines[i]
            out.append(f'\033[{i + 1};1H\033[2K{line}{SGR_RESET}')
        out.append(f'\033[{rows};1H\033[2K{_status_row()}')
        out.extend(_status_cells(content_rows, cols))
        out.append(SYNC_END)
        sys.stdout.write(''.join(out))
        sys.stdout.flush()
        painted = _paint_key()

    def _paint_key():
        panel = None
        if status_open:
            panel = tuple(status_lines)
        return (view.version, offset, screen._rows, screen._cols, alive, _ctx(), panel)

    def _stale():
        return painted != _paint_key()

    frame = OverlayFrame(screen)
    sys.stdout.write(f'{ALT_ENTER}{ERASE_SCREEN}{CUR_HIDE}')
    sys.stdout.flush()
    try:
        frame.enter()
        _redraw()
        last_paint = time.monotonic()

        while True:
            if frame.resized():
                view.rewrap(screen._cols)

            now = time.monotonic()
            if status_open and now - status_read >= _STATUS_REFRESH:
                _read_status()
            if _stale() and now - last_paint >= _PAINT_INTERVAL:
                _redraw()
                last_paint = now

            channels = [screen._tty_fd]
            if alive:
                channels.append(watch)
            try:
                readable, _, _ = select.select(channels, [], [], 0.05)
            except (OSError, ValueError):
                continue                 # the socket closed under us; re-select

            if alive and watch in readable:
                alive = drain_fn()

            if screen._tty_fd not in readable:
                continue
            key = read_key(screen._tty_fd)

            content_rows = max(1, screen._rows - 1)
            max_offset = max(0, view.line_count() - content_rows)

            if status_open:
                status_open = False
                if key == KEY_TAB or key == KEY_ESC:
                    prev_key = ''
                    continue
            elif key == KEY_TAB:
                if status_fn is not None:
                    _read_status()
                    status_open = True
                prev_key = ''
                continue

            mouse = parse_mouse(key)
            if mouse is not None:
                action = mouse[0]
                if action == 'wheel_up':
                    follow = False
                    offset = max(0, offset - 3)
                elif action == 'wheel_down':
                    offset = min(max_offset, offset + 3)
                    follow = offset >= max_offset
                prev_key = ''
                continue

            if key == KEY_ESC or key == 'q' or key == KEY_CTRL_C:
                return None
            if key == KEY_CTRL_L:
                return 'messages'
            if key == KEY_CTRL_R:
                return 'requests'
            if key == KEY_CTRL_K:
                if alive and kill_fn is not None:
                    kill_fn()
                prev_key = ''
                continue

            if key in (KEY_DOWN, 'j'):
                offset = min(max_offset, offset + 1)
                follow = offset >= max_offset
            elif key in (KEY_UP, 'k'):
                follow = False
                offset = max(0, offset - 1)
            elif key == 'G':
                # move the offset too: the repaint is keyed on it, so follow
                # alone would only show once the agent streamed something new.
                follow = True
                offset = max_offset
            elif key == 'g' and prev_key == 'g':
                follow = False
                offset = 0
            elif key == KEY_CTRL_U:
                follow = False
                offset = max(0, offset - max(1, content_rows // 2))
            elif key == KEY_CTRL_D:
                offset = min(max_offset, offset + max(1, content_rows // 2))
                follow = offset >= max_offset
            elif key == KEY_PGUP:
                follow = False
                offset = max(0, offset - max(1, content_rows - 1))
            elif key == KEY_PGDN:
                offset = min(max_offset, offset + max(1, content_rows - 1))
                follow = offset >= max_offset
            prev_key = key

    finally:
        frame.leave()
        # stay in the alternate screen: the main TUI lives there too, so
        # leaving it would flash the terminal's primary buffer (the shell's
        # scrollback) until the screen's restore repaints the session.
        sys.stdout.write(CUR_HIDE)
        sys.stdout.flush()
