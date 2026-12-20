"""Screen - alternate-screen TUI for --interactive mode.

all content is managed in an internal buffer with a scrollable viewport.
the screen uses vim-like modal keybindings:
  Normal  - navigate content (j/k, Ctrl-U/D, gg/G, /search)
  Insert  - edit the prompt (i to enter, Esc to exit)
  Visual  - select text (v/V to enter, y to yank)
  Command - enter slash commands (: to enter)

layout (top to bottom): content viewport | prompt | status line"""

import json
import os
import select
import shutil
import signal
import sys
import termios
import threading
import time
import tty

from .ansi import (
    SGR_RESET, SGR_BOLD, SGR_CYAN, SGR_DIM_GRAY, SGR_BOLD_RED,
    SGR_GREEN, SGR_YELLOW, SGR_RED, SGR_MAGENTA,
    SGR_AZURE_ON_DGRAY,
    CUR_SHOW, CUR_HIDE,
    CURSOR_BAR, CURSOR_BLOCK, CURSOR_RESET,
    ERASE_SCREEN,
    ALT_ENTER, ALT_EXIT,
    MOUSE_ON, MOUSE_OFF,
    BRACKET_PASTE_ON, BRACKET_PASTE_OFF,
    SYNC_START, SYNC_END,
    cur_move, ansi_strip, wrap_ansi, display_width,
    KEY_TAB, KEY_ESC,
)
from .state import Mode, TUIState, SubmitException, CommandException
from .buffer import ContentBuffer, GUTTER_GLYPH
from .ask import ConfirmAsk, SelectAsk, MultiAsk, TextAsk
from .layout import Layout
from .modes import ModeHandler
from .input import read_key, run_editor

# minimum time between streaming redraws (~60fps).
_RENDER_INTERVAL = 0.016


class Screen:
    """alternate-screen TUI for --interactive mode."""

    _PROMPT_PREFIX = '> '
    _CONT_PREFIX   = '  '

    # what's currently being written. callers pass one of these as `kind`
    # to Screen.write(); the screen owns the style and emits SGR
    # transitions on state change (or on a fresh segment, so a stream of
    # chunks that happens to break on '\n' keeps its color).
    USER      = 'user'
    RESPONSE  = 'response'
    REASONING = 'reasoning'
    META      = 'meta'
    TOOL      = 'tool'
    ERROR     = 'error'
    ASK       = 'ask'
    DEFAULT   = 'default'

    _KIND_STYLES = {
        USER:      SGR_BOLD,
        RESPONSE:  SGR_CYAN,
        REASONING: SGR_DIM_GRAY,
        META:      SGR_DIM_GRAY,
        TOOL:      SGR_DIM_GRAY,
        ERROR:     SGR_BOLD_RED,
        ASK:       '',
        DEFAULT:   '',
    }

    # the message frame: a colored gutter bar at the start of every wrapped
    # line of a kind-styled block. colors follow the overlays' role palette
    # (user green, assistant cyan, tools yellow) so the conversation and the
    # pickers read the same.
    _KIND_GUTTERS = {
        USER:      SGR_GREEN,
        RESPONSE:  SGR_CYAN,
        REASONING: SGR_DIM_GRAY,
        META:      SGR_DIM_GRAY,
        TOOL:      SGR_YELLOW,
        ERROR:     SGR_RED,
        ASK:       SGR_MAGENTA,
        DEFAULT:   '',
    }

    # back-compat aliases still referenced by cli.py and tests.
    _USER_STYLE   = SGR_BOLD
    _RESPONSE_STYLE = SGR_CYAN
    _META_STYLE   = SGR_DIM_GRAY
    _ERROR_STYLE  = SGR_BOLD_RED
    _RESET        = SGR_RESET
    _STATUS_STYLE = SGR_AZURE_ON_DGRAY

    _HISTORY_FILE = os.path.join(os.path.expanduser('~'), '.config', 'cai', '.prompts_history')
    _HISTORY_MAX = 1000

    def __init__(self):
        ts = shutil.get_terminal_size()
        self._rows = ts.lines
        self._cols = ts.columns

        self._input_buf = []
        self._cursor_pos = 0
        self._history = self._load_history()
        self._history_idx = -1
        self._history_draft = []
        self._in_prompt = False
        self._current_prompt_msg = '> '

        self._status_text = ''
        self._status_right = ''

        self._command_result = None

        # in-memory conversation-history tree for the :history view, bound to
        # the run it was built from so attaching elsewhere starts fresh.
        self.history_tree = None

        # command-mode completions: top-level commands and sub-options
        # {cmd_name: [sub_options]} - empty list means no sub-options
        self._cmd_completions = {}

        # command palette (Ctrl-P): [(name, help)] entries plus the subset
        # of commands that expect an argument (picked -> pre-filled ':').
        self._palette_commands = []
        self._palette_arg_commands = set()

        # hover widgets: name -> pre-styled lines, painted over the content
        # viewport (top-right, stacked in insertion order) after every
        # content render so they always sit above the conversation.
        self._widgets = {}

        # bottom hover widgets: name -> pre-styled lines, stacked up from the
        # bottom-right corner of the viewport, just above the prompt.
        self._bottom_widgets = {}

        # centre hover widgets: name -> pre-styled lines, painted as one
        # block in the middle of the viewport, over everything else.
        self._center_widgets = {}

        # widgets that go away on the next keypress: name -> the callback
        # that hides it (see add_widget's dismiss).
        self._key_dismiss = {}

        # chips with an explicit position: name -> Chip, painted at their
        # own (row, col) anchor instead of the top-right stack. chip
        # timeouts live in _chip_timers so replacing a chip cancels the
        # removal its predecessor scheduled.
        self._positioned_chips = {}
        self._chip_timers = {}

        self._closed = False
        self._resize_pending = False

        self._render_lock = threading.RLock()
        self._interrupt_event = threading.Event()

        # cross-thread UI requests. a non-UI thread (the LLM worker) can ask
        # the main thread - which owns the terminal inside prompt() - to run
        # a blocking interaction (e.g. an allow/deny confirmation) and hand
        # back its result. one slot at a time; the worker serialises its own
        # calls.
        self._req_lock = threading.Lock()
        self._req_pending = None  # (request: dict, done: Event, box: dict) | None

        # the ask element (ask.py) the conversation is waiting on, the buffer
        # segment it is drawn in, and the (done, box) of the request it
        # answers. _live_nested marks a request from the main thread, which
        # drives its own prompt() and must be released when the answer lands.
        self._live = None
        self._live_seg = -1
        self._live_request = None
        self._live_nested = False
        # the mode the user was in when the live element took the keyboard.
        self._live_prev_mode = None

        # set by abort_prompt() so a background thread can make a blocked
        # prompt() return without a keypress (the attach pump on host-exit).
        self._prompt_abort = False

        # focus stack: bottom is 'main' (the conversation view), each
        # overlay pushes its name on entry and pops on exit. only the
        # focused window emits ANSI to the terminal - write()/set_status()/
        # _handle_resize() still update the buffer and state when an overlay
        # owns the screen, but skip the redraw so they don't paint over the
        # overlay's frame.
        self._focus_stack = ['main']

        # optional callback invoked on Ctrl-C when the input buffer is
        # empty. returning True signals that the event was handled (e.g.
        # the LLM was interrupted) and the default double-tap quit logic
        # should be skipped.
        self._interrupt_handler = None

        # set by the caller (cli.py) so Ctrl-X can pull the last (interrupted)
        # user prompt back out of the conversation and into the input box.
        self._recall_handler = None

        # set by the caller (cli.py) while an LLM response is in flight so
        # the TUI can distinguish "interrupt LLM" from "quit" on Ctrl-C.
        self._busy = False

        # track whether new content arrived while user is scrolled up
        self._new_content_below = False

        # what's currently being written (see Screen.USER/RESPONSE/...).
        # transitions emit SGR automatically; a fresh buffer segment in the
        # same kind re-emits the style so the color survives \n boundaries.
        self._current_kind = None

        # batch rendering for streaming: accumulate writes, flush periodically
        self._write_pending = False
        self._last_render_time = 0.0

        # nesting depth of _begin_frame/_end_frame: the outermost frame hides
        # the cursor before any row lands and flushes once at the end, so a
        # repaint reaches the terminal as one write with no cursor wandering.
        self._frame_depth = 0

        self._tty_file, self._tty_fd = self._open_tty()
        self._cooked_attrs = self._cooked_for(self._tty_fd)
        self._quiet_attrs = self._quiet_from(self._cooked_attrs)
        # quiet from the start: startup work (loading tools) can take seconds
        # before the first prompt(), and what is typed then is kept too.
        termios.tcsetattr(self._tty_fd, termios.TCSADRAIN, self._quiet_attrs)

        # core TUI components
        self._buffer = ContentBuffer(self._cols)
        self._layout = Layout(self._rows, self._cols)
        self._state = TUIState()
        self._modes = ModeHandler()

        # enter alternate screen
        sys.stdout.write(ALT_ENTER + MOUSE_ON + BRACKET_PASTE_ON + ERASE_SCREEN + CUR_HIDE)
        sys.stdout.flush()

        signal.signal(signal.SIGWINCH, self._on_resize)

    # the terminal's own (cooked) settings per tty device, read once: a
    # second Screen on the same terminal (a tab) is created while the first
    # has it in quiet mode, and must not take that for the user's settings.
    _cooked_by_tty = {}

    @classmethod
    def _cooked_for(cls, fd):
        attrs = termios.tcgetattr(fd)
        try:
            device = os.fstat(fd).st_rdev
        except OSError:
            return attrs
        return cls._cooked_by_tty.setdefault(device, attrs)

    @staticmethod
    def _quiet_from(cooked):
        """the terminal mode between two prompt() calls, while the main
        thread is busy (a command loading tools): cooked, minus echo and
        line editing, with keys passed through as raw mode would. what is
        typed meanwhile is neither printed over the screen nor held back as
        an unfinished line - it waits, byte for byte, for the next prompt().
        signals (Ctrl-C) and output processing stay as in cooked mode."""
        try:
            quiet = list(cooked)
            quiet[6] = list(cooked[6])
            quiet[0] &= ~(termios.BRKINT | termios.ICRNL | termios.INPCK | termios.ISTRIP | termios.IXON)
            quiet[3] &= ~(termios.ECHO | termios.ICANON | termios.IEXTEN)
            quiet[6][termios.VMIN] = 1
            quiet[6][termios.VTIME] = 0
        except (TypeError, IndexError):
            return cooked
        return quiet

    def _attrs_after_prompt(self, old):
        """what prompt() leaves the terminal in: the mode it found when that
        was raw (a prompt nested in another prompt's key loop), quiet mode
        otherwise."""
        try:
            if not old[3] & termios.ISIG:
                return old
        except (TypeError, IndexError):
            return old
        return self._quiet_attrs

    @staticmethod
    def _open_tty():
        """the terminal to read keys from, as (file-or-None, fd). stdin is the
        keyboard whenever it is a terminal - the same choice ncurses, readline
        and every stdin-driven TUI make - so a sandbox that hands cai a pty on
        fd 0 but no /dev/tty (no controlling terminal, a device node that is
        not bind-mounted) still works. only when stdin is something else (a
        pipe: `git diff | cai -i`) is /dev/tty opened, the way less and fzf
        reach the keyboard behind a piped stdin; failing that, a terminal on
        stderr or stdout is read instead (less falls back to fd 2 the same
        way). the file is None for an inherited fd, which teardown must not
        close."""
        def terminal_fd(stream):
            try:
                if stream.isatty(): return stream.fileno()
            except (AttributeError, ValueError, OSError):
                pass
            return None

        fd = terminal_fd(sys.stdin)
        if fd is not None: return None, fd
        try:
            f = open('/dev/tty', 'rb+', buffering=0)
            return f, f.fileno()
        except OSError as e:
            tty_error = e
        for stream in (sys.stderr, sys.stdout):
            fd = terminal_fd(stream)
            if fd is not None: return None, fd
        raise OSError(tty_error.errno,
                      "no terminal to read keys from: stdin is not a terminal "
                      f"and /dev/tty could not be opened ({tty_error}); run cai "
                      "with a terminal on stdin, or give it a prompt "
                      "(cai -- ...) to run headless")

    @classmethod
    def _load_history(cls):
        """load prompt history from disk. returns most-recent-first list.
        each entry is one JSON-encoded string per file line, so multi-line
        prompts round-trip as a single entry. legacy plain-text lines (from
        before this format) are treated as raw entries."""
        try:
            with open(cls._HISTORY_FILE, 'r') as f:
                raw = [l.rstrip('\n') for l in f if l.strip()]
        except FileNotFoundError:
            return []
        except OSError:
            return []

        entries = []
        for line in raw:
            try:
                value = json.loads(line)
            except ValueError:
                entries.append(line)
                continue
            if isinstance(value, str):
                entries.append(value)
            else:
                entries.append(line)
        entries.reverse()
        return entries[:cls._HISTORY_MAX]

    def _save_history_entry(self, entry):
        """append a single entry to the history file on disk. the entry is
        JSON-encoded so embedded newlines do not split it across multiple
        physical lines."""
        try:
            os.makedirs(os.path.dirname(self._HISTORY_FILE), exist_ok=True)
            with open(self._HISTORY_FILE, 'a') as f:
                f.write(json.dumps(entry) + '\n')
        except OSError:
            pass

    def write(self, text, kind=None, block=False):
        """append text to the content buffer and refresh the viewport.

        when kind is one of the class kind constants (USER, RESPONSE, ...), the
        screen owns styling: the caller writes plain text and the screen
        emits SGR transitions on state change, and re-emits the active style
        at the start of a fresh buffer segment so streamed chunks that
        happen to break on '\\n' keep their color.

        kind=None means the caller manages styling itself (raw ANSI in
        text); the screen leaves _current_kind untouched.

        block=True marks the start of a new logical block (a user prompt, an
        assistant message, a tool call, a notice): the screen normalizes the
        boundary to exactly one blank line - trailing blank rows the previous
        block streamed are dropped first, so the gap never depends on however
        many newlines the model happened to emit. streamed continuation
        chunks pass block=False."""
        if not text: return

        with self._render_lock:
            # handle resize that may have occurred outside the prompt loop
            if self._resize_pending:
                self._resize_pending = False
                self._handle_resize()

            if block:
                self._start_block()
            if kind is not None:
                text = self._apply_kind(text, kind, separated=block)

            self._buffer.append_text(text, gutter=self._kind_gutter(kind))
            self._after_content_change()

    def _after_content_change(self):
        """the tail every content mutation shares (write, write_block,
        replace_block): follow the stream when auto-scrolling, then paint -
        deferred while an overlay owns the screen, and throttled to ~60fps
        otherwise. called under the render lock."""
        total = self._buffer.line_count()
        content_rows = self._layout.content_rows

        if self._state.auto_scroll:
            self._state.viewport_offset = max(0, total - content_rows)
            # pin the cursor to the tail while following the stream -
            # otherwise G drops cursor_row on the old bottom and each
            # new line pushes the viewport past it, stranding the block
            # cursor above the viewport.
            self._state.cursor_row = max(0, total - 1)
            self._new_content_below = False
        else:
            self._new_content_below = True

        # an overlay owns the screen - buffer the write but don't paint.
        # the eventual pop_focus -> _restore_after_overlay does a full
        # repaint with whatever accumulated.
        if self._focus_stack[-1] != 'main':
            self._write_pending = True
            return

        # batch rendering: don't redraw more than ~60fps
        now = time.monotonic()
        if now - self._last_render_time >= _RENDER_INTERVAL:
            self._stream_frame()
        else:
            self._write_pending = True

    # --- rendered blocks: a block painted whole and repainted in place ---
    #
    # the transcript paints a block through a renderer (cai.renderer) as ONE
    # buffer segment it keeps re-rendering while the block streams: write_block
    # opens it and hands back its index, replace_block swaps its text. the
    # same segment mechanics the live ask element uses (repaint_live).

    def content_width(self, kind=None):
        """the columns a block of `kind` may use: the terminal width minus
        the kind's gutter - what a renderer gets as RenderContext.width."""
        return max(1, self._cols - len(ansi_strip(self._kind_gutter(kind))))

    def _block_text(self, text, kind):
        """a rendered block as one self-contained segment: the kind's style
        re-opened at its start (wrap_ansi tracks style per segment, and a
        replace must not depend on what the open prefix once was) and a
        closing newline so the next write lands on its own row and starts
        its own segment."""
        style = self._KIND_STYLES.get(kind, '')
        if not text.endswith('\n'):
            text = text + '\n'
        return style + text

    def write_block(self, text, kind=None):
        """start a new logical block (a normalized one-blank-row boundary,
        like write(block=True)) holding `text` whole, and return the index of
        the buffer segment it lives in, for replace_block."""
        with self._render_lock:
            if self._resize_pending:
                self._resize_pending = False
                self._handle_resize()
            self._start_block()
            prev = self._current_kind
            prefix = ''
            if kind != prev and prev is not None and self._KIND_STYLES.get(prev):
                prefix = SGR_RESET
            self._current_kind = kind
            self._buffer.append_text(prefix + self._block_text(text, kind),
                                     gutter=self._kind_gutter(kind))
            index = self._buffer.segment_count() - 1
            self._after_content_change()
            return index

    def replace_block(self, index, text, kind=None):
        """swap the text of the block segment write_block returned, in place;
        only that segment is rewrapped. the viewport follows the stream the
        way a write does."""
        with self._render_lock:
            if self._resize_pending:
                self._resize_pending = False
                self._handle_resize()
            if index < 0 or index >= self._buffer.segment_count():
                return
            self._buffer.replace_segment(index, self._block_text(text, kind))
            self._after_content_change()

    def _begin_frame(self):
        """open a paint: the outermost frame hides the cursor so it does not
        wander across the rows as they land (region painters re-show it once
        they have placed it)."""
        self._render_lock.acquire()
        if self._frame_depth == 0:
            sys.stdout.write(SYNC_START + CUR_HIDE)
        self._frame_depth += 1

    def _end_frame(self):
        """close a paint: the outermost frame flushes, once. the frame holds
        the render lock from begin to end, so two threads never interleave
        their rows on the terminal."""
        self._frame_depth -= 1
        if self._frame_depth == 0:
            sys.stdout.write(SYNC_END)
            sys.stdout.flush()
        self._render_lock.release()

    def _stream_frame(self):
        """the streaming repaint: content and status, and - while the user
        is at the prompt - the input area too, so their cursor stays parked
        where they type instead of jumping into the viewport with every
        chunk (in NORMAL/VISUAL position_cursor parks the block cursor in the
        content area instead). the layout skips rows that did not change, so
        a token costs one row."""
        self._begin_frame()
        self._refresh_content()
        self._refresh_status()
        if self._in_prompt:
            self._refresh_input()
            self._layout.position_cursor(self._state.mode,
                                         self._state.cursor_row,
                                         self._state.viewport_offset,
                                         self._state.cursor_col)
            self._place_live_cursor()
        self._end_frame()
        self._last_render_time = time.monotonic()
        self._write_pending = False

    def _kind_gutter(self, kind):
        """the styled gutter prefix for a kind, or '' for unstyled writes."""
        color = self._KIND_GUTTERS.get(kind, '')
        if not color:
            return ''
        return f'{color}{GUTTER_GLYPH}{SGR_RESET} '

    def _apply_kind(self, text, kind, separated=False):
        """derive the SGR/newline prefix required to render text as kind.

        three things the state transition takes care of:
          1. kind change mid-line - insert '\\n' so the new state starts on
             a fresh row instead of continuing the previous one.
          2. kind change - reset the previous style (if any) and open the
             new one.
          3. same kind but last write ended with '\\n' - wrap_ansi resets
             style tracking per segment, so re-open the style or the new
             segment would render in default color.

        separated=True means _start_block already terminated the line, so
        the mid-line '\\n' is not needed - the line is treated as already
        ended for the prefix decision."""
        style = self._KIND_STYLES.get(kind, '')
        prev = self._current_kind
        partial = self._buffer._partial and not separated
        prefix = ''
        if kind != prev:
            if partial:
                prefix += '\n'
            if prev is not None and self._KIND_STYLES.get(prev):
                prefix += SGR_RESET
            if style:
                prefix += style
        elif not partial and style:
            prefix += style
        self._current_kind = kind
        if not prefix:
            return text
        return prefix + text

    def _start_block(self):
        """normalize the boundary before a new block so it is exactly one
        blank row, always: terminate a partial line, drop whatever trailing
        blank rows the previous block streamed (the source of the historic
        non-deterministic spacing), then lay down one gutter-free blank row.
        the cursor and viewport are clamped against the removed rows."""
        self._buffer.end_line()
        self._buffer.trim_trailing_blanks()
        if self._buffer.line_count() > 0:
            self._buffer.append_text('\n')
        total = self._buffer.line_count()
        self._state.cursor_row = min(self._state.cursor_row, max(0, total - 1))
        self._state.viewport_offset = min(self._state.viewport_offset, max(0, total - 1))

    def set_status(self, text, right=''):
        """update status bar text and refresh. right is rendered flush against
        the scroll percentage on the far right (e.g. context usage)."""
        self._status_text = text
        self._status_right = right
        with self._render_lock:
            if self._focus_stack[-1] != 'main': return
            if self._resize_pending:
                self._resize_pending = False
                self._handle_resize()
            else:
                self._refresh_status()

    def write_status_hint(self, hint):
        """temporarily show a hint on the status bar."""
        old = self._status_text
        self._status_text = hint
        with self._render_lock:
            if self._focus_stack[-1] == 'main':
                self._refresh_status()
        self._status_text = old

    def set_cmd_completions(self, completions):
        """set command-mode completions: a dict mapping command names to
        lists of sub-options, e.g. {"skill": ["off", "git"], "new": []}."""
        self._cmd_completions = dict(completions)

    def set_palette_commands(self, commands, arg_commands=None):
        """register the Ctrl-P palette entries. commands is a list of
        (name, help) pairs. arg_commands names the subset that takes an
        argument - picking one pre-fills COMMAND mode (":save ") instead of
        dispatching immediately."""
        self._palette_commands = list(commands)
        self._palette_arg_commands = set(arg_commands or ())

    def open_palette(self):
        """show the command palette. returns the picked command or None."""
        from .overlays.palette import prompt_palette_overlay

        if not self._palette_commands:
            return None
        self.push_focus('palette')
        try:
            return prompt_palette_overlay(self, self._palette_commands)
        finally:
            self.pop_focus()

    def add_widget(self, name, lines, bottom=False, center=False, dismiss=None):
        """add or replace a hover widget: a block of pre-styled lines painted
        over the conversation, anchored top-right (bottom-right, just above the
        prompt, with bottom=True; the middle of the viewport, over the other
        widgets, with center=True). widgets stack vertically in insertion
        order; replacing an existing name keeps its slot. lines carry their
        own SGR styling - the screen just places them. dismiss is a callback
        that hides the widget: when given, the next input event at the main
        prompt calls it (Tab and Esc are swallowed doing so, any other key
        still does its usual job)."""
        with self._render_lock:
            if dismiss is not None:
                self._key_dismiss[name] = dismiss
            if center:
                self._center_widgets[name] = list(lines)
            elif bottom:
                self._bottom_widgets[name] = list(lines)
            else:
                self._widgets[name] = list(lines)
            if self._focus_stack[-1] != 'main': return
            self._refresh_all()

    def remove_widget(self, name):
        """remove a hover widget. unknown names are ignored."""
        with self._render_lock:
            self._key_dismiss.pop(name, None)
            stacked = self._widgets.pop(name, None)
            bottom = self._bottom_widgets.pop(name, None)
            centered = self._center_widgets.pop(name, None)
            if stacked is None and bottom is None and centered is None: return
            if self._focus_stack[-1] != 'main': return
            self._refresh_all()

    def _dismiss_on_key(self, key):
        """hide every widget registered to go away on a keypress. returns
        True when key was spent on the dismissal (Tab, Esc) and must not
        reach the mode handlers."""
        with self._render_lock:
            callbacks = list(self._key_dismiss.values())
            self._key_dismiss.clear()
        if not callbacks: return False
        for callback in callbacks:
            callback()
        return key in (KEY_TAB, KEY_ESC)

    def add_chip(self, name, chip):
        """add or replace a chip (screen.chip.Chip): a single framed piece
        of text. a chip without a position joins the top-right widget stack;
        one with a position is painted at its own (row, col) viewport anchor.
        a chip with a timeout removes itself that many seconds later."""
        timer = self._chip_timers.pop(name, None)
        if timer is not None:
            timer.cancel()
        with self._render_lock:
            if chip.position is None:
                self._positioned_chips.pop(name, None)
                self._widgets[name] = chip.lines()
            else:
                self._widgets.pop(name, None)
                self._positioned_chips[name] = chip
            if chip.timeout is not None:
                timer = threading.Timer(chip.timeout, self.remove_chip, (name,))
                timer.daemon = True
                self._chip_timers[name] = timer
                timer.start()
            if self._focus_stack[-1] != 'main': return
            self._refresh_all()

    def remove_chip(self, name):
        """remove a chip added by add_chip. unknown names are ignored."""
        timer = self._chip_timers.pop(name, None)
        if timer is not None:
            timer.cancel()
        with self._render_lock:
            stacked = self._widgets.pop(name, None)
            anchored = self._positioned_chips.pop(name, None)
            if stacked is None and anchored is None: return
            if self._focus_stack[-1] != 'main': return
            self._refresh_all()

    def _positioned_cells(self):
        """(vrow, col, text) placements for the positioned chips, one cell
        per framed line, anchored at each chip's (row, col), then the bottom
        widgets stacked up from the viewport's bottom-right corner, then the
        centre widgets - last, so they paint over whatever they overlap."""
        cells = []
        for chip in self._positioned_chips.values():
            row, col = chip.position
            for i, line in enumerate(chip.lines()):
                cells.append((row + i, col, line))
        lines = []
        for name in self._bottom_widgets:
            if lines:
                lines.append('')
            lines.extend(self._bottom_widgets[name])
        if not lines and not self._center_widgets: return cells
        rows = self._layout.content_rows
        cols = self._layout.cols
        top = rows - len(lines)
        for i, line in enumerate(lines):
            width = len(ansi_strip(line))
            if width == 0: continue
            cells.append((top + i, max(0, cols - width), line))
        for block in self._center_widgets.values():
            width = 0
            for line in block:
                width = max(width, display_width(line))
            top = max(0, (rows - len(block)) // 2)
            left = max(0, (cols - width) // 2)
            for i, line in enumerate(block):
                cells.append((top + i, left, line))
        return cells

    def viewport_size(self):
        """(rows, cols) of the content viewport - what a centre widget has
        to fit inside."""
        return self._layout.content_rows, self._layout.cols

    def _widget_lines(self):
        """all widgets' lines flattened in insertion order, top to bottom,
        with one empty line between blocks. an empty line paints nothing, so
        the gap row shows the conversation through."""
        lines = []
        for name in self._widgets:
            if lines:
                lines.append('')
            lines.extend(self._widgets[name])
        return lines

    def set_interrupt_handler(self, fn):
        """register a Ctrl-C handler invoked when the input buffer is empty.
        the handler should return True if it consumed the interrupt (e.g.
        cancelled a running LLM response); in that case the TUI skips its
        double-tap quit logic."""
        self._interrupt_handler = fn

    def set_recall_handler(self, fn):
        """register a Ctrl-X handler that pulls the last user prompt back into
        the input box. the handler should return the prompt text to recall (it
        also removes that message from the conversation), or None to do nothing
        (mid-run, last message isn't a plain user prompt, etc.)."""
        self._recall_handler = fn

    def set_busy(self, busy):
        """mark whether an LLM response is currently in flight."""
        self._busy = busy

    @property
    def busy(self):
        """whether an LLM response is in flight (see set_busy)."""
        return self._busy

    @property
    def cols(self):
        """the terminal's width in columns."""
        return self._cols

    @property
    def awaiting_answer(self):
        """whether the agent is waiting on the user: a confirmation or a
        question is on screen (or queued for the prompt loop) unanswered."""
        return self._req_pending is not None or self._live is not None

    def pop_command(self):
        """the `:`-command (or key-bound command, like 'tabnext') the last
        prompt() ended on, or None when it ended on something else. reading
        it clears it."""
        command = self._command_result
        self._command_result = None
        return command

    def prompt_history(self):
        """the prompts submitted so far, oldest first (a copy)."""
        return list(self._history)

    def abort_prompt(self):
        """make a blocked prompt() return promptly from another thread (no
        keypress). used by the attach pump when the served host exits."""
        self._prompt_abort = True

    def get_input(self):
        """the unsent draft in the input box as one string."""
        return ''.join(self._input_buf)

    def set_input(self, text):
        """replace the unsent draft; cursor to the end. the next prompt() call
        re-measures the input height and repaints, so no render is needed here
        (a command handler runs between two prompt() calls on the main thread)."""
        self._input_buf = list(text)
        self._cursor_pos = len(self._input_buf)

    def clear_buffer(self):
        """clear the content buffer and refresh."""
        with self._render_lock:
            self._buffer.clear()
            self._state.viewport_offset = 0
            self._state.cursor_row = 0
            self._state.auto_scroll = True
            self._new_content_below = False
            self._current_kind = None
            if self._focus_stack[-1] != 'main': return
            self._refresh_all()

    # --- tabs: several Screens sharing the one terminal ---
    #
    # each tab owns a whole Screen (its own conversation buffer, input draft,
    # scroll position, widgets). exactly one is in the foreground - the one
    # whose prompt() the main loop is inside. the others sit in the
    # background on the same mechanism an overlay uses: a pushed focus, so
    # their writes still land in the buffer but nothing is painted.

    def set_tabline(self, cells, fill=''):
        """show a tab line across the top row - cells is its (text, sgr)
        segments, fill the sgr for the unused width - or hide it with None.
        the conversation viewport gives up (or takes back) that row."""
        with self._render_lock:
            resized = self._layout.set_tabline(cells, fill)
            if resized:
                # the viewport changed height: keep the buffer anchored, the
                # way a growing input box does.
                total = self._buffer.line_count()
                max_offset = max(0, total - self._layout.content_rows)
                if self._state.auto_scroll:
                    self._state.viewport_offset = max_offset
                else:
                    self._state.viewport_offset = min(self._state.viewport_offset, max_offset)
            if self._focus_stack[-1] != 'main': return
            self._refresh_all()

    def background(self):
        """give the terminal up to another Screen: keep taking writes, stop
        painting. called between two prompt() calls on the main thread."""
        self.push_focus('background')

    def foreground(self):
        """take the terminal back from another Screen: pick up the size it
        may have been resized to meanwhile, own SIGWINCH again, and repaint
        with whatever was written while in the background."""
        ts = shutil.get_terminal_size()
        self._rows = ts.lines
        self._cols = ts.columns
        self._resize_pending = False
        signal.signal(signal.SIGWINCH, self._on_resize)
        self.pop_focus()

    def close(self, restore_terminal=True):
        """exit alternate screen and restore the terminal. restore_terminal
        False closes just this Screen (a tab) and leaves the terminal to the
        Screens still open."""
        if self._closed: return
        self._closed = True
        # wake a worker blocked in submit_request so it doesn't hang on a UI
        # request that will never be serviced now the prompt loop is gone.
        with self._req_lock:
            pend = self._req_pending
            self._req_pending = None
        if pend is not None:
            pend[1].set()
        if self._live_request is not None:
            self._live_request[0].set()
        if restore_terminal:
            sys.stdout.write(f'{MOUSE_OFF}{BRACKET_PASTE_OFF}{ALT_EXIT}{CUR_SHOW}{CURSOR_RESET}{SGR_RESET}\n')
            sys.stdout.flush()
            signal.signal(signal.SIGWINCH, signal.SIG_DFL)
            # prompt() leaves the terminal in quiet mode; the shell gets the
            # settings it had.
            try:
                termios.tcsetattr(self._tty_fd, termios.TCSADRAIN, self._cooked_attrs)
                self._cooked_by_tty.pop(os.fstat(self._tty_fd).st_rdev, None)
            except (termios.error, OSError, TypeError):
                pass
        if self._tty_file is not None:
            try:
                self._tty_file.close()
            except Exception:
                pass

    def view_in_editor(self, text, *, suffix='.txt'):
        """open text in the editor read-only as a pager, then restore the screen.
        for inspecting large content (the system prompt) without dumping it
        into the conversation buffer. the next prompt() repaints; the brief
        cooked window between here and there reads no input."""
        import tempfile

        with tempfile.NamedTemporaryFile(mode='w', suffix=suffix, delete=False) as f:
            f.write(text)
            tmp = f.name
        self.push_focus('editor')
        try:
            sys.stdout.write(f'{ALT_EXIT}{CUR_SHOW}')
            sys.stdout.flush()
            termios.tcsetattr(self._tty_fd, termios.TCSADRAIN, self._cooked_attrs)
            run_editor(tmp, readonly=True)
        finally:
            try:
                os.unlink(tmp)
            except OSError:
                pass
            self.pop_focus()

    def edit_in_editor(self, text, *, suffix='.txt'):
        """open text in the editor (writable), restore the screen, and return the
        edited text - or None if the buffer was left unchanged. companion to
        view_in_editor, which is read-only. focus handling is identical: the
        pump's writes buffer behind the 'editor' focus and repaint on pop."""
        import tempfile

        with tempfile.NamedTemporaryFile(mode='w', suffix=suffix, delete=False) as f:
            f.write(text)
            tmp = f.name
        new_text = text
        self.push_focus('editor')
        try:
            sys.stdout.write(f'{ALT_EXIT}{CUR_SHOW}')
            sys.stdout.flush()
            termios.tcsetattr(self._tty_fd, termios.TCSADRAIN, self._cooked_attrs)
            run_editor(tmp)
            with open(tmp) as f:
                new_text = f.read()
        finally:
            try:
                os.unlink(tmp)
            except OSError:
                pass
            self.pop_focus()
        if new_text == text:
            return None
        return new_text

    def prompt(self, msg='> '):
        """collect user input. blocking. raises KeyboardInterrupt / EOFError."""
        self._in_prompt = True
        self._current_prompt_msg = msg
        # the input buffer persists across prompt() calls: it is only emptied on
        # submit (below) or Ctrl-C (see modes.py). so a ':' command that exits
        # and re-enters prompt() keeps the half-typed input intact.
        self._history_idx = -1
        self._history_draft = []
        self._command_result = None

        # normal is the resting mode: a fresh screen starts in it, a
        # submitted prompt returns to it (modes.py), and a ':' command or a
        # search leaves through it. insert survives only a re-entry that
        # interrupted typing - an overlay opened mid-draft (Ctrl-T, Ctrl-P)
        # hands the keyboard back where it was.
        if self._state.mode != Mode.INSERT:
            self._state.mode = Mode.NORMAL
        # still following the conversation: keep the viewport, and the
        # normal-mode cursor, on its tail.
        if self._state.auto_scroll:
            total = self._buffer.line_count()
            content_rows = self._layout.content_rows
            self._state.viewport_offset = max(0, total - content_rows)
            self._state.cursor_row = max(0, total - 1)
            self._new_content_below = False

        self._layout.update_input_height(self._input_buf, self._PROMPT_PREFIX, self._CONT_PREFIX)

        old = termios.tcgetattr(self._tty_fd)
        result = None
        caught_exc = None
        cmd_result = None

        try:
            # TCSADRAIN, and no flush: keys typed while the main thread was
            # busy between two prompts (see _quiet_from) are kept and read
            # here, in order.
            tty.setraw(self._tty_fd, termios.TCSADRAIN)
            self._refresh_all()
            if self._state.mode == Mode.INSERT:
                sys.stdout.write(f'{CUR_SHOW}{CURSOR_BAR}')
            else:
                sys.stdout.write(f'{CUR_SHOW}{CURSOR_BLOCK}')
            self._place_live_cursor()
            sys.stdout.flush()

            while True:
                # under the render lock: the rewrap rebuilds the buffer's
                # segment tables, and the worker thread may be replacing a
                # streamed block in them right now.
                with self._render_lock:
                    if self._resize_pending:
                        self._resize_pending = False
                        self._handle_resize()

                # service any pending cross-thread UI request (e.g. an
                # allow/deny confirmation issued by the LLM worker) before
                # reading the next key.
                if self._req_pending is not None:
                    self._service_requests()

                # a background thread (e.g. the attach pump on host-exit) asked
                # prompt() to return without a keypress.
                if self._prompt_abort:
                    self._prompt_abort = False
                    break

                rlist, _, _ = select.select([self._tty_fd], [], [], 0.05)

                # flush any pending batched writes
                if self._write_pending:
                    with self._render_lock:
                        self._stream_frame()

                if not rlist: continue

                key = read_key(self._tty_fd)
                if self._key_dismiss and self._dismiss_on_key(key):
                    sys.stdout.flush()
                    continue
                try:
                    self._modes.handle_key(key, self._state, self)
                except SubmitException as e:
                    result = e.value
                    break
                except CommandException as e:
                    cmd_result = e.value
                    break

                sys.stdout.flush()

        except (KeyboardInterrupt, EOFError) as exc:
            caught_exc = exc
        finally:
            termios.tcsetattr(self._tty_fd, termios.TCSADRAIN, self._attrs_after_prompt(old))
            self._in_prompt = False
            if caught_exc is not None:
                raise caught_exc

        if cmd_result is not None:
            # command mode produced a command - store it for the caller
            self._command_result = cmd_result
            return ''

        # clear the input area on submit so the next prompt() call starts clean.
        # the caller is responsible for echoing the submitted text into the
        # content buffer at the right time - when prompts are queued the
        # echo should happen when the LLM actually starts processing it,
        # not at submit time. a ':' command exits via the cmd_result path above,
        # so it never reaches here and keeps the buffer.
        if result is not None:
            self._input_buf = []
            self._cursor_pos = 0
            with self._render_lock:
                self._layout.render_input([],
                                          0,
                                          Mode.NORMAL,
                                          self._PROMPT_PREFIX,
                                          self._CONT_PREFIX,
                                          self._cols)

        return result

    def push_focus(self, name):
        """mark name as the currently-focused window. while the focus stack
        is not at 'main', the conversation view's ANSI emit is suppressed.
        write()/set_status() still update the buffer so nothing is lost -
        they just don't paint."""
        with self._render_lock:
            self._focus_stack.append(name)

    def pop_focus(self):
        """pop the top window. when we land back on 'main', redraw fully."""
        with self._render_lock:
            if len(self._focus_stack) > 1:
                self._focus_stack.pop()
            if self._focus_stack[-1] == 'main':
                self._restore_after_overlay()

    def current_focus(self):
        return self._focus_stack[-1]

    def _restore_after_overlay(self):
        """restore the main TUI after an overlay exits: sync dimensions (the
        overlay may have handled resize), re-enter alternate screen, rewrap
        content, and redraw."""
        # the overlay's resize handler updated self._rows/self._cols
        self._layout.resize(self._rows, self._cols)
        self._buffer.rewrap(self._cols)
        total = self._buffer.line_count()
        content_rows = self._layout.content_rows
        if self._state.auto_scroll:
            self._state.viewport_offset = max(0, total - content_rows)
        # one synchronized frame: the erase and the repaint land together, so
        # the terminal never shows the blank (or the overlay's leftovers) in
        # between. ALT_ENTER is a no-op after an overlay (it never left the
        # alternate screen) and the way back after an editor, which did.
        self._begin_frame()
        try:
            sys.stdout.write(ALT_ENTER + MOUSE_ON + BRACKET_PASTE_ON + ERASE_SCREEN)
            self._refresh_all()
        finally:
            self._end_frame()
        self._write_pending = False
        self._last_render_time = time.monotonic()

    def prompt_tools_overlay(self, tool_entries, enabled):
        """interactive tools toggle overlay. see overlays/tools.py for docs."""
        from .overlays.tools import prompt_tools_overlay

        self.push_focus('tools')
        try:
            return prompt_tools_overlay(self, tool_entries, enabled)
        finally:
            self.pop_focus()

    def prompt_skills_overlay(self, skill_names, active):
        """interactive skills toggle overlay (same UI as the tools toggle).
        skill_names is the list of available skills; active the names
        currently enabled. returns the new active set."""
        from .overlays.tools import prompt_tools_overlay

        entries = [(name, 'skill') for name in sorted(skill_names)]
        self.push_focus('skills')
        try:
            return prompt_tools_overlay(self, entries, set(active))
        finally:
            self.pop_focus()

    def prompt_model_overlay(self, models, prices=None, favorites=False):
        """interactive model picker. returns selected model name or None.
        prices maps model id -> price record for a right-aligned label;
        favorites=True enables the favorites section (the :models view)."""
        from .overlays.model import prompt_model_overlay

        self.push_focus('model')
        try:
            return prompt_model_overlay(self, models, prices=prices, favorites=favorites)
        finally:
            self.pop_focus()

    def prompt_config_overlay(self, settings):
        """interactive session-config menu. see overlays/config.py for docs.
        returns True if any setting changed."""
        from .overlays.config import prompt_config_overlay

        self.push_focus('config')
        try:
            return prompt_config_overlay(self, settings)
        finally:
            self.pop_focus()

    def prompt_session_overlay(self, sessions, preview_fn=None):
        """interactive session picker. returns the selected label or None on
        cancel. sessions is kept in the caller's order (newest-first). the
        list is navigated tools/skills-style (j/k, gg/G, /search) so the
        preview only follows the cursor. preview_fn(label, width, max_lines)
        renders the preview pane for the selected session."""
        from .overlays.model import prompt_model_overlay

        self.push_focus('model')
        try:
            return prompt_model_overlay(self,
                                        sessions,
                                        presorted=True,
                                        noun="sessions",
                                        preview_fn=preview_fn,
                                        navigate=True)
        finally:
            self.pop_focus()

    def prompt_theme_overlay(self, themes, current=None, on_move=None):
        """theme picker over theme names (kept in the caller's order), the
        cursor starting on `current`. on_move(name) is called as the cursor
        lands on each one, so the caller can preview it live. returns the
        picked name or None on cancel."""
        from .overlays.model import prompt_model_overlay

        self.push_focus('model')
        try:
            return prompt_model_overlay(self,
                                        themes,
                                        presorted=True,
                                        noun="themes",
                                        navigate=True,
                                        on_move=on_move,
                                        initial=current)
        finally:
            self.pop_focus()

    def prompt_history_overlay(self, entries, preview_fn=None):
        """picker over prompt-history entries (kept in the caller's
        newest-first order): type words to filter - every word must appear in
        the prompt - and the preview pane shows the full prompt. returns the
        picked entry or None on cancel."""
        from .overlays.model import prompt_model_overlay, _terms_match

        self.push_focus('model')
        try:
            return prompt_model_overlay(self,
                                        entries,
                                        presorted=True,
                                        noun="prompts",
                                        preview_fn=preview_fn,
                                        match_fn=_terms_match)
        finally:
            self.pop_focus()

    def prompt_agents_overlay(self, fetch_fn, preview_fn, stop_fn=None, self_id=None):
        """live agents tree (tree(1)-style hierarchy + auto-refreshing preview).
        fetch_fn() returns the node snapshot (see cli._agent_tree_nodes);
        preview_fn(node, width, max_lines) renders the selected agent; stop_fn(id)
        interrupts one live agent (Ctrl-K); self_id marks the agent being viewed
        from. returns the selected run id or None."""
        from .overlays.agents import prompt_agents_overlay

        self.push_focus('agents')
        try:
            return prompt_agents_overlay(self, fetch_fn, preview_fn, stop_fn, self_id)
        finally:
            self.pop_focus()

    def prompt_attach_overlay(self, view, *, title, watch=None, drain_fn=None,
                              kill_fn=None, ctx_fn=None, status_fn=None):
        """live read-only mirror of another agent's conversation (see
        overlays/attach.py). view holds the rendered lines; watch is the
        socket carrying the agent's event broadcast and drain_fn appends
        what it receives; kill_fn() interrupts the agent on Ctrl-K; ctx_fn()
        is the agent's context readout for the status row; status_fn(max_rows,
        max_cols) is its status panel, toggled on Tab."""
        from .overlays.attach import prompt_attach_overlay

        self.push_focus('attach')
        try:
            return prompt_attach_overlay(self,
                                         view,
                                         title=title,
                                         watch=watch,
                                         drain_fn=drain_fn,
                                         kill_fn=kill_fn,
                                         ctx_fn=ctx_fn,
                                         status_fn=status_fn)
        finally:
            self.pop_focus()

    def prompt_tree_overlay(self, fetch_fn, **kwargs):
        """generic tree picker (see overlays.tree.prompt_tree_overlay). exposed
        for future hierarchical views; the agents view uses it via
        prompt_agents_overlay."""
        from .overlays.tree import prompt_tree_overlay

        self.push_focus('tree')
        try:
            return prompt_tree_overlay(self, fetch_fn, **kwargs)
        finally:
            self.pop_focus()

    def prompt_requests_overlay(self, fetch_fn, detail_fn, *, title='Requests'):
        """the HTTP requests an agent sent to the model server. see
        overlays/requests.py for docs."""
        from .overlays.requests import prompt_requests_overlay

        self.push_focus('requests')
        try:
            return prompt_requests_overlay(self, fetch_fn, detail_fn, title=title)
        finally:
            self.pop_focus()

    def prompt_messages_overlay(self, messages, *,
                                context_size=0, prompt_tokens=0, sample_chars=0,
                                refetch=None, revision=None, readonly=False):
        """interactive messages overlay. see overlays/messages.py for docs."""
        from .overlays.messages import prompt_messages_overlay

        self.push_focus('messages')
        try:
            return prompt_messages_overlay(self,
                                           messages,
                                           context_size=context_size,
                                           prompt_tokens=prompt_tokens,
                                           sample_chars=sample_chars,
                                           refetch=refetch,
                                           revision=revision,
                                           readonly=readonly)
        finally:
            self.pop_focus()

    def submit_request(self, request):
        """hand a UI request to the conversation and wait for its answer. the
        request becomes a live ask element (see ask.py) appended to the
        conversation, answered by the user in insert mode. from a non-UI
        thread (the LLM worker) the main thread services it from inside
        prompt() (see _service_requests) and we block on the answer; from the
        main thread (a `:` command) there is no prompt loop running, so we
        nest one and let finish_live abort it once the answer lands. returns
        the element's result (a bool for 'confirm', ...), or None if the
        screen is closed / the element was abandoned."""
        if self._closed:
            return None
        done = threading.Event()
        box = {}
        with self._req_lock:
            self._req_pending = (request, done, box)
        if threading.current_thread() is not threading.main_thread():
            done.wait()
            return box.get('result')
        self._live_nested = True
        try:
            self.prompt(self._current_prompt_msg)
        finally:
            self._live_nested = False
            if self._live is not None:
                self.finish_live()
        return box.get('result')

    def _service_requests(self):
        """turn the pending cross-thread UI request into the live ask
        element: append it to the conversation as its own block and hold it
        until a key answers it (modes.py routes insert-mode keys to it).
        called from prompt()'s input loop on the main thread."""
        with self._req_lock:
            pend = self._req_pending
            self._req_pending = None
        if pend is None: return

        request, done, box = pend
        kind = request.get('kind')
        if kind == 'confirm':
            element = ConfirmAsk(request.get('title', 'Allow this action?'),
                                 body=request.get('body', ''))
        elif kind == 'select':
            element = SelectAsk(request.get('title', ''), request.get('options', []))
        elif kind == 'multiselect':
            element = MultiAsk(request.get('title', ''),
                               request.get('options', []),
                               default=request.get('default', []))
        elif kind == 'text':
            element = TextAsk(request.get('title', ''),
                              default=request.get('default', ''),
                              secret=request.get('secret', False))
        else:
            box['result'] = None
            done.set()
            return

        self._live = element
        self._live_request = (done, box)
        # an ask takes its keys in insert mode: switch there so it can be
        # answered at once, and go back to where the user was afterwards.
        self._live_prev_mode = self._state.mode
        self._state.mode = Mode.INSERT
        with self._render_lock:
            self._start_block()
            self._current_kind = self.ASK
            self._buffer.append_text(self._live_text(element), gutter=self._kind_gutter(self.ASK))
            self._live_seg = self._buffer.segment_count() - 1
            total = self._buffer.line_count()
            if self._state.auto_scroll:
                self._state.viewport_offset = max(0, total - self._layout.content_rows)
                self._state.cursor_row = max(0, total - 1)
                self._new_content_below = False
            else:
                self._new_content_below = True
            self._refresh_all()

    def _live_text(self, element):
        """the element rendered as one buffer segment."""
        width = max(1, self._cols - len(ansi_strip(self._kind_gutter(self.ASK))))
        return '\n'.join(element.lines(width)) + '\n'

    def repaint_live(self):
        """redraw the live element in place after a key it consumed."""
        with self._render_lock:
            self._buffer.replace_segment(self._live_seg, self._live_text(self._live))
            if self._state.auto_scroll:
                total = self._buffer.line_count()
                self._state.viewport_offset = max(0, total - self._layout.content_rows)
                self._state.cursor_row = max(0, total - 1)
            self._refresh_all()

    def finish_live(self):
        """the live element answered (or was abandoned): paint its final
        state, hand the result to the waiting request, free the slot. a
        request nested from the main thread also gets its prompt() aborted."""
        element = self._live
        done, box = self._live_request
        self._live = None
        self._live_request = None
        element.answered = True
        if self._state.mode == Mode.INSERT and self._live_prev_mode != Mode.INSERT:
            self._state.mode = Mode.NORMAL
        self._live_prev_mode = None
        with self._render_lock:
            self._buffer.replace_segment(self._live_seg, self._live_text(element))
            self._refresh_all()
        box['result'] = element.result
        done.set()
        if self._live_nested:
            self._prompt_abort = True

    def _live_cursor_line(self):
        """the buffer line the live element's cursor sits on. the element's
        cursor row counts its logical lines; the buffer wraps them (a long
        confirm detail spans several rows), so the rows before it are wrapped
        with the buffer's own width and wrapper and counted as display rows."""
        gutter_w = len(ansi_strip(self._kind_gutter(self.ASK)))
        width = max(1, self._cols - gutter_w)
        row_off, _ = self._live.cursor
        rows = 0
        for text in self._live.lines(width)[:row_off]:
            rows += len(wrap_ansi(text, width))
        return self._buffer.segment_start(self._live_seg) + rows

    def _place_live_cursor(self):
        """park the cursor inside the live element while insert mode is
        answering it; render_input parked it in the input box before us."""
        if self._live is None: return
        if self._state.mode != Mode.INSERT: return
        line = self._live_cursor_line()
        vrow = line - self._state.viewport_offset
        if vrow < 0 or vrow >= self._layout.content_rows: return
        _, col = self._live.cursor
        gutter_w = len(ansi_strip(self._kind_gutter(self.ASK)))
        sys.stdout.write(cur_move(vrow + 1 + self._layout.content_top, min(gutter_w + col + 1, self._cols)))
        sys.stdout.write(f'{CUR_SHOW}{CURSOR_BLOCK}')

    def _refresh_content(self):
        """re-render the content viewport area (and the widgets above it)."""
        self._layout.render_content(self._buffer._lines,
                                    self._layout.content_rows,
                                    self._cols,
                                    cursor_row=self._state.cursor_row,
                                    selection=self._build_selection(),
                                    search_spans=self._build_search_spans(),
                                    viewport_offset=self._state.viewport_offset,
                                    widget_lines=self._widget_lines(),
                                    positioned_cells=self._positioned_cells())

    def _refresh_status(self):
        """re-render the status line (its own frame when called directly)."""
        self._begin_frame()
        search_buf = None
        if self._state.mode == Mode.SEARCH:
            search_buf = self._state.search_buf
        command_buf = None
        if self._state.mode == Mode.COMMAND:
            command_buf = self._state.command_buf

        self._layout.render_status(self._state.mode,
                                   self._status_text,
                                   status_right=self._status_right,
                                   search_buf=search_buf,
                                   search_direction=self._state.search_direction,
                                   viewport_offset=self._state.viewport_offset,
                                   total_lines=self._buffer.line_count(),
                                   cols=self._cols,
                                   auto_scroll=self._state.auto_scroll,
                                   new_content_below=self._new_content_below,
                                   command_buf=command_buf,
                                   cursor_row=self._state.cursor_row)
        self._end_frame()

    def _refresh_input(self):
        """re-render the input/prompt area (its own frame when called directly)."""
        self._begin_frame()
        prev_height = self._layout.input_height
        self._layout.update_input_height(self._input_buf, self._PROMPT_PREFIX, self._CONT_PREFIX)
        if self._layout.input_height != prev_height:
            # input area resized - the content viewport grew or shrank.
            # rebalance viewport_offset so the buffer stays anchored, and
            # redraw content + status so rows that transitioned between
            # input and content don't keep stale text.
            total = self._buffer.line_count()
            content_rows = self._layout.content_rows
            max_offset = max(0, total - content_rows)
            if self._state.auto_scroll:
                self._state.viewport_offset = max_offset
            else:
                self._state.viewport_offset = min(self._state.viewport_offset, max_offset)
            self._refresh_content()
            self._refresh_status()
        self._layout.render_input(self._input_buf,
                                  self._cursor_pos,
                                  self._state.mode,
                                  self._PROMPT_PREFIX,
                                  self._CONT_PREFIX,
                                  self._cols,
                                  command_buf=self._state.command_buf)
        self._end_frame()

    def _build_search_spans(self):
        """group the flat match list into per-line (start, end) spans."""
        if not self._state.search_matches:
            return None
        spans = {}
        for row, s, e in self._state.search_matches:
            spans.setdefault(row, []).append((s, e))
        return spans

    def _build_selection(self):
        """build the selection tuple for visual mode, or None."""
        if self._state.mode not in (Mode.VISUAL, Mode.VISUAL_LINE):
            return None
        line_mode = self._state.mode == Mode.VISUAL_LINE
        sr = self._state.visual_anchor_row
        er = self._state.cursor_row
        sc = self._state.visual_anchor_col
        ec = self._state.cursor_col
        if sr > er or (sr == er and sc > ec):
            sr, sc, er, ec = er, ec, sr, sc
        return (sr, er, line_mode, sc, ec)

    def _refresh_all(self):
        """full screen redraw, presented as one frame."""
        self._begin_frame()
        self._layout.update_input_height(self._input_buf, self._PROMPT_PREFIX, self._CONT_PREFIX)
        search_buf = None
        if self._state.mode == Mode.SEARCH:
            search_buf = self._state.search_buf

        self._layout.render_all(self._buffer._lines,
                                self._state.viewport_offset,
                                self._state.mode,
                                self._status_text,
                                self._input_buf,
                                self._cursor_pos,
                                self._PROMPT_PREFIX,
                                self._CONT_PREFIX,
                                status_right=self._status_right,
                                search_buf=search_buf,
                                search_direction=self._state.search_direction,
                                search_spans=self._build_search_spans(),
                                selection=self._build_selection(),
                                total_lines=self._buffer.line_count(),
                                command_buf=self._state.command_buf,
                                auto_scroll=self._state.auto_scroll,
                                new_content_below=self._new_content_below,
                                cursor_row=self._state.cursor_row,
                                cursor_col=self._state.cursor_col,
                                widget_lines=self._widget_lines(),
                                positioned_cells=self._positioned_cells())
        self._place_live_cursor()
        self._end_frame()

    def _on_resize(self, signum, frame):
        ts = shutil.get_terminal_size()
        self._rows = ts.lines
        self._cols = ts.columns
        self._resize_pending = True

    def _handle_resize(self):
        """handle terminal resize: rewrap buffer and full redraw. while an
        overlay owns the screen, just rewrap the buffer/layout - the overlay
        has its own SIGWINCH handler and will repaint itself; drawing the
        conversation view here would punch through the overlay."""
        self._buffer.rewrap(self._cols)
        self._layout.resize(self._rows, self._cols)
        total = self._buffer.line_count()
        content_rows = self._layout.content_rows
        max_offset = max(0, total - content_rows)
        if self._state.auto_scroll:
            self._state.viewport_offset = max(0, total - content_rows)
        else:
            self._state.viewport_offset = min(self._state.viewport_offset, max_offset)

        # clamp cursor to valid range and ensure it's visible
        self._state.cursor_row = max(0, min(self._state.cursor_row, max(0, total - 1)))
        if self._state.cursor_row < self._state.viewport_offset:
            self._state.viewport_offset = self._state.cursor_row
        elif self._state.cursor_row >= self._state.viewport_offset + content_rows:
            self._state.viewport_offset = self._state.cursor_row - content_rows + 1

        if self._focus_stack[-1] != 'main': return
        sys.stdout.write(ERASE_SCREEN)
        self._refresh_all()
