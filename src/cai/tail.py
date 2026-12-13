"""tail: follow a live served agent's conversation from the terminal.

`cai --tail <id>` attaches a read-only wire to the agent's unix socket
(~/.config/cai/agents/<id>.sock) and prints the conversation as it happens:
the stored messages first (the backlog), then the run's EVENT broadcast
streamed live. nothing is ever sent on the wire - no SUBMIT/STEER/INTERRUPT,
and PROMPT broadcasts are ignored (the owner answers them) - so the tailed
agent cannot be driven or disturbed from here; a UnixWiredAgent broadcasts to
every attached wire, and this one may come and go freely.

bare `--tail` picks the agent from the :agents view, the same picker bare
`cai --attach` opens. the flag's tab completion lists the same live agents; a
stale socket file left by a crash is skipped by both - and reaped by the
registry's connect() the moment the probe finds it refusing connections.

kept import-light on purpose: the CLI dispatches --tail before the heavy LLM
bootstrap, so tailing (and completing) needs neither config nor an API key."""
from __future__ import annotations

import sys

from cai.agents_registry import AgentsRegistry
from cai.events import EventType
from cai.origin import origin_label, origin_of
from cai.wire import Wire


_DIM = "\033[2m"
_RESET = "\033[0m"


def live_names():
    """the served agents whose socket accepts a connection."""
    return AgentsRegistry.list_names()


def _stored_call_args(function):
    """a stored tool call's arguments dict (they cross the API as JSON text)."""
    import json

    try:
        args = json.loads(function.get("arguments") or "{}")
    except ValueError:
        return {}
    if not isinstance(args, dict):
        return {}
    return args


class _Printer:
    """paints the conversation to stdout in the headless CLI's idiom: user
    turns as '> ...', streamed content raw, tool traffic and notes dimmed (on
    a TTY). tracks whether the cursor sits mid-stream so a line never glues
    onto a half-written content chunk. a stream chunk's trailing newlines are
    held back and only flushed when more text arrives - the model closes every
    reasoning/content block with '\\n\\n' before a tool call, and written
    eagerly those paint a stray blank line above each '->' line."""

    def __init__(self, out=None, show_reasoning=True):
        if out is None:
            out = sys.stdout
        self.out = out
        self.tty = out.isatty()
        self.show_reasoning = show_reasoning
        self.midline = False
        self.pending = 0        # held-back trailing newlines from stream()
        self.dirty = False      # anything painted since the last separator

    def stream(self, text, dim=False):
        if not text: return
        body = text.rstrip("\n")
        if body:
            if self.pending:
                self.out.write("\n" * self.pending)
                self.pending = 0
            if dim and self.tty:
                body = _DIM + body + _RESET
            self.out.write(body)
            self.out.flush()
            self.midline = True
            self.dirty = True
        self.pending += len(text) - len(body)

    def line(self, text, dim=True):
        # held newlines collapse into this line's own break: a block's
        # trailing '\n\n' must not blank-line the '->' that follows it.
        self.pending = 0
        if self.midline:
            self.out.write("\n")
            self.midline = False
        if dim and self.tty:
            text = _DIM + text + _RESET
        self.out.write(text + "\n")
        self.out.flush()
        self.dirty = True

    def separator(self):
        """the blank line between turns - skipped for a turn that painted
        nothing, so an invisible turn stays silent."""
        if not self.dirty: return
        self.line("", dim=False)
        self.dirty = False

    def tool_call(self, name, args):
        # the same rendering as the TUI transcript (render_tool_call): short
        # values inline, long ones as labelled blocks under the line, python
        # code syntax-colored - all of it, never truncated. the block carries
        # its own colors, so off a tty it is written stripped, not dropped.
        from cai.screen.ansi import ansi_strip
        from cai.screen.render import render_tool_call

        header, block = render_tool_call(name, args)
        self.line("  " + header)
        if not block:
            return
        if not self.tty:
            block = ansi_strip(block)
        for text in block.splitlines():
            self.out.write("  " + text + "\n")
        self.out.flush()
        self.out.flush()

    def user_turn(self, text, origin):
        """a user-role turn: the user's own as a '> ' prompt, one the harness
        injected (a sub-agent's report - see cai.origin) under a dim header
        naming who wrote it."""
        if origin is None:
            self.line(f"> {text}", dim=False)
            return
        self.line(f"[report from {origin_label(origin)}]")
        self.line(text, dim=False)

    def event(self, event):
        if event.type == EventType.USER:
            self.user_turn(event.text or "", getattr(event, "origin", None))
            return
        if event.type == EventType.CONTENT:
            self.stream(event.text or "")
            return
        if event.type == EventType.REASONING:
            if not self.show_reasoning: return
            self.stream(event.text or "", dim=True)
            return
        if event.type == EventType.TOOL_CALL:
            self.tool_call(event.tool_name, event.tool_args or {})
            return
        if event.type == EventType.TOOL_RESULT:
            self.line(f"  <- {event.tool_name}: {len(event.tool_result or '')} chars")
            return
        if event.type == EventType.RETRY:
            self.line(f"[{event.text}]")
            return


def _replay(printer, messages):
    """print the stored conversation the way the TUI's replay paints it: user
    turns, assistant content, tool calls as '->' lines, each tool reply as
    '<- name: N chars' (the name mapped back through the call id). system
    turns and stored reasoning are skipped - a tail wants the visible
    conversation, not the scaffolding."""
    call_names = {}
    for message in messages:
        role = message.get("role")
        content = message.get("content")
        if content is None:
            content = ""
        if not isinstance(content, str):
            content = str(content)
        if role == "user":
            printer.user_turn(content, origin_of(message))
            continue
        if role == "tool":
            name = call_names.get(message.get("tool_call_id"), "?")
            printer.line(f"  <- {name}: {len(content)} chars")
            continue
        if role != "assistant":
            continue
        if content.strip():
            printer.stream(content + "\n")
        for call in (message.get("tool_calls") or []):
            function = call.get("function") or {}
            name = function.get("name") or "?"
            call_names[call.get("id")] = name
            printer.tool_call(name, _stored_call_args(function))


def _settings():
    """the user's cai.settings, the same ones the TUI honors. loading the
    environment runs extension/init.py registrations - what every CLI run
    does anyway; still no config.json or API key needed. a broken init.py must
    not take a passive tail down with it, so any load failure means the
    defaults."""
    from cai.environment import Environment, Settings

    try:
        return Environment.default().load().settings
    except Exception:
        return Settings()


def _control(name, op):
    """run one read-only control op over a short-lived connection; None when
    the socket is gone or the op fails (the :agents view reads the same way)."""
    try:
        conn = AgentsRegistry.connect(name)
    except OSError:
        return None
    wire = Wire(conn)
    try:
        ok, value, _error = wire.control(op)
    except OSError:
        ok, value = False, None
    finally:
        conn.close()
    if not ok:
        return None
    return value


def _pick(names, settings):
    """pick one of the live agents `names` in the :agents view (the picker
    bare `cai --attach` opens) and return its id - None when the view was
    left without picking one, or when there is no terminal to show it on
    (the ids are printed so the user can retry with `--tail <id>`)."""
    from cai.tui.pickers import _pick_agent
    from cai.tui.requests import RequestStore

    try:
        return _pick_agent(settings, RequestStore(settings))
    except OSError:
        print("no terminal to pick on - live agents:", file=sys.stderr)
        for name in names:
            print(f"  {name}", file=sys.stderr)
        return None


def _print_msg(printer, msg):
    kind = msg.get("type")
    if kind == Wire.EVENT:
        printer.event(Wire.event_from_dict(msg["event"]))
        return
    if kind == Wire.RESULT:
        # end of turn: a blank line keeps turns visually separate.
        printer.separator()
        return
    if kind == Wire.PROMPT:
        # the owner answers prompts; a tail just shows them. status updates
        # are transient noise, so only real prompts and notifies print.
        if msg.get("kind") == "status": return
        printer.line(f"[{msg.get('kind')}] {msg.get('message') or ''}")
        return


def _follow(printer, name, wire):
    """block on the broadcast and print it until the agent goes away."""
    while True:
        try:
            messages = wire.recv()
        except OSError:
            messages = None
        if messages is None:
            printer.line(f"[{name} finished]")
            return 0
        for msg in messages:
            _print_msg(printer, msg)


def run(name):
    """the `cai --tail` entry: tail the agent whose id is `name`, or pick a
    live agent when name is empty. returns the process exit code."""
    settings = None
    if not name:
        names = live_names()
        if not names:
            print("no available running agent")
            return 1
        settings = _settings()
        name = _pick(names, settings)
        if name is None:
            return 1
    try:
        conn = AgentsRegistry.connect(name)
    except PermissionError as e:
        print(f"cai: --tail {name!r}: {e}", file=sys.stderr)
        return 1
    except OSError:
        print(f"cai: --tail {name!r}: no agent of that id is being served", file=sys.stderr)
        return 1
    # the stream attaches before the snapshot is read, so a message completing
    # in between renders twice at worst - never gets lost.
    wire = Wire(conn)
    if settings is None:
        settings = _settings()
    printer = _Printer(show_reasoning=settings.show_reasoning)
    _replay(printer, _control(name, "get_messages") or [])
    try:
        return _follow(printer, name, wire)
    except KeyboardInterrupt:
        return 0
    finally:
        try:
            conn.close()
        except OSError:
            pass
