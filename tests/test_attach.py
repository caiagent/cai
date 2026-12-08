"""Tests for the read-only attach path of the :agents view.

_AttachView is the write(text, kind=, block=) surface the attach overlay
paints from - the same contract Screen offers, so the shared renderers
(tui._replay_messages, tui._Transcript) paint into it unchanged. _attach_agent
mirrors a served agent over a second wire: the stored conversation first, then
the run's EVENT broadcast - without ever driving the agent. The overlay's tty
loop is not under test (it needs a terminal); a fake screen stands in for it
and drives the drain callback directly.
"""
import threading

from test_wired_agent import UsageApi, make_agent, run_turn_over

from cai import channel
from cai.environment import Settings
from cai.screen.ansi import ansi_strip
from cai.screen.screen import Screen
from cai.tui import _AttachView, _attach_agent, _replay_messages
from cai.wire import Wire
from cai.wired_agent import UnixWiredAgent


def _plain_text(view):
    lines = []
    for line in view.get_lines(0, view.line_count()):
        lines.append(ansi_strip(line))
    return "\n".join(lines)


# --------------------------------------------------------------------------
# _AttachView: the paint surface
# --------------------------------------------------------------------------

def test_attach_view_replays_a_conversation():
    view = _AttachView(80)
    messages = []
    messages.append({"role": "user", "content": "hello"})
    messages.append({"role": "assistant", "content": "world"})
    _replay_messages(view, messages, Settings())
    text = _plain_text(view)
    assert "> hello" in text
    assert "world" in text


def test_attach_view_separates_blocks_with_one_blank_row():
    view = _AttachView(80)
    view.write("> hello\n", kind=Screen.USER, block=True)
    view.write("world\n\n\n", kind=Screen.RESPONSE, block=True)
    view.write("again\n", kind=Screen.RESPONSE, block=True)
    lines = []
    for line in view.get_lines(0, view.line_count()):
        lines.append(ansi_strip(line).strip("▌ "))
    assert lines == ["> hello", "", "world", "", "again"]


def test_attach_view_versions_every_write():
    view = _AttachView(80)
    before = view.version
    view.write("chunk", kind=Screen.RESPONSE)
    assert view.version > before


def test_attach_view_rewraps_to_a_new_width():
    view = _AttachView(80)
    view.write("x" * 100 + "\n", kind=Screen.RESPONSE)
    wide = view.line_count()
    view.rewrap(40)
    assert view.line_count() > wide


# --------------------------------------------------------------------------
# _attach_agent: the read-only mirror over the wire
# --------------------------------------------------------------------------

class _OverlayScreen:
    """just enough of a Screen for _attach_agent: the width the view wraps at,
    and a prompt_attach_overlay that - instead of painting a tty - submits one
    more turn through the driver wire and drains the broadcast into the view
    until the streamed answer shows."""

    cols = 80

    def __init__(self, driver, answer):
        self._driver = driver
        self._answer = answer
        self.view = None

    def prompt_attach_overlay(self, view, *, title, watch=None, drain_fn=None,
                              kill_fn=None, ctx_fn=None, status_fn=None):
        self.view = view
        self.status = status_fn(30, 100)
        self.ctx_before = ctx_fn()
        self._driver.send_submit("two")
        while self._answer not in _plain_text(view) or ctx_fn() == self.ctx_before:
            assert drain_fn() is True
        self.ctx_after = ctx_fn()


def _patch_registry(tmp_path, monkeypatch):
    from cai.agents_registry import AgentsRegistry

    def _sock_path(name):
        return str(tmp_path / f"{name}.sock")

    monkeypatch.setattr(AgentsRegistry, "sock_path", staticmethod(_sock_path))
    return _sock_path


def test_attach_agent_mirrors_snapshot_then_live_stream(tmp_path, monkeypatch):
    sock_path = _patch_registry(tmp_path, monkeypatch)
    agent = make_agent(api=UsageApi(chunks=["echo"], totals=[100, 250]))
    served = UnixWiredAgent(agent, sock_path(agent.name))
    thread = threading.Thread(target=served.serve, daemon=True)
    thread.start()
    driver = channel.connect(sock_path(agent.name))
    driver_wire = Wire(driver)
    stops = []

    try:
        assert run_turn_over(driver_wire, "one") == "echo"

        node = {}
        node["id"] = agent.name
        node["name"] = agent.name
        screen = _OverlayScreen(driver_wire, "> two")
        assert _attach_agent(screen, node, Settings(), stops.append, None,
                             lambda model: 1000) is True
        assert screen.ctx_before == "ctx 10% (100/1000)"
        assert screen.ctx_after == "ctx 25% (250/1000)"

        text = _plain_text(screen.view)
        assert "> one" in text          # the snapshot, replayed before streaming
        assert "> two" in text          # the live turn, streamed off the broadcast
        assert stops == []              # never killed, never driven
        # the watcher sent nothing on its wire: both turns belong to the driver.
        ok, messages, _error = driver_wire.control("get_messages")
        assert ok is True
        roles = []
        for message in messages:
            roles.append(message["role"])
        assert roles == ["user", "assistant", "user", "assistant"]
    finally:
        driver.close()
        served.close()
        thread.join(timeout=5)


def test_attach_agent_falls_back_when_the_socket_is_gone(tmp_path, monkeypatch):
    _patch_registry(tmp_path, monkeypatch)
    node = {}
    node["id"] = "ghost"
    node["name"] = "ghost"
    assert _attach_agent(None, node, Settings(), None, None) is False


# --------------------------------------------------------------------------
# _conversation_tail: the :agents preview pane
# --------------------------------------------------------------------------

def test_conversation_tail_paints_like_the_attach_view():
    from cai.tui import _conversation_tail

    messages = [{"role": "user", "content": "hi"},
                {"role": "assistant", "content": "hello there"}]
    lines = [ansi_strip(l) for l in _conversation_tail(messages, 40, 10)]
    assert lines == ["▌ > hi", "", "▌ hello there"]
    assert [ansi_strip(l) for l in _conversation_tail(messages, 40, 1)] == ["▌ hello there"]


def test_conversation_tail_replays_only_the_newest_turns_from_a_user_turn():
    from cai.tui import _conversation_tail, _PREVIEW_MESSAGES

    messages = []
    for i in range(_PREVIEW_MESSAGES):
        messages.append({"role": "user", "content": f"old {i}"})
    messages.append({"role": "tool", "tool_call_id": "t", "content": "orphan reply"})
    messages.append({"role": "user", "content": "newest"})
    lines = [ansi_strip(l) for l in _conversation_tail(messages, 40, 100)]
    assert lines[-1] == "▌ > newest"
    assert "orphan reply" not in "\n".join(lines)
    assert "old 0" not in "\n".join(lines)
    assert "old 1" in "\n".join(lines)


def test_screen_wrapper_accepts_every_overlay_parameter():
    import inspect
    from cai.screen.overlays.attach import prompt_attach_overlay

    wrapper = set(inspect.signature(Screen.prompt_attach_overlay).parameters) - {"self"}
    overlay = set(inspect.signature(prompt_attach_overlay).parameters) - {"screen"}
    assert wrapper == overlay


class _TtyScreen:
    """the slice of a Screen the attach overlay itself reads: the tty it
    select()s for keys and the size it paints at."""

    def __init__(self, tty_fd, rows, cols):
        self._tty_fd = tty_fd
        self._rows = rows
        self._cols = cols


def _top_rows_after(keys, capsys):
    """open the attach overlay over a 100-line view on a 11-row screen (10
    content rows), feed it `keys` one at a time, and return the first content
    line on screen after each key."""
    import os
    import pty
    import re
    import time

    from cai.screen.ansi import KEY_ESC
    from cai.screen.overlays.attach import prompt_attach_overlay

    view = _AttachView(80)
    for i in range(100):
        view.write(f"line{i:03d}\n")
    master, slave = pty.openpty()
    tops = []

    def press():
        time.sleep(0.3)
        capsys.readouterr()
        for key in keys:
            os.write(master, key.encode())
            time.sleep(0.3)
            painted = re.findall(r"\x1b\[1;1H\x1b\[2K(?:\x1b\[[0-9;]*m)*\s*(line\d+)",
                                 capsys.readouterr().out)
            top = None
            if painted:
                top = painted[-1]
            tops.append(top)
        os.write(master, KEY_ESC.encode())

    presser = threading.Thread(target=press, daemon=True)
    presser.start()
    try:
        prompt_attach_overlay(_TtyScreen(slave, 11, 80), view, title="sub")
    finally:
        presser.join(timeout=5)
        os.close(master)
        os.close(slave)
    return tops


def test_attach_overlay_G_jumps_back_to_the_tail(capsys):
    # gg to the head, then G: the tail must repaint without new content.
    tops = _top_rows_after(["g", "g", "G"], capsys)
    assert tops[1] == "line000"
    assert tops[2] == "line090"


def test_attach_overlay_pages_with_pgup_and_pgdn(capsys):
    from cai.screen.ansi import KEY_PGDN, KEY_PGUP

    tops = _top_rows_after([KEY_PGUP, KEY_PGUP, KEY_PGDN], capsys)
    assert tops == ["line081", "line072", "line081"]


def test_attach_overlay_tab_shows_the_status_panel_and_the_next_key_closes_it(capsys):
    import os
    import pty
    import time

    from cai.screen.ansi import KEY_ESC, KEY_TAB
    from cai.screen.overlays.attach import prompt_attach_overlay

    view = _AttachView(80)
    for i in range(100):
        view.write(f"line{i:03d}\n")
    master, slave = pty.openpty()
    asked = []
    seen = []

    def _status(max_rows, max_cols):
        asked.append((max_rows, max_cols))
        return ["+--------+", "| PANEL  |", "+--------+"]

    def press():
        time.sleep(0.3)
        capsys.readouterr()
        # Tab opens the panel; 'g','g' close it and still jump to the head;
        # Tab reopens it and Esc only closes it; the last Esc leaves.
        for key in [KEY_TAB, "g", "g", KEY_TAB, KEY_ESC]:
            os.write(master, key.encode())
            time.sleep(0.3)
            seen.append(capsys.readouterr().out)
        os.write(master, KEY_ESC.encode())

    presser = threading.Thread(target=press, daemon=True)
    presser.start()
    try:
        result = prompt_attach_overlay(_TtyScreen(slave, 11, 80), view,
                                       title="sub", status_fn=_status)
    finally:
        presser.join(timeout=5)
        os.close(master)
        os.close(slave)
    assert result is None
    assert asked[0] == (10, 80)                 # sized to the conversation rows
    # centred: 3 lines over 10 rows start on row 4, 10 columns in 80 on column 36
    assert "\x1b[4;36H+--------+" in seen[0]
    assert "\x1b[5;36H| PANEL  |" in seen[0]
    assert "PANEL" not in seen[1]               # the first 'g' closed it
    assert "line000" in seen[2]                 # ... and 'gg' still jumped
    assert "PANEL" in seen[3]
    assert "PANEL" not in seen[4]               # Esc closed the panel, not the view
    assert "line000" in seen[4]


def test_agent_status_lines_reads_a_live_agent_over_its_socket(tmp_path, monkeypatch):
    from cai.tui.status import _agent_status_lines

    sock_path = _patch_registry(tmp_path, monkeypatch)
    agent = make_agent(api=UsageApi())
    served = UnixWiredAgent(agent, sock_path(agent.name))
    thread = threading.Thread(target=served.serve, daemon=True)
    thread.start()
    try:
        lines = _agent_status_lines(agent.name, 30, 100)
    finally:
        served.close()
        thread.join(timeout=2)
    text = ansi_strip("\n".join(lines))
    assert "status" in text
    assert agent.model in text
    assert _agent_status_lines("no-such-agent", 30, 100) is None
