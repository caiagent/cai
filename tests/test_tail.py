"""Tests for cai.tail - `cai --tail` following a served agent read-only.

Integration-style but fully offline: a real UnixWiredAgent serves a FakeApi
agent over a unix socket in tmp_path, the registry is pointed there, and
tail.run() attaches like any other client. No network, no config, no terminal -
the picker is exercised with the :agents view stubbed."""
import io
import socket
import sys
import threading
import time

import pytest

from test_wired_agent import FakeApi, make_agent, run_turn_over

from cai import channel
from cai import tail
from cai.environment import Settings
from cai.agents_registry import AgentsRegistry
from cai.events import Event, EventType
from cai.wire import Wire
from cai.wired_agent import UnixWiredAgent


def _registry_at(monkeypatch, tmp_path):
    """the registry in a tmp dir; returns its agents folder (the sockets)."""
    monkeypatch.setenv("CAI_REGISTRY", str(tmp_path))
    AgentsRegistry.ensure_dir()
    return tmp_path / "agents"


def _wait_for(predicate, message, timeout=5.0):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if predicate():
            return
        time.sleep(0.01)
    pytest.fail(f"timed out waiting for {message}")


# --------------------------------------------------------------------------
# live_names / completion
# --------------------------------------------------------------------------

def _stale_socket(path):
    """a crash leftover: a socket file whose listener is long gone."""
    sock = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    sock.bind(str(path))
    sock.close()


def test_live_names_skips_and_reaps_stale_sockets(monkeypatch, tmp_path):
    agents = _registry_at(monkeypatch, tmp_path)
    _stale_socket(agents / "dead.sock")

    agent = make_agent(api=FakeApi(chunks=["hello"]))
    served = UnixWiredAgent(agent, str(agents / "alive.sock"))
    thread = threading.Thread(target=served.serve, daemon=True)
    thread.start()

    assert tail.live_names() == ["alive"]
    # the probe that found the corpse also buried it.
    assert not (agents / "dead.sock").exists()

    served.close()
    thread.join(timeout=5)


def test_registry_connect_reaps_only_on_refused(monkeypatch, tmp_path):
    agents = _registry_at(monkeypatch, tmp_path)
    _stale_socket(agents / "dead.sock")

    # refused: the definitive stale signal - raised through, file reaped.
    with pytest.raises(ConnectionRefusedError):
        AgentsRegistry.connect("dead")
    assert not (agents / "dead.sock").exists()

    # missing: plain OSError, nothing to reap, nothing created.
    with pytest.raises(OSError):
        AgentsRegistry.connect("ghost")

    # live: connects, and the socket file stays.
    agent = make_agent(api=FakeApi(chunks=["hello"]))
    served = UnixWiredAgent(agent, str(agents / "alive.sock"))
    thread = threading.Thread(target=served.serve, daemon=True)
    thread.start()
    conn = AgentsRegistry.connect("alive")
    conn.close()
    assert (agents / "alive.sock").exists()
    served.close()
    thread.join(timeout=5)


# --------------------------------------------------------------------------
# tailing a live agent
# --------------------------------------------------------------------------

def test_tail_replays_backlog_then_streams_live(monkeypatch, tmp_path):
    agents = _registry_at(monkeypatch, tmp_path)
    # keep the test hermetic: the real settings read imports ~/.config/cai.
    monkeypatch.setattr(tail, "_settings", Settings)
    agent = make_agent(api=FakeApi(chunks=["hello"]))
    served = UnixWiredAgent(agent, str(agents / "a.sock"))
    serve_thread = threading.Thread(target=served.serve, daemon=True)
    serve_thread.start()

    # the owner drives one turn first, so the tail has a backlog to replay.
    owner = AgentsRegistry.connect("a")
    owner_wire = Wire(owner)
    assert run_turn_over(owner_wire, "hi") == "hello"

    out = io.StringIO()
    monkeypatch.setattr(sys, "stdout", out)
    box = {}
    def _tail():
        box["code"] = tail.run("a")
    tail_thread = threading.Thread(target=_tail, daemon=True)
    tail_thread.start()

    # backlog: the stored user turn and answer, replayed on attach.
    _wait_for(lambda: "> hi" in out.getvalue(), "backlog user turn")
    _wait_for(lambda: "hello" in out.getvalue(), "backlog answer")

    # live: a turn another client submits broadcasts to the tail.
    assert run_turn_over(owner_wire, "again") == "hello"
    _wait_for(lambda: "> again" in out.getvalue(), "live user turn")
    _wait_for(lambda: out.getvalue().count("hello") >= 2, "live answer")

    owner.close()
    served.close()
    tail_thread.join(timeout=5)
    assert not tail_thread.is_alive()
    assert box["code"] == 0
    assert "[a finished]" in out.getvalue()
    serve_thread.join(timeout=5)


def test_tail_unknown_agent_fails(monkeypatch, tmp_path, capsys):
    agents = _registry_at(monkeypatch, tmp_path)
    assert tail.run("ghost") == 1
    assert "--tail 'ghost': no agent of that id is being served" in capsys.readouterr().err


def test_bare_tail_without_live_agents_says_so(monkeypatch, tmp_path, capsys):
    agents = _registry_at(monkeypatch, tmp_path)
    assert tail.run("") == 1
    assert "no available running agent" in capsys.readouterr().out


# --------------------------------------------------------------------------
# the picker: the :agents view, the one bare --attach opens
# --------------------------------------------------------------------------

def test_pick_returns_the_agent_picked_in_the_agents_view(monkeypatch):
    from cai.tui import pickers

    settings = Settings()
    seen = {}
    def fake_pick(given, requests):
        seen["settings"] = given
        return "beta"
    monkeypatch.setattr(pickers, "_pick_agent", fake_pick)
    assert tail._pick(["alpha", "beta"], settings) == "beta"
    assert seen["settings"] is settings


def test_pick_left_without_a_pick_returns_none(monkeypatch):
    from cai.tui import pickers

    monkeypatch.setattr(pickers, "_pick_agent", lambda settings, requests: None)
    assert tail._pick(["alpha"], Settings()) is None


def test_pick_without_a_terminal_lists_the_ids(monkeypatch, capsys):
    from cai.tui import pickers

    def no_terminal(settings, requests):
        raise OSError("no tty")
    monkeypatch.setattr(pickers, "_pick_agent", no_terminal)
    assert tail._pick(["alpha", "beta"], Settings()) is None
    err = capsys.readouterr().err
    assert "no terminal to pick on" in err
    assert "alpha" in err
    assert "beta" in err


def test_agent_completer_filters_by_prefix(monkeypatch):
    from cai import cli
    monkeypatch.setattr(tail, "live_names", lambda: ["alpha", "beta", "alps"])
    assert cli._agent_completer("al") == ["alpha", "alps"]


# --------------------------------------------------------------------------
# rendering
# --------------------------------------------------------------------------

def test_replay_renders_the_stored_conversation():
    out = io.StringIO()
    printer = tail._Printer(out)
    messages = [
        {"role": "system", "content": "rules"},
        {"role": "user", "content": "do it"},
        {"role": "assistant",
         "content": "on it",
         "tool_calls": [{"id": "c1",
                         "type": "function",
                         "function": {"name": "fs__read",
                                      "arguments": "{\"path\": \"x\"}"}}]},
        {"role": "tool", "tool_call_id": "c1", "content": "12345"},
        {"role": "assistant", "content": "done"},
    ]
    tail._replay(printer, messages)
    text = out.getvalue()
    assert "rules" not in text                    # system turns are scaffolding
    assert "> do it" in text
    assert "on it" in text
    assert "-> fs__read(path=x)" in text
    assert "<- fs__read: 5 chars" in text
    assert "done" in text


def test_printer_honors_show_reasoning():
    out = io.StringIO()
    printer = tail._Printer(out, show_reasoning=False)
    printer.event(Event(type=EventType.REASONING, text="pondering"))
    printer.event(Event(type=EventType.CONTENT, text="answer"))
    assert "pondering" not in out.getvalue()
    assert "answer" in out.getvalue()


def test_printer_closes_a_midstream_line_before_a_tool_line():
    out = io.StringIO()
    printer = tail._Printer(out)
    printer.event(Event(type=EventType.CONTENT, text="thinking"))
    printer.event(Event(type=EventType.TOOL_CALL, tool_name="t", tool_args={}))
    assert "thinking\n" in out.getvalue()


def test_result_message_separates_turns():
    out = io.StringIO()
    printer = tail._Printer(out)
    printer.event(Event(type=EventType.CONTENT, text="answer"))
    tail._print_msg(printer, {"type": Wire.RESULT, "text": "x"})
    assert out.getvalue() == "answer\n\n"


def test_result_after_a_silent_turn_prints_nothing():
    out = io.StringIO()
    printer = tail._Printer(out)
    tail._print_msg(printer, {"type": Wire.RESULT, "text": "x"})
    tail._print_msg(printer, {"type": Wire.RESULT, "text": "x"})
    assert out.getvalue() == ""


def test_stream_trailing_newlines_never_blank_a_tool_line():
    out = io.StringIO()
    printer = tail._Printer(out)
    printer.event(Event(type=EventType.REASONING, text="pondering\n\n"))
    printer.event(Event(type=EventType.TOOL_CALL, tool_name="t", tool_args={}))
    assert out.getvalue() == "pondering\n  -> t()\n"


def test_stream_paragraph_breaks_inside_text_survive():
    out = io.StringIO()
    printer = tail._Printer(out)
    printer.event(Event(type=EventType.CONTENT, text="one\n\n"))
    printer.event(Event(type=EventType.CONTENT, text="two"))
    assert out.getvalue() == "one\n\ntwo"


def test_prompt_broadcasts_render_but_status_is_skipped():
    out = io.StringIO()
    printer = tail._Printer(out)
    tail._print_msg(printer, {"type": Wire.PROMPT, "kind": "confirm", "message": "sure?"})
    tail._print_msg(printer, {"type": Wire.PROMPT, "kind": "status", "message": "working"})
    text = out.getvalue()
    assert "[confirm] sure?" in text
    assert "working" not in text


def test_printer_long_args_render_as_a_block_plain_off_a_tty():
    out = io.StringIO()
    printer = tail._Printer(out)
    args = {"file_path": "n.txt", "content": "one\ntwo"}
    printer.event(Event(type=EventType.TOOL_CALL, tool_name="fs__create_file", tool_args=args))
    assert out.getvalue() == ("  -> fs__create_file(file_path=n.txt)\n"
                              "    content:\n"
                              "      one\n"
                              "      two\n")
    assert "\033[" not in out.getvalue()          # no colors off a tty, nothing dropped


def test_printer_python_code_prints_off_a_tty_too():
    out = io.StringIO()
    printer = tail._Printer(out)
    printer.event(Event(type=EventType.TOOL_CALL, tool_name="python", tool_args={"code": "print(1)"}))
    assert out.getvalue() == "  -> python()\n    print(1)\n"
