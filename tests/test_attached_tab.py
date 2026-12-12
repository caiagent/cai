"""A tab is a client of a served agent, nothing more: it is built from a
socket path and reaches its agent only over the wire, so the agent may be one
this process does not own - here an agent served by the test itself, the way
a `cai --headless` process or a sub-agent serves one.

Offline: the agent's model is a fake api, and the tab's Screen runs on a pty.
"""
import os
import threading
import time

import pytest

from cai.agent import Agent
from cai.channel import connect
from cai.environment import Environment
from cai.origin import first_prompt, subagent_origin
from cai.tui import _Shared, _Tab, _Tabs
from cai.wire import Wire
from cai.wired_agent import UnixWiredAgent


class FakeApi:
    """streams `chunks` as one turn's answer (no tool calls -> final)."""

    def __init__(self, chunks):
        self.chunks = chunks

    def chat(self, messages, model, **kwargs):
        chunks = self.chunks
        def gen():
            for chunk in chunks:
                yield (chunk, None, None, {})
        return gen()


class GatedApi:
    """holds the turn open until `release` is set, then streams `chunks`.
    `started` fires when the model call begins."""

    def __init__(self, chunks):
        self.chunks = chunks
        self.started = threading.Event()
        self.release = threading.Event()

    def chat(self, messages, model, **kwargs):
        chunks = self.chunks
        started = self.started
        release = self.release
        def gen():
            started.set()
            release.wait()
            for chunk in chunks:
                yield (chunk, None, None, {})
        return gen()


class _Registry:
    """the models registry a status line asks for a context window."""

    def context_length(self, model):
        return 0


class _Stdin:
    """a terminal on stdin, for the Screen to take its keys from."""

    def __init__(self, fd):
        self._fd = fd

    def isatty(self):
        return True

    def fileno(self):
        return self._fd


@pytest.fixture
def terminal(tmp_path, monkeypatch):
    """a pty on stdin and a private HOME (the Screen's input history)."""
    import sys

    monkeypatch.setenv("HOME", str(tmp_path))
    master, slave = os.openpty()
    monkeypatch.setattr(sys, "stdin", _Stdin(slave))
    yield
    os.close(master)
    os.close(slave)


@pytest.fixture
def served(tmp_path):
    """serve(api) -> (agent, server): an agent served on a socket the way a
    process of its own would serve it - nothing a tab is handed but the path."""
    servers = []

    def serve(api):
        agent = Agent(name="elsewhere", model="m", api=api, env=Environment())
        server = UnixWiredAgent(agent, path=str(tmp_path / "elsewhere.sock"))
        threading.Thread(target=server.serve, daemon=True).start()
        servers.append(server)
        return agent, server

    yield serve
    for server in servers:
        server.close()
        server.agent.close()


def _shared():
    return _Shared(Environment(), _Registry(), 0, [], (), {}, None)


def _open(path, tabs):
    """a tab on the agent served at path, started the way the TUI starts one."""
    tab = _Tab(path, _shared(), tabs)
    tab.poll_loop.start()
    return tab


def _wait(condition, timeout=5.0):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if condition():
            return True
        time.sleep(0.01)
    return False


def _text(tab):
    buffer = tab.screen._buffer
    lines = []
    for index in range(buffer.line_count()):
        lines.append(buffer.get_plain_text(index))
    return "\n".join(lines)


def test_first_prompt_is_the_first_thing_the_user_typed():
    assert first_prompt([]) == ""
    messages = []
    messages.append({"role": "system", "content": "s"})
    report = {"role": "user", "content": "a report"}
    report["_origin"] = subagent_origin("child")
    messages.append(report)
    messages.append({"role": "user", "content": "  fix the\n login bug  "})
    messages.append({"role": "user", "content": "and then this"})
    assert first_prompt(messages) == "fix the login bug"
    assert len(first_prompt([{"role": "user", "content": "x" * 5000}])) == 200


def test_get_info_reports_busy_and_the_first_prompt(served):
    api = GatedApi(["done"])
    agent, server = served(api)
    client = Wire(connect(server.path))
    try:
        ok, info, _error = client.control("get_info")
        assert ok and info["busy"] is False and info["first_prompt"] == ""
        client.send_submit("count the files")
        assert api.started.wait(5)
        other = Wire(connect(server.path))
        try:
            ok, info, _error = other.control("get_info")
        finally:
            other.channel.close()
        assert ok and info["busy"] is True and info["first_prompt"] == "count the files"
    finally:
        api.release.set()
        client.channel.close()


def test_a_tab_drives_an_agent_it_does_not_own(terminal, served):
    agent, server = served(FakeApi(["the ", "answer"]))
    tabs = _Tabs()
    tab = _open(server.path, tabs)
    try:
        assert tab.server is None
        assert tab.model == "m" and tab.label == "elsewhere"
        tab.pending.user_queued()
        tab.jobs.put("what is it?")
        assert _wait(lambda: "the answer" in _text(tab))
        assert _wait(lambda: not tab.screen.busy)
        assert agent.messages[-1]["content"] == "the answer"
        tab.note_info(tab.client.get_info())
        assert tab.label == "what is it?"
    finally:
        tab.close(restore_terminal=True)


def test_closing_a_tab_leaves_an_agent_served_elsewhere_running(terminal, served):
    agent, server = served(FakeApi(["ok"]))
    tabs = _Tabs()
    tab = _open(server.path, tabs)
    tabs.add(tab)
    tabs.close_all()
    assert tabs.count() == 0
    # still served, and its tools were not closed from under it.
    client = Wire(connect(server.path))
    try:
        ok, info, _error = client.control("get_info")
    finally:
        client.channel.close()
    assert ok and info["name"] == "elsewhere"


def test_a_tab_takes_up_a_turn_already_in_flight(terminal, served):
    api = GatedApi(["late ", "answer"])
    agent, server = served(api)
    owner = Wire(connect(server.path))
    tab = None
    try:
        owner.send_submit("started before the tab opened")
        assert api.started.wait(5)
        tab = _open(server.path, _Tabs())
        assert tab.screen.busy
        api.release.set()
        assert _wait(lambda: "late answer" in _text(tab))
        assert _wait(lambda: not tab.screen.busy)
    finally:
        api.release.set()
        owner.channel.close()
        if tab is not None:
            tab.close(restore_terminal=True)


# --------------------------------------------------------------------------
# :agents Enter: the tab attaches to a live agent (_Tab.attach)
# --------------------------------------------------------------------------

@pytest.fixture
def registry(tmp_path, monkeypatch):
    """the agents folder in a tmp dir, so a name resolves to a test socket."""
    from cai.agents_registry import AgentsRegistry

    def _sock_path(name):
        return str(tmp_path / f"{name}.sock")

    monkeypatch.setattr(AgentsRegistry, "sock_path", staticmethod(_sock_path))


def _own_tab(tabs):
    """the TUI's own tab, in front - what :agents is opened from."""
    agent = Agent(name="mine", model="m", api=FakeApi(["ok"]), env=Environment())
    tab = _Tab.serving(agent, _shared(), tabs)
    tabs.add(tab)
    tab.poll_loop.start()
    return tab


def _alive(path):
    """whether an agent answers on the socket at path."""
    try:
        client = Wire(connect(path))
    except OSError:
        return False
    try:
        ok, _info, _error = client.control("get_info")
        return ok
    finally:
        client.channel.close()


def test_attach_points_the_tab_at_the_agent_as_a_full_client(terminal, registry, served):
    agent, server = served(FakeApi(["the ", "answer"]))
    agent.messages = [{"role": "user", "content": "earlier"},
                      {"role": "assistant", "content": "reply"}]
    tabs = _Tabs()
    own = _own_tab(tabs)
    try:
        own.screen.write("MINE ONLY\n", block=True)
        own.attach("elsewhere")

        assert tabs.count() == 1 and tabs.current is own   # the same tab, moved
        assert own.server is None                          # attached, not owned
        assert own.client.get_info()["name"] == "elsewhere"
        text = _text(own)
        assert "earlier" in text and "reply" in text       # that agent's conversation
        assert "MINE ONLY" not in text                     # ... and no longer its own
        assert "attached to elsewhere" in text
        # a full client: a prompt typed in the tab runs on that agent.
        own.pending.user_queued()
        own.jobs.put("and now?")
        assert _wait(lambda: "the answer" in _text(own))
        assert agent.messages[-1]["content"] == "the answer"
    finally:
        tabs.close_all()
    # quitting only detached: the agent is not this TUI's to close.
    assert _alive(server.path)


def test_the_agent_a_tab_left_runs_on_until_the_tui_quits(terminal, registry, served):
    # the TUI's own agent, mid-turn, when its tab attaches elsewhere: the turn
    # is not cut short, the agent stays served, and quitting the TUI ends it.
    served(FakeApi(["ok"]))
    api = GatedApi(["finished ", "anyway"])
    agent = Agent(name="mine", model="m", api=api, env=Environment())
    tabs = _Tabs()
    own = _Tab.serving(agent, _shared(), tabs)
    tabs.add(own)
    own.poll_loop.start()
    mine = own.server.path
    try:
        own.pending.user_queued()
        own.jobs.put("a long task")
        assert api.started.wait(5)
        own.attach("elsewhere")
        assert _alive(mine)
        api.release.set()
        assert _wait(lambda: agent.messages and agent.messages[-1].get("content") == "finished anyway")
        assert not agent.busy()
    finally:
        api.release.set()
        tabs.close_all()
    assert not os.path.exists(mine)


def test_attaching_back_to_its_own_agent_makes_the_tab_its_owner_again(terminal, registry, served):
    served(FakeApi(["ok"]))
    tabs = _Tabs()
    own = _own_tab(tabs)
    server = own.server
    try:
        own.attach("elsewhere")
        assert own.server is None
        own.attach("mine")
        assert own.server is server
        assert own.client.get_info()["name"] == "mine"
        assert "attached to mine" in _text(own)
        # owned again: closing the tab closes the agent, as before it left.
        tabs.close_current()
        assert not os.path.exists(server.path)
    finally:
        if tabs.count():
            tabs.close_all()


def test_attach_to_an_agent_that_is_gone_raises_and_the_tab_stays_put(terminal, registry):
    tabs = _Tabs()
    own = _own_tab(tabs)
    try:
        with pytest.raises(OSError):
            own.attach("ghost")
        assert own.server is not None
        assert own.client.get_info()["name"] == "mine"
    finally:
        tabs.close_all()


def test_a_steer_typed_in_an_attached_tab_reaches_the_running_agent(terminal, registry, served):
    api = GatedApi(["done"])
    agent, server = served(api)
    owner = Wire(connect(server.path))
    tabs = _Tabs()
    own = _own_tab(tabs)
    try:
        owner.send_submit("the task")
        assert api.started.wait(5)
        own.attach("elsewhere")
        assert _wait(lambda: own.screen.busy)            # the turn in flight is taken up
        own.client.steer("also do this")
        assert _wait(lambda: own.client.get_info().get("pending_steer") == 1)
        api.release.set()
        assert _wait(lambda: not own.screen.busy)
    finally:
        api.release.set()
        owner.channel.close()
        tabs.close_all()


def test_a_tab_whose_agent_is_gone_says_so_and_can_attach_elsewhere(terminal, registry, served):
    agent, server = served(FakeApi(["ok"]))
    tabs = _Tabs()
    own = _own_tab(tabs)
    try:
        own.attach("elsewhere")
        server.close()                                   # the agent finishes
        assert _wait(lambda: own.worker.lost)
        assert "the agent is gone" in _text(own)
        # the tab still answers, with nothing, instead of raising.
        assert own.client.get_messages() == []
        assert own.client.get_info() == {}
        # ... and comes back to life on another agent.
        own.attach("mine")
        assert _wait(lambda: not own.worker.lost)
        own.pending.user_queued()
        own.jobs.put("still there?")
        assert _wait(lambda: "ok" in _text(own))
    finally:
        tabs.close_all()


def test_the_last_client_leaving_does_not_end_a_turn(registry, served):
    # an agent's work is not its clients': one that submitted and went away -
    # a detached tab, a --tail that ended - leaves the turn running.
    api = GatedApi(["done"])
    agent, server = served(api)
    client = Wire(connect(server.path))
    client.send_submit("the task")
    assert api.started.wait(5)
    client.channel.close()
    time.sleep(0.3)
    api.release.set()
    assert _wait(lambda: agent.messages and agent.messages[-1].get("content") == "done")


def test_a_tab_that_serves_its_agent_owns_it(terminal):
    agent = Agent(name="mine", model="m", api=FakeApi(["ok"]), env=Environment())
    tabs = _Tabs()
    tab = _Tab.serving(agent, _shared(), tabs)
    tab.poll_loop.start()
    tabs.add(tab)
    path = tab.server.path
    assert tab.server.agent is agent and os.path.exists(path)
    tabs.close_all()
    assert not os.path.exists(path)
