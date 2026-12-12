"""Leaving a session for another one - :new, :load, a checkpoint, :checkout -
never changes the agent behind a socket: a NEW agent is launched from a
session file (its own name, socket, session file and scratch) and the tab's
client moves to it.

Offline: no turn is run on a launched agent, so the config's base_url points
nowhere; each tab's Screen runs on a pty.
"""
import json
import os
import sys
import threading
import time

import pytest

from cai.agent import Agent
from cai.agents_registry import AgentsRegistry
from cai.environment import Environment
from cai.session import SessionsRegistry
from cai.tui import _Shared, _Tab, _Tabs, _open_clone_tab
from cai.tui.commands import _new
from cai.tui.tabs import _branch_payload
from cai.wired_agent import UnixWiredAgent


class FakeApi:
    def chat(self, messages, model, **kwargs):
        def gen():
            yield ("ok", None, None, {})
        return gen()


class _Registry:
    def context_length(self, model):
        return 0


class _Stdin:
    def __init__(self, fd):
        self._fd = fd

    def isatty(self):
        return True

    def fileno(self):
        return self._fd


@pytest.fixture(autouse=True)
def home(tmp_path, monkeypatch):
    """a private ~/.config/cai with the two files a launched agent reads, and
    a pty on stdin for the tabs' Screens."""
    monkeypatch.setenv("HOME", str(tmp_path))
    config_dir = tmp_path / ".config" / "cai"
    config_dir.mkdir(parents=True)
    config = {}
    config["base_url"] = "http://127.0.0.1:1/v1"
    config["model"] = "config-model"
    (config_dir / "config.json").write_text(json.dumps(config))
    (config_dir / "api_key").write_text("sk-test\n")
    master, slave = os.openpty()
    monkeypatch.setattr(sys, "stdin", _Stdin(slave))
    yield tmp_path
    os.close(master)
    os.close(slave)


@pytest.fixture
def tabs():
    out = _Tabs()
    yield out
    if out.count():
        out.close_all()


def _user(text):
    return {"role": "user", "content": text}


def _answer(text):
    return {"role": "assistant", "content": text}


def _agent(name, messages=()):
    agent = Agent(name=name, model="m", api=FakeApi(), env=Environment())
    agent.messages = list(messages)
    return agent


def _saved(name, messages):
    """write a session file the way an agent of that name saves itself."""
    agent = _agent(name, messages)
    agent._system_prompt = "base"
    path = agent.save()
    agent.close()
    return path


def _open(agent, tabs):
    """a tab that serves `agent`, in front, started the way the TUI starts one."""
    tab = _Tab.serving(agent, _Shared(Environment(), _Registry(), 0, [], (), {}, None), tabs)
    tabs.add(tab)
    tab.poll_loop.start()
    return tab


def _live(name):
    try:
        probe = AgentsRegistry.connect(name)
    except OSError:
        return False
    probe.close()
    return True


def _wait(condition, timeout=5.0):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if condition():
            return True
        time.sleep(0.01)
    return False


# --------------------------------------------------------------------------
# the session file a branch is launched from
# --------------------------------------------------------------------------

def _payload():
    messages = [{"role": "system", "content": "composed"}, _user("one"), _answer("two")]
    return SessionsRegistry.flow_payload(messages[1:], "composed", "base", ["fs"], ["t"], "m",
                                         reasoning_effort="high", children=["kid"])


def test_a_branch_inherits_the_conversation_and_settings_but_not_the_children():
    branch = _branch_payload(_payload(), None, busy=False)
    assert branch["messages"] == [_user("one"), _answer("two")]   # composed prompt dropped
    assert branch["children"] == []
    assert branch["settings"]["model"] == "m"
    assert branch["settings"]["skills"] == ["fs"]
    assert branch["settings"]["reasoning_effort"] == "high"


def test_a_branch_spec_overrides_what_it_names():
    spec = {}
    spec["messages"] = [_user("seed")]
    spec["model"] = "m2"
    spec["system_prompt"] = None
    spec["tools"] = None
    branch = _branch_payload(_payload(), spec, busy=False)
    assert branch["messages"] == [_user("seed")]
    assert branch["settings"]["model"] == "m2"
    assert branch["settings"]["system_prompt_base"] is None      # present None clears
    assert branch["settings"]["selected_tools"] == []
    assert branch["settings"]["skills"] == ["fs"]                # absent key inherits


def test_a_branch_spec_with_an_unknown_key_is_refused():
    with pytest.raises(ValueError):
        _branch_payload(_payload(), {"frobnicate": 1}, busy=False)


def test_a_branch_of_a_running_agent_stops_at_its_last_finished_step():
    payload = _payload()
    call = {"role": "assistant", "content": None, "tool_calls": [{"id": "1"}, {"id": "2"}]}
    payload["messages"].append(call)
    payload["messages"].append({"role": "tool", "tool_call_id": "1", "content": "r"})
    assert _branch_payload(payload, None, busy=True)["messages"] == [_user("one"), _answer("two")]
    assert len(_branch_payload(payload, None, busy=False)["messages"]) == 4


# --------------------------------------------------------------------------
# client.clone: leave an agent for a branch of it
# --------------------------------------------------------------------------

def test_clone_launches_a_new_agent_and_moves_the_tab_to_it(tabs):
    old = _agent("old", [_user("one"), _answer("two")])
    tab = _open(old, tabs)
    old_scratch = old.scratch()

    info = tab.client.clone()

    branch = tab.server.agent
    assert info["name"] == branch.name != "old"
    assert tab.client.get_info()["name"] == branch.name          # the same client, moved
    assert tab.client.get_messages() == [_user("one"), _answer("two")]
    assert tab.server.path == AgentsRegistry.sock_path(branch.name)
    assert branch.model == "m"
    # the agent left behind is closed, its socket gone; its conversation is its own.
    assert not _live("old") and not os.path.isdir(old_scratch)
    assert old.messages == [_user("one"), _answer("two")]
    assert branch.scratch() != old_scratch
    # the branch writes its session on its first turn, not at the fork.
    assert not os.path.exists(SessionsRegistry.session_path(branch.name))


def test_clone_with_a_spec_shapes_the_branch(tabs):
    tab = _open(_agent("old", [_user("one")]), tabs)
    spec = {}
    spec["messages"] = [_user("[summary]")]
    spec["model"] = "m2"
    assert tab.client.clone(spec) is not None
    assert tab.client.get_messages() == [_user("[summary]")]
    assert tab.client.get_info()["model"] == "m2"


def test_clone_with_a_bad_spec_leaves_the_tab_where_it_was(tabs):
    old = _agent("old", [_user("one")])
    tab = _open(old, tabs)
    assert tab.client.clone({"frobnicate": 1}) is None
    assert tab.server.agent is old and _live("old")
    assert tab.client.get_info()["name"] == "old"


def test_an_owned_agent_is_not_left_mid_run(tabs, home):
    class HeldApi:
        started = threading.Event()
        release = threading.Event()

        def chat(self, messages, model, **kwargs):
            def gen():
                HeldApi.started.set()
                HeldApi.release.wait(5)
                yield ("done", None, None, {})
            return gen()

    old = _agent("old")
    old.api = HeldApi()
    tab = _open(old, tabs)
    path = _saved("saved", [_user("then")])
    tab.pending.user_queued()
    tab.jobs.put("go")
    assert HeldApi.started.wait(5)
    try:
        assert tab.client.clone() is None
        assert tab.client.load(path) is False
        assert tab.server.agent is old and _live("old")
    finally:
        HeldApi.release.set()
    assert _wait(lambda: not tab.screen.busy)
    assert old.messages[-1]["content"] == "done"                 # the run was not killed
    assert tab.client.clone() is not None                        # idle now: it goes


def test_a_client_without_a_tab_cannot_clone_or_load(home):
    from cai.tui import AgentClient

    server = UnixWiredAgent(_agent("bare"))
    threading.Thread(target=server.serve, daemon=True).start()
    client = AgentClient(server.path)
    try:
        assert client.clone() is None
        assert client.load(str(home / "x.flow")) is False
    finally:
        client.close()
        server.close()


def test_new_command_leaves_the_session_for_an_empty_one(tabs):
    class _Ctx:
        pass

    old = _agent("old", [_user("old talk")])
    tab = _open(old, tabs)
    tab.screen.history_tree = object()
    ctx = _Ctx()
    ctx.client = tab.client
    ctx.screen = tab.screen
    ctx.status = tab.status

    _new(ctx)

    assert tab.server.agent is not old
    assert tab.client.get_messages() == []
    assert tab.server.agent.model == "m"
    assert old.messages == [_user("old talk")]
    assert tab.screen.history_tree is None


def test_the_worker_follows_the_client_to_the_new_agent(tabs):
    tab = _open(_agent("old"), tabs)
    assert tab.client.clone() is not None
    tab.server.agent.api = FakeApi()
    tab.pending.user_queued()
    tab.jobs.put("hello")
    assert _wait(lambda: len(tab.server.agent.messages) == 2)
    assert tab.server.agent.messages[-1]["content"] == "ok"
    assert _wait(lambda: not tab.screen.busy)


def test_cloning_an_agent_served_elsewhere_leaves_it_running(tabs, home):
    elsewhere = _agent("elsewhere", [_user("theirs")])
    server = UnixWiredAgent(elsewhere)
    threading.Thread(target=server.serve, daemon=True).start()
    try:
        tab = _Tab(server.path, _Shared(Environment(), _Registry(), 0, [], (), {}, None), tabs)
        tabs.add(tab)
        tab.poll_loop.start()
        assert tab.client.clone() is not None
        assert tab.server is not None                            # the branch is this TUI's
        assert tab.client.get_messages() == [_user("theirs")]
        assert _live("elsewhere")
        assert elsewhere.messages == [_user("theirs")]
    finally:
        server.close()
        elsewhere.close()


# --------------------------------------------------------------------------
# client.load: leave an agent for a saved session
# --------------------------------------------------------------------------

def test_load_launches_the_saved_session_as_a_new_agent(tabs):
    path = _saved("saved", [_user("then"), _answer("there")])
    old = _agent("old", [_user("now")])
    tab = _open(old, tabs)

    assert tab.client.load(path) is True

    loaded = tab.server.agent
    assert loaded is not old and loaded.name == "saved"
    assert tab.server.path == AgentsRegistry.sock_path("saved")
    assert tab.client.get_messages() == [_user("then"), _answer("there")]
    assert tab.client.get_info()["system_prompt_base"] == "base"
    assert not _live("old")
    assert tab.label == "then"


def test_load_of_a_missing_file_leaves_the_tab_where_it_was(tabs, home):
    old = _agent("old")
    tab = _open(old, tabs)
    assert tab.client.load(str(home / "nope.flow")) is False
    assert tab.server.agent is old and _live("old")


def test_load_of_the_session_the_tab_is_on_changes_nothing(tabs):
    old = _agent("old", [_user("now")])
    tab = _open(old, tabs)
    assert tab.client.load(old.save()) is True
    assert tab.server.agent is old


def test_load_of_a_session_that_is_live_attaches_to_its_agent(tabs):
    live = _agent("shared", [_user("live talk")])
    first = _open(live, tabs)
    path = live.save()
    second = _open(_agent("other"), tabs)

    assert second.client.load(path) is True

    # one agent, two tabs on it: nothing was launched to write the same file.
    assert second.server is None
    assert second.client.get_info()["name"] == "shared"
    assert first.server.agent is live and not _live("other")
    # closing the attached tab leaves the agent to the tab that owns it.
    tabs.close(second)
    assert _live("shared")


# --------------------------------------------------------------------------
# :checkout: a branch in a tab of its own
# --------------------------------------------------------------------------

def test_checkout_opens_a_branch_in_a_new_tab_with_its_own_scratch(tabs):
    old = _agent("old", [_user("one"), _answer("two")])
    source = _open(old, tabs)
    old_scratch = old.scratch()

    _open_clone_tab(tabs)

    assert tabs.count() == 2
    branch_tab = tabs.current
    assert branch_tab is not source
    branch = branch_tab.server.agent
    assert branch.name != "old" and branch.messages == [_user("one"), _answer("two")]
    assert branch.scratch() != old_scratch
    assert source.server.agent is old and _live("old")           # the original runs on
    # closing the source deletes only its own scratch.
    tabs.close(source)
    assert not os.path.isdir(old_scratch) and os.path.isdir(branch.scratch())
