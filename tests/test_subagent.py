"""Tests for cai.subagent - launching, polling, and killing sub-agents.

Every child here is a real `cai --headless --child-of parent` process, started by the
tools under test against a private ~/.config/cai (HOME is a tmp dir), and
reached only over its unix socket. No network: the install's init.py - which
every child loads, like any cai process - replaces the model call with a
scripted one, steered by files in that home:

  model.json  what a turn answers: {"chunks": [...], "block": bool, "gated": bool}
  started     written when a child's model call begins; holds the endpoint
              (base_url, api_key) the child was calling
  release     a gated turn streams its chunks once this file exists

The parent stays in this process, with a FakeApi of its own. A child follows
its parent over the parent's socket, so every parent here has one: a real
served Agent, or - for the bare make_parent() one - a stand-in listener at the
parent's socket path that accepts and holds whoever connects.
"""
import json
import os
import signal
import socket
import threading
import time

import pytest

from cai import subagent
from cai.agent import Agent
from cai.agents_registry import AgentsRegistry
from cai.api import OpenAiApi
from cai.environment import Environment
from cai.tools import ToolsRegistry
from cai.skills import SkillsRegistry
from cai.subagent import _child_command
from cai.subagent import _child_environ
from cai.subagent import _inherit_tools
from cai.subagent import _inherit_skills
from cai.subagent import _kill_agent
from cai.subagent import _launch_agent
from cai.subagent import _list_agents
from cai.subagent import _wait_agent
from cai.subagent import make_launch_agent
from cai.tools import schema_from_function
from cai.wire import Wire
from cai.wired_agent import UnixWiredAgent


# the install's init.py: two function tools (what a parent can hand a child by
# name) and the scripted model.
_INIT = '''
import json
import os
import time

import cai
from cai.api import OpenAiApi

_HOME = os.path.expanduser("~")


@cai.tool
def foo(x: str) -> str:
    return x


@cai.tool
def bar() -> str:
    return "b"


def _chat(self, messages, model, **kwargs):
    with open(os.path.join(_HOME, "model.json")) as f:
        script = json.load(f)
    called = {}
    called["base_url"] = self.base_url
    called["api_key"] = self.api_key
    def gen():
        with open(os.path.join(_HOME, "started"), "w") as f:
            json.dump(called, f)
        while script.get("block"):
            yield ("", None, None, {})
            time.sleep(0.005)
        while script.get("gated") and not os.path.exists(os.path.join(_HOME, "release")):
            time.sleep(0.01)
        for chunk in script["chunks"]:
            yield (chunk, None, None, {})
    return gen()


OpenAiApi.chat = _chat
'''


def foo(x: str) -> str:
    return x


def bar() -> str:
    return "b"


def only_here() -> str:
    """a tool that exists only as a callable in the parent's process."""
    return "h"


@pytest.fixture(autouse=True)
def home(tmp_path, monkeypatch):
    """a private install - config, key, init.py - shared by this process (which
    resolves socket paths) and every child. children left over by a test are
    killed over their sockets."""
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setattr(subagent, "STOP_GRACE", 2.0)
    config_dir = tmp_path / ".config" / "cai"
    config_dir.mkdir(parents=True)
    config = {}
    config["base_url"] = "http://config.invalid/v1"
    config["model"] = "test-model"
    (config_dir / "config.json").write_text(json.dumps(config))
    (config_dir / "api_key").write_text("sk-config\n")
    (config_dir / "init.py").write_text(_INIT)
    script(tmp_path, chunks=["ok"])
    stand_in = _StandInParent("parent")
    _stand_ins.append(stand_in)
    yield tmp_path
    _stand_ins.remove(stand_in)
    stand_in.close()                      # its children leave with it
    for name in AgentsRegistry.list_names():
        subagent._send_kill(name)


# the stand-in parent of the running test (see the home fixture).
_stand_ins = []


class _StandInParent:
    """a socket at a parent's path that takes whoever presents its token and
    holds the connection - what a child needs of its parent to stay alive -
    and reads nothing more of it."""

    def __init__(self, name):
        AgentsRegistry.ensure_dir()
        self.name = name
        self.token = AgentsRegistry.new_token()
        AgentsRegistry.write_token(name, self.token)
        self.path = AgentsRegistry.sock_path(name)
        self.listener = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        self.listener.bind(self.path)
        self.listener.listen(16)
        self.held = []
        threading.Thread(target=self._accept, daemon=True).start()

    def _accept(self):
        while True:
            try:
                connection, _address = self.listener.accept()
            except OSError:
                return
            threading.Thread(target=self._admit, args=(connection,), daemon=True).start()

    def _admit(self, connection):
        if AgentsRegistry.admit(connection, self.token):
            self.held.append(connection)
            return
        connection.close()

    def close(self):
        """stop being served: what closing the parent looks like to a child."""
        try:
            self.listener.shutdown(socket.SHUT_RDWR)
        except OSError:
            pass
        self.listener.close()
        for connection in self.held:
            connection.close()
        try:
            os.unlink(self.path)
        except OSError:
            pass
        AgentsRegistry.remove_token(self.name)


class _Served:
    """serve a real Agent on its socket for the length of a with-block."""

    def __init__(self, agent):
        self.agent = agent
        self.server = UnixWiredAgent(agent)
        self.thread = threading.Thread(target=self.server.serve, daemon=True)

    def __enter__(self):
        self.thread.start()
        return self.agent

    def __exit__(self, *exc):
        self.server.close()
        self.agent.close()
        self.thread.join(timeout=5)


def script(home, chunks=None, block=False, gated=False):
    """what every child's next model call does."""
    spec = {}
    spec["chunks"] = chunks or []
    spec["block"] = block
    spec["gated"] = gated
    (home / "model.json").write_text(json.dumps(spec))


def started(home, timeout=30.0):
    """wait for a child's model call to begin; the endpoint it called."""
    path = home / "started"
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        try:
            return json.loads(path.read_text())
        except (OSError, ValueError):
            time.sleep(0.02)
    pytest.fail("no child ever called its model")


def release(home):
    (home / "release").write_text("")


def until(predicate, timeout=20.0):
    """poll `predicate` until it is true; whether it ever was."""
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if predicate():
            return True
        time.sleep(0.02)
    return False


def info_of(name):
    """a child's get_info, asked over its socket like any client would."""
    channel = AgentsRegistry.connect(name)
    try:
        channel.settimeout(10)
        ok, info, error = Wire(channel).control("get_info")
        assert ok, error
        return info
    finally:
        channel.close()


class FakeApi:
    """the parent's model: streams `chunks` as one turn's answer."""

    def __init__(self, chunks=None):
        self.chunks = chunks
        if self.chunks is None:
            self.chunks = ["ok"]

    def chat(self, messages, model, **kwargs):
        chunks = self.chunks
        def gen():
            for chunk in chunks:
                yield (chunk, None, None, {})
        return gen()


def make_parent(api=None, tools=None, skills=None, scratch=None):
    """a parent Agent without config/network (bypass __init__), carrying just the
    state the sub-agent tools read: model, api, env, registries, children,
    scratch. a callable in `tools` named foo/bar is also registered on the
    parent's env, the way the install's init.py registers it in a child - so
    it is a tool the child can be handed by name; any other callable lives in
    this process alone."""
    parent = Agent.__new__(Agent)
    parent.name = "parent"
    parent.model = "m"
    parent.api = api or FakeApi()
    parent.env = Environment()
    parent._system_prompt = "PARENT PROMPT"
    for tool in (tools or []):
        if tool in (foo, bar):
            parent.env.register_tool(tool)
    parent.tools_registry = ToolsRegistry.for_tools(tools or [], env=parent.env)
    parent.skills_registry = SkillsRegistry.for_skills([], tools_registry=parent.tools_registry)
    parent.skills_registry._names = list(skills or ["subagents"])
    parent._hooks = None
    # run() reads this when wrapping the tool dispatcher; __init__ sets it, so a
    # helper that bypasses __init__ must too, or run() hits AttributeError.
    parent.tool_result_max_chars = None
    parent.children = []
    parent._scratch = scratch
    return parent


# --------------------------------------------------------------------------
# reduce-only inheritance
# --------------------------------------------------------------------------

def test_inherit_tools_is_reduce_only_and_keeps_request_order():
    parent = make_parent(tools=[foo, bar])
    assert _inherit_tools(parent, ["foo", "ghost"]) == ["foo"]
    assert _inherit_tools(parent, ["bar", "foo"]) == ["bar", "foo"]
    assert _inherit_tools(parent, None) == []


def test_a_tool_defined_only_in_code_cannot_be_inherited():
    # the child is another process: it can be handed a name, not a callable.
    parent = make_parent(tools=[foo, only_here])
    assert _inherit_tools(parent, ["only_here", "foo"]) == ["foo"]


def test_inherit_skills_is_reduce_only():
    parent = make_parent(skills=["subagents", "fs"])
    assert _inherit_skills(parent, ["fs", "nope"]) == ["fs"]
    assert _inherit_skills(parent, None) == []


# --------------------------------------------------------------------------
# what crosses to the child process
# --------------------------------------------------------------------------

def test_the_endpoint_rides_the_environment_never_the_command_line():
    environ = _child_environ(OpenAiApi("http://handed.invalid/v1", "sk-handed"))
    assert environ["CAI_BASE_URL"] == "http://handed.invalid/v1"
    assert environ["CAI_API_KEY"] == "sk-handed"
    command = _child_command("w", "parent", "m", "PROMPT", ["foo"], ["fs"], "/tmp/sessions")
    assert "sk-handed" not in " ".join(command)
    assert "--child-of=parent" in command


def test_a_parent_with_its_own_api_object_hands_no_endpoint_over(monkeypatch):
    monkeypatch.delenv("CAI_BASE_URL", raising=False)
    monkeypatch.delenv("CAI_API_KEY", raising=False)
    environ = _child_environ(FakeApi())
    assert "CAI_BASE_URL" not in environ
    assert "CAI_API_KEY" not in environ


def test_child_calls_the_endpoint_its_parent_uses(home):
    parent = make_parent(api=OpenAiApi("http://handed.invalid/v1", "sk-handed"))
    _launch_agent(parent, "task", "worker")
    called = started(home)
    assert called["base_url"] == "http://handed.invalid/v1"
    assert called["api_key"] == "sk-handed"


def test_child_without_a_handed_endpoint_reads_the_config(home):
    parent = make_parent()
    _launch_agent(parent, "task", "worker")
    called = started(home)
    assert called["base_url"] == "http://config.invalid/v1"
    assert called["api_key"] == "sk-config"


# --------------------------------------------------------------------------
# launch -> wait
# --------------------------------------------------------------------------

def test_launch_starts_the_child_as_a_process_of_its_own(home):
    script(home, block=True)
    records = {}
    parent = make_parent()
    message = _launch_agent(parent, "do the thing", "worker", records=records)
    assert "worker" in message
    assert parent.children == ["worker"]
    process = records["worker"].process
    assert process.pid != os.getpid()
    assert process.poll() is None
    info = info_of("worker")
    assert info["name"] == "worker"
    assert info["model"] == "m"
    assert "PARENT PROMPT" in info["system_prompt_base"]


def test_launch_dedupes_duplicate_names_and_returns_the_new_one(home):
    script(home, block=True)
    parent = make_parent()
    first = _launch_agent(parent, "a", "twin")
    second = _launch_agent(parent, "b", "twin")
    assert "twin" in first
    assert "twin-2" in second
    assert parent.children == ["twin", "twin-2"]


def test_launch_tool_requires_tools_or_skills():
    parent = make_parent()
    launch_agent = make_launch_agent(parent, {})
    schema = schema_from_function(launch_agent)
    assert "tools" not in schema["function"]["parameters"]["required"]
    message = launch_agent(prompt="p", name="w")
    assert message.startswith("Error: pass tools and/or skills")
    assert parent.children == []


def test_launch_reports_granted_and_dropped_names():
    parent = make_parent(tools=[foo, bar, only_here], skills=["subagents", "fs"])
    message = _launch_agent(parent,
                            "t",
                            "w",
                            tools=["foo", "ghost", "only_here"],
                            skills=["fs", "nope"])
    assert "tools: foo" in message
    assert "skills: fs, fs-read-only." in message
    assert "ghost, only_here, nope." in message
    assert "defined only in code" in message


def test_launch_with_no_tools_says_none():
    parent = make_parent(tools=[foo])
    message = _launch_agent(parent, "t", "w", tools=[])
    assert "tools: none; skills: none." in message
    assert "Dropped" not in message


def test_a_child_that_cannot_start_is_reported_not_left_behind(home):
    # a config the child cannot read: the process exits before it ever serves.
    (home / ".config" / "cai" / "config.json").write_text("{not json")
    parent = make_parent()
    message = _launch_agent(parent, "t", "w")
    assert message.startswith("Error: launch_agent failed")
    assert "exited" in message
    assert parent.children == []
    assert not os.path.exists(AgentsRegistry.sock_path("w"))


def test_wait_attached_mid_run_returns_the_answer(home):
    script(home, chunks=["the answer"], gated=True)
    parent = make_parent()
    _launch_agent(parent, "task", "worker")
    started(home)                         # child running, gated before any output
    box = {}
    def waiter():
        box["out"] = _wait_agent(parent, "worker", timeout=20)
    thread = threading.Thread(target=waiter)
    thread.start()
    time.sleep(0.3)                       # let the waiter attach to the broadcast
    release(home)                         # now the run completes and broadcasts
    thread.join(30)
    assert box["out"] == "the answer"


def test_child_tools_are_restricted_to_the_requested_subset(home):
    script(home, block=True)
    parent = make_parent(tools=[foo, bar])
    _launch_agent(parent, "t", "w", tools=["foo", "ghost"])
    assert info_of("w")["tools"] == ["foo"]


def test_child_shares_its_parents_scratch_and_never_deletes_it(home, tmp_path):
    scratch = tmp_path / "parent-scratch"
    scratch.mkdir()
    script(home, block=True)
    records = {}
    parent = make_parent(scratch=str(scratch))
    _launch_agent(parent, "t", "w", records=records)
    command = records["w"].process.args
    assert f"--scratch={scratch}" in command
    _kill_agent(parent, "w", records)
    assert until(lambda: records["w"].process.poll() is not None)
    assert scratch.is_dir()


def test_an_agent_that_is_not_served_cannot_launch(home):
    # a child follows its parent over the parent's socket; no socket, no child.
    agent = Agent(model="m", api=FakeApi(), skills=["subagents"])
    out = agent.tools_registry.dispatch("launch_agent", {"prompt": "p", "name": "c1", "tools": []})
    assert out.startswith("Error: launch_agent needs this agent to be served")
    assert agent.children == []
    assert not os.path.exists(AgentsRegistry.sock_path("c1"))
    agent.close()


def test_children_leave_when_their_parent_stops_being_served(home):
    # the parent agent closing - its process still very much alive - is enough.
    script(home, block=True)
    records = {}
    parent = make_parent()
    _launch_agent(parent, "loop forever", "one", records=records)
    _launch_agent(parent, "loop forever", "two", records=records)
    _stand_ins[0].close()
    assert until(lambda: records["one"].process.poll() is not None)
    assert until(lambda: records["two"].process.poll() is not None)
    assert not os.path.exists(AgentsRegistry.sock_path("one"))
    assert not os.path.exists(AgentsRegistry.sock_path("two"))


def test_wait_on_unknown_agent_is_an_error():
    parent = make_parent()
    out = _wait_agent(parent, "nope", timeout=1)
    assert "no sub-agent" in out


# --------------------------------------------------------------------------
# timeout + kill
# --------------------------------------------------------------------------

def test_wait_timeout_reports_still_running(home):
    script(home, block=True)
    parent = make_parent()
    _launch_agent(parent, "loop forever", "runner")
    started(home)
    out = _wait_agent(parent, "runner", timeout=1)
    assert "still running" in out


def test_kill_ends_a_running_childs_process(home):
    script(home, block=True)
    records = {}
    parent = make_parent()
    _launch_agent(parent, "loop forever", "runner", records=records)
    started(home)
    process = records["runner"].process
    out = _kill_agent(parent, "runner", records)
    assert "Killing" in out
    assert until(lambda: process.poll() is not None)
    assert process.returncode == 0                    # asked, and it left cleanly
    assert not os.path.exists(AgentsRegistry.sock_path("runner"))
    assert until(lambda: records["runner"].done)
    # the aborted run's ending is an empty answer (already pushed to the
    # parent), or none at all.
    out = _wait_agent(parent, "runner", timeout=1, records=records)
    assert "already delivered" in out or "without a result" in out
    assert "already finished" in _kill_agent(parent, "runner", records)


def test_kill_ends_a_child_that_no_longer_answers(home, monkeypatch):
    # a child frozen solid: it cannot answer the kill op and SIGTERM stays
    # pending, so the parent has to go all the way to SIGKILL - and clears the
    # socket file the child never got to unlink.
    monkeypatch.setattr(subagent, "STOP_GRACE", 0.5)
    script(home, block=True)
    records = {}
    parent = make_parent()
    _launch_agent(parent, "loop forever", "runner", records=records)
    started(home)
    process = records["runner"].process
    os.kill(process.pid, signal.SIGSTOP)
    out = _kill_agent(parent, "runner", records)
    assert "Killing" in out
    assert until(lambda: process.poll() is not None)
    assert process.returncode == -signal.SIGKILL
    assert until(lambda: not os.path.exists(AgentsRegistry.sock_path("runner")))


def test_wait_with_kill_stops_the_child_when_the_timeout_expires(home):
    script(home, block=True)
    records = {}
    parent = make_parent()
    _launch_agent(parent, "loop forever", "runner", records=records)
    started(home)
    out = _wait_agent(parent, "runner", timeout=1, kill=True, records=records)
    assert "Killed" in out or out == "" or "without a result" in out
    assert until(lambda: records["runner"].process.poll() is not None)


# --------------------------------------------------------------------------
# bootstrap via the 'subagents' skill on a real Agent
# --------------------------------------------------------------------------

def test_subagents_skill_bootstraps_the_tools():
    agent = Agent(model="m", api=FakeApi(), skills=["subagents"])
    assert agent.tools_registry.has("launch_agent")
    assert agent.tools_registry.has("wait_agent")
    assert agent.tools_registry.has("list_agents")
    assert agent.tools_registry.has("kill_agent")
    assert agent.children == []
    agent.close()


def test_bootstrapped_tools_drive_a_child_end_to_end(home):
    script(home, chunks=["hi"], gated=True)
    with _Served(Agent(model="m", api=FakeApi(), skills=["subagents"])) as agent:
        out = agent.tools_registry.dispatch("launch_agent", {"prompt": "p", "name": "c1", "tools": []})
        assert "c1" in out
        started(home)
        box = {}
        def waiter():
            box["out"] = agent.tools_registry.dispatch("wait_agent",
                                                        {"agent_id": "c1", "timeout": 20})
        thread = threading.Thread(target=waiter)
        thread.start()
        time.sleep(0.3)
        release(home)
        thread.join(30)
        assert box["out"] == "hi"


def test_a_child_can_be_given_the_subagent_tools_themselves(home):
    # the tools every agent is born with cross by name: the child binds its own.
    script(home, block=True)
    with _Served(Agent(model="m", api=FakeApi(), skills=["subagents"])) as agent:
        out = agent.tools_registry.dispatch("launch_agent",
                                            {"prompt": "p", "name": "c1", "tools": ["launch_agent"]})
        assert "tools: launch_agent" in out
        assert "Dropped" not in out


def test_push_is_skipped_when_the_result_was_already_delivered():
    # when a wait_agent collected the result inline it holds the child's claim;
    # the owner's push must then be a no-op, so the parent isn't told twice.
    from cai.wired_agent import UnixWiredAgent
    from cai.subagent import _Child
    from cai.subagent import _push_result_to_parent

    parent = Agent(model="m", api=FakeApi(chunks=["x"]), skills=["subagents"])
    served = UnixWiredAgent(parent)
    thread = threading.Thread(target=served.serve, daemon=True)
    thread.start()
    try:
        child = _Child()
        assert child.claim()                  # wait_agent already returned the result
        _push_result_to_parent(parent.name, "c1", "the result", None, child)
        time.sleep(0.3)                       # give any (erroneous) steered turn time to land
        for m in list(parent.messages):
            assert m.get("_origin") is None
            assert "the result" not in (m.get("content") or "")
    finally:
        served.close()
        parent.close()
        thread.join(timeout=5)


def test_a_finished_child_is_retired_and_its_result_delivered_once(home):
    # the owner parks the result, pushes it to the parent, then retires the
    # process. the push spent the claim, so a wait arriving afterwards points
    # at the delivery that happened instead of handing the answer over twice.
    script(home, chunks=["late answer"])
    records = {}
    parent = make_parent()
    _launch_agent(parent, "t", "w", records=records)
    record = records["w"]
    assert until(lambda: record.done)
    assert record.result == "late answer"
    assert until(lambda: record.process.poll() is not None)   # retired after its result
    assert until(record.claimed)
    out = _wait_agent(parent, "w", timeout=1, records=records)
    assert "already delivered" in out


def test_a_parked_result_is_handed_to_the_first_wait_only():
    # the window between parking and the push: a wait that gets there first
    # takes the answer, and the next one is told it was delivered.
    from cai.subagent import _Child

    records = {}
    records["w"] = _Child()
    records["w"].finish("late answer", None)
    parent = make_parent()
    parent.children.append("w")
    assert "wait_agent" in _list_agents(parent, records)      # parked, still claimable
    assert _wait_agent(parent, "w", timeout=1, records=records) == "late answer"
    assert "already delivered" in _wait_agent(parent, "w", timeout=1, records=records)
    assert "result delivered" in _list_agents(parent, records)


def test_list_agents_tracks_the_childs_lifecycle(home):
    # one status line per child, read without blocking: running while the run
    # is gated, delivered once the owner pushed the result to the parent.
    script(home, chunks=["done"], gated=True)
    records = {}
    parent = make_parent()
    assert _list_agents(parent, records) == "No sub-agents launched."
    _launch_agent(parent, "t", "runner", records=records)
    started(home)
    assert _list_agents(parent, records) == "runner: running"
    release(home)
    record = records["runner"]
    assert until(lambda: record.done)
    assert until(record.claimed)
    assert _list_agents(parent, records) == "runner: finished - result delivered"


def test_owner_gives_up_on_a_wedged_child(home, monkeypatch):
    # a child whose run never produces a RESULT must not hang its owner thread
    # forever: the owner's drain is bounded, the failure is parked so the
    # parent can read it from wait_agent, and the process is stopped.
    monkeypatch.setattr("cai.subagent.OWNER_TIMEOUT", 0.5)
    script(home, block=True)
    records = {}
    parent = make_parent()
    _launch_agent(parent, "loop forever", "runner", records=records)
    record = records["runner"]
    assert until(lambda: record.done)
    assert record.error is not None
    assert "timed out" in record.error
    out = _wait_agent(parent, "runner", timeout=1, records=records)
    assert "timed out" in out
    assert until(lambda: record.process.poll() is not None)


def test_a_child_that_dies_is_reported_to_its_parent(home):
    # the process vanishing under its owner reads as an ending without a result.
    script(home, block=True)
    records = {}
    parent = make_parent()
    _launch_agent(parent, "loop forever", "runner", records=records)
    started(home)
    record = records["runner"]
    record.process.kill()
    assert until(lambda: record.done)
    assert "without a result" in _wait_agent(parent, "runner", timeout=1, records=records)
    assert "without a result" in _list_agents(parent, records)


def test_owner_failure_is_steered_to_a_served_parent(home, monkeypatch):
    # fix for silent child death: when the owner gives up (or fails), the parent
    # is told via the same steer path a successful result takes.
    from cai.wired_agent import UnixWiredAgent

    monkeypatch.setattr("cai.subagent.OWNER_TIMEOUT", 0.5)
    script(home, block=True)
    parent = Agent(model="m", api=FakeApi(), skills=["subagents"])
    served = UnixWiredAgent(parent)
    thread = threading.Thread(target=served.serve, daemon=True)
    thread.start()
    try:
        out = parent.tools_registry.dispatch("launch_agent", {"prompt": "p", "name": "c1", "tools": []})
        assert "c1" in out
        landed = []
        def failure_landed():
            for m in list(parent.messages):
                content = m.get("content") or ""
                if m.get("role") == "user" and "c1" in content and "timed out" in content:
                    landed.append(content)
                    return True
            return False
        assert until(failure_landed)          # the failure reached the parent as a user turn
    finally:
        served.close()
        parent.close()
        thread.join(timeout=5)


def test_child_result_steers_an_idle_served_parent(home):
    # a served, idle parent: when its child finishes, the owner thread pushes the
    # result as a STEER over the parent's socket, and the idle parent runs a turn
    # on it - so the result lands in the parent's conversation without wait_agent.
    from cai.wired_agent import UnixWiredAgent

    script(home, chunks=["child output"], gated=True)
    parent = Agent(model="m", api=FakeApi(), skills=["subagents"])
    served = UnixWiredAgent(parent)
    thread = threading.Thread(target=served.serve, daemon=True)
    thread.start()
    try:
        out = parent.tools_registry.dispatch("launch_agent", {"prompt": "p", "name": "c1", "tools": []})
        assert "c1" in out
        started(home)
        release(home)                     # child finishes, then steers its result up
        landed = []
        def result_landed():
            for m in list(parent.messages):
                if m.get("role") == "user" and m.get("_origin") == "subagent:c1":
                    landed.append(m.get("content") or "")
                    return True
            return False
        assert until(result_landed)
        # the child's result reached the parent as a user turn: stored raw,
        # its provenance on `_origin` (the envelope is put on at the API).
        assert landed[0] == "child output"
    finally:
        served.close()
        parent.close()
        thread.join(timeout=5)
