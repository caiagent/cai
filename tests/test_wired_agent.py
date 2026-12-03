"""Tests for cai.wired_agent - WiredAgent and WireUI over the wire protocol.

Integration-style but fully offline: a real socket.socketpair is the channel, a
background thread runs WiredAgent.serve, and the client side drives it with a
Wire. The model is a FakeApi that streams canned content - no network, no
config, no API key.
"""
import os
import select
import socket
import threading

import pytest

from cai import channel
from cai.agent import Agent
from cai.environment import Environment
from cai.hooks import HookEvent
from cai.llm import SteerQueue
from cai.skills import SkillsRegistry
from cai.tools import ToolsRegistry
from cai.wire import Wire
from cai.wired_agent import UnixWiredAgent, WiredAgent, WireUI, _tool_names


# --------------------------------------------------------------------------
# fakes / helpers
# --------------------------------------------------------------------------

class FakeApi:
    """streams `chunks` as one turn's answer (no tool calls -> final). raise=exc
    makes chat raise, to exercise the error path."""

    def __init__(self, chunks=None, raise_exc=None):
        self.chunks = chunks
        if self.chunks is None:
            self.chunks = ["ok"]
        self.raise_exc = raise_exc

    def chat(self, messages, model, **kwargs):
        if self.raise_exc is not None:
            raise self.raise_exc
        chunks = self.chunks
        def gen():
            for chunk in chunks:
                yield (chunk, None, None, {})
        return gen()


class UsageApi(FakeApi):
    """a FakeApi whose final chunk carries a usage report; each turn takes the
    next total from `totals` (the last one repeats)."""

    def __init__(self, chunks=None, totals=None):
        FakeApi.__init__(self, chunks=chunks)
        self.totals = list(totals or [0])

    def chat(self, messages, model, **kwargs):
        total = self.totals[0]
        if len(self.totals) > 1:
            self.totals.pop(0)
        chunks = self.chunks
        def gen():
            for i, chunk in enumerate(chunks):
                report = {}
                if i == len(chunks) - 1:
                    report["total_tokens"] = total
                yield (chunk, None, None, report)
        return gen()


class ToolThenTextApi:
    """turn 1 asks for `tool_name`, turn 2 answers with text. records what it was
    handed on turn 2 so an injected steer turn can be asserted."""

    def __init__(self, tool_name, answer="final"):
        self.tool_name = tool_name
        self.answer = answer
        self.calls = 0
        self.turn2_messages = None

    def chat(self, messages, model, **kwargs):
        self.calls += 1
        n = self.calls
        if n == 2:
            self.turn2_messages = list(messages)
        name = self.tool_name
        answer = self.answer
        def gen():
            if n == 1:
                call = {"id": "c1", "type": "function",
                        "function": {"name": name, "arguments": "{}"}}
                yield (None, None, [call], {})
            else:
                yield (answer, None, None, {})
        return gen()


def _fake_register(registry, tools):
    """register and select `tools` into `registry` offline: a callable as a
    function tool, an MCP-name string as an MCP tool faked in place (no server is
    spawned), so get_tools (the selected set) sees it without loading."""
    for tool in (tools or []):
        if callable(tool):
            registry.register_function(tool)
            registry._selected.append(tool.__name__)
            continue
        registry._dispatch[tool] = ("mcp", *tool.split("__", 1))
        registry._schemas[tool] = {"type": "function",
                                   "function": {"name": tool,
                                                "description": "",
                                                "parameters": {"type": "object", "properties": {}}}}
        registry._order.append(tool)
        registry._selected.append(tool)


def make_agent(tools=None, skills=None, hooks=None, api=None):
    """build an Agent without touching config/network (bypass __init__). tools are
    registered into the registry (the agent's source of truth); skill names are
    set directly without activating real skill files."""
    agent = Agent.__new__(Agent)
    agent.name = "test"
    agent.model = "m"
    agent.api = api or FakeApi()
    agent.env = Environment()
    agent._system_prompt = None
    agent.tools_registry = ToolsRegistry.for_tools([], env=agent.env)
    _fake_register(agent.tools_registry, tools)
    agent.skills_registry = SkillsRegistry.for_skills([], tools_registry=agent.tools_registry)
    agent.skills_registry._names = list(skills or [])
    agent._hooks = hooks
    agent._ui = None
    agent.reasoning_effort = None
    agent.temperature = None
    agent.max_steps = None
    # run() reads this when wrapping the tool dispatcher; __init__ sets it, so a
    # helper that bypasses __init__ must too, or run() hits AttributeError.
    agent.tool_result_max_chars = None
    agent.stream = True
    agent.interrupt = threading.Event()
    agent._killed = threading.Event()
    agent._steer = SteerQueue()
    agent._run_lock = threading.Lock()
    agent.messages = []
    agent.children = []
    return agent


class ClientUI:
    """client-side UI that records prompts and returns canned answers."""

    interactive = True

    def __init__(self, confirm=True, select="green", text="bob"):
        self.calls = []
        self._confirm = confirm
        self._select = select
        self._text = text

    def confirm(self, message, *, default=False, detail=""):
        self.calls.append(("confirm", message, detail))
        return self._confirm

    def select(self, message, options, *, default=None, detail=""):
        self.calls.append(("select", message, options))
        return self._select

    def text(self, message, *, default="", secret=False):
        self.calls.append(("text", message, secret))
        return self._text

    def notify(self, message, *, level="info"):
        self.calls.append(("notify", message, level))


@pytest.fixture
def serve():
    """serve an agent on a background thread; yield the client-side Wire. all
    sockets are closed on teardown, which ends the serve loop."""
    socks = []
    def _serve(agent):
        server_sock, client_sock = socket.socketpair()
        socks.append(server_sock)
        socks.append(client_sock)
        wired = WiredAgent(agent, server_sock)
        thread = threading.Thread(target=wired.serve, daemon=True)
        thread.start()
        return Wire(client_sock)
    yield _serve
    for sock in socks:
        try:
            sock.close()
        except OSError:
            pass


def run_turn(wire, text, ui=None):
    """submit a turn and drain it; answer any PROMPT via `ui`. returns
    (events, result_text)."""
    wire.send_submit(text)
    events = []
    result = None
    while result is None:
        messages = wire.recv()
        for msg in messages:
            if ui is not None and wire.answer(msg, ui):
                continue
            if msg["type"] == Wire.EVENT:
                events.append(Wire.event_from_dict(msg["event"]))
            elif msg["type"] == Wire.RESULT:
                result = msg["text"]
    return events, result


# --------------------------------------------------------------------------
# wiring
# --------------------------------------------------------------------------

def test_serving_installs_a_wire_ui_on_the_agent():
    agent = make_agent()
    server_sock, client_sock = socket.socketpair()
    WiredAgent(agent, server_sock)
    assert isinstance(agent._ui, WireUI)
    server_sock.close()
    client_sock.close()


def test_tool_names_maps_callables_and_strings():
    def my_tool(x: str) -> str:
        return x
    assert _tool_names([my_tool, "srv__search"]) == ["my_tool", "srv__search"]


# --------------------------------------------------------------------------
# turns: SUBMIT -> EVENT* -> RESULT
# --------------------------------------------------------------------------

def test_turn_streams_events_then_result(serve):
    wire = serve(make_agent(api=FakeApi(chunks=["hello ", "world"])))
    events, result = run_turn(wire, "hi")
    streamed = ""
    for ev in events:
        if ev.type != "content": continue
        streamed += ev.text
    assert streamed == "hello world"
    assert result == "hello world"


def test_conversation_persists_across_turns(serve):
    agent = make_agent(api=FakeApi(chunks=["first"]))
    wire = serve(agent)
    run_turn(wire, "one")
    # second turn: the FakeApi answers "first" again, but messages keep growing
    agent.api = FakeApi(chunks=["second"])
    run_turn(wire, "two")
    ok, messages, error = wire.control("get_messages")
    roles = []
    for m in messages:
        roles.append(m["role"])
    assert roles == ["user", "assistant", "user", "assistant"]
    assert messages[0]["content"] == "one"
    assert messages[2]["content"] == "two"


def test_turn_error_comes_back_as_result(serve):
    wire = serve(make_agent(api=FakeApi(raise_exc=RuntimeError("boom"))))
    events, result = run_turn(wire, "hi")
    assert result.startswith("Error:")
    assert "boom" in result


# --------------------------------------------------------------------------
# control ops
# --------------------------------------------------------------------------

def test_control_get_messages_after_a_turn(serve):
    wire = serve(make_agent(api=FakeApi(chunks=["answer"])))
    run_turn(wire, "hi")
    ok, messages, error = wire.control("get_messages")
    assert ok is True
    assert error is None
    assert messages[-1]["content"] == "answer"


def test_control_set_then_get_messages(serve):
    wire = serve(make_agent())
    seed = [{"role": "user", "content": "seeded"}]
    ok, value, error = wire.control("set_messages", seed)
    assert ok is True
    ok, messages, error = wire.control("get_messages")
    assert messages == seed


def test_control_get_tool_processes_empty(serve):
    wire = serve(make_agent())
    ok, processes, error = wire.control("get_tool_processes")
    assert ok is True
    assert processes == {}


def test_control_get_skill_tools_empty(serve):
    wire = serve(make_agent())
    ok, grouped, error = wire.control("get_skill_tools")
    assert ok is True
    assert grouped == {}


def test_control_get_selected_skills_empty(serve):
    wire = serve(make_agent())
    ok, skills, error = wire.control("get_selected_skills")
    assert ok is True
    assert skills == []


def test_control_set_selected_skills_records_names(serve):
    wire = serve(make_agent())
    ok, value, error = wire.control("set_selected_skills", ["does-not-exist"])
    assert ok is True
    ok, skills, error = wire.control("get_selected_skills")
    assert skills == ["does-not-exist"]


def test_control_get_selected_tools_returns_names(serve):
    def my_tool(x: str) -> str:
        return x
    wire = serve(make_agent(tools=[my_tool, "srv__search"]))
    ok, tools, error = wire.control("get_selected_tools")
    assert ok is True
    assert set(tools) == {"my_tool", "srv__search"}


def test_control_set_selected_tools_skips_an_unavailable_function_name(serve):
    wire = serve(make_agent())
    ok, value, error = wire.control("set_selected_tools", ["my_tool"])
    assert ok is True
    ok, tools, error = wire.control("get_selected_tools")
    assert tools == []


def test_control_set_model_switches_the_model(serve):
    agent = make_agent()
    wire = serve(agent)
    ok, value, error = wire.control("set_model", "new-model")
    assert ok is True
    ok, info, error = wire.control("get_info")
    assert info["model"] == "new-model"


def test_control_lists_and_removes_queued_steers(serve):
    agent = make_agent()
    # queue directly (no run in flight, and no drain-run wanted): what a
    # client would see after two '!' steers on a busy agent
    agent.steer("first", run_on_idle=False)
    agent.steer("second", run_on_idle=False)
    wire = serve(agent)
    ok, listed, error = wire.control("get_steer")
    assert ok is True
    assert listed == ["first", "second"]
    ok, removed, error = wire.control("remove_steer", {"index": 0, "text": "first"})
    assert ok is True
    assert removed is True
    ok, listed, error = wire.control("get_steer")
    assert listed == ["second"]
    ok, info, error = wire.control("get_info")
    assert info["pending_steer"] == 1
    # a stale removal (the text no longer sits at that index) is refused
    ok, removed, error = wire.control("remove_steer", {"index": 0, "text": "first"})
    assert ok is True
    assert removed is False
    assert agent.steer_snapshot() == ["second"]


def test_control_get_info_reports_the_last_turns_tokens(serve):
    wire = serve(make_agent(api=UsageApi(chunks=["a", "b"], totals=[120, 340])))
    ok, info, error = wire.control("get_info")
    assert info["tokens"] == 0
    run_turn(wire, "one")
    ok, info, error = wire.control("get_info")
    assert info["tokens"] == 120
    run_turn(wire, "two")
    ok, info, error = wire.control("get_info")
    assert info["tokens"] == 340


def test_control_get_available_tools_includes_a_registered_tool(serve):
    def my_tool(x: str) -> str:
        return x
    wire = serve(make_agent(tools=[my_tool]))
    ok, tools, error = wire.control("get_available_tools")
    assert ok is True
    assert "my_tool" in tools


def test_read_control_answered_during_a_running_turn(serve):
    started = threading.Event()
    release = threading.Event()

    class BlockApi:
        def chat(self, messages, model, **kwargs):
            started.set()
            def gen():
                release.wait(2)
                yield ("done", None, None, {})
            return gen()

    wire = serve(make_agent(api=BlockApi()))
    wire.send_submit("hi")
    assert started.wait(2)
    ok, info, error = wire.control("get_info")
    assert ok is True
    release.set()


def test_mutating_control_defers_until_the_turn_ends(serve):
    # a state-mutating op sent mid-run is queued to the worker: its answer must
    # arrive only after the turn's RESULT, and the change must have applied.
    started = threading.Event()
    release = threading.Event()

    class BlockApi:
        def chat(self, messages, model, **kwargs):
            started.set()
            def gen():
                release.wait(2)
                yield ("done", None, None, {})
            return gen()

    agent = make_agent(api=BlockApi())
    wire = serve(agent)
    wire.send_submit("hi")
    assert started.wait(2)
    wire.send_control("set_system_prompt_base", "NEW BASE")
    release.set()

    kinds = []
    answered = False
    while not answered:
        for msg in wire.recv():
            kinds.append(msg["type"])
            if msg["type"] != Wire.CONTROL_RESULT: continue
            assert msg["ok"] is True
            answered = True
    assert kinds.index(Wire.RESULT) < kinds.index(Wire.CONTROL_RESULT)
    assert agent.system_prompt_base == "NEW BASE"


def test_control_unknown_op_errs(serve):
    wire = serve(make_agent())
    ok, value, error = wire.control("frobnicate")
    assert ok is False
    assert "unknown control op" in error


# --------------------------------------------------------------------------
# the clone control op: swap the served agent for a branch of itself
# --------------------------------------------------------------------------

def wired_pair(agent):
    """a WiredAgent served on a background thread + the client-side Wire, with
    the hub exposed so a test can inspect the (possibly swapped) agent."""
    server_sock, client_sock = socket.socketpair()
    wired = WiredAgent(agent, server_sock)
    thread = threading.Thread(target=wired.serve, daemon=True)
    thread.start()
    return wired, Wire(client_sock)


def test_clone_op_swaps_in_a_branch_carrying_the_conversation():
    agent = make_agent(api=FakeApi(chunks=["first"]))
    wired, wire = wired_pair(agent)
    run_turn(wire, "one")

    ok, info, error = wire.control("clone")
    assert ok is True
    assert error is None
    assert info["name"] != agent.name          # a fresh identity
    assert wired.agent is not agent            # the hub serves the branch now
    assert wired.agent.name == info["name"]

    ok, messages, error = wire.control("get_messages")
    assert messages[0]["content"] == "one"     # conversation carried over
    assert messages[-1]["content"] == "first"
    wired.shutdown()


def test_turn_after_clone_lands_on_the_branch_not_the_checkpoint():
    agent = make_agent(api=FakeApi(chunks=["first"]))
    wired, wire = wired_pair(agent)
    run_turn(wire, "one")
    frozen = len(agent.messages)

    wire.control("clone")
    wired.agent.api = FakeApi(chunks=["second"])
    run_turn(wire, "two")

    assert len(agent.messages) == frozen       # the checkpoint never moved
    assert wired.agent.messages[-1]["content"] == "second"
    wired.shutdown()


def test_clone_op_hands_the_owned_scratch_to_the_branch():
    agent = make_agent()
    wired, wire = wired_pair(agent)
    path = agent.scratch()                     # created -> owned by the original

    ok, _info, error = wire.control("clone")
    assert ok is True
    branch = wired.agent
    assert branch._scratch == path             # same dir, referenced paths survive
    assert branch._scratch_owned is True       # ownership rode the swap
    assert agent._scratch_owned is False
    assert os.path.isdir(path)                 # closing the retiree spared it
    branch.close()
    assert not os.path.isdir(path)             # the branch's close deletes it
    wired.shutdown()


def test_clone_op_defers_until_the_turn_ends():
    started = threading.Event()
    release = threading.Event()

    class BlockApi:
        def chat(self, messages, model, **kwargs):
            started.set()
            def gen():
                release.wait(2)
                yield ("done", None, None, {})
            return gen()

    agent = make_agent(api=BlockApi())
    wired, wire = wired_pair(agent)
    wire.send_submit("hi")
    assert started.wait(2)
    wire.send_control("clone")
    release.set()

    kinds = []
    answered = False
    while not answered:
        for msg in wire.recv():
            kinds.append(msg["type"])
            if msg["type"] != Wire.CONTROL_RESULT: continue
            assert msg["ok"] is True
            answered = True
    assert kinds.index(Wire.RESULT) < kinds.index(Wire.CONTROL_RESULT)
    assert wired.agent is not agent            # swapped only after the turn
    assert agent.messages[-1]["content"] == "done"
    wired.shutdown()


def test_agent_clone_overrides_take_and_absent_keys_inherit():
    agent = make_agent()
    agent._system_prompt = "base"
    agent.reasoning_effort = "high"
    agent.messages = [{"role": "user", "content": "old"}]
    seed = [{"role": "user", "content": "seed"}]
    overrides = {}
    overrides["messages"] = seed
    overrides["model"] = "m2"
    overrides["system_prompt"] = None          # present None = explicit clear
    branch = agent.clone(overrides=overrides)
    assert branch.model == "m2"
    assert branch._system_prompt is None
    assert branch.get_messages() == seed
    assert branch.reasoning_effort == "high"   # absent key inherits
    assert agent.messages[-1]["content"] == "old"


def test_agent_clone_unknown_override_raises():
    agent = make_agent()
    with pytest.raises(ValueError):
        agent.clone(overrides={"frobnicate": 1})


def test_clone_op_spec_shapes_the_branch():
    agent = make_agent(api=FakeApi(chunks=["first"]))
    wired, wire = wired_pair(agent)
    run_turn(wire, "one")

    seed = [{"role": "user", "content": "[summary]"}]
    spec = {}
    spec["messages"] = seed
    spec["model"] = "m2"
    ok, info, error = wire.control("clone", spec)
    assert ok is True
    assert wired.agent.model == "m2"
    ok, messages, error = wire.control("get_messages")
    assert messages == seed                    # replaced, not carried over
    wired.shutdown()


def test_clone_op_rejects_an_unknown_spec_key_and_keeps_the_incumbent():
    agent = make_agent()
    wired, wire = wired_pair(agent)
    ok, _value, error = wire.control("clone", {"frobnicate": 1})
    assert ok is False
    assert "frobnicate" in error
    assert wired.agent is agent                # no swap on a bad spec
    wired.shutdown()


def test_agent_clone_borrows_scratch_and_carries_the_result_cap():
    agent = make_agent()
    agent.tool_result_max_chars = 9
    path = agent.scratch()
    branch = agent.clone()
    assert branch.tool_result_max_chars == 9
    assert branch._scratch == path
    assert branch._scratch_owned is False      # borrowed: the original owns it
    branch.close()
    assert os.path.isdir(path)                 # closing the borrower spares it
    agent.close()
    assert not os.path.isdir(path)


# --------------------------------------------------------------------------
# save / load (the .flow format)
# --------------------------------------------------------------------------

def test_agent_save_load_round_trip(tmp_path):
    import json

    agent = make_agent()
    agent._system_prompt = "be terse"
    agent.reasoning_effort = "high"
    agent.temperature = 0.5
    agent.max_steps = 7
    agent.model = "gpt-x"
    agent.set_messages([{"role": "user", "content": "hi"},
                        {"role": "assistant", "content": "yo"}])

    path = str(tmp_path / "s.flow")
    assert agent.save(path) == path

    payload = json.loads((tmp_path / "s.flow").read_text())
    assert payload["version"] == 3
    # the composed prompt is stored as a leading system message.
    assert payload["messages"][0] == {"role": "system", "content": "be terse"}
    assert payload["settings"]["system_prompt_base"] == "be terse"
    assert payload["settings"]["model"] == "gpt-x"
    assert payload["settings"]["max_steps"] == 7

    other = make_agent()
    alias = other.messages
    other.load(path)
    # the leading system message is dropped; the prompt re-derives from base.
    assert other.get_messages() == [{"role": "user", "content": "hi"},
                                    {"role": "assistant", "content": "yo"}]
    assert other._system_prompt == "be terse"
    assert other.model == "gpt-x"
    assert other.reasoning_effort == "high"
    assert other.temperature == 0.5
    assert other.max_steps == 7
    # load mutates in place, so external aliases keep pointing at live state.
    assert other.messages is alias


def test_control_save_then_load_over_the_wire(serve, tmp_path):
    saver = make_agent()
    saver.set_messages([{"role": "user", "content": "remember me"}])
    save_wire = serve(saver)
    path = str(tmp_path / "wire.flow")
    ok, written, error = save_wire.control("save", path)
    assert ok is True
    assert error is None
    assert written == path

    loader = serve(make_agent())
    ok, _value, error = loader.control("load", path)
    assert ok is True
    assert error is None
    ok, messages, error = loader.control("get_messages")
    assert messages == [{"role": "user", "content": "remember me"}]


def test_control_save_defaults_to_a_sessions_path(serve, tmp_path, monkeypatch):
    from cai.session import SessionsRegistry

    monkeypatch.setattr(SessionsRegistry, "sessions_dir",
                        staticmethod(lambda: str(tmp_path)))
    wire = serve(make_agent())
    ok, written, error = wire.control("save", None)
    assert ok is True
    assert written.startswith(str(tmp_path))
    assert written.endswith(".flow")


# --------------------------------------------------------------------------
# UI prompts over the wire
# --------------------------------------------------------------------------

def test_hook_ui_prompts_travel_to_the_client(serve):
    seen = {}
    def on_final(ctx):
        seen["confirm"] = ctx.ui.confirm("proceed?", default=False, detail="risky")
        seen["select"] = ctx.ui.select("color?", ["red", "green"], default=0)
        seen["text"] = ctx.ui.text("name?", default="")
        ctx.ui.notify("thinking done", level="warn")

    agent = make_agent(api=FakeApi(chunks=["answer"]),
                       hooks=[(HookEvent.ON_FINAL_RESPONSE, on_final)])
    wire = serve(agent)
    ui = ClientUI(confirm=True, select="green", text="bob")
    events, result = run_turn(wire, "hi", ui=ui)

    assert result == "answer"
    assert seen["confirm"] is True
    assert seen["select"] == "green"
    assert seen["text"] == "bob"
    kinds = []
    for call in ui.calls:
        kinds.append(call[0])
    assert kinds == ["confirm", "select", "text", "notify"]


# --------------------------------------------------------------------------
# UnixWiredAgent: the unix-socket listener baked in
# --------------------------------------------------------------------------

def run_turn_over(client_wire, text):
    """drain one turn on an already-connected client Wire."""
    client_wire.send_submit(text)
    result = None
    while result is None:
        messages = client_wire.recv()
        for msg in messages:
            if msg["type"] == Wire.RESULT:
                result = msg["text"]
    return result


def test_unix_wired_agent_serves_over_a_socket(tmp_path):
    path = str(tmp_path / "a.sock")
    agent = make_agent(api=FakeApi(chunks=["hello"]))
    served = UnixWiredAgent(agent, path)
    assert os.path.exists(path)
    thread = threading.Thread(target=served.serve, daemon=True)
    thread.start()

    client = channel.connect(path)
    wire = Wire(client)
    assert run_turn_over(wire, "hi") == "hello"
    client.close()

    served.close()
    thread.join(timeout=5)
    assert not thread.is_alive()
    assert not os.path.exists(path)        # socket file unlinked on close


def test_unix_wired_agent_persists_across_reconnects(tmp_path):
    path = str(tmp_path / "a.sock")
    agent = make_agent(api=FakeApi(chunks=["answer"]))
    served = UnixWiredAgent(agent, path)
    thread = threading.Thread(target=served.serve, daemon=True)
    thread.start()

    # first client: one turn, then disconnect
    first = channel.connect(path)
    run_turn_over(Wire(first), "one")
    first.close()

    # second client: the same agent, conversation carried over
    second = channel.connect(path)
    ok, messages, error = Wire(second).control("get_messages")
    second.close()
    assert ok is True
    assert messages[0]["content"] == "one"
    assert messages[-1]["content"] == "answer"

    served.close()
    thread.join(timeout=5)
    assert not thread.is_alive()


def test_agent_client_drives_runs_and_controls_over_the_wire(tmp_path):
    from cai.tui import AgentClient

    path = str(tmp_path / "c.sock")
    agent = make_agent(api=FakeApi(chunks=["hi ", "there"]))
    served = UnixWiredAgent(agent, path)
    thread = threading.Thread(target=served.serve, daemon=True)
    thread.start()
    client = AgentClient(path)
    try:
        assert client.get_info()["model"] == "m"
        client.set_model("m2")
        assert client.get_info()["model"] == "m2"
        assert client.get_selected_tools() == []

        client.submit("hello")
        result = None
        while result is None:
            for msg in client.recv():
                if msg.get("type") == Wire.RESULT:
                    result = msg["text"]
        assert result == "hi there"
        assert client.get_messages()[-1]["content"] == "hi there"
    finally:
        client.close()
        served.close()
        thread.join(timeout=5)


def test_agent_client_clone_swaps_behind_the_same_socket(tmp_path):
    from cai.tui import AgentClient

    path = str(tmp_path / "c.sock")
    agent = make_agent(api=FakeApi(chunks=["hi"]))
    served = UnixWiredAgent(agent, path)
    thread = threading.Thread(target=served.serve, daemon=True)
    thread.start()
    client = AgentClient(path)
    try:
        info = client.clone()
        assert info["name"] != agent.name
        assert served.agent.name == info["name"]   # .agent reads through the swap
        # the same client on the same socket now drives the branch.
        client.set_model("m2")
        assert served.agent.model == "m2"
        assert agent.model == "m"
    finally:
        client.close()
        served.close()
        thread.join(timeout=5)


def test_new_command_swaps_in_an_empty_session_and_leaves_the_old_one(tmp_path):
    """:new - the tab's agent becomes a fresh branch with no conversation but
    the same model; the agent left behind keeps its own."""
    from cai.tui import AgentClient
    from cai.tui.commands import _new

    class _Screen:
        history_tree = object()
        cleared = 0

        def clear_buffer(self):
            self.cleared += 1

    class _Status:
        tokens = None

        def set_tokens(self, count):
            self.tokens = count

    class _Ctx:
        pass

    path = str(tmp_path / "n.sock")
    agent = make_agent(api=FakeApi(chunks=["hi"]))
    agent.messages = [{"role": "user", "content": "old talk"}]
    served = UnixWiredAgent(agent, path)
    thread = threading.Thread(target=served.serve, daemon=True)
    thread.start()
    ctx = _Ctx()
    ctx.client = AgentClient(path)
    ctx.screen = _Screen()
    ctx.status = _Status()
    try:
        _new(ctx)
        assert served.agent.name != agent.name
        assert ctx.client.get_messages() == []
        assert served.agent.model == agent.model
        assert agent.messages == [{"role": "user", "content": "old talk"}]
        assert ctx.screen.cleared == 1 and ctx.screen.history_tree is None
        assert ctx.status.tokens == 0
    finally:
        ctx.client.close()
        served.close()
        thread.join(timeout=5)


# --------------------------------------------------------------------------
# many clients at once: broadcast turns, unicast control replies, first-wins
# --------------------------------------------------------------------------

def two_clients(path):
    """connect two clients and round-trip a control on each, so both are attached
    (and quiescent) before the test drives a turn."""
    a = Wire(channel.connect(path))
    b = Wire(channel.connect(path))
    a.control("get_messages")
    b.control("get_messages")
    return a, b


def no_pending(wire, timeout=0.3):
    """True if nothing is waiting to be read on the wire within `timeout`."""
    readable, _, _ = select.select([wire.channel], [], [], timeout)
    return not readable


def read_until_prompt(wire):
    while True:
        for msg in wire.recv():
            if msg["type"] == Wire.PROMPT:
                return msg


def test_a_turn_broadcasts_to_every_connected_client(tmp_path):
    path = str(tmp_path / "a.sock")
    agent = make_agent(api=FakeApi(chunks=["hi"]))
    served = UnixWiredAgent(agent, path)
    thread = threading.Thread(target=served.serve, daemon=True)
    thread.start()

    a, b = two_clients(path)
    a.send_submit("ping")
    assert read_to_result(a) == "hi"
    assert read_to_result(b) == "hi"          # b never submitted; sees the broadcast

    served.close()
    a.channel.close()
    b.channel.close()
    thread.join(timeout=5)
    assert not thread.is_alive()


def test_control_result_is_unicast_to_the_asking_client(tmp_path):
    path = str(tmp_path / "a.sock")
    agent = make_agent(api=FakeApi(chunks=["hi"]))
    served = UnixWiredAgent(agent, path)
    thread = threading.Thread(target=served.serve, daemon=True)
    thread.start()

    a, b = two_clients(path)
    a.send_submit("one")                      # a turn, drained on both -> buffers empty
    assert read_to_result(a) == "hi"
    assert read_to_result(b) == "hi"

    ok, messages, error = a.control("get_messages")
    assert ok is True
    assert messages[-1]["content"] == "hi"
    assert no_pending(b)                       # b asked nothing -> never gets a's reply

    served.close()
    a.channel.close()
    b.channel.close()
    thread.join(timeout=5)
    assert not thread.is_alive()


def test_prompt_broadcasts_and_first_reply_wins(tmp_path):
    asked = {}
    def before_tool(ctx):
        asked["confirm"] = ctx.ui.confirm("run it?", default=False)

    def the_tool() -> str:
        return "tool-ran"

    api = ToolThenTextApi(tool_name="the_tool")
    agent = make_agent(tools=[the_tool],
                       api=api,
                       hooks=[(HookEvent.BEFORE_TOOL_CALL, before_tool)])
    path = str(tmp_path / "a.sock")
    served = UnixWiredAgent(agent, path)
    thread = threading.Thread(target=served.serve, daemon=True)
    thread.start()

    a, b = two_clients(path)
    a.send_submit("go")
    pa = read_until_prompt(a)
    pb = read_until_prompt(b)                  # the PROMPT reached both clients
    assert pa["id"] == pb["id"]

    a.send_reply(pa["id"], True)              # first (and only) answer wins
    result = read_to_result(a)
    b.send_reply(pb["id"], False)             # lands after resolution -> ignored

    assert asked["confirm"] is True           # b's later False never flipped it
    assert result == "final"

    served.close()
    a.channel.close()
    b.channel.close()
    thread.join(timeout=5)
    assert not thread.is_alive()


def test_wire_ui_falls_back_to_default_when_client_gone():
    # no client will ever answer: each prompt resolves to the BaseUI default
    # instead of blocking the run forever.
    server_sock, client_sock = socket.socketpair()
    ui = WireUI(Wire(server_sock))
    client_sock.close()

    box = {}
    def ask():
        box["confirm"] = ui.confirm("ok?", default=True)
        box["text"] = ui.text("name?", default="z")
        box["select"] = ui.select("pick", ["a", "b"], default=1)

    thread = threading.Thread(target=ask)
    thread.start()
    thread.join(timeout=5)
    assert not thread.is_alive()
    assert box == {"confirm": True, "text": None, "select": "b"}
    server_sock.close()


def test_wire_ui_close_wakes_a_pending_prompt():
    # a prompt is in flight (registered and blocking); close() must wake it with
    # no answer so the caller falls back to the default.
    server_sock, client_sock = socket.socketpair()
    ui = WireUI(Wire(server_sock))
    result = {}
    def ask():
        result["confirm"] = ui.confirm("ok?", default=True)
    thread = threading.Thread(target=ask)
    thread.start()
    while True:                              # wait until the prompt is registered
        with ui._lock:
            if ui._pending: break
    ui.close()
    thread.join(timeout=5)
    assert not thread.is_alive()
    assert result["confirm"] is True
    server_sock.close()
    client_sock.close()


# --------------------------------------------------------------------------
# control plane while a turn is in flight: STEER / INTERRUPT / mid-run PROMPT
# --------------------------------------------------------------------------

def read_until_tool_call(wire):
    """drain events until turn 1 dispatches its tool (a TOOL_CALL event)."""
    while True:
        for msg in wire.recv():
            if msg["type"] != Wire.EVENT: continue
            if Wire.event_from_dict(msg["event"]).type == "tool_call":
                return


def read_to_result(wire):
    while True:
        for msg in wire.recv():
            if msg["type"] == Wire.RESULT:
                return msg["text"]


def test_steer_over_wire_folds_in_mid_run(serve):
    applied = threading.Event()
    def slow_tool() -> str:
        applied.wait(timeout=2)              # hold turn 1 until the steer is applied
        return "tool-done"

    api = ToolThenTextApi(tool_name="slow_tool")
    agent = make_agent(tools=[slow_tool], api=api)
    # signal once the reader applies the steer, so the tool releases deterministically
    inner_steer = agent.steer
    def steer_and_signal(text, run_on_idle=True, origin=None):
        handled = inner_steer(text, run_on_idle=run_on_idle, origin=origin)
        applied.set()
        return handled
    agent.steer = steer_and_signal

    wire = serve(agent)
    wire.send_submit("do X")
    read_until_tool_call(wire)               # turn 1's drain already happened (empty)
    wire.send_steer("also consider Y")
    result = read_to_result(wire)

    assert result == "final"
    seen = []
    for m in api.turn2_messages:
        seen.append((m["role"], m.get("content")))
    assert ("tool", "tool-done") in seen
    assert ("user", "also consider Y") in seen   # folded in after the tool, before turn 2


def test_idle_steer_over_wire_runs_as_a_drain_turn(serve):
    # with no run in flight, the reader's steer() queues the text and returns
    # False, so a drain-run is queued to the worker - it delivers the text as a
    # user turn and streams a RESULT back to the client (it does not run
    # silently on the reader thread).
    agent = make_agent(api=FakeApi(chunks=["reacted"]))
    wire = serve(agent)
    wire.send_steer("a sub-agent finished: here is its result")
    result = read_to_result(wire)

    assert result == "reacted"
    ok, messages, error = wire.control("get_messages")
    roles = []
    for m in messages:
        roles.append((m["role"], m.get("content")))
    assert ("user", "a sub-agent finished: here is its result") in roles
    assert ("assistant", "reacted") in roles


def test_interrupt_over_wire_stops_the_run(serve):
    applied = threading.Event()
    def slow_tool() -> str:
        applied.wait(timeout=2)              # hold turn 1 until the interrupt is applied
        return "tool-done"

    api = ToolThenTextApi(tool_name="slow_tool")
    agent = make_agent(tools=[slow_tool], api=api)
    inner_stop = agent.stop
    def stop_and_signal():
        inner_stop()
        applied.set()
    agent.stop = stop_and_signal

    wire = serve(agent)
    wire.send_submit("go")
    read_until_tool_call(wire)
    wire.send_interrupt()
    result = read_to_result(wire)

    assert api.calls == 1                     # the second model turn never ran
    assert result == ""                       # partial: no content this run


def test_prompt_answered_during_a_multi_turn_run(serve):
    asked = {}
    def before_tool(ctx):
        asked["confirm"] = ctx.ui.confirm("run the tool?", default=False)

    def the_tool() -> str:
        return "tool-ran"

    api = ToolThenTextApi(tool_name="the_tool")
    agent = make_agent(tools=[the_tool],
                       api=api,
                       hooks=[(HookEvent.BEFORE_TOOL_CALL, before_tool)])
    wire = serve(agent)
    ui = ClientUI(confirm=True)
    events, result = run_turn(wire, "go", ui=ui)

    assert asked["confirm"] is True           # prompt answered while the run was in flight
    assert result == "final"


# --------------------------------------------------------------------------
# the kill control op: retire the agent and end the serve loop
# --------------------------------------------------------------------------

def test_kill_control_op_retires_agent_and_ends_serve():
    agent = make_agent(api=FakeApi(chunks=["hi"]))
    server_sock, client_sock = socket.socketpair()
    thread = threading.Thread(target=WiredAgent(agent, server_sock).serve, daemon=True)
    thread.start()
    wire = Wire(client_sock)

    assert run_turn_over(wire, "first") == "hi"     # a normal turn first
    ok, value, error = wire.control("kill")
    assert ok is True
    assert agent.killed is True

    thread.join(timeout=5)
    assert not thread.is_alive()                    # serve ended after kill
    client_sock.close()
    server_sock.close()


def test_kill_during_a_run_aborts_it():
    applied = threading.Event()
    def slow_tool() -> str:
        applied.wait(timeout=2)                     # hold turn 1 until kill is applied
        return "tool-done"

    api = ToolThenTextApi(tool_name="slow_tool")
    agent = make_agent(tools=[slow_tool], api=api)
    inner_kill = agent.kill
    def kill_and_signal():
        inner_kill()
        applied.set()
    agent.kill = kill_and_signal

    server_sock, client_sock = socket.socketpair()
    thread = threading.Thread(target=WiredAgent(agent, server_sock).serve, daemon=True)
    thread.start()
    wire = Wire(client_sock)

    wire.send_submit("go")
    read_until_tool_call(wire)
    wire.send_control("kill")
    # drain: a partial RESULT for the aborted turn, then the CONTROL_RESULT ok
    killed_ok = None
    while killed_ok is None:
        for msg in wire.recv():
            if msg["type"] == Wire.CONTROL_RESULT:
                killed_ok = msg["ok"]

    assert api.calls == 1                           # the second model turn never ran
    assert killed_ok is True
    assert agent.killed is True
    thread.join(timeout=5)
    assert not thread.is_alive()
    client_sock.close()
    server_sock.close()


def test_control_get_and_set_paths(serve, tmp_path, monkeypatch):
    extra = tmp_path / "extra"
    extra.mkdir()
    monkeypatch.delenv("CAI_ALLOWED_PATHS", raising=False)
    monkeypatch.delenv("CAI_DISALLOWED_PATHS", raising=False)
    agent = make_agent()
    wire = serve(agent)
    ok, value, error = wire.control("get_paths")
    assert ok is True
    assert value == {"allowed": [], "disallowed": []}
    ok, value, error = wire.control("set_paths", {"allowed": str(extra), "disallowed": None})
    assert ok is True
    ok, value, error = wire.control("get_paths")
    assert value == {"allowed": [str(extra)], "disallowed": []}


def test_control_set_paths_missing_entry_fails_cleanly(serve, tmp_path, monkeypatch):
    monkeypatch.delenv("CAI_ALLOWED_PATHS", raising=False)
    monkeypatch.delenv("CAI_DISALLOWED_PATHS", raising=False)
    agent = make_agent()
    wire = serve(agent)
    ok, value, error = wire.control("set_paths", {"allowed": str(tmp_path / "nope")})
    assert ok is False
    assert "does not exist" in error
    ok, value, error = wire.control("get_paths")
    assert value == {"allowed": [], "disallowed": []}


def test_steer_origin_over_wire_tags_the_stored_message(serve):
    # a STEER carrying an origin (a sub-agent's report) lands as a user turn
    # with `_origin`, and its broadcast USER event names the origin - a plain
    # steer leaves both unset.
    agent = make_agent(api=FakeApi(chunks=["reacted"]))
    wire = serve(agent)
    wire.send_steer("the findings", origin="subagent:c1")
    origins = []
    done = False
    while not done:
        for msg in wire.recv():
            if msg["type"] == Wire.EVENT and msg["event"]["type"] == "user":
                origins.append(msg["event"].get("origin"))
            if msg["type"] == Wire.RESULT:
                done = True
    assert origins == ["subagent:c1"]
    ok, messages, error = wire.control("get_messages")
    assert {"role": "user", "content": "the findings", "_origin": "subagent:c1"} in messages


def test_control_drain_errors_drains_them(serve):
    agent = make_agent()
    wire = serve(agent)
    agent.set_selected_tools(["nosuchserver__tool"])
    ok, errors, error = wire.control("drain_errors")
    assert ok is True
    assert len(errors) == 1
    assert "nosuchserver__tool" in errors[0]
    ok, errors, error = wire.control("drain_errors")
    assert errors == []                            # each failure is reported once
