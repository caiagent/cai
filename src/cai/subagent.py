"""subagent: launch / wait / list / kill sub-agents as bound tools on a parent Agent.

A parent activates these by listing the 'subagents' skill: the Environment's
default agent-tool factory hands the tools (subagent_tools) to every
Agent at construction, bound to that agent so they read its live state - the
env is the composition root, so the core Agent never imports this module. They
are in-process bound tools, NOT MCP tools - an MCP server runs in its own
subprocess and cannot reach the parent's live Agent.

A sub-agent is an ordinary agent in a process of its own: launch_agent starts
`cai --headless <name> --child-of <parent id>` (cai.headless), waits for its
socket, and hands the connection to one owner thread that submits the task,
waits for the result and retires the process. Nothing of the child lives in
the parent's process: the parent keeps the child's id (its socket is
AgentsRegistry.sock_path(id)) and the process handle, and reaches the child
only over that socket - as any other client can, at the same time.

What crosses to the child is what can be named on a command line: the model,
the system prompt, and tools and skills by name - reduce-only, a subset of the
parent's own. The child resolves those names against the same install
(~/.config/cai) it loads itself, so a tool that exists only as a Python
callable handed to the parent's Agent(tools=[...]) cannot cross and is
reported dropped. The endpoint (base URL, API key) is handed over in the
child's environment, never on its command line. The child shares the parent's
working directory, path grants and scratch directory (which stays the
parent's to delete), and exits on its own once the parent agent is gone -
it keeps checking that the parent's socket is still served and leaves when it
is not, so only an agent that is served on its socket can launch sub-agents.

wait_agent attaches to the child's socket and waits for the run's RESULT;
kill_agent sends the kill control op over the wire and, if the process is
still there a moment later, signals it - a child can always be killed, running
or not. When a child's run finishes (or its owner gives up on a wedged child -
see OWNER_TIMEOUT), the owner thread parks the final result (or error note) in
the child's _Child record, then pushes it to the parent as a STEER over the
parent's socket just before retiring the process, so the parent receives it as
a user turn (an idle parent runs on it, a busy one folds it into its current
run) even if it never calls wait_agent. The steer is tagged with the child's
origin (cai.origin): the turn is stored with `_origin` and reaches the model
enveloped as a sub-agent report, never as its user's words. Delivery is
exactly-once either way: the record carries a first-wins claim, and whichever
path hands the answer to the parent - a wait_agent returning it inline, or the
owner's steer push - takes the claim; the loser stands down. A wait_agent that
arrives after the process is gone reads the parked record, so a late wait
still returns the answer. Ownership is a plain membership check: an id must be
in parent.children for these tools to act on it."""
from __future__ import annotations

import logging
import os
import socket
import subprocess
import sys
import tempfile
import threading
import time

from cai.agents_registry import AgentsRegistry
from cai.api import OpenAiApi
from cai.origin import subagent_origin
from cai.tools import _function_tool_name
from cai.ui import BaseUI
from cai.wire import Wire


log = logging.getLogger("cai")

# the skill name a parent lists to get these tools bootstrapped (see Agent).
SUBAGENT_SKILL = "subagents"

PREAMBLE = ("You are a sub-agent spawned by a parent agent to complete a specific "
            "task. Work autonomously - you cannot ask the parent questions. Your "
            "final message is the only thing the parent receives, so make it a "
            "complete, self-contained answer.")

# how long an owner thread waits for its child's RESULT before giving up,
# reporting the failure to the parent, and tearing the child down - the bound
# that keeps a wedged child (a stuck stream, a RESULT lost to backpressure)
# from leaking its owner thread and socket forever.
OWNER_TIMEOUT = 3600.0

# how long launch_agent waits for a started child process to answer on its
# socket before giving up on it.
START_TIMEOUT = 60.0

# how long a child told to stop gets at each step (the kill op, then SIGTERM)
# before the next, harder one.
STOP_GRACE = 5.0


class _Child:
    """one child's record, shared (via the tools' records map) between its
    owner thread and the parent's wait/list/kill tools. it holds the child's
    process handle - what lets the parent stop it whatever state it is in -
    and its delivery state, which has two jobs:

    - exactly-once delivery: claim() is a first-wins right to hand the answer
      to the parent; the owner's steer push and an inline wait_agent both try,
      and the loser stands down instead of delivering a duplicate.
    - retention: the owner parks the final result (or error note) here just
      before retiring the process, so a wait_agent arriving after the socket
      is gone still reads the answer."""

    def __init__(self, process=None):
        self.process = process   # the child's subprocess.Popen
        self._claim = threading.Lock()
        self.result = None    # the child's final text; None when it produced none
        self.error = None     # the owner's failure note; None on a clean finish
        self.done = False     # set once, after result/error are final

    def finish(self, result, error):
        """park the child's ending; called by the owner before it retires
        the process."""
        self.result = result
        self.error = error
        self.done = True

    def claim(self):
        """take the right to deliver the answer; True for exactly one caller."""
        return self._claim.acquire(blocking=False)

    def release(self):
        """hand a claim back (the delivery attempt failed mid-send), so the
        other path can still deliver."""
        self._claim.release()

    def claimed(self):
        return self._claim.locked()


def _child_has(parent, name):
    """whether a child process finds the parent's tool `name` on its own, by
    name: an MCP tool (the child spawns the server itself), a function tool
    registered on the install (cai.tool in an extension or init.py, which the
    child loads too), or a tool every agent is born with (these tools, the
    python tool). False for a callable handed straight to the parent's
    Agent(tools=[...]): it exists only in the parent's process."""
    tool = parent.tools_registry.get(name)
    if not callable(tool):
        return True
    if parent.env.function_tool(name) is not None:
        return True
    # the factories are asked again only for the names of what they bind.
    for bound in parent.env.agent_tools(parent):
        if _function_tool_name(bound) == name:
            return True
    return False


def _inherit_tools(parent, names):
    """the names in `names` the child can be given, in request order.
    reduce-only: a child only ever gets a subset of the parent's *active*
    (selected) tools, and only those it can find itself by name (_child_has);
    any other name is dropped."""
    if not names:
        return []
    selected = set(parent.tools)
    chosen = []
    for name in names:
        if name not in selected: continue
        if not _child_has(parent, name): continue
        chosen.append(name)
    return chosen


def _split_grant(requested, allowed):
    """split `requested` names into (granted, dropped) against `allowed`, in
    request order - what the launch result reports back to the parent."""
    granted = []
    dropped = []
    if not requested:
        return granted, dropped
    allowed = set(allowed)
    for name in requested:
        if name in allowed:
            granted.append(name)
            continue
        dropped.append(name)
    return granted, dropped


def _names(names):
    """a comma list for the launch result; 'none' when empty."""
    if not names:
        return "none"
    return ", ".join(names)


def _launched_text(name, tools, skills, dropped):
    """the launch result: what the child was actually granted - its effective
    tools (its skills' tools included) and skills - so the parent sees the
    outcome instead of assuming it."""
    text = f"Launched sub-agent '{name}' with tools: {_names(tools)}; skills: {_names(skills)}."
    if dropped:
        text += f" Dropped (not yours, or defined only in code): {_names(dropped)}."
    return text + f" Collect its result with wait_agent('{name}')."


def _inherit_skills(parent, names):
    """the requested skills the parent itself has, in request order. reduce-only,
    like the tools: an unknown skill is dropped rather than granted."""
    if not names:
        return []
    allowed = set(parent.skills)
    chosen = []
    for name in names:
        if name not in allowed: continue
        chosen.append(name)
    return chosen


def _child_system_prompt(parent, override):
    """the child's system prompt: the autonomous-sub-agent PREAMBLE, then the
    override if given else the parent's own base prompt."""
    base = override or parent.system_prompt_base
    parts = [PREAMBLE]
    if base:
        parts.append(base)
    return "\n\n".join(parts)


def _unique_name(parent, name):
    """a child name not already taken by a sibling or a live socket; append a
    numeric suffix on collision so each child gets its own socket. checked against
    parent.children (ids never leave the list, so this is the durable guard) and
    against an existing socket file (a live agent elsewhere)."""
    candidate = name
    n = 1
    taken = set(parent.children)
    while candidate in taken or os.path.exists(AgentsRegistry.sock_path(candidate)):
        n += 1
        candidate = f"{name}-{n}"
    return candidate


def _steer_text(child_name, result, error):
    """the text a child's ending is steered into the parent as: its final answer,
    or a one-line failure notice. raw on purpose - the steer carries the child's
    origin (cai.origin.subagent_origin), which is what makes the parent's model
    read it as automatically delivered tool output rather than words its user
    typed: the envelope saying so is put on at the API boundary, from the
    stored message's `_origin`. a child's answer must not speak to the parent
    with user authority."""
    if error is not None:
        return f"Sub-agent '{child_name}' {error}."
    return result


def _push_result_to_parent(parent_name, child_name, result, error, child=None):
    """deliver the child's ending to the parent as a STEER over the parent's
    socket: an idle parent then runs a turn on it (Agent.steer), and a busy parent
    folds it into its in-flight run. best effort - if the parent isn't served (no
    socket) or has already gone, the push is skipped, the same way the rest of the
    wire path tolerates a missing peer; the parked record still holds the answer
    for a later wait_agent.

    `child` is the child's shared record: the claim is taken only after the
    parent's socket connects (a push that can't reach the parent must not spend
    the claim), and a claim whose send then fails is released, so exactly one
    path delivers. a wait_agent that collected the result inline holds the claim
    already and this push stands down."""
    if child is not None and child.claimed():
        return
    try:
        client = AgentsRegistry.connect(parent_name)
    except OSError:
        return
    try:
        if child is not None and not child.claim():
            return
        try:
            Wire(client).send_steer(_steer_text(child_name, result, error),
                                    origin=subagent_origin(child_name))
        except OSError:
            if child is not None:
                child.release()
    finally:
        try:
            client.close()
        except OSError:
            pass


def _own_child(parent_name, name, wire, prompt, child):
    """own one launched child end to end on a single thread: submit its task
    over the socket launch_agent connected, drain the run (poll-only - streamed
    events are dropped), park and deliver its ending, then retire the process.
    a BaseUI answers any wire PROMPT with its default, so a child whose hook
    asks the human never hangs. the drain is bounded by OWNER_TIMEOUT so a
    wedged child becomes a reported failure, not a leaked owner thread; any
    other way the child ends without an answer (EOF - the process died or was
    killed - or an owner exception) is reported the same way. the ending is
    parked in the child's record first (a late wait_agent reads it there),
    then pushed to the parent as a steer - unless a wait_agent already claimed
    it inline, in which case the push stands down (see _push_result_to_parent)."""
    ui = BaseUI()
    result = None
    error = None
    try:
        wire.send_submit(prompt)
        result, timed_out = _drain(wire, OWNER_TIMEOUT, ui=ui)
        if timed_out:
            error = f"timed out after {OWNER_TIMEOUT:g}s and was shut down"
        elif result is None:
            error = "ended without a result"
    except Exception as e:
        log.exception("sub-agent %r owner failed", name)
        error = f"failed: {type(e).__name__}: {e}"
    finally:
        child.finish(result, error)
        _push_result_to_parent(parent_name, name, result, error, child)
        try:
            wire.channel.close()
        except OSError:
            pass
        _stop_process(name, child.process)


def _stop_process(name, process):
    """make sure a child's process ends, asking first and insisting after: the
    kill op over its socket (it closes its tools and unlinks its socket), then
    SIGTERM (the same clean exit, for a child that no longer answers), then
    SIGKILL - whose leftover socket file is removed here. safe to call from
    several threads and on a process already gone."""
    if process.poll() is None:
        _send_kill(name)
        if _exited(process, STOP_GRACE):
            return
        process.terminate()
        if _exited(process, STOP_GRACE):
            return
        process.kill()
        process.wait()
    AgentsRegistry.reap(name)


def _exited(process, timeout):
    try:
        process.wait(timeout)
    except subprocess.TimeoutExpired:
        return False
    return True


def _child_command(name, parent_name, model, system_prompt, tools, skills, scratch):
    """the command line of a child process. every value rides in '--flag=value'
    form (or after a multi-value flag), so a name or prompt that starts with a
    dash is never read as a flag."""
    command = [sys.executable, "-m", "cai",
               f"--headless={name}",
               f"--child-of={parent_name}",
               f"--scratch={scratch}",
               f"--model={model}",
               f"--system-prompt={system_prompt}"]
    if tools:
        command.append("--tool")
        command.extend(tools)
    if skills:
        command.append("--skill")
        command.extend(skills)
    return command


def _child_environ(api):
    """the environment of a child process: this process's own (the working
    directory's path grants ride there), plus the parent's endpoint when it is
    the stock client - so a parent started with --base-url / --api-key, or
    switched to another provider since, hands the child the same one. any other
    api object has nothing to hand over; the child then reads config.json."""
    environ = dict(os.environ)
    if isinstance(api, OpenAiApi):
        environ["CAI_BASE_URL"] = api.base_url
        environ["CAI_API_KEY"] = api.api_key
    return environ


def _await_child(name, process, log_file):
    """block until the started child answers on its socket and return the
    connection. raises RuntimeError - with what the process wrote to stderr -
    when it exits first or never comes up within START_TIMEOUT."""
    deadline = time.monotonic() + START_TIMEOUT
    while time.monotonic() < deadline:
        if process.poll() is not None:
            log_file.seek(0)
            said = log_file.read().decode(errors="replace").strip()
            raise RuntimeError(f"the sub-agent process exited {process.returncode}: {said[-2000:]}")
        try:
            return AgentsRegistry.connect(name)
        except OSError:
            time.sleep(0.05)
    process.kill()
    process.wait()
    AgentsRegistry.reap(name)
    raise RuntimeError(f"the sub-agent process did not come up within {START_TIMEOUT:g}s")


def _start_child(name, command, environ):
    """start a child process and wait for its socket; returns (process, wire).
    the child gets its own session, so a Ctrl-C at the parent's terminal is the
    parent's alone to handle; its stderr goes to an unnamed temp file, read
    back only when the start fails."""
    with tempfile.TemporaryFile() as log_file:
        process = subprocess.Popen(command,
                                   env=environ,
                                   stdin=subprocess.DEVNULL,
                                   stdout=subprocess.DEVNULL,
                                   stderr=log_file,
                                   start_new_session=True)
        channel = _await_child(name, process, log_file)
    return process, Wire(channel)


def _child_grant(wire):
    """the tools and skills the child actually ended up with, asked of the child
    itself (its skills bring tools of their own)."""
    wire.channel.settimeout(START_TIMEOUT)
    ok, info, error = wire.control("get_info")
    wire.channel.settimeout(None)
    if not ok:
        raise RuntimeError(f"the sub-agent did not report its tools: {error}")
    return info.get("tools") or [], info.get("skills") or []


_LAUNCH_DOC = """Launch ONE background sub-agent, return its agent_id (name). Call like launch_agent(prompt="<self-contained task>", name="audit-auth-flow", skills=["fs-read-only"]).

    Pass ``tools`` and/or ``skills`` - at least one: the child gets exactly
    these (a skill brings its own tools), nothing else (``tools=[]`` for
    none). The child shares your working directory but not your
    conversation, so ``prompt`` must be self-contained. ``tools`` and
    ``skills`` are each a LIST of exact names, a subset of your own (a
    skill's name is the 'skill:' line above it in your prompt); the result
    lists the child's tools and skills and any name dropped. ``model`` /
    ``system_prompt`` override the inherited model / prompt. When it
    finishes its result is delivered to you as a message; you can also collect
    it with wait_agent. Use the returned name — it may be de-duplicated.
    """


def _launch_agent(parent,
                  prompt,
                  name,
                  tools=None,
                  skills=None,
                  model="",
                  system_prompt="",
                  records=None):
    """start a reduce-only child agent in a process of its own and hand it to
    an owner thread that drives its task to completion and retires it. returns
    once the child is up, with the (possibly de-duplicated) name and what it
    was granted. `records` is the shared name->_Child map every tool closes
    over: this registers the child's record, which holds the process handle,
    carries the exactly-once claim and retains the parked result."""
    if records is None:
        records = {}
    # a child keeps checking that its parent's socket is served and leaves
    # when it is not, so a parent nobody serves cannot have one.
    if not os.path.exists(AgentsRegistry.sock_path(parent.name)):
        return ("Error: launch_agent needs this agent to be served on its socket "
                "(the TUI, `cai --headless` and a one-shot run do that); an agent "
                "that is not served cannot launch sub-agents.")
    process = None
    try:
        name = _unique_name(parent, name)
        child_tools = _inherit_tools(parent, tools)
        child_skills = _inherit_skills(parent, skills)
        _granted, dropped_tools = _split_grant(tools, child_tools)
        _granted, dropped_skills = _split_grant(skills, child_skills)
        command = _child_command(name,
                                 parent.name,
                                 model or parent.model,
                                 _child_system_prompt(parent, system_prompt),
                                 child_tools,
                                 child_skills,
                                 # share the parent's scratch: a path the child
                                 # reports in its final text must outlive it.
                                 parent.scratch())
        process, wire = _start_child(name, command, _child_environ(parent.api))
        granted_tools, granted_skills = _child_grant(wire)
        child = _Child(process)
        records[name] = child
        thread = threading.Thread(target=_own_child,
                                  args=(parent.name, name, wire, prompt, child),
                                  daemon=True,
                                  name=f"cai-sub-{name}")
        parent.children.append(name)
        thread.start()
        return _launched_text(name, granted_tools, granted_skills, dropped_tools + dropped_skills)
    except Exception as e:
        log.exception("launch_agent failed")
        if process is not None:
            _stop_process(name, process)
        return f"Error: launch_agent failed: {type(e).__name__}: {e}"


def make_launch_agent(parent, records):
    """build a launch_agent tool bound to its launching agent; the child's
    toolset/skills/model/hooks are read from `parent` at call time. `records` is
    shared with the matching wait_agent so the two can coordinate result delivery."""
    def launch_agent(prompt: str,
                     name: str,
                     tools: list[str] = None,
                     skills: list[str] = None,
                     model: str = "",
                     system_prompt: str = "") -> str:
        if tools is None and skills is None:
            return ("Error: pass tools and/or skills - the child gets only what "
                    "you list (tools=[] for a tool-less child).")
        return _launch_agent(parent, prompt, name, tools, skills, model, system_prompt, records)
    launch_agent.__doc__ = _LAUNCH_DOC
    return launch_agent


def _send_kill(agent_id):
    """send the kill control op to a child over a short-lived connection. returns
    False when there is no socket to reach (the child already tore down)."""
    try:
        client = AgentsRegistry.connect(agent_id)
    except OSError:
        return False
    try:
        # bounded: a child too stuck to answer must not hold its killer up.
        client.settimeout(STOP_GRACE)
        Wire(client).control("kill")
        return True
    except OSError:
        return False
    finally:
        try:
            client.close()
        except OSError:
            pass


def _drain(wire, timeout, ui=None):
    """read a child's stream until its RESULT (returned) or EOF (None), bounded by
    `timeout` seconds total. non-RESULT messages (events, broadcast prompts) are
    skipped - except a PROMPT when a `ui` is given (the owner passes its BaseUI so
    a child whose hook asks the human gets the default instead of hanging).
    returns (result_or_None, timed_out)."""
    deadline = time.monotonic() + timeout
    while True:
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            return None, True
        try:
            wire.channel.settimeout(remaining)
            messages = wire.recv()
        except socket.timeout:
            return None, True
        except OSError:
            return None, False     # socket gone mid-read: the child tore down
        if messages is None:
            return None, False
        for msg in messages:
            if ui is not None and wire.answer(msg, ui): continue
            if msg.get("type") != Wire.RESULT: continue
            return (msg.get("text") or ""), False


_WAIT_DOC = """Wait for ONE sub-agent, return its answer. Call like wait_agent(agent_id="audit-auth-flow"). agent_id is a single string, one per call - to wait on several, make several calls.

    Blocks up to `timeout` seconds (default 30). On timeout the sub-agent keeps
    running; call again to keep waiting, or pass kill=True to kill it when the
    timeout expires. A finished child keeps its
    answer parked, so a call after it ended still returns the result (once).
    """


def _finished(agent_id, child):
    """report a child that already tore down, from its parked record: the error
    note when it ended without an answer, the result for the caller that wins the
    claim, or a pointer at the delivery that already happened."""
    if child.error is not None:
        return f"Sub-agent '{agent_id}' {child.error}."
    if child.claim():
        return child.result
    return (f"Sub-agent '{agent_id}' already finished; its result was already "
            f"delivered to you.")


def _collected(agent_id, child, result):
    """hand an inline-collected result to the parent, exactly once: claim the
    delivery so the owner's steer push stands down. a lost claim means the push
    is delivering the same answer as a message, so point at it instead of
    returning a duplicate. a None result (EOF before any RESULT) falls back to
    the parked record, which the owner fills before closing the socket."""
    if result is None:
        if child is not None and child.done:
            return _finished(agent_id, child)
        return f"Sub-agent '{agent_id}' already finished."
    if child is None or child.claim():
        return result
    return (f"Sub-agent '{agent_id}' finished; its result is being delivered "
            f"to you as a separate message.")


def _wait_agent(parent, agent_id, timeout=30, kill=False, records=None):
    """wait for a child's answer. a child that already tore down is answered from
    its parked _Child record; a live one is attached to over its socket and
    drained until the run's RESULT. on timeout report it is still running, or
    (kill=True) kill it and drain what it emits. every path that returns the
    answer claims the delivery first, so the owner's steer push never delivers
    the same answer twice."""
    if agent_id not in parent.children:
        return f"Error: no sub-agent named '{agent_id}'."
    child = None
    if records is not None:
        child = records.get(agent_id)
    if child is not None and child.done:
        return _finished(agent_id, child)
    try:
        client = AgentsRegistry.connect(agent_id)
    except OSError:
        # the socket is gone: the child tore down. the owner parks the record
        # before closing the socket, so a recheck reads the ending it left; a
        # direct call with no record has nothing more to say.
        if child is not None and child.done:
            return _finished(agent_id, child)
        return f"Sub-agent '{agent_id}' already finished."
    wire = Wire(client)
    try:
        result, timed_out = _drain(wire, timeout)
        if not timed_out:
            return _collected(agent_id, child, result)
        if not kill:
            return (f"Sub-agent '{agent_id}' is still running after {timeout}s; "
                    f"call wait_agent('{agent_id}') again to keep waiting.")
        _kill_agent(parent, agent_id, records)
        result, _timed_out = _drain(wire, timeout)
        if result is None:
            return f"Killed sub-agent '{agent_id}'; it produced no output."
        return _collected(agent_id, child, result)
    finally:
        try:
            client.close()
        except OSError:
            pass


def make_wait_agent(parent, records):
    """build a wait_agent tool bound to its launching agent; `records` is shared
    with the matching launch_agent so collecting a result here suppresses the owner
    thread's duplicate push."""
    def wait_agent(agent_id: str, timeout: int = 30, kill: bool = False) -> str:
        return _wait_agent(parent, agent_id, timeout, kill, records)
    wait_agent.__doc__ = _WAIT_DOC
    return wait_agent


_LIST_DOC = """List your sub-agents and their status, one per line. Call like list_agents(); no arguments.

    Each line is '<agent_id>: <status>' - running, finished (noting whether the
    result still awaits a wait_agent or was already delivered), or how it ended
    when it produced no result.
    """


def _list_agents(parent, records=None):
    """one status line per launched child, in launch order, read from the same
    state the other tools use: the parked _Child record for a finished child
    (its error, or whether the result's claim is spent), the socket file for a
    live one. no wire traffic - a poll that never blocks on a busy child."""
    if not parent.children:
        return "No sub-agents launched."
    lines = []
    for name in parent.children:
        record = None
        if records is not None:
            record = records.get(name)
        if record is not None and record.done:
            if record.error is not None:
                lines.append(f"{name}: {record.error}")
            elif record.claimed():
                lines.append(f"{name}: finished - result delivered")
            else:
                lines.append(f"{name}: finished - result ready; collect it with wait_agent('{name}')")
            continue
        if os.path.exists(AgentsRegistry.sock_path(name)):
            lines.append(f"{name}: running")
            continue
        lines.append(f"{name}: finished")
    return "\n".join(lines)


def make_list_agents(parent, records):
    """build a list_agents tool bound to its launching agent; `records` is the
    same record map the launch/wait tools share, so the status lines reflect
    parked results and spent claims."""
    def list_agents() -> str:
        return _list_agents(parent, records)
    list_agents.__doc__ = _LIST_DOC
    return list_agents


_KILL_DOC = """Kill ONE sub-agent now; call it like kill_agent(agent_id="audit-auth-flow") with the name launch_agent returned. It winds down in the background.

    Returns immediately. A child that already finished is gone.
    """


def _kill_agent(parent, agent_id, records=None):
    """stop a child, whatever it is doing: its process is asked over the wire
    and then signalled (_stop_process), on a thread of its own so this returns
    at once. a direct call with no record can only ask over the wire."""
    if agent_id not in parent.children:
        return f"Error: no sub-agent named '{agent_id}'."
    child = None
    if records is not None:
        child = records.get(agent_id)
    if child is None:
        if not _send_kill(agent_id):
            return f"Sub-agent '{agent_id}' already finished."
        return f"Killing sub-agent '{agent_id}'."
    if child.process.poll() is not None:
        return f"Sub-agent '{agent_id}' already finished."
    threading.Thread(target=_stop_process,
                     args=(agent_id, child.process),
                     daemon=True,
                     name=f"cai-sub-kill-{agent_id}").start()
    return f"Killing sub-agent '{agent_id}'."


def make_kill_agent(parent, records):
    """build a kill_agent tool bound to its launching agent; `records` holds
    the process handle of each child it may stop."""
    def kill_agent(agent_id: str) -> str:
        return _kill_agent(parent, agent_id, records)
    kill_agent.__doc__ = _KILL_DOC
    return kill_agent


def subagent_tools(parent):
    """the sub-agent tools (launch/wait/list/kill) bound to `parent`, for the
    Agent to register on its tool registry so the model can call them. this is how
    the tools become accessible to the Agent class. the four share one
    `records` map (name -> _Child) created here: each record carries the
    first-wins claim that keeps delivery exactly-once, and retains the child's
    parked result so a wait after teardown still reads the answer (and a list
    reports it waiting), and holds the process handle kill_agent stops."""
    records = {}
    tools = []
    tools.append(make_launch_agent(parent, records))
    tools.append(make_wait_agent(parent, records))
    tools.append(make_list_agents(parent, records))
    tools.append(make_kill_agent(parent, records))
    return tools
