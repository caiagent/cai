"""headless: `cai --headless [ID]` - one agent, headless, in a process of its own.

The process builds an Agent from the usual flags (--model, --skill, --tool,
--system-prompt, ...), binds its unix socket in the common agents folder
(~/.config/cai/agents/<id>.sock) and does nothing else: every turn, steer,
interrupt and state change reaches it over the wire (cai.wire), from any
number of clients at once - `cai --tail ID` to follow it, the TUI's :agents
view, a parent agent that launched it.

It runs until it is told to stop: the wire's 'kill' control op, SIGTERM or
SIGINT. Each ends the same way - the listener is closed and its socket file
unlinked, the agent's tool processes are terminated - and the process exits 0.

A sub-agent is this same process, started by its parent's launch_agent with
--child-of ID, the parent's id (cai.subagent): it takes exactly the tools,
skills and system prompt it was handed, uses the parent's scratch directory
(--scratch) without ever deleting it, and exits when the parent agent is gone.

The session is autosaved to '<id>.flow' the way a TUI session is
(cai.session.autosave_hooks), so a served agent's conversation outlives its
process and shows up in :sessions.
"""
import logging
import os
import signal
import sys
import threading
import time


log = logging.getLogger("cai")


def _exit_on_signal(signum, _frame):
    raise SystemExit(128 + signum)


def _id_problem(name):
    """why `name` cannot be a served agent's id, or None when it can. the id is
    the socket's file name, and a live agent already bound there must not have
    its socket taken from under it (binding unlinks whatever is at the path)."""
    from cai.agents_registry import AgentsRegistry

    if "/" in name or name in (".", ".."):
        return f"--headless {name!r}: an id cannot contain '/'"
    if not AgentsRegistry.alive(name):
        return None
    return f"--headless {name!r}: an agent of that id is already being served"


# how often a sub-agent looks whether its parent is still being served.
_PARENT_CHECK = 0.5


def _served(agent_id):
    """whether an agent of that id is being served right now. the socket file
    is looked at first - a parent that stopped cleanly unlinked it - and only
    then connected to, which is what tells a live agent from the file a
    crashed one left behind. the connection is closed at once: a sub-agent
    must not sit among its parent's clients, where a hook's question would
    wait on it for an answer."""
    from cai.agents_registry import AgentsRegistry

    if not os.path.exists(AgentsRegistry.sock_path(agent_id)):
        return False
    return AgentsRegistry.alive(agent_id)


def _exit_with_parent(parent_id):
    """end this process once its parent agent is no longer served - its tab
    closed, it was killed, its process died, however abruptly. ends the way a
    `kill` does (SIGTERM to self), so the socket and the tool processes are
    cleaned up on the one exit path."""
    while _served(parent_id):
        time.sleep(_PARENT_CHECK)
    os.kill(os.getpid(), signal.SIGTERM)


def run(name=None,
        *,
        display_name=None,
        model=None,
        system_prompt=None,
        tools=None,
        skills=None,
        reasoning_effort=None,
        temperature=None,
        max_steps=None,
        child_of=None,
        scratch=None):
    """serve one agent on its socket until it is killed or the process is
    signalled. blocks; returns the process exit code. `name` is the agent's
    id and its socket's; None generates one. `display_name` is what its
    clients call it (None: by that name). `child_of` is the id of the
    parent agent when this agent is a sub-agent: its tools and skills are then
    exactly the ones given, and it exits when that agent is gone.
    `scratch` is an existing scratch directory to use (and never delete)."""
    from cai.agent import Agent
    from cai.environment import Environment
    from cai.session import autosave_hooks
    from cai.agents_registry import AgentsRegistry
    from cai.wired_agent import UnixWiredAgent

    try:
        # a headless agent is there to be reached: no private registry.
        AgentsRegistry.prepare(private_ok=False)
    except OSError as e:
        print(f"cai: --headless: {e}", file=sys.stderr)
        return 1

    if name is not None:
        problem = _id_problem(name)
        if problem is not None:
            print(f"cai: {problem}", file=sys.stderr)
            return 1

    if child_of is not None:
        if not _served(child_of):
            print(f"cai: --child-of {child_of!r}: no agent of that id is being served",
                  file=sys.stderr)
            return 1

    try:
        env = Environment.default().load()
    except ValueError as e:
        # a cai.sandbox that covers nothing: see Environment.check_sandboxes.
        print(f"cai: {e}", file=sys.stderr)
        return 2
    if child_of is None:
        # the cai.settings skills / tools are auto-activated like on every CLI
        # run. not for a sub-agent: its grant is exactly what its parent chose.
        skills = Environment.merge_activations(skills, env.settings.skills)
        tools = Environment.merge_activations(tools, env.settings.tools)

    # a plain `kill` unwinds through the finally below, so the socket file and
    # the tool processes never outlive the agent.
    signal.signal(signal.SIGTERM, _exit_on_signal)

    agent = Agent(name=name,
                  display_name=display_name,
                  model=model,
                  env=env,
                  system_prompt=system_prompt,
                  tools=tools or [],
                  skills=skills or [],
                  hooks=autosave_hooks(env.settings),
                  reasoning_effort=reasoning_effort,
                  temperature=temperature,
                  max_steps=max_steps,
                  tool_result_max_chars=env.settings.tool_result_max_chars,
                  scratch=scratch)
    server = UnixWiredAgent(agent)
    try:
        if child_of is not None:
            threading.Thread(target=_exit_with_parent,
                             args=(child_of,),
                             daemon=True,
                             name="cai-headless-parent").start()
        threading.Thread(target=server.serve, daemon=True, name="cai-headless").start()
        print(f"cai: serving {agent.name} at {server.path}", file=sys.stderr, flush=True)
        server.wired.wait_closed()
    except (KeyboardInterrupt, SystemExit):
        pass
    finally:
        server.close()
        try:
            agent.close()
        except Exception:
            log.exception("headless: closing agent %r failed", agent.name)
    return 0
