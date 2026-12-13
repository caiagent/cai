"""tools: the ToolsRegistry - one Agent's dispatch table over the two kinds of
tool its Environment offers.

  - function tools: plain Python callables registered via the cai.tool
    decorator (an extension's tools/*.py, imported by Environment.load). The
    env holds them by exposed name; a registry resolves a bare name against it.
    cai.wrap registers a function tool that builds on another tool: its first
    parameter receives the target's dispatch at call time (see wrap).
  - MCP tools: each *.py under an extension's mcps/ dir (or the builtins/mcps/
    dir shipped with cai) is an MCP server (an MCPServer stdio program), and
    cai.mcp_server declares one programmatically into the env. This module
    spawns each as a subprocess, speaks the MCP JSON-RPC handshake over its
    stdin/stdout, and lists/calls its tools. MCP tool names are namespaced
    {label}__{name}, where label is the file's basename, so two servers can each
    expose a `search` without colliding.

A ToolsRegistry instance exposes the two things the agentic loop needs:

  registry.tools            - OpenAI-format tool schemas for the model
                              (call_llm tools=)
  registry.dispatch(name, args) - run a tool by name, returns its text result
                              (call_llm tools_dispatch=)

The install-wide catalogue (which tools exist at all) is the Environment's:
env.available_tools() lists it, and each registry keeps an env reference to
resolve names and server specs against.

Minimal by design: blocking JSON-RPC (no timeouts/retries/threads), one
request/response at a time; a stdio server's stderr is discarded. Local stdio
servers (a command, run as a subprocess) and remote servers (a URL, spoken to
over Streamable HTTP) sit side by side; images and user-only display blocks are
still later layers."""
from __future__ import annotations

import os
import sys
import json
import select
import signal
import threading
import time
import typing
import atexit
import inspect
import logging
import subprocess

import requests
import urllib3

from cai import paths
from cai.agents_registry import AgentsRegistry, TOKEN_VAR
from cai.environment import Environment
from cai.hooks import current_agent, reset_agent, set_agent


log = logging.getLogger("cai")

MCP_PROTOCOL_VERSION = "2024-11-05"

# how often a tool call blocked on its server re-checks the run's interrupt
# Event (the same cadence cai.api uses for a model request).
_POLL_TICK = 0.2


class ToolInterrupted(Exception):
    """a tool call was abandoned because the run's interrupt Event was set
    while the server was still working on it."""


def _interrupted(interrupt):
    return interrupt is not None and interrupt.is_set()


# how much of a local MCP server's stderr is kept (its newest bytes), and how
# many of its last lines an "exited" error quotes - enough for a traceback's
# tail, which is where the exception is.
_STDERR_KEPT = 16384
_STDERR_LINES = 20


class _StderrTail(threading.Thread):
    """drains a server's stderr pipe on its own thread (so a chatty server
    never blocks on a full pipe) and keeps the newest _STDERR_KEPT bytes: what
    the server said before it died is the only place its Python exception
    shows up."""

    def __init__(self, pipe, label):
        super().__init__(daemon=True, name=f"cai-mcp-stderr-{label}")
        self._pipe = pipe
        self._lock = threading.Lock()
        self._tail = bytearray()
        self.start()

    def run(self):
        fd = self._pipe.fileno()
        while True:
            try:
                chunk = os.read(fd, 65536)
            except OSError:
                break
            if not chunk: break
            with self._lock:
                self._tail.extend(chunk)
                del self._tail[:-_STDERR_KEPT]
        self._pipe.close()

    def text(self):
        """the last _STDERR_LINES lines the server wrote, after giving the
        reader a moment to reach the end of a just-exited server's output."""
        self.join(0.5)
        with self._lock:
            text = self._tail.decode("utf-8", errors="replace")
        lines = text.strip().splitlines()
        return "\n".join(lines[-_STDERR_LINES:])


def sandboxed_command(prefix, command, env=None, scratch=None):
    """the argv that runs `command` inside the sandbox `prefix` (an argv list
    registered with cai.sandbox, e.g. ["bwrap", "--ro-bind", "/", "/", "--bind",
    "{scratch}", "{scratch}"]):

        prefix + ["env", "NAME=value", ...] + command

    these holes are filled in the prefix's arguments: {scratch} with `scratch`
    (the agent's scratch directory - ValueError when the prefix names it and
    there is none), {cwd} with the working directory, {tokens} with the
    folder holding every agent's token (to hide it: see cai.sandbox), and {python} /
    {python_base} with the installation cai itself runs from (sys.prefix /
    sys.base_prefix - the same directory unless cai lives in a venv). a
    mcps/<name>.py server is run by that interpreter, so those are the paths
    its sandbox has to show for the server to start at all.

    a sandbox may start its command with an environment of its own, so the
    variables the tool process cannot work without do not ride on the
    inherited one: every CAI_* variable of this process and everything in
    `env` are handed over through env(1), which runs inside the sandbox -
    all but CAI_AGENT_TOKEN, a secret that must not show on a command line.
    anything else the process needs from the environment is the sandbox
    command's business."""
    argv = []
    for arg in prefix:
        if "{scratch}" in arg:
            if not scratch:
                raise ValueError("the sandbox command names {scratch}, but there is no scratch directory")
            arg = arg.replace("{scratch}", scratch)
        if "{cwd}" in arg:
            arg = arg.replace("{cwd}", os.getcwd())
        if "{tokens}" in arg:
            # it has to exist for a wrapper to mount something over it.
            AgentsRegistry.ensure_tokens_dir()
            arg = arg.replace("{tokens}", AgentsRegistry.tokens_dir())
        if "{python_base}" in arg:
            arg = arg.replace("{python_base}", sys.base_prefix)
        if "{python}" in arg:
            arg = arg.replace("{python}", sys.prefix)
        argv.append(arg)
    carried = {}
    for key, value in os.environ.items():
        if not key.startswith("CAI_"): continue
        carried[key] = value
    carried.update(env or {})
    # an agent's token is never spelled out on a command line - every user
    # of the machine can read those. it reaches a server in its environment
    # alone, which the sandbox has to let through.
    carried.pop(TOKEN_VAR, None)
    if carried:
        argv.append("env")
        for key in sorted(carried):
            argv.append(f"{key}={carried[key]}")
    argv.extend(command)
    return argv


class LocalMCPServer:
    """One MCP stdio server subprocess, spoken to over line-delimited JSON-RPC.
    The loop runs tools one at a time, so this stays single-threaded: write a
    request, read stdout lines until the matching id comes back.

    A request made with an `interrupt` Event is abandonable: the read polls
    the Event every _POLL_TICK, and when it is set the server is killed -
    its whole process tree, so a tool's own child (the fs search's rg) dies
    with it - and ToolInterrupted is raised. That is the only stop that
    reaches a sync tool mid-flight: the protocol's notifications/cancelled
    cannot unwind a thread blocked in a sleep or a subprocess wait. The
    server is respawned lazily by the next request, so the following tool
    call just works, at the price of one startup.

    The server leads its own session (start_new_session) so the tree kill
    is one killpg, and so a Ctrl-C SIGINT on cai's own terminal never
    reaches it: the loop decides when a tool stops, not the tty.

    With `sandbox` (the argv prefix cai.sandbox registered for this server)
    the command runs behind it - see sandboxed_command; `scratch` fills the
    prefix's {scratch} hole. `secret_env` is put in the process environment
    like `env`, but is never spelled out on the sandbox's command line: the
    wrapper has to let those variables through itself."""

    def __init__(self, command, label, env=None, cwd=None, sandbox=None, scratch=None,
                 secret_env=None):
        self.label = label
        self._command = command
        self._cwd = cwd
        self._env = env
        self._sandbox = sandbox
        self._scratch = scratch
        self._popen_env = None
        if env is not None or secret_env is not None:
            self._popen_env = dict(os.environ)
            self._popen_env.update(env or {})
            # in the environment alone: a sandbox is handed `env` on its
            # command line, which every user of the machine can read.
            self._popen_env.update(secret_env or {})
        self._req_id = 0
        self._buf = bytearray()   # stdout bytes read but not yet split into lines
        self._process = None
        self._stderr = None
        atexit.register(self.close)
        self._spawn()

    def _spawn(self):
        """start (or restart) the server subprocess and run the handshake. the
        request ids restart with it: the new process has never seen any."""
        self._req_id = 0
        self._buf.clear()
        command = self._command
        if self._sandbox is not None:
            # built per spawn, so a respawn carries the CAI_* variables as
            # they are now (a path grant changed since the first start).
            command = sandboxed_command(self._sandbox,
                                        command,
                                        env=self._env,
                                        scratch=self._scratch)
        self._process = subprocess.Popen(command,
                                         stdin=subprocess.PIPE,
                                         stdout=subprocess.PIPE,
                                         stderr=subprocess.PIPE,
                                         env=self._popen_env,
                                         cwd=self._cwd,
                                         start_new_session=True)
        self._stderr = _StderrTail(self._process.stderr, self.label)
        self._handshake()

    def _exited(self, method):
        """the error for a server that went away mid-request: its exit code
        and the tail of its stderr - the traceback of whatever killed it."""
        process = self._process
        code = None
        if process is not None:
            try:
                code = process.wait(timeout=1.0)
            except subprocess.TimeoutExpired:
                pass
        message = f"MCP server {self.label!r} exited during {method!r}"
        if code is not None:
            message += f" (exit code {code})"
        said = ""
        if self._stderr is not None:
            said = self._stderr.text()
        if said:
            message += f":\n{said}"
        return ConnectionError(message)

    def _ensure(self):
        """a live server to talk to: respawn one killed by an interrupt (or
        one that died on its own) before the next request."""
        if self._process is None or self._process.poll() is not None:
            log.info("MCP server %r: (re)starting", self.label)
            self._spawn()

    def _abort(self):
        """stop the server mid-request: kill its process tree and forget it,
        so _ensure respawns on the next call."""
        process = self._process
        self._process = None
        self._buf.clear()
        _kill_tree(process)

    def _handshake(self):
        params = {}
        params["protocolVersion"] = MCP_PROTOCOL_VERSION
        params["capabilities"] = {}
        params["clientInfo"] = {"name": "cai", "version": "1.0"}
        self._request("initialize", params)
        self._notify("notifications/initialized")
        log.info("MCP server %r started", self.label)

    def _write(self, message):
        self._process.stdin.write((json.dumps(message) + "\n").encode("utf-8"))
        self._process.stdin.flush()

    def _notify(self, method, params=None):
        message = {}
        message["jsonrpc"] = "2.0"
        message["method"] = method
        if params is not None:
            message["params"] = params
        self._write(message)

    def _readline(self, interrupt):
        """the next line of the server's stdout (bytes, newline stripped), ""
        at EOF. reads the pipe in chunks through select so a set interrupt is
        seen within _POLL_TICK even while the server is silent."""
        fd = self._process.stdout.fileno()
        while True:
            nl = self._buf.find(b"\n")
            if nl >= 0:
                line = bytes(self._buf[:nl])
                del self._buf[:nl + 1]
                return line
            if _interrupted(interrupt):
                raise ToolInterrupted()
            ready, _, _ = select.select([fd], [], [], _POLL_TICK)
            if fd not in ready: continue
            chunk = os.read(fd, 65536)
            if not chunk:
                if self._buf:
                    line = bytes(self._buf)
                    self._buf.clear()
                    return line
                return ""
            self._buf.extend(chunk)

    def _request(self, method, params, interrupt=None):
        """send one JSON-RPC request and return its response dict, skipping any
        interleaved notification/log line until the matching id comes back.
        with an interrupt Event, a set flag mid-wait kills the server (see the
        class note) and raises ToolInterrupted."""
        if _interrupted(interrupt):
            # already set before the request went out (the rest of a batch
            # after one call was abandoned): refuse without touching the
            # server, so no spawn-and-kill per remaining call.
            raise ToolInterrupted()
        self._ensure()
        self._req_id += 1
        req_id = self._req_id
        message = {}
        message["jsonrpc"] = "2.0"
        message["id"] = req_id
        message["method"] = method
        message["params"] = params
        try:
            self._write(message)
        except OSError:
            # the pipe is gone: the server died before it could be asked.
            raise self._exited(method) from None

        while True:
            try:
                line = self._readline(interrupt)
            except ToolInterrupted:
                log.info("MCP %r: %s %s interrupted, killing the server", self.label, method, req_id)
                self._abort()
                raise
            if line == "":
                raise self._exited(method)
            line = line.decode("utf-8", errors="replace").strip()
            if not line: continue
            try:
                response = json.loads(line)
            except json.JSONDecodeError:
                log.warning("MCP %r: ignoring non-JSON line: %r", self.label, line[:200])
                continue
            if not isinstance(response, dict): continue
            if response.get("id") != req_id: continue
            return response

    def list_tools(self):
        response = self._request("tools/list", {})
        return _tools_from_response(response)

    def call_tool(self, name, arguments, interrupt=None):
        response = self._request("tools/call", {"name": name, "arguments": arguments or {}},
                                 interrupt=interrupt)
        return _text_from_response(response)

    def close(self):
        process = self._process
        self._process = None
        _kill_tree(process)


def _signal_tree(process, signum):
    """send `signum` to the server's process group, falling back to the
    server process alone when the group cannot be signalled. False when
    nothing could be signalled at all.

    killpg is refused (EPERM) when the server runs behind a sandbox that
    changes its credentials or confines signals - a setuid launcher, a
    user namespace, a Landlock/seccomp policy cai itself runs under. the
    direct child is then the most that can be reached; often not even that."""
    try:
        os.killpg(process.pid, signum)
        return True
    except ProcessLookupError:
        return False
    except PermissionError:
        pass
    try:
        os.kill(process.pid, signum)
        return True
    except (ProcessLookupError, PermissionError):
        return False


def _close_pipe(pipe):
    if pipe is None: return
    try:
        pipe.close()
    except OSError:
        pass


def _exits_within(process, seconds):
    try:
        process.wait(timeout=seconds)
    except subprocess.TimeoutExpired:
        return False
    return True


def _kill_tree(process):
    """end a server and everything it spawned (it leads its own session, so
    one killpg covers the tree): SIGTERM, a short grace, then SIGKILL. a
    None or already-exited process is a no-op.

    never raises and never waits forever: a server cai is not permitted to
    signal (see _signal_tree) is asked to leave the only way left - its
    stdin is closed, which a stdio MCP server reads as the end of the
    session - and one that outlives even that is logged and left behind."""
    if process is None: return
    if process.poll() is not None: return
    # EOF on stdin first: it needs no permission, and it is what lets a
    # sandbox launcher that cannot be signalled wind its command down.
    _close_pipe(process.stdin)
    signalled = _signal_tree(process, signal.SIGTERM)
    if _exits_within(process, 1.0): return
    if _signal_tree(process, signal.SIGKILL):
        signalled = True
    if _exits_within(process, 2.0): return
    if signalled:
        log.warning("MCP server pid %s did not exit after SIGKILL", process.pid)
    else:
        log.warning("MCP server pid %s could not be signalled (no permission) "
                    "and did not exit on stdin EOF; leaving it running", process.pid)


class RemoteMCPServer:
    """One remote MCP server reached over Streamable HTTP - the remote
    counterpart to LocalMCPServer, same list_tools / call_tool / close surface.
    Each JSON-RPC request is one POST to the server URL; the reply is either a
    JSON body or an SSE stream, from which the response matching the request id
    is read (any notifications ahead of it are skipped). A session id handed back
    on initialize (the Mcp-Session-Id header) is echoed on later requests. One
    request/response at a time, matching the loop - no retries or timeouts."""

    def __init__(self, url, label, headers=None, ssl_verify=True):
        self.label = label
        self._url = url
        self._req_id = 0
        self._session_id = None
        self._ssl_verify = ssl_verify
        self._headers = {}
        if headers is not None:
            self._headers = dict(headers)
        if not ssl_verify:
            urllib3.disable_warnings(urllib3.exceptions.InsecureRequestWarning)
        self._handshake()

    def _handshake(self):
        params = {}
        params["protocolVersion"] = MCP_PROTOCOL_VERSION
        params["capabilities"] = {}
        params["clientInfo"] = {"name": "cai", "version": "1.0"}
        self._request("initialize", params)
        self._notify("notifications/initialized")
        log.info("MCP server %r started", self.label)

    def _post(self, message, expect_reply):
        headers = dict(self._headers)
        headers["Content-Type"] = "application/json"
        headers["Accept"] = "application/json, text/event-stream"
        if self._session_id is not None:
            headers["Mcp-Session-Id"] = self._session_id
        response = requests.post(self._url, json=message, headers=headers, stream=expect_reply,
                                 verify=self._ssl_verify)
        session_id = response.headers.get("Mcp-Session-Id")
        if session_id:
            self._session_id = session_id
        return response

    def _notify(self, method, params=None):
        message = {}
        message["jsonrpc"] = "2.0"
        message["method"] = method
        if params is not None:
            message["params"] = params
        self._post(message, False)

    def _request(self, method, params, interrupt=None):
        self._req_id += 1
        req_id = self._req_id
        message = {}
        message["jsonrpc"] = "2.0"
        message["id"] = req_id
        message["method"] = method
        message["params"] = params
        if interrupt is None:
            return self._read_reply(self._post(message, True), req_id)

        # abandonable: the blocking POST + reply read run on a pump thread and
        # this side polls the interrupt (cai.api's pattern). an abandoned pump
        # finishes on its own and its reply is dropped; the server is told to
        # stop with notifications/cancelled - a remote process is not ours to
        # kill, unlike a stdio server's.
        outcome = {}

        def pump():
            try:
                outcome["reply"] = self._read_reply(self._post(message, True), req_id)
            except BaseException as e:
                outcome["error"] = e

        thread = threading.Thread(target=pump, daemon=True, name=f"cai-mcp-{self.label}")
        thread.start()
        while thread.is_alive():
            thread.join(_POLL_TICK)
            if thread.is_alive() and _interrupted(interrupt):
                log.info("MCP %r: %s %s interrupted, cancelling", self.label, method, req_id)
                try:
                    self._notify("notifications/cancelled",
                                 {"requestId": req_id, "reason": "interrupted by user"})
                except Exception:
                    pass
                raise ToolInterrupted()
        if "error" in outcome:
            raise outcome["error"]
        return outcome["reply"]

    def _read_reply(self, response, req_id):
        """the JSON-RPC response dict matching req_id, from either a JSON body or
        an SSE stream of `data:` lines (notifications before it are skipped)."""
        content_type = response.headers.get("Content-Type", "")
        if "text/event-stream" not in content_type:
            return response.json()
        for raw in response.iter_lines():
            if not raw: continue
            line = raw.decode("utf-8").strip()
            if not line.startswith("data:"): continue
            payload = line[len("data:"):].strip()
            if not payload: continue
            try:
                message = json.loads(payload)
            except json.JSONDecodeError:
                continue
            if not isinstance(message, dict): continue
            if message.get("id") != req_id: continue
            return message
        raise ConnectionError(f"MCP server {self.label!r} closed the stream during request {req_id}")

    def list_tools(self):
        response = self._request("tools/list", {})
        return _tools_from_response(response)

    def call_tool(self, name, arguments, interrupt=None):
        response = self._request("tools/call", {"name": name, "arguments": arguments or {}},
                                 interrupt=interrupt)
        return _text_from_response(response)

    def close(self):
        pass


def _tools_from_response(response):
    """the tool definitions out of a tools/list response (the shared shape both
    a local and a remote server return)."""
    return response.get("result", {}).get("tools", [])


def _text_from_response(response):
    """the joined text blocks out of a tools/call response, or an Error: line
    when the server reported one."""
    if response.get("error") is not None:
        return f"Error: {response['error']}"
    blocks = response.get("result", {}).get("content", [])
    texts = []
    for block in blocks:
        if block.get("type") != "text": continue
        if block.get("text") is None: continue
        texts.append(block["text"])
    return "\n".join(texts)


_PY_TO_JSON_TYPE = {
    str: "string",
    int: "integer",
    float: "number",
    bool: "boolean",
    list: "array",
    dict: "object",
}


def _function_tool_name(fn):
    """the exposed name of a function tool: the '<extension>__<name>' stamped on
    it by Environment.register_tool, or the bare __name__ for a callable that was
    never registered on an env (a direct tools= callable, user/SDK tool)."""
    return getattr(fn, "_cai_tool_name", fn.__name__)


def server_from_spec(name, spec, extra_env=None, secret_env=None, sandbox=None, scratch=None):
    """build a live MCP server connection from a declared spec - a
    RemoteMCPServer for a url spec, a LocalMCPServer for a command one.
    extra_env (the registry's CAI_SCRATCH/CAI_AGENT injection) is merged under a command
    spec's own env - a declared variable wins; a url server has no process to
    inject into, so it is ignored there, and so are secret_env (what goes in
    the process environment only - see LocalMCPServer), sandbox (the
    cai.sandbox prefix a command server runs behind) and scratch (its
    {scratch} hole)."""
    if "url" in spec:
        return RemoteMCPServer(spec["url"], name,
                               headers=spec.get("headers"),
                               ssl_verify=spec.get("ssl_verify", True))
    env = spec.get("env")
    if extra_env is not None:
        merged = dict(extra_env)
        merged.update(env or {})
        env = merged
    return LocalMCPServer(spec["command"],
                          name,
                          env=env,
                          secret_env=secret_env,
                          cwd=spec.get("cwd"),
                          sandbox=sandbox,
                          scratch=scratch)


def schema_from_function(fn):
    """build an OpenAI tool schema from a Python callable. param types come from
    annotations (unannotated default to string; unsupported types raise
    TypeError); the description is the first line of the docstring. a wrap
    tool's first parameter receives the injected target call, so it is left out
    of the schema the model sees."""
    sig = inspect.signature(fn)
    try:
        hints = typing.get_type_hints(fn)
    except Exception:
        hints = {}

    params = list(sig.parameters.items())
    if getattr(fn, "_cai_wrap_target", None) is not None:
        params = params[1:]

    properties = {}
    required = []
    for pname, param in params:
        ann = hints.get(pname, param.annotation)
        item_type = None
        if ann is inspect.Parameter.empty:
            json_type = "string"
        elif ann in _PY_TO_JSON_TYPE:
            json_type = _PY_TO_JSON_TYPE[ann]
        else:
            # generic aliases like list[str]: read the origin, carry the element
            # type into the array schema when it is a known type.
            origin = getattr(ann, "__origin__", None)
            if origin not in _PY_TO_JSON_TYPE:
                raise TypeError(f"unsupported annotation {ann!r} on parameter "
                                f"{pname!r} of {fn.__name__}")
            json_type = _PY_TO_JSON_TYPE[origin]
            args = getattr(ann, "__args__", None) or ()
            if args and args[0] in _PY_TO_JSON_TYPE:
                item_type = _PY_TO_JSON_TYPE[args[0]]

        prop = {}
        prop["type"] = json_type
        if item_type is not None:
            prop["items"] = {"type": item_type}
        properties[pname] = prop
        if param.default is inspect.Parameter.empty:
            required.append(pname)

    description = ""
    doc = (fn.__doc__ or "").strip()
    if doc:
        description = doc.splitlines()[0]

    parameters = {}
    parameters["type"] = "object"
    parameters["properties"] = properties
    parameters["required"] = required

    function = {}
    function["name"] = _function_tool_name(fn)
    function["description"] = description
    function["parameters"] = parameters

    schema = {}
    schema["type"] = "function"
    schema["function"] = function
    return schema


def _mcp_tool_schema(exposed, tool):
    """OpenAI schema for one MCP tool definition, exposed under `exposed`."""
    function = {}
    function["name"] = exposed
    function["description"] = tool.get("description") or ""
    function["parameters"] = tool.get("inputSchema") or {"type": "object", "properties": {}}
    return {"type": "function", "function": function}


def _signature_line(schema):
    """a one-line call signature from a tool's OpenAI schema, e.g.
    `fs__create_file(file_path, content, encoding=...)` - required params bare,
    optional ones marked `=...`."""
    function = schema["function"]
    params = function.get("parameters") or {}
    properties = params.get("properties") or {}
    required = params.get("required") or []
    parts = []
    for pname in properties:
        if pname in required:
            parts.append(pname)
        else:
            parts.append(pname + "=...")
    return function["name"] + "(" + ", ".join(parts) + ")"


class ToolsRegistry:
    """The tools an Agent/Run can reach: in-process Python functions and MCP
    server tools, in one dispatch table.

    Registering a tool and selecting it are separate: register() makes a tool
    known (and dispatchable), select() marks it active. `tools` - what the model
    sees - is the selected subset; `dispatch` runs any registered tool. So a tool
    can be available without being offered to the model (e.g. the sub-agent tools
    an Agent always registers but only sends once a skill or the user selects).
    dispatch itself is the programmatic API and does not check selection -
    dispatch_selected is the model-facing variant that refuses unselected names
    (the Agent run loop and the python tool's tool_call() both route through
    it), so a model naming an unselected tool is refused even though the
    registration would run it.

    A bare tool name resolves against the registry's Environment - the function
    tools registered there via cai.tool: an Agent can select such a tool by
    name, since its callable is recoverable from the env's catalogue.

    An MCP tool referenced by name ('<mcp_name>__<tool_name>') is lazy: the
    server - declared on the env via cai.mcp_server, or the file <mcp_name>.py
    under one of the env's mcp dirs - is spawned on first use, when its schema
    is read for the model or when the tool is called, not before."""

    def __init__(self, env=None, agent=None):
        self.env = env or Environment.default()
        # agent: the Agent this registry serves, or None for a bare registry
        # (tests, tooling). duck-typed - only two attributes are read, and
        # both lazily, at spawn/dispatch rather than here, so a scratch dir is
        # still only created when a tool asks and a name change on load/clone
        # is seen:
        #   agent.scratch() - the session scratch directory, handed to every
        #     local MCP spawn as CAI_SCRATCH and to in-process tools through
        #     cai.scratch_dir(), so tools share one place to exchange
        #     binary/bulky intermediates as files.
        #   agent.name - the name its socket is registered under
        #     (AgentsRegistry.sock_path), handed to every local MCP spawn as
        #     CAI_AGENT so a server can steer or ask the agent that spawned it.
        # None: no injection, no scratch.
        self.agent = agent
        self._functions = {}     # name -> callable
        self._dispatch = {}      # exposed_name -> tagged entry
        self._schemas = {}       # exposed_name -> schema (eager, or resolved lazily)
        self._order = []         # exposed names, registration order
        self._selected = []      # exposed names that are active (sent to the model)
        # mcp_name -> LocalMCPServer/RemoteMCPServer: both the connected-once
        # cache and the set of servers to close.
        self._mcp_servers = {}

    def report_error(self, message):
        """log an error that was recovered from and keep it on the env for a
        front end to show (see Environment.report_error)."""
        self.env.report_error(message)

    @classmethod
    def for_tools(cls, tools, env=None):
        """build a registry from a mixed list, registering and selecting each: a
        callable becomes a Python function tool; a string is an MCP tool
        reference '<mcp>__<tool>'."""
        registry = cls(env)
        if not tools:
            return registry
        for item in tools:
            registry.select(item)
        return registry

    def register_function(self, fn):
        """expose a Python callable as a tool. its schema is derived from the
        signature + docstring, and a call runs it in-process. the tool name is
        the function's exposed name (namespaced '<extension>__<name>' for an
        extension tool, else its __name__); a duplicate name raises ValueError.

        a wrap tool (cai.wrap) also registers its target - dispatchable but
        unselected, so the model sees the wrapper and not the tool it builds
        on. a target that cannot be registered (its bundle not installed, its
        server failing) unregisters the wrapper again, logged and skipped like
        a failed MCP tool."""
        name = _function_tool_name(fn)
        self._is_name_free(name)
        target = getattr(fn, "_cai_wrap_target", None)
        if target == name:
            self.report_error(f"wrap tool {name!r} wraps itself; skipped")
            return
        self._functions[name] = fn
        self._dispatch[name] = ("function", name)
        self._schemas[name] = schema_from_function(fn)
        self._order.append(name)
        if target is None: return
        reason = "not available"
        try:
            self.register(target)
        except Exception as e:
            log.exception("wrap tool %r: registering target %r failed", name, target)
            reason = f"failed to register: {e}"
        if self.has(target): return
        self.report_error(f"wrap tool {name!r}: target {target!r} {reason}; skipped")
        self.remove(name)

    def register_mcp_tool(self, name):
        """register an MCP tool reference '<mcp_name>__<tool_name>'. the server
        file <mcp_name>.py under an extension's mcps/ dir is loaded into this registry now -
        lazily, in the sense that only referenced servers load, once each - so
        the dispatcher has a live connection to use. a load failure or unknown
        tool is logged and the tool is skipped."""
        if "__" not in name:
            raise ValueError(f"MCP tool {name!r} must be '<mcp_name>__<tool_name>'")
        self._is_name_free(name)
        mcp_name, tool_name = name.split("__", 1)
        try:
            server = self._load_server(mcp_name)
            schema = self._find_tool_schema(server, tool_name, name)
        except Exception as e:
            self.report_error(f"failed loading MCP tool {name!r}: {e}")
            return
        if schema is None:
            self.report_error(f"MCP server {mcp_name!r} exposes no tool {tool_name!r}")
            return
        self._dispatch[name] = ("mcp", mcp_name, tool_name)
        self._schemas[name] = schema
        self._order.append(name)

    def _find_tool_schema(self, server, tool_name, exposed):
        for tool in server.list_tools():
            if tool["name"] != tool_name: continue
            return _mcp_tool_schema(exposed, tool)
        return None

    def register(self, tool, override=False):
        """make one tool known (dispatchable) without selecting it. `tool` may be
        a callable (a function tool), the name of a function tool registered on
        the env via cai.tool, or an MCP tool reference '<mcp>__<tool>'.
        a tool already registered is left as-is, unless override=True, which
        replaces the existing registration with this tool - e.g. to bind an
        inherited tool name to this agent's own tool. like any fresh
        registration, the replacement is left unselected."""
        name = _function_tool_name(tool) if callable(tool) else tool
        if self.has(name):
            if not override: return
            self.remove(name)
        if callable(tool):
            self.register_function(tool)
            return
        fn = self.env.function_tool(tool)
        if fn is not None:
            self.register_function(fn)
            return
        self.register_mcp_tool(tool)

    def select(self, tool, auto_register=True):
        """mark `tool` active (sent to the model). `tool` may be a callable or an
        MCP-ref name.

        with auto_register=True (default) the tool is registered first if it isn't
        known yet (a malformed name raises, from register; an MCP name whose
        server fails to load registers nothing and so selects nothing). with
        auto_register=False the tool must already be registered - an unknown tool
        is left unselected, so registering and selecting stay fully separate."""
        if auto_register:
            self.register(tool)
        name = _function_tool_name(tool) if callable(tool) else tool
        if not self.has(name): return
        if name in self._selected: return
        self._selected.append(name)

    def deselect(self, name):
        """make a tool inactive (no longer sent to the model). it stays
        registered, so it can be selected again. unknown/unselected names are
        ignored."""
        if name not in self._selected: return
        self._selected.remove(name)

    def remove(self, name):
        """fully unregister a tool by its exposed name (and deselect it); unknown
        names are ignored. an MCP server connection stays cached (closed with the
        registry), since other tools may still use it."""
        self.deselect(name)
        if name not in self._dispatch: return
        del self._dispatch[name]
        self._schemas.pop(name, None)
        self._functions.pop(name, None)
        self._order.remove(name)

    def has(self, name):
        """True if a tool with this exposed name is registered (selected or not)."""
        return name in self._dispatch

    def names(self):
        """exposed names of every registered tool, selected or not, in
        registration order."""
        return list(self._order)

    def selected(self):
        """exposed names of the active tools (the subset sent to the model), in
        selection order."""
        return list(self._selected)

    def get(self, name):
        """the original tool behind `name`, for re-registering it elsewhere (a
        clone carrying its source's tool over): the callable for a function tool,
        or the '<mcp>__<tool>' name string for an MCP tool. None if unknown."""
        entry = self._dispatch.get(name)
        if entry is None:
            return None
        if entry[0] == "function":
            return self._functions[name]
        return name

    def process_of(self, name):
        """the tool process behind the registered tool `name`: an MCP
        server's name, "python" for the python tool, or None for a function
        tool, which runs in cai's own process."""
        entry = self._dispatch.get(name)
        if entry is None:
            return None
        if entry[0] == "mcp":
            return entry[1]
        fn = self._functions.get(name)
        return getattr(fn, "_cai_tool_process", None)

    def _is_name_free(self, name):
        if name in self._dispatch:
            raise ValueError(f"tool name collision: {name!r}")

    @property
    def tools(self):
        """OpenAI-format schemas of the selected tools, in selection order, or
        None when none are selected so call_llm omits the tools field entirely.
        only selected tools are offered to the model; registered-but-unselected
        ones stay dispatchable but hidden."""
        if not self._selected:
            return None
        schemas = []
        for exposed in self._selected:
            schemas.append(self._schemas[exposed])
        return schemas

    def signatures(self):
        """one-line call signatures of the selected tools, newline-joined - what a
        skill prompt's `{{tools}}` slot is filled with, so the model sees the
        concrete tools it can drive by name, not an abstraction. a tool whose
        function opts out with `_cai_hide_from_tool_list` (the python tool, which
        can't call itself) is skipped; MCP tools have no function object and are
        always listed."""
        lines = []
        for name in self._selected:
            fn = self._functions.get(name)
            if getattr(fn, "_cai_hide_from_tool_list", False): continue
            schema = self._schemas.get(name)
            if schema is None: continue
            lines.append(_signature_line(schema))
        return "\n".join(lines)

    def dispatch(self, name, arguments):
        """run one tool by its exposed name. matches call_llm's tools_dispatch
        contract: always returns a string, never raises."""
        entry = self._dispatch.get(name)
        if entry is None:
            return f"Error: unknown tool '{name}'"
        if entry[0] == "function":
            return self._call_function(entry[1], arguments)
        _kind, mcp_name, tool_name = entry
        try:
            server = self._load_server(mcp_name)
            return server.call_tool(tool_name, arguments, interrupt=self._interrupt())
        except ToolInterrupted:
            return f"Error: tool '{name}' interrupted by user"
        except Exception as e:
            log.exception("tool %s failed", name)
            return f"Error: tool '{name}' failed: {e}"

    def _interrupt(self):
        """the run's interrupt Event, off the agent this registry serves - None
        for a registry with no agent (or a stub without one), meaning a tool
        call cannot be abandoned."""
        return getattr(self.agent, "interrupt", None)

    def dispatch_selected(self, name, arguments):
        """run one tool by its exposed name, refusing any that isn't selected -
        the model-facing dispatcher. registered-but-unselected tools (wrap
        targets, deselected tools, the always-registered sub-agent tools) stay
        reachable through dispatch programmatically, but a model that names one
        gets the same error as for a tool that doesn't exist. checks selection
        per call, so tools a skill selects mid-run become callable
        immediately."""
        if name not in self._selected:
            return f"Error: unknown tool '{name}'"
        return self.dispatch(name, arguments)

    def _load_server(self, mcp_name):
        """the live server for mcp_name, connected once and cached in this
        registry. a server declared on the env via cai.mcp_server wins; otherwise
        its source file is resolved from the env's mcp dirs (the extension dirs
        first, then the builtins) and spawned as a stdio subprocess - behind
        the sandbox cai.sandbox registered for it, when there is one."""
        server = self._mcp_servers.get(mcp_name)
        if server is not None:
            return server
        extra_env = self._spawn_env()
        secret_env = self._spawn_secrets()
        sandbox = self.env.sandbox_for(mcp_name)
        scratch = None
        if extra_env is not None:
            scratch = extra_env.get("CAI_SCRATCH")
        spec = self.env.server_spec(mcp_name)
        if spec is not None:
            server = server_from_spec(mcp_name,
                                      spec,
                                      extra_env=extra_env,
                                      secret_env=secret_env,
                                      sandbox=sandbox,
                                      scratch=scratch)
        else:
            path = _mcp_server_path(mcp_name, self.env.mcp_dirs())
            if path is None:
                raise FileNotFoundError(
                    f"no MCP server {mcp_name!r} declared, or in any extension mcps dir or builtins")
            server = LocalMCPServer([sys.executable, path],
                                    mcp_name,
                                    env=extra_env,
                                    secret_env=secret_env,
                                    sandbox=sandbox,
                                    scratch=scratch)
        self._mcp_servers[mcp_name] = server
        return server

    def _spawn_env(self):
        """the env injected into every local MCP spawn: the agent's scratch
        directory as CAI_SCRATCH and its name as CAI_AGENT, each only when
        set; None for a bare registry or when neither is. the agent's token
        travels apart: see _spawn_secrets."""
        if self.agent is None:
            return None
        env = {}
        path = self.agent.scratch()
        if path:
            env["CAI_SCRATCH"] = path
        name = self.agent.name
        if name:
            env["CAI_AGENT"] = name
        if not env:
            return None
        return env

    def _spawn_secrets(self):
        """what a local MCP spawn gets in its environment and nowhere else -
        never on the command line a sandbox is handed the rest on (see
        sandboxed_command): the token of this registry's agent as
        CAI_AGENT_TOKEN, so the server can reach the agent that spawned it
        without reading the tokens folder, which holds every agent's. None for
        a bare registry or a nameless agent."""
        if self.agent is None:
            return None
        if not self.agent.name:
            return None
        secrets = {}
        secrets[TOKEN_VAR] = self.agent.access_token()
        return secrets

    def _call_function(self, name, arguments):
        fn = self._functions[name]
        target = getattr(fn, "_cai_wrap_target", None)
        args = [] # a wrap tool's injected first argument: its target's dispatch
        if target is not None:
            def call(**kwargs):
                return self.dispatch(target, kwargs)
            args.append(call)
        # bracket the call with the agent and its scratch provider, so
        # in-process tool code reaches them through cai.current_agent() /
        # cai.scratch_dir() the same way a spawned server reaches
        # CAI_AGENT / CAI_SCRATCH.
        agent_token = None
        scratch_token = None
        if self.agent is not None:
            agent_token = set_agent(self.agent)
            scratch_token = paths._scratch_provider.set(self.agent.scratch)
        try:
            if arguments:
                result = fn(*args, **arguments)
            else:
                result = fn(*args)
        except Exception as e:
            log.exception("tool %s raised", name)
            return f"Error: tool '{name}' raised: {e}"
        finally:
            if scratch_token is not None:
                paths._scratch_provider.reset(scratch_token)
            if agent_token is not None:
                reset_agent(agent_token)
        if result is None:
            return ""
        return str(result)

    def close(self):
        for server in self._mcp_servers.values():
            try:
                server.close()
            except Exception:
                log.exception("closing MCP server %r failed", server.label)

    def restart_servers(self):
        """drop every connected MCP server so the next dispatch spawns it
        afresh from the current os.environ - how a runtime change to the
        CAI_ALLOWED_PATHS / CAI_DISALLOWED_PATHS policy reaches a long-lived
        server that snapshotted its env at spawn. selections are untouched."""
        self.close()
        self._mcp_servers = {}


def _mcp_server_path(mcp_name, dirs):
    """resolve <mcp_name>.py to a source file, searching `dirs` in order (the
    env's mcp dirs: extensions first, then the bundled builtins). None when no
    dir has it."""
    filename = mcp_name + ".py"
    for directory in dirs:
        path = os.path.join(directory, filename)
        if os.path.exists(path):
            return path
    return None


def tool(fn):
    """decorator: register a function tool on the current Environment, e.g.

        @cai.tool
        def add(a: int, b: int) -> int:
            \"\"\"Add two numbers.\"\"\"
            return a + b

    the tool's name is the function's __name__ (namespaced
    '<extension>__<name>' when an extension is being loaded); its schema comes
    from the signature and the first docstring line (see schema_from_function).
    it lands on the env being load()ed - else the process default - so once
    Environment.load() imports the extensions every agent on that env can select
    it by name. see Environment / ToolsRegistry."""
    Environment.target().register_tool(fn)
    return fn


def wrap(target):
    """decorator: register a function tool that wraps another tool, e.g.

        @cai.wrap("fs__read_file")
        def read_note(call, id: str):
            \"\"\"Read a note from cai's memory vault.\"\"\"
            return call(file_path=f"~/.config/cai/notes/{id}.md")

    `target` names any registered tool - a function tool, an MCP tool
    ('<mcp>__<tool>'), or another wrapper. the wrapper is a normal function
    tool in every respect (namespaced, schema from its own signature +
    docstring), except its first parameter receives the target at dispatch
    time - a callable taking the target's kwargs and returning its text result
    (an 'Error: ...' string on failure, never an exception) - and is hidden
    from the model's schema. selecting the wrapper registers the target too,
    dispatchable but unselected. see ToolsRegistry.register_function.

    before_tool_call hooks fire on the tool the model calls - the wrapper -
    not on the inner call, so wrapping a gated tool creates an ungated path:
    ship a gate for the wrapper if its target had one."""
    if not isinstance(target, str):
        raise TypeError(f"cai.wrap: target must be a tool name string, got {target!r}")

    def decorator(fn):
        sig = inspect.signature(fn)
        if not sig.parameters:
            raise TypeError(f"wrap tool {fn.__name__!r} needs a first parameter "
                            f"to receive the target call")
        fn._cai_wrap_target = target
        Environment.target().register_tool(fn)
        return fn
    return decorator


def mcp_server(name, command=None, url=None, env=None, headers=None, cwd=None, ssl_verify=True):
    """declare an MCP server from init.py, the programmatic counterpart to
    dropping a <name>.py into ~/.config/cai/mcps/. give exactly one of:

        cai.mcp_server("github",
                       command=["npx", "-y", "@modelcontextprotocol/server-github"],
                       env={"GITHUB_TOKEN": "..."})        # local stdio server

        cai.mcp_server("linear",
                       url="https://mcp.linear.app/mcp",
                       headers={"Authorization": "Bearer ..."})   # remote server

    a url server verifies the TLS certificate by default; pass ssl_verify=False
    to skip verification (self-signed or otherwise problematic certificates).

    it lands on the env being load()ed - else the process default. its tools
    surface namespaced '<name>__<tool>'; callers still list them in tools=[...]
    to expose them for a run. see Environment / ToolsRegistry."""
    Environment.target().register_server(name,
                                         command=command,
                                         url=url,
                                         env=env,
                                         headers=headers,
                                         cwd=cwd,
                                         ssl_verify=ssl_verify)


def sandbox(name, command):
    """run a tool process inside a sandbox, from init.py:

        # the python tool: everything read-only, scratch writable, the
        # agents' tokens hidden, other processes out of sight
        cai.sandbox("python", ["bwrap", "--ro-bind", "/", "/", "--bind", "{scratch}", "{scratch}",
                               "--tmpfs", "{tokens}", "--unshare-pid", "--proc", "/proc"])
        cai.sandbox("github", ["firejail", "--profile=tools"])              # one MCP server
        cai.sandbox("*", ["bwrap", "--ro-bind", "/", "/", "--unshare-net"])  # every other one
        cai.sandbox("fs", None)                                             # this one: none

    `name` is "python" for the python tool, the name of a local MCP server
    (a mcps/<name>.py file or a cai.mcp_server command), or "*" for every
    tool process without a registration of its own. `command` is an argv
    list; the process's own command is appended to it, so any wrapper that
    takes a command to run works. None means no sandbox.

    {scratch} and {cwd} in an argument are replaced with the agent's scratch
    directory and the working directory; {tokens} with the folder holding the
    token of every served agent (~/.config/cai/tokens) - a process that can
    read it can drive all of them, its own included, so a sandbox meant to
    confine a tool mounts something empty over it, and keeps the tool from
    reading other processes' environment (/proc), where a local MCP server
    carries its agent's token; {python} and {python_base} with the
    python installation cai runs from (sys.prefix and sys.base_prefix - one
    directory unless cai is in a venv), which a mcps/<name>.py server needs
    to see because cai's interpreter is what runs it. cai passes its own CAI_* variables
    (and a declared server's env=) to the process through env(1), whatever
    the wrapper does with the environment - see sandboxed_command. the one
    it does not pass that way is CAI_AGENT_TOKEN, the secret an MCP server
    reaches its agent with: it is in the environment the wrapper inherits,
    and a wrapper that clears the environment has to keep that key (never by
    restating its value on the command line) or the server cannot reach its
    agent.

    what the process can then read, write and reach is what the wrapper
    allows; cai does not look inside it. a sandbox covers a process: function
    tools (cai.tool) run in cai itself and remote MCP servers (url=) run
    elsewhere, so neither can have one.

    any name is taken here, since the server it names may be declared later;
    one that turns out to cover nothing - a misspelling, a function tool, a
    remote server - is refused once all is registered, at the end of
    Environment.load() and by each new Agent (Environment.check_sandboxes).

    it lands on the env being load()ed - else the process default; a later
    registration of the same name wins. see Environment.sandbox_for."""
    Environment.target().register_sandbox(name, command)
