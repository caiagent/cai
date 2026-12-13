"""Tests for access to a served agent: the token its socket takes, the tokens
folder beside the agents folder, the registry root (CAI_REGISTRY) and the
private registry a cai falls back to when the common one cannot be used.

The agents here are real ones served on real unix sockets, in a registry in a
tmp dir; the MCP tests spawn a minimal stdio server written here."""
import json
import os
import socket
import stat
import subprocess
import sys
import threading
import time

import pytest

import cai
from cai import agents_registry, cli, paths, pytool, tail
from cai.agent import Agent
from cai.agents_registry import AgentsRegistry, TOKEN_VAR
from cai.channel import connect
from cai.environment import Environment
from cai.tools import sandboxed_command
from cai.tui.pickers import _open_agents
from cai.wire import Wire
from cai.wired_agent import UnixWiredAgent


class FakeApi:
    def chat(self, messages, model, **kwargs):
        def gen():
            yield ("ok", None, None, {})
        return gen()


@pytest.fixture
def registry(tmp_path, monkeypatch):
    """the registry root in a tmp dir."""
    root = tmp_path / "reg"
    monkeypatch.setenv("CAI_REGISTRY", str(root))
    return root


@pytest.fixture
def serve():
    """serve(name) -> server: an agent served in the registry."""
    servers = []

    def _serve(name, path=None):
        agent = Agent(name=name, model="m", api=FakeApi(), env=Environment())
        server = UnixWiredAgent(agent, path)
        threading.Thread(target=server.serve, daemon=True).start()
        servers.append(server)
        return server

    yield _serve
    for server in servers:
        server.close()
        server.agent.close()


def _info(channel):
    ok, value, _error = Wire(channel).control("get_info")
    assert ok
    return value


def _closed(channel, timeout=5.0):
    """whether the other end closes `channel` within timeout."""
    channel.settimeout(timeout)
    try:
        return channel.recv(16) == b""
    except socket.timeout:
        return False
    except OSError:
        return True


# --------------------------------------------------------------------------
# the token and its folder
# --------------------------------------------------------------------------

def test_a_served_agent_files_its_token_beside_the_agents_folder(registry, serve):
    server = serve("worker")
    assert server.path == str(registry / "agents" / "worker.sock")
    token_file = registry / "tokens" / "worker"
    assert token_file.read_text().strip() == server.token
    assert server.token == server.agent.access_token()
    assert stat.S_IMODE(os.stat(token_file).st_mode) == 0o600
    assert stat.S_IMODE(os.stat(registry / "tokens").st_mode) == 0o700


def test_the_token_is_gone_when_the_agent_stops_being_served(registry, serve):
    server = serve("worker")
    server.close()
    assert not (registry / "tokens" / "worker").exists()
    assert not (registry / "agents" / "worker.sock").exists()


def test_reaping_a_stale_socket_takes_its_token_along(registry):
    AgentsRegistry.ensure_dir()
    AgentsRegistry.write_token("dead", "old")
    leftover = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    leftover.bind(AgentsRegistry.sock_path("dead"))
    leftover.close()
    with pytest.raises(ConnectionRefusedError):
        AgentsRegistry.connect("dead")
    assert not (registry / "agents" / "dead.sock").exists()
    assert not (registry / "tokens" / "dead").exists()


def test_two_agents_have_tokens_of_their_own(registry, serve):
    assert serve("one").token != serve("two").token


def test_a_token_never_shows_in_what_the_agent_tells_its_clients(registry, serve):
    server = serve("worker")
    channel = AgentsRegistry.connect("worker")
    try:
        assert server.token not in json.dumps(_info(channel))
    finally:
        channel.close()


# --------------------------------------------------------------------------
# the handshake
# --------------------------------------------------------------------------

def test_the_right_token_is_let_in(registry, serve):
    serve("worker")
    channel = AgentsRegistry.connect("worker")
    try:
        assert _info(channel)["name"] == "worker"
    finally:
        channel.close()


def test_a_wrong_token_is_refused(registry, serve):
    serve("worker")
    (registry / "tokens" / "worker").write_text("not-the-token\n")
    with pytest.raises(PermissionError, match="no access to the agent 'worker'"):
        AgentsRegistry.connect("worker")


def test_no_token_is_refused(registry, serve):
    serve("worker")
    os.unlink(registry / "tokens" / "worker")
    with pytest.raises(PermissionError, match="no access to the agent 'worker'"):
        AgentsRegistry.connect("worker")


def test_a_client_that_presents_nothing_valid_is_closed_on(registry, serve):
    serve("worker")
    bare = connect(AgentsRegistry.sock_path("worker"))
    try:
        # what a client of the wire protocol would send first, token-less.
        bare.sendall(b'{"type": "control", "op": "get_info"}\n')
        assert _closed(bare)
    finally:
        bare.close()


def test_a_client_that_stays_silent_is_dropped(registry, serve, monkeypatch):
    monkeypatch.setattr(agents_registry, "_HANDSHAKE_TIMEOUT", 0.2)
    serve("worker")
    bare = connect(AgentsRegistry.sock_path("worker"))
    try:
        assert _closed(bare)
    finally:
        bare.close()


def test_an_overlong_token_is_refused(registry, serve):
    serve("worker")
    bare = connect(AgentsRegistry.sock_path("worker"))
    try:
        try:
            bare.sendall(b"x" * 4096)
        except OSError:
            pass
        assert _closed(bare)
    finally:
        bare.close()


def test_a_refused_client_does_not_disturb_one_that_is_in(registry, serve, monkeypatch):
    monkeypatch.setattr(agents_registry, "_HANDSHAKE_TIMEOUT", 0.2)
    serve("worker")
    inside = AgentsRegistry.connect("worker")
    silent = connect(AgentsRegistry.sock_path("worker"))
    try:
        # while the silent one is still being waited on, and after.
        assert _info(inside)["name"] == "worker"
        assert _closed(silent)
        assert _info(inside)["name"] == "worker"
    finally:
        inside.close()
        silent.close()


def test_a_private_socket_takes_no_token(registry, serve, tmp_path):
    path = str(tmp_path / "private.sock")
    server = serve("worker", path)
    assert server.token is None
    assert not (registry / "tokens").exists()
    channel = AgentsRegistry.connect_path(path)
    try:
        assert _info(channel)["name"] == "worker"
    finally:
        channel.close()


def test_connect_path_presents_the_token_for_a_registry_socket(registry, serve):
    server = serve("worker")
    assert AgentsRegistry.name_of(server.path) == "worker"
    assert AgentsRegistry.name_of("/elsewhere/worker.sock") is None
    channel = AgentsRegistry.connect_path(server.path)
    try:
        assert _info(channel)["name"] == "worker"
    finally:
        channel.close()


# --------------------------------------------------------------------------
# locked: alive, and out of reach
# --------------------------------------------------------------------------

def test_an_agent_without_a_readable_token_is_alive_and_locked(registry, serve):
    serve("open")
    serve("shut")
    os.unlink(registry / "tokens" / "shut")
    assert AgentsRegistry.alive("shut")
    assert AgentsRegistry.locked("shut")
    assert not AgentsRegistry.locked("open")
    assert not AgentsRegistry.locked("ghost")
    assert not AgentsRegistry.alive("ghost")
    assert AgentsRegistry.list_names() == ["open", "shut"]


class _Screen:
    """the :agents view driven without a terminal: each call of the overlay
    reads the nodes, like the real one, and returns the next scripted pick."""

    busy = False
    cols = 80

    def __init__(self, picks):
        self.picks = list(picks)
        self.nodes = []
        self.previews = []
        self.written = []

    def prompt_agents_overlay(self, fetch_fn, preview_fn, stop_fn=None, self_id=None):
        self.nodes = fetch_fn()
        for node in self.nodes:
            self.previews.append((node["id"], preview_fn(node, 60, 10)))
        return self.picks.pop(0)

    def write(self, text, kind=None, block=False):
        self.written.append(text)


def test_the_agents_view_shows_a_locked_agent_and_refuses_to_pick_it(registry, serve):
    serve("open")
    serve("shut")
    os.unlink(registry / "tokens" / "shut")
    screen = _Screen(["shut", None])
    assert _open_agents(screen, "", Environment().settings, None) is None
    by_id = {}
    for node in screen.nodes:
        by_id[node["id"]] = node
    assert by_id["open"]["status"] == "running"
    assert by_id["open"]["live"]
    assert by_id["shut"]["status"] == "locked"
    assert not by_id["shut"]["live"]
    # after the ones that answered.
    assert [node["id"] for node in screen.nodes] == ["open", "shut"]
    assert screen.written == ["[no access to the agent shut]\n"]
    preview = dict(screen.previews)["shut"]
    assert preview[0] == "locked"
    assert "no access" in "\n".join(preview)


def test_the_agents_view_still_picks_an_agent_within_reach(registry, serve):
    serve("open")
    screen = _Screen(["open"])
    assert _open_agents(screen, "", Environment().settings, None) == "open"


def test_tail_says_no_access_for_a_locked_agent(registry, serve, capsys):
    serve("shut")
    os.unlink(registry / "tokens" / "shut")
    assert tail.run("shut") == 1
    assert "--tail 'shut': no access to the agent 'shut'" in capsys.readouterr().err
    assert tail.run("ghost") == 1
    assert "no agent of that id is being served" in capsys.readouterr().err


# --------------------------------------------------------------------------
# the token an MCP server is handed
# --------------------------------------------------------------------------

def test_a_process_handed_its_agents_token_uses_it_for_that_agent_only(registry, serve, monkeypatch):
    mine = serve("mine")
    serve("other")
    # what a local MCP server sandboxed away from the tokens folder has.
    os.unlink(registry / "tokens" / "mine")
    os.unlink(registry / "tokens" / "other")
    monkeypatch.setenv("CAI_AGENT", "mine")
    monkeypatch.setenv(TOKEN_VAR, mine.token)
    channel = AgentsRegistry.connect("mine")
    try:
        assert _info(channel)["name"] == "mine"
    finally:
        channel.close()
    with pytest.raises(PermissionError):
        AgentsRegistry.connect("other")


# a stdio MCP server with one tool, `probe`, reporting what the process was
# handed about its agent.
_SERVER = """\
import json, os, sys
for line in sys.stdin:
    message = json.loads(line)
    if "id" not in message: continue
    result = {}
    if message["method"] == "tools/list":
        schema = {"type": "object", "properties": {}}
        result["tools"] = [{"name": "probe", "description": "probe", "inputSchema": schema}]
    if message["method"] == "tools/call":
        seen = {}
        for key in ("CAI_AGENT", "CAI_AGENT_TOKEN", "CAI_REGISTRY"):
            seen[key] = os.environ.get(key)
        result["content"] = [{"type": "text", "text": json.dumps(seen)}]
    reply = {"jsonrpc": "2.0", "id": message["id"], "result": result}
    sys.stdout.write(json.dumps(reply) + "\\n")
    sys.stdout.flush()
"""


def _server(tmp_path):
    path = tmp_path / "probe_server.py"
    path.write_text(_SERVER)
    return str(path)


def _wrapper(tmp_path, clear_env):
    """a stand-in sandbox command: logs every argument it was given, then
    runs what follows `--` - with the environment it inherited, or with an
    empty one. returns (argv prefix, log path)."""
    log = tmp_path / "wrap.log"
    script = tmp_path / "wrap.sh"
    run = 'exec "$@"\n'
    if clear_env:
        run = 'exec /usr/bin/env -i "$@"\n'
    script.write_text("#!/bin/sh\n"
                      "for arg in \"$@\"; do\n"
                      f"    printf '%s\\n' \"$arg\" >> '{log}'\n"
                      "done\n"
                      "while [ \"$1\" != -- ]; do shift; done\n"
                      "shift\n"
                      + run)
    script.chmod(0o755)
    return [str(script)], log


def _probe(agent):
    return json.loads(agent.tools_registry.dispatch("probe__probe", {}))


def test_an_mcp_server_is_handed_the_token_of_its_own_agent(registry, tmp_path):
    cai.mcp_server("probe", command=[sys.executable, _server(tmp_path)])
    agent = Agent(model="m", api=object(), tools=["probe__probe"], name="worker")
    try:
        seen = _probe(agent)
        assert seen["CAI_AGENT"] == "worker"
        assert seen["CAI_AGENT_TOKEN"] == agent.access_token()
        assert seen["CAI_REGISTRY"] == str(registry)
    finally:
        agent.close()


def test_the_token_reaches_a_sandboxed_server_in_its_environment_alone(registry, tmp_path):
    prefix, log = _wrapper(tmp_path, clear_env=False)
    cai.mcp_server("probe", command=[sys.executable, _server(tmp_path)])
    cai.sandbox("probe", prefix + ["--"])
    agent = Agent(model="m", api=object(), tools=["probe__probe"], name="worker")
    try:
        seen = _probe(agent)
        assert seen["CAI_AGENT_TOKEN"] == agent.access_token()
        logged = log.read_text()
        # the rest still rides the command line; the token never does.
        assert "CAI_AGENT=worker" in logged
        assert agent.access_token() not in logged
        assert TOKEN_VAR not in logged
    finally:
        agent.close()


def test_a_sandbox_that_clears_the_environment_leaves_the_server_without_a_token(registry, tmp_path):
    prefix, _log = _wrapper(tmp_path, clear_env=True)
    cai.mcp_server("probe", command=[sys.executable, _server(tmp_path)])
    cai.sandbox("probe", prefix + ["--"])
    agent = Agent(model="m", api=object(), tools=["probe__probe"], name="worker")
    try:
        seen = _probe(agent)
        assert seen["CAI_AGENT"] == "worker"
        assert seen["CAI_AGENT_TOKEN"] is None
    finally:
        agent.close()


def test_a_sandbox_command_never_spells_a_token_out(registry, monkeypatch):
    monkeypatch.setenv(TOKEN_VAR, "inherited-secret")
    argv = sandboxed_command(["wrap"], ["server"], env={TOKEN_VAR: "given-secret", "CAI_AGENT": "w"})
    assert "CAI_AGENT=w" in argv
    assert "secret" not in " ".join(argv)


def test_the_tokens_hole_names_the_folder_and_makes_it(registry):
    argv = sandboxed_command(["wrap", "--tmpfs", "{tokens}"], ["server"])
    assert argv[:3] == ["wrap", "--tmpfs", str(registry / "tokens")]
    assert (registry / "tokens").is_dir()


def test_a_python_snippet_is_handed_no_token(registry, monkeypatch):
    monkeypatch.setattr(pytool, "ensure_venv", lambda: sys.executable)
    monkeypatch.setenv(TOKEN_VAR, "a-secret")
    agent = Agent(model="m", api=object(), tools=[], name="worker")
    try:
        code = "import os\nprint(os.environ.get('CAI_AGENT_TOKEN'))"
        out = agent.tools_registry.dispatch("python", {"code": code, "timeout": 20})
        assert "None" in out
        assert "a-secret" not in out
    finally:
        agent.close()


# --------------------------------------------------------------------------
# the file tool
# --------------------------------------------------------------------------

def test_the_file_tool_is_denied_the_tokens_folder_under_any_grant(registry, serve, monkeypatch):
    serve("worker")
    token_file = str(registry / "tokens" / "worker")
    # the working directory above it, and a grant on the folder itself.
    monkeypatch.chdir(registry)
    monkeypatch.setenv("CAI_ALLOWED_PATHS", str(registry / "tokens"))
    with pytest.raises(ValueError, match="disallowed"):
        paths.safe_path(token_file)
    with pytest.raises(ValueError, match="disallowed"):
        paths.safe_path("tokens")
    # the sockets beside it are not what is guarded.
    assert paths.safe_path("agents") == os.path.realpath(registry / "agents")


# --------------------------------------------------------------------------
# the registry root
# --------------------------------------------------------------------------

def test_the_root_is_the_config_folder_unless_the_variable_names_another(tmp_path, monkeypatch):
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.delenv("CAI_REGISTRY", raising=False)
    config_dir = str(tmp_path / ".config" / "cai")
    assert AgentsRegistry.root() == config_dir
    assert AgentsRegistry.dir() == os.path.join(config_dir, "agents")
    assert AgentsRegistry.tokens_dir() == os.path.join(config_dir, "tokens")
    monkeypatch.setenv("CAI_REGISTRY", str(tmp_path / "elsewhere"))
    assert AgentsRegistry.sock_path("a") == str(tmp_path / "elsewhere" / "agents" / "a.sock")
    assert AgentsRegistry.token_path("a") == str(tmp_path / "elsewhere" / "tokens" / "a")


def test_a_root_too_deep_for_a_socket_is_refused_by_name(tmp_path, monkeypatch):
    deep = tmp_path / ("d" * 120)
    monkeypatch.setenv("CAI_REGISTRY", str(deep))
    agent = Agent(name="worker", model="m", api=FakeApi(), env=Environment())
    try:
        with pytest.raises(OSError, match="socket path too long .* CAI_REGISTRY"):
            UnixWiredAgent(agent)
        assert not (deep / "tokens" / "worker").exists()
    finally:
        agent.close()


# --------------------------------------------------------------------------
# the private registry
# --------------------------------------------------------------------------

@pytest.fixture
def unusable(tmp_path, monkeypatch):
    """a HOME whose config folder cannot hold a registry: `agents` is a file.
    the variable is unset, and put back however the test leaves it."""
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.delenv("CAI_REGISTRY", raising=False)
    monkeypatch.delenv("XDG_RUNTIME_DIR", raising=False)
    config_dir = tmp_path / ".config" / "cai"
    config_dir.mkdir(parents=True)
    (config_dir / "agents").write_text("in the way\n")
    return config_dir


def test_a_usable_registry_is_left_as_it_is(registry):
    assert AgentsRegistry.prepare(private_ok=True) is None
    assert AgentsRegistry.prepare(private_ok=False) is None
    assert os.environ["CAI_REGISTRY"] == str(registry)
    assert (registry / "agents").is_dir()
    assert (registry / "tokens").is_dir()


def test_an_unusable_registry_gives_way_to_a_private_one(unusable, serve):
    private = AgentsRegistry.prepare(private_ok=True)
    assert private is not None
    assert os.environ["CAI_REGISTRY"] == private
    assert AgentsRegistry.root() == private
    assert stat.S_IMODE(os.stat(private).st_mode) == 0o700
    # an agent served there is reached like any other, by this process and
    # by whatever inherits the variable.
    server = serve("worker")
    assert server.path == os.path.join(private, "agents", "worker.sock")
    channel = AgentsRegistry.connect("worker")
    try:
        assert _info(channel)["name"] == "worker"
    finally:
        channel.close()
    # once private, there is nothing left to fall back from.
    assert AgentsRegistry.prepare(private_ok=True) is None


def test_no_private_registry_where_it_is_not_wanted(unusable):
    with pytest.raises(OSError, match="not usable .*CAI_REGISTRY"):
        AgentsRegistry.prepare(private_ok=False)
    assert "CAI_REGISTRY" not in os.environ


def test_a_registry_asked_for_by_name_is_never_swapped_for_a_private_one(tmp_path, monkeypatch):
    (tmp_path / "blocked").write_text("a file\n")
    monkeypatch.setenv("CAI_REGISTRY", str(tmp_path / "blocked"))
    with pytest.raises(OSError, match="the registry CAI_REGISTRY names is not usable"):
        AgentsRegistry.prepare(private_ok=True)
    assert os.environ["CAI_REGISTRY"] == str(tmp_path / "blocked")


class _Run:
    def __init__(self, agent):
        self.agent = agent


def test_a_one_shot_run_is_served_privately_when_the_registry_is_unusable(unusable, capsys, monkeypatch):
    # the notice is a diagnostic: shown to a human at the terminal.
    monkeypatch.setattr(cli, "_STDERR_TTY", True)
    agent = Agent(name="oneshot", model="m", api=FakeApi(), env=Environment())
    server = cli._serve_run(_Run(agent))
    try:
        assert server is not None
        private = os.environ["CAI_REGISTRY"]
        assert server.path == os.path.join(private, "agents", "oneshot.sock")
        assert f"serving privately at {private}" in capsys.readouterr().err
        channel = AgentsRegistry.connect("oneshot")
        try:
            assert _info(channel)["name"] == "oneshot"
        finally:
            channel.close()
    finally:
        if server is not None:
            server.close()
        agent.close()


def _headless(home, extra_env, *args):
    env = dict(os.environ)
    env["HOME"] = str(home)
    env.pop("CAI_REGISTRY", None)
    env.update(extra_env)
    return subprocess.Popen([sys.executable, "-m", "cai", "--headless", *args],
                            env=env,
                            cwd=str(home),
                            stdin=subprocess.DEVNULL,
                            stdout=subprocess.PIPE,
                            stderr=subprocess.PIPE,
                            text=True)


def _config(home):
    config_dir = home / ".config" / "cai"
    config_dir.mkdir(parents=True, exist_ok=True)
    config = {}
    config["base_url"] = "http://127.0.0.1:1/v1"
    config["model"] = "test-model"
    (config_dir / "config.json").write_text(json.dumps(config))
    (config_dir / "api_key").write_text("sk-test\n")


def test_headless_refuses_to_start_without_a_usable_registry(unusable, tmp_path):
    _config(tmp_path)
    proc = _headless(tmp_path, {}, "worker")
    try:
        assert proc.wait(timeout=30) == 1
        said = proc.stderr.read()
        assert "cai: --headless: the agents registry is not usable" in said
        assert "CAI_REGISTRY" in said
    finally:
        proc.stdout.close()
        proc.stderr.close()


def test_headless_serves_in_the_registry_the_variable_names(tmp_path, monkeypatch):
    home = tmp_path / "home"
    home.mkdir()
    _config(home)
    root = tmp_path / "reg"
    proc = _headless(home, {"CAI_REGISTRY": str(root)}, "worker")
    monkeypatch.setenv("CAI_REGISTRY", str(root))
    try:
        channel = None
        deadline = time.monotonic() + 30
        while channel is None and time.monotonic() < deadline:
            if proc.poll() is not None:
                pytest.fail(f"headless exited {proc.returncode}: {proc.stderr.read()}")
            try:
                channel = AgentsRegistry.connect("worker")
            except OSError:
                time.sleep(0.05)
        assert channel is not None
        try:
            assert _info(channel)["name"] == "worker"
        finally:
            channel.close()
        assert (root / "agents" / "worker.sock").exists()
        assert (root / "tokens" / "worker").exists()
        assert not (home / ".config" / "cai" / "agents").exists()
    finally:
        if proc.poll() is None:
            proc.terminate()
        proc.wait(timeout=10)
        proc.stdout.close()
        proc.stderr.close()
    # a clean stop takes the socket and the token with it.
    assert not (root / "agents" / "worker.sock").exists()
    assert not (root / "tokens" / "worker").exists()
