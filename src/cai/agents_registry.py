"""agents registry: the common folder where every UnixWiredAgent binds its
unix socket - ~/.config/cai/agents/<agent_name>.sock.

the registry has a root - ~/.config/cai unless CAI_REGISTRY names another -
holding agents/ (the sockets) and tokens/ (below). the variable is inherited:
a sub-agent and every tool process land in the registry of the cai that
started them. a cai whose root is not usable - a sandbox that shows it
read-only, or not at all - goes private (see prepare): a root of its own in a
temp folder, which its sub-agents share and nobody else knows of.

the socket file IS the registry entry: a served agent creates it on bind and
the UnixSocketServer unlinks it on close (deterministic cleanup); a crashed
agent leaves a stale socket, which connect() reaps the moment any caller
finds it refusing connections. no metadata lives on disk - the file name
carries the agent's name and nothing else. kept free of heavy imports so it
stays cheap to pull in.

access is by token. an agent served here writes a secret of its own to the
sibling folder tokens/<agent_name> before it binds, and takes a
connection only once the client has presented it (see connect / admit). so
whoever can read the tokens folder can drive every agent, and nobody else can
drive any: there are no roles, it is all or nothing. the folder is how a
process is let in or kept out - a tool behind a sandbox that hides it (the
{tokens} hole of cai.sandbox) has no way in. the one exception is a local MCP
server, handed the token of the agent that spawned it - and of no other - as
CAI_AGENT_TOKEN beside CAI_AGENT, in its environment and never on a command
line. an agent whose token this process cannot present is locked to it: it
can tell the agent is there (alive) and nothing more.

AgentsRegistry is a static class (no instances): it owns the folder, not any
one agent, so its methods read like AgentsRegistry.sock_path(name)."""
from __future__ import annotations

import atexit
import hmac
import os
import secrets
import shutil
import socket
import tempfile

# the handshake: the client sends its token and a newline, the agent answers
# _ADMITTED or closes. both ends give up after _HANDSHAKE_TIMEOUT seconds.
_ADMITTED = b"ok\n"
_TOKEN_LIMIT = 256
_HANDSHAKE_TIMEOUT = 5.0

# the variable naming the registry root, and the longest socket path the
# kernel binds (sun_path is 108 bytes, the terminator included).
_ROOT_VAR = "CAI_REGISTRY"
# the variable a local MCP server finds the token of its own agent in.
TOKEN_VAR = "CAI_AGENT_TOKEN"
_SOCK_PATH_LIMIT = 107

from cai import config


class AgentsRegistry:
    """manages ~/.config/cai/agents/ - the one place UnixWiredAgents put their
    sockets. all methods are static; the class is a namespace, not a value."""

    @staticmethod
    def root():
        """the folder holding agents/ and tokens/: what CAI_REGISTRY names,
        else the config folder."""
        named = os.environ.get(_ROOT_VAR)
        if named:
            return os.path.abspath(os.path.expanduser(named))
        return config.config_dir()

    @staticmethod
    def dir():
        return os.path.join(AgentsRegistry.root(), "agents")

    @staticmethod
    def _problem():
        """why this process cannot serve an agent in the registry, or None
        when it can: both folders exist (made here when missing) and take new
        files."""
        for folder, ensure in ((AgentsRegistry.dir(), AgentsRegistry.ensure_dir),
                               (AgentsRegistry.tokens_dir(), AgentsRegistry.ensure_tokens_dir)):
            try:
                ensure()
            except OSError as e:
                return f"{folder}: {e.strerror or e}"
            if not os.access(folder, os.R_OK | os.W_OK | os.X_OK):
                return f"{folder}: not writable"
        return None

    @staticmethod
    def prepare(private_ok):
        """make sure this process has a registry to serve agents in, before
        the first one is bound. returns None when the root is usable as it
        is. when it is not: with `private_ok` a private root is made in a temp
        folder, CAI_REGISTRY is pointed at it - for this process and every one
        it starts - and its path is returned, for the caller to tell the user
        (the agents served there are out of reach of `cai --attach` elsewhere);
        it is removed at exit. without `private_ok`, or when the unusable root
        is one CAI_REGISTRY asked for, OSError says what is wrong with it."""
        problem = AgentsRegistry._problem()
        if problem is None:
            return None
        if os.environ.get(_ROOT_VAR):
            raise OSError(f"the registry {_ROOT_VAR} names is not usable ({problem})")
        if not private_ok:
            raise OSError(f"the agents registry is not usable ({problem}); "
                          f"point {_ROOT_VAR} at a folder that is")
        # the runtime folder when there is one: short, and the user's alone.
        base = os.environ.get("XDG_RUNTIME_DIR")
        if not base or not os.access(base, os.W_OK | os.X_OK):
            base = None
        private = tempfile.mkdtemp(prefix="cai-", dir=base)
        atexit.register(shutil.rmtree, private, True)
        os.environ[_ROOT_VAR] = private
        return private

    @staticmethod
    def check_sock_path(path):
        """raise OSError when `path` is longer than a unix socket's may be -
        named for what it is, where bind() would only say 'AF_UNIX path too
        long'."""
        length = len(os.fsencode(path))
        if length > _SOCK_PATH_LIMIT:
            raise OSError(f"socket path too long ({length} bytes, the limit is "
                          f"{_SOCK_PATH_LIMIT}): {path} - point {_ROOT_VAR} at a shorter folder")

    @staticmethod
    def ensure_dir():
        os.makedirs(AgentsRegistry.dir(), exist_ok=True)

    @staticmethod
    def sock_path(name):
        return os.path.join(AgentsRegistry.dir(), f"{name}.sock")

    @staticmethod
    def name_of(path):
        """the agent name a socket path registers, or None for a path outside
        the agents folder (a private socket: a test, an isolated child)."""
        folder, entry = os.path.split(os.path.abspath(path))
        if folder != os.path.abspath(AgentsRegistry.dir()):
            return None
        if not entry.endswith(".sock"):
            return None
        return entry[:-len(".sock")]

    @staticmethod
    def tokens_dir():
        return os.path.join(AgentsRegistry.root(), "tokens")

    @staticmethod
    def ensure_tokens_dir():
        os.makedirs(AgentsRegistry.tokens_dir(), mode=0o700, exist_ok=True)

    @staticmethod
    def token_path(name):
        return os.path.join(AgentsRegistry.tokens_dir(), name)

    @staticmethod
    def new_token():
        return secrets.token_hex(32)

    @staticmethod
    def write_token(name, token):
        """file `token` as the one the agent `name` takes, where its clients
        look. called before the socket is bound, so no client can find the
        socket and not the token."""
        AgentsRegistry.ensure_tokens_dir()
        path = AgentsRegistry.token_path(name)
        try:
            os.unlink(path)     # a crash leftover, whatever its mode
        except OSError:
            pass
        fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
        with os.fdopen(fd, "w") as f:
            f.write(token + "\n")

    @staticmethod
    def read_token(name):
        """the token of the agent `name`, read from the tokens folder. raises
        OSError when there is none or this process may not read it."""
        with open(AgentsRegistry.token_path(name)) as f:
            return f.read().strip()

    @staticmethod
    def token_for(name):
        """the token this process holds for the agent `name`: the one it was
        handed in its environment when `name` is the agent that spawned it (a
        local MCP server: CAI_AGENT / CAI_AGENT_TOKEN), else the one in the
        tokens folder. raises OSError when it holds none."""
        if os.environ.get("CAI_AGENT") == name:
            handed = os.environ.get(TOKEN_VAR)
            if handed:
                return handed
        return AgentsRegistry.read_token(name)

    @staticmethod
    def remove_token(name):
        try:
            os.unlink(AgentsRegistry.token_path(name))
        except OSError:
            pass

    @staticmethod
    def list_names():
        """names of the live agents, the ones locked to this process included
        (see locked). every socket file is probed, so listing doubles as a
        sweep: stale sockets (crash leftovers refusing connections) are reaped
        and left out."""
        try:
            entries = os.listdir(AgentsRegistry.dir())
        except OSError:
            return []
        names = []
        for entry in sorted(entries):
            if not entry.endswith(".sock"): continue
            name = entry[:-len(".sock")]
            if not AgentsRegistry.alive(name): continue
            names.append(name)
        return names

    @staticmethod
    def locked(name):
        """whether the agent `name` is being served but will not take this
        process: it holds no token for it, or the wrong one."""
        try:
            channel = AgentsRegistry.connect(name)
        except PermissionError:
            return True
        except OSError:
            return False
        channel.close()
        return False

    @staticmethod
    def _dial(name):
        """a bare connection to a served agent's socket, nothing presented
        yet. a refused connection is the definitive stale signal (the file
        exists, nobody listens: a crash leftover), so it is reaped here before
        the error propagates - every probe doubles as the registry's garbage
        collection. other failures (already gone, transient) raise untouched."""
        from cai.channel import connect
        try:
            return connect(AgentsRegistry.sock_path(name))
        except ConnectionRefusedError:
            AgentsRegistry.reap(name)
            raise

    @staticmethod
    def alive(name):
        """whether an agent of that name is being served right now, asked
        without a token: a process that may not drive the agent can still tell
        its socket is taken."""
        try:
            probe = AgentsRegistry._dial(name)
        except OSError:
            return False
        probe.close()
        return True

    @staticmethod
    def connect(name):
        """connect to a served agent's socket and present its token - the one
        way callers should reach a registry agent. raises OSError when nobody
        serves `name`, and PermissionError (an OSError) when this process
        holds no token for it or the agent refuses the one it holds."""
        channel = AgentsRegistry._dial(name)
        try:
            try:
                token = AgentsRegistry.token_for(name)
            except OSError as e:
                raise PermissionError(f"no access to the agent {name!r}: "
                                      f"no token for it ({e.strerror or e})")
            channel.settimeout(_HANDSHAKE_TIMEOUT)
            channel.sendall(token.encode() + b"\n")
            answer = b""
            while len(answer) < len(_ADMITTED):
                chunk = channel.recv(len(_ADMITTED) - len(answer))
                if not chunk: break
                answer += chunk
            if answer != _ADMITTED:
                raise PermissionError(f"no access to the agent {name!r}: it refused the token")
            channel.settimeout(None)
        except OSError:
            channel.close()
            raise
        return channel

    @staticmethod
    def connect_path(path):
        """connect to the agent served at `path`: through connect() - token
        and all - when the path is in the agents folder, bare when it is a
        private socket, which takes no token."""
        from cai.channel import connect
        name = AgentsRegistry.name_of(path)
        if name is None:
            return connect(path)
        return AgentsRegistry.connect(name)

    @staticmethod
    def admit(conn, token):
        """the agent's side of the handshake: read what the client presents on
        the fresh connection `conn` and answer. True when it was `token` - the
        connection is then an ordinary channel; False otherwise (a wrong
        token, none in time, a probe that only looked) and the caller closes."""
        try:
            conn.settimeout(_HANDSHAKE_TIMEOUT)
            presented = b""
            while not presented.endswith(b"\n"):
                if len(presented) > _TOKEN_LIMIT:
                    return False
                chunk = conn.recv(1)
                if not chunk:
                    return False
                presented += chunk
            if not hmac.compare_digest(presented[:-1], token.encode()):
                return False
            conn.sendall(_ADMITTED)
            conn.settimeout(None)
            return True
        except (OSError, socket.timeout):
            return False

    @staticmethod
    def reap(name):
        """unlink a stale socket left by a crashed agent, and its token. clean
        shutdowns unlink their own, so this is only the crash safety-net."""
        try:
            os.unlink(AgentsRegistry.sock_path(name))
        except OSError:
            pass
        AgentsRegistry.remove_token(name)
