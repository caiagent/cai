"""environment: the loaded install catalogue - everything ~/.config/cai offers.

An Environment holds what used to live in process-global class stores: the
function tools registered via cai.tool, the skill-body slot fillers registered
via cai.slot, the MCP servers declared via cai.mcp_server, the sandboxes
tool processes run inside (cai.sandbox), the hooks and
commands registered via cai.hook / cai.command, the display renderers
registered via cai.renderer, the discovered extension bundles, and the live
Settings (cai.settings). An
Agent is constructed against an Environment (env=) and resolves everything
install-wide through it, so two agents in one process can see two different
installs, and a test builds a private empty one instead of resetting globals.

An extension is a self-contained bundle at ~/.config/cai/extensions/<name>/
that may contribute skills/*.md, tools/*.py (function tools), mcps/*.py (MCP
servers), and Python that registers hooks and commands through cai.hook /
cai.command in init.py / hooks/init.py / commands/init.py.

Construction and loading are separate:

  Environment()                     - empty; touches no disk. tests, embedders.
  Environment(list_extensions())    - the on-disk view without importing any
                                      extension Python (tab completion).
  Environment.default()             - the process-wide instance, created empty
                                      on first touch. Agent's env= default.
  env.load()                        - discover the extensions and import their
                                      Python into this env: while the imports
                                      run, the cai.tool / cai.hook / cai.command
                                      / cai.mcp_server decorators (and
                                      cai.settings) target it via
                                      Environment.target(). the CLI and TUI call
                                      Environment.default().load() at startup.

Function tools registered while an extension loads are namespaced
'<extension>__<name>' (mirroring MCP tools); the user's top-level init.py and
plain SDK registrations keep the bare name. The loader knows which bundle it is
importing, so no path-matching attribution is needed.

One caveat: Python imports each bundle file once per process (sys.modules), so
only the first load() of a given bundle runs its decorators. The isolation an
extra Environment buys is for synthetic/test catalogues and embedders with
different dirs - not for loading the same bundles twice."""
from __future__ import annotations

import os
import sys
import shutil
import hashlib
import logging
import tempfile
import threading
import importlib.util
from dataclasses import dataclass
from dataclasses import field

from cai import config


log = logging.getLogger("cai")


@dataclass
class Extension:
    name: str
    path: str

    @property
    def dir(self):
        return self.path

    @property
    def skills_dir(self):
        return os.path.join(self.path, "skills")

    @property
    def tools_dir(self):
        return os.path.join(self.path, "tools")

    @property
    def mcps_dir(self):
        return os.path.join(self.path, "mcps")

    @property
    def init_file(self):
        return os.path.join(self.path, "init.py")

    @property
    def hooks_file(self):
        return os.path.join(self.path, "hooks", "init.py")

    @property
    def commands_file(self):
        return os.path.join(self.path, "commands", "init.py")


@dataclass
class Settings:
    """the live session settings (cai.settings): an extension/init.py tunes
    them by attribute during load, the :config overlay edits the same object in
    place. the skills / tools lists are auto-activated on every CLI run and
    merged into --skill / --tool by Environment.merge_activations; an SDK run
    builds Agent/Run directly and never passes through that merge."""
    show_reasoning: bool = True
    tool_result_max_chars: int = 40_000
    # how many recent HTTP requests the TUI remembers for the :requests view
    # (in memory only, across the agents it launched itself - not their
    # sub-agents, which are processes of their own); 0 keeps none.
    keep_requests: int = 200
    auto_save_sessions: bool = True
    max_sessions_mb: int = 500
    skills: list = field(default_factory=list)
    tools: list = field(default_factory=list)
    # config.json shadows: None means "not set here - read config.json". a
    # non-None value (set by init.py or an extension) wins over the config.json
    # field of the same name, in every place cai reads it.
    base_url: str = None
    model: str = None
    ssl_verify: bool = None
    default_context_size: int = None
    python_base: str = None
    python_venv: str = None
    # the defaults an agent is created with when its caller named none (a
    # flag, a constructor argument): taken once, at construction, the way the
    # model is. None means "say nothing": no reasoning effort and no
    # temperature are sent, and a run has no step limit. the config.json keys
    # of the same names fill these in at load() when init.py left them None.
    reasoning_effort: str = None
    temperature: float = None
    max_steps: int = None


def extensions_dir():
    return os.path.join(config.config_dir(), "extensions")


def init_path():
    return os.path.join(config.config_dir(), "init.py")


def builtin_skills_dir():
    """the skills shipped with cai, in builtins/skills/ inside the package -
    searched after the extension skills dirs."""
    return os.path.join(os.path.dirname(__file__), "builtins", "skills")


def builtin_mcp_dir():
    """the MCP servers shipped with cai, in builtins/mcps/ inside the package -
    searched after the extension mcps dirs."""
    return os.path.join(os.path.dirname(__file__), "builtins", "mcps")


def builtin_extensions_dir():
    """the extensions shipped with cai, in builtins/extensions/ inside the
    package - loaded before the installed ones, so an installed bundle (or
    init.py) registering the same command or hook name wins."""
    return os.path.join(os.path.dirname(__file__), "builtins", "extensions")


def _scan_extensions(directory):
    """the bundle directories under `directory`, sorted by name."""
    extensions = []
    try:
        entries = sorted(os.listdir(directory))
    except OSError:
        return extensions
    for name in entries:
        if name.startswith((".", "_")): continue
        path = os.path.join(directory, name)
        if not os.path.isdir(path): continue
        extensions.append(Extension(name=name, path=path))
    return extensions


def list_extensions():
    """the extension bundles under ~/.config/cai/extensions/, sorted by name.
    a filesystem scan only - no extension Python is run."""
    return _scan_extensions(extensions_dir())


def builtin_extensions():
    """the extension bundles shipped with cai (builtins/extensions/), sorted
    by name. they are not installed bundles: `cai extend` neither lists nor
    removes them."""
    return _scan_extensions(builtin_extensions_dir())


def _import_file(path, fresh=False):
    if not os.path.exists(path):
        return
    _load_module(path, fresh=fresh)


def _load_module(path, fresh=False):
    """load a bundle file as a package whose search path is its own directory,
    so it can `from . import helper` a sibling file, and cache it in
    sys.modules so its body (and the cai.hook / cai.command registrations)
    runs once per process. fresh runs the body again whatever is cached -
    the shipped bundles, which every env that load()s must get. None (logged)
    on failure."""
    name = _module_name(path)
    cached = sys.modules.get(name)
    if cached is not None and not fresh:
        return cached
    try:
        spec = importlib.util.spec_from_file_location(
            name,
            path,
            submodule_search_locations=[os.path.dirname(path)])
        module = importlib.util.module_from_spec(spec)
        sys.modules[name] = module
        spec.loader.exec_module(module)
        return module
    except Exception as e:
        sys.modules.pop(name, None)
        log.exception("environment: failed loading %s", path)
        Environment.target().report_error(f"failed loading {path}: {type(e).__name__}: {e}")
        return None


def _module_name(path):
    """a stable, collision-free package name for a bundle file: its directory
    name for readable tracebacks plus a short hash of the absolute path so two
    files never map to the same name."""
    folder = os.path.basename(os.path.dirname(path))
    digest = hashlib.sha1(os.path.abspath(path).encode()).hexdigest()[:8]
    return "cai_ext_" + folder + "_" + digest


def _import_tool_files(extension):
    """import each tools/*.py in an extension so its cai.tool decorators
    register their function tools. files prefixed with _ are skipped, matching
    the MCP server discovery."""
    directory = extension.tools_dir
    if not os.path.isdir(directory):
        return
    for filename in sorted(os.listdir(directory)):
        if not filename.endswith(".py"): continue
        if filename.startswith("_"): continue
        _import_file(os.path.join(directory, filename))


def _subagent_tools(agent):
    """the sub-agent tools (launch/wait/list/kill) bound to `agent`; the import is
    deferred so building an env - or importing cai.agent - never pulls the
    serving stack. wired here, at the composition root, so the core Agent
    stays ignorant of the layers above it."""
    from cai.subagent import subagent_tools
    return subagent_tools(agent)


def _python_tools(agent):
    """the python tool bound to `agent`; deferred import, same reason
    as _subagent_tools - so an env never pulls the tool's subprocess machinery."""
    from cai.pytool import python_tools
    return python_tools(agent)


# how many undrained errors an Environment keeps (the newest ones).
_ERRORS_KEPT = 50


class Environment:
    """one install catalogue: extensions, function tools, declared MCP servers,
    hooks, commands, and the live Settings. see the module docstring for how
    construction, default() and load() relate."""

    # the process-wide default (created empty on first touch), and the env a
    # load() is currently importing into - the decorators' registration target.
    _default = None
    _loading = None

    def __init__(self, extensions=None):
        self.extensions = list(extensions or [])
        self.settings = Settings()
        self._function_tools = {}    # exposed name -> callable
        self._slots = {}             # exposed name -> callable (skill-body slots)
        self._declared_servers = {}  # server name -> spec dict
        self._sandboxes = {}         # tool process name (or "*") -> argv prefix, or None
        self._hooks = []             # (event, fn) pairs, registration order
        self._commands = {}          # name -> cai.commands.Command
        self._renderers = {}         # kind -> [fn], registration order (cai.renderer)
        # factories called with each new Agent to produce tools bound to it -
        # registered on the agent (unselected) until a skill or the user
        # selects them. default: the sub-agent tools.
        self._agent_tools = [_subagent_tools, _python_tools]
        # the bundle load() is importing right now: an extension name, 'user'
        # for the top-level init.py, or None outside a load. register_tool
        # reads it to namespace extension tools.
        self._loading_extension = None
        # errors recovered from without raising (an extension that failed to
        # import, a tool or skill that failed to load, a hook that raised)
        # that nobody has shown yet, oldest first: this is how a front end
        # (the TUI) gets to tell the user. capped, for a host that never
        # drains it.
        self._errors = []
        self._errors_lock = threading.Lock()

    def report_error(self, message):
        """log an error that was recovered from and keep it for
        drain_errors. one still waiting to be drained is not queued twice,
        so a failure that repeats (a hook raising every turn) shows once per
        drain rather than flooding."""
        log.error("%s", message)
        with self._errors_lock:
            if message in self._errors: return
            self._errors.append(message)
            del self._errors[:-_ERRORS_KEPT]

    def drain_errors(self):
        """the errors reported since the last call, oldest first; draining
        clears them, so each is shown once."""
        with self._errors_lock:
            errors = self._errors
            self._errors = []
        return errors

    @classmethod
    def default(cls):
        """the process-wide Environment, created empty on first touch. Agent
        falls back to it when no env= is given; the CLI/TUI load() it at
        startup."""
        if cls._default is None:
            cls._default = cls()
        return cls._default

    @classmethod
    def target(cls):
        """where the cai.tool / cai.hook / cai.command / cai.mcp_server
        decorators (and cai.settings) register right now: the env being
        load()ed when one is, else the process default."""
        if cls._loading is not None:
            return cls._loading
        return cls.default()

    @staticmethod
    def merge_activations(selected, configured):
        """CLI helper: the --skill / --tool names plus the cai.settings ones,
        de-duplicated, the explicit names first. an SDK run builds Agent/Run
        directly and never reaches here, so the settings lists are CLI-only."""
        merged = list(selected or [])
        for name in (configured or []):
            if name not in merged:
                merged.append(name)
        return merged

    def load(self):
        """import the shipped extensions' Python (builtins/extensions/), then
        discover the installed extensions and import theirs (alphabetical), then
        the user's top-level init.py, all registering into this env: while the
        imports run this env is Environment.target(), so the cai.hook /
        cai.command / cai.tool / cai.mcp_server decorators and cai.settings land
        here. returns self."""
        self.extensions = list_extensions()
        previous = Environment._loading
        Environment._loading = self
        try:
            for extension in builtin_extensions():
                self._loading_extension = extension.name
                _import_file(extension.init_file, fresh=True)
            for extension in self.extensions:
                self._loading_extension = extension.name
                _import_file(extension.init_file)
                _import_file(extension.hooks_file)
                _import_file(extension.commands_file)
                _import_tool_files(extension)
            self._loading_extension = "user"
            _import_file(init_path())
        finally:
            self._loading_extension = None
            Environment._loading = previous
        # only now: an init.py may name a server in cai.sandbox before the
        # line that declares it.
        self.check_sandboxes()
        self._adopt_run_defaults()
        return self

    def _adopt_run_defaults(self):
        """settle the run defaults (cai.settings reasoning_effort, temperature,
        max_steps): one init.py left None takes config.json's key of the same
        name, and each is checked whichever of the two it came from. raises
        ValueError naming the setting that cannot be used."""
        settings = self.settings
        if settings.reasoning_effort is None:
            settings.reasoning_effort = config.load_optional("reasoning_effort")
        if settings.temperature is None:
            settings.temperature = config.load_optional("temperature")
        if settings.max_steps is None:
            settings.max_steps = config.load_optional("max_steps")
        settings.reasoning_effort = config.check_reasoning_effort(settings.reasoning_effort)
        settings.temperature = config.check_temperature(settings.temperature)
        settings.max_steps = config.check_max_steps(settings.max_steps)

    # --- registration (the decorators' backing) ---

    def register_tool(self, fn):
        """record a function tool, keyed by its exposed name. a tool registered
        while an extension loads is namespaced '<extension>__<name>' (mirroring
        MCP tools); the user's init.py and plain SDK registrations keep the bare
        __name__. the exposed name is stamped on fn so the schema, dispatch key
        and selection all agree on it. a later registration of the same name
        wins (the user's init runs last)."""
        name = fn.__name__
        extension = self._loading_extension
        if extension and extension != "user":
            name = f"{extension}__{name}"
        fn._cai_tool_name = name
        self._function_tools[name] = fn

    def function_tool(self, name):
        """the callable registered under `name` via cai.tool, or None when no
        function tool by that name is known."""
        return self._function_tools.get(name)

    def function_tools(self):
        """the registered function tools as exposed name -> callable (a copy)."""
        return dict(self._function_tools)

    def register_slot(self, fn):
        """record a skill-body slot filler (cai.slot's backing), keyed by its
        exposed name. namespaced '<extension>__<name>' while an extension loads,
        exactly like register_tool, so a skill body references it as
        '{{<extension>__<name>}}'. a later registration of the same name wins
        (the user's init runs last)."""
        name = fn.__name__
        extension = self._loading_extension
        if extension and extension != "user":
            name = f"{extension}__{name}"
        fn._cai_slot_name = name
        self._slots[name] = fn

    def slot(self, name):
        """the slot filler registered under `name` via cai.slot, or None."""
        return self._slots.get(name)

    def slots(self):
        """the registered slot fillers as exposed name -> callable (a copy)."""
        return dict(self._slots)

    def register_server(self, name, command=None, url=None, env=None, headers=None, cwd=None,
                        ssl_verify=True):
        """declare a named MCP server (cai.mcp_server's backing), the
        programmatic counterpart to dropping a <name>.py into an mcps/ dir.
        exactly one of `command` (a stdio server: an argv list, with optional
        env/cwd) or `url` (a remote Streamable-HTTP server, with optional
        headers, and ssl_verify=False to skip certificate verification) must be
        given. its tools surface namespaced '<name>__<tool>' like any MCP
        server's. a later declaration of the same name wins."""
        if command is None and url is None:
            raise ValueError(f"MCP server {name!r}: give command= or url=")
        if command is not None and url is not None:
            raise ValueError(f"MCP server {name!r}: give command= or url=, not both")
        if url is not None and (env is not None or cwd is not None):
            raise ValueError(f"MCP server {name!r}: env/cwd apply to a command server, not a url")
        if command is not None and headers is not None:
            raise ValueError(f"MCP server {name!r}: headers apply to a url server, not a command")
        if command is not None and ssl_verify is not True:
            raise ValueError(f"MCP server {name!r}: ssl_verify applies to a url server, not a command")
        spec = {}
        if command is not None:
            if isinstance(command, str):
                raise ValueError(f"MCP server {name!r}: command must be an argv list, not a string")
            spec["command"] = list(command)
            if env is not None:
                spec["env"] = dict(env)
            if cwd is not None:
                spec["cwd"] = cwd
        else:
            spec["url"] = url
            if headers is not None:
                spec["headers"] = dict(headers)
            if not ssl_verify:
                spec["ssl_verify"] = False
        self._declared_servers[name] = spec

    def server_spec(self, name):
        """the spec dict declared for MCP server `name`, or None."""
        return self._declared_servers.get(name)

    def declared_servers(self):
        """the declared MCP servers as name -> spec dict (a copy)."""
        return dict(self._declared_servers)

    def register_sandbox(self, name, command):
        """record the sandbox a tool process runs inside (cai.sandbox's
        backing). `name` is "python" for the python tool, an MCP server's
        name, or "*" for every tool process that has none of its own.
        `command` is the argv the process's own command is appended to, e.g.
        ["firejail", "--profile=tools"]; None means no sandbox for that name,
        which is how one process is taken out of a "*" default. a later
        registration of the same name wins (the user's init.py runs last)."""
        if not isinstance(name, str) or not name:
            raise ValueError(f"cai.sandbox: name must be a non-empty string, got {name!r}")
        if command is None:
            self._sandboxes[name] = None
            return
        if isinstance(command, str):
            raise ValueError(f"sandbox {name!r}: command must be an argv list, not a string")
        prefix = list(command)
        if not prefix:
            raise ValueError(f"sandbox {name!r}: command is empty - pass None for no sandbox")
        for arg in prefix:
            if isinstance(arg, str): continue
            raise ValueError(f"sandbox {name!r}: every argument must be a string, got {arg!r}")
        self._sandboxes[name] = prefix

    def sandbox_for(self, name):
        """the argv prefix the tool process `name` runs behind, or None when
        it runs unsandboxed: its own registration, else the "*" default."""
        if name in self._sandboxes:
            prefix = self._sandboxes[name]
        else:
            prefix = self._sandboxes.get("*")
        if prefix is None:
            return None
        return list(prefix)

    def sandboxes(self):
        """the registered sandboxes as name -> argv prefix or None (a copy)."""
        return dict(self._sandboxes)

    def process_kind(self, name):
        """what the tool process `name` is: "python" (the python tool),
        "local" (an MCP server cai starts: declared with command=, or a file
        in an mcps/ dir), "remote" (an MCP server declared with url=), or
        None when there is no such process. only "python" and "local" can
        run behind a sandbox."""
        from cai.tools import _mcp_server_path

        if name == "python":
            return "python"
        spec = self._declared_servers.get(name)
        if spec is not None:
            if "url" in spec:
                return "remote"
            return "local"
        if _mcp_server_path(name, self.mcp_dirs()) is not None:
            return "local"
        return None

    def _sandbox_problem(self, name):
        """why a sandbox registered under `name` would cover nothing, or None
        when it names a process cai starts."""
        if name == "*":
            return None
        kind = self.process_kind(name)
        if kind == "remote":
            return ("is a remote MCP server: it runs somewhere else, so there is "
                    "no process here to put in a sandbox")
        if kind is not None:
            return None
        if name in self._function_tools:
            return ("is a function tool: it runs inside cai's own process, which "
                    "only a sandbox around cai itself covers")
        if "__" in name:
            server = name.split("__", 1)[0]
            if self.process_kind(server) is not None:
                return (f"names one tool: a sandbox covers a whole MCP server - "
                        f"register it for {server!r}")
        return ('names nothing cai starts: a sandbox applies to "python", to a '
                'local MCP server by its name, or to "*"')

    def check_sandboxes(self):
        """refuse a sandbox that covers nothing. cai.sandbox takes any name,
        because a server may be declared after the line that sandboxes it;
        once everything is registered (the end of load(), and each new Agent)
        a name that is not "python", "*" or a local MCP server is an error -
        a misspelled name, a function tool or a remote server would otherwise
        run unconfined while the configuration says it is sandboxed. raises
        ValueError naming every such registration."""
        problems = []
        for name in sorted(self._sandboxes.keys()):
            problem = self._sandbox_problem(name)
            if problem is None: continue
            problems.append(f"cai.sandbox({name!r}, ...): {name!r} {problem}")
        if problems:
            raise ValueError("\n".join(problems))

    def register_hook(self, event, fn):
        """record a hook pair (cai.hook's backing; the event is validated by
        the decorator). every run of an agent on this env fires it."""
        self._hooks.append((event, fn))

    def hooks(self):
        """the registered (event, fn) hook pairs, registration order (a copy)."""
        return list(self._hooks)

    def register_command(self, name, command):
        """record a :command (cai.command's backing). a later registration of
        the same name wins (the user's init.py runs last)."""
        self._commands[name] = command

    def commands(self):
        """the registered commands as name -> Command (a copy)."""
        return dict(self._commands)

    def register_renderer(self, kind, fn):
        """record a display renderer for a text kind (cai.renderer's backing;
        the kind is validated by the decorator). renderers of one kind chain in
        registration order, so the user's init.py - loaded last - renders
        last."""
        self._renderers.setdefault(kind, []).append(fn)

    def renderers(self, kind):
        """the renderers registered for `kind`, registration order (a copy);
        [] when none - the transcript then paints the text as it is."""
        return list(self._renderers.get(kind, []))

    def agent_tools(self, agent):
        """the tools bound to a new Agent, from every registered factory.
        Agent.__init__ registers them (unselected, override=True) so each
        agent - a clone, a child - gets its OWN bindings, never an inherited
        parent's."""
        tools = []
        for factory in self._agent_tools:
            tools.extend(factory(agent))
        return tools

    # --- the filesystem search paths and the install-wide catalogue ---

    def skill_dirs(self):
        """the skill source dirs in resolution order: each extension's skills/
        dir (an earlier one shadows a later one) then the bundled builtins."""
        dirs = []
        for extension in self.extensions:
            dirs.append(extension.skills_dir)
        dirs.append(builtin_skills_dir())
        return dirs

    def mcp_dirs(self):
        """the MCP source dirs in resolution order: each extension's mcps/ dir
        (an earlier one shadows a later one) then the bundled builtins."""
        dirs = []
        for extension in self.extensions:
            dirs.append(extension.mcps_dir)
        dirs.append(builtin_mcp_dir())
        return dirs

    def available_skills(self):
        """every skill name available to activate: the *.md stems across the
        skill dirs, deduped and sorted. a filesystem scan only - no skill is
        loaded."""
        names = set()
        for directory in self.skill_dirs():
            if not os.path.isdir(directory): continue
            for filename in sorted(os.listdir(directory)):
                if not filename.endswith(".md"): continue
                names.add(filename[:-len(".md")])
        return sorted(names)

    def available_tools(self):
        """every tool this env offers, as a flat list of names in the form
        `tools=` accepts: the registered function tools (their exposed names)
        followed by every MCP tool ('<mcp_name>__<tool_name>') the servers
        expose - declared via cai.mcp_server first, then across the mcp dirs.
        each MCP server is spawned (or, when remote, contacted) briefly to list
        its tools and then closed - nothing is left running. a declared server
        shadows an on-disk one of the same name, and an extension file shadows a
        builtin; a server that fails to start is logged and skipped."""
        names = list(self._function_tools.keys())
        # the servers are spawned behind their sandbox here too. there is no
        # agent, so no scratch dir: a throwaway one stands in for a sandbox
        # command that names {scratch}.
        scratch = tempfile.mkdtemp(prefix="cai-scratch-")
        try:
            self._append_mcp_tools(names, scratch)
        finally:
            shutil.rmtree(scratch, ignore_errors=True)
        return names

    def _append_mcp_tools(self, names, scratch):
        """available_tools' MCP half: append '<label>__<tool>' for every
        declared server, then every server file across the mcp dirs."""
        from cai.tools import LocalMCPServer, server_from_spec

        seen_labels = set()
        for label in sorted(self._declared_servers.keys()):
            seen_labels.add(label)
            server = None
            try:
                server = server_from_spec(label,
                                          self._declared_servers[label],
                                          sandbox=self.sandbox_for(label),
                                          scratch=scratch)
                for tool in server.list_tools():
                    names.append(f"{label}__{tool['name']}")
            except Exception as e:
                self.report_error(f"MCP server {label!r} failed listing its tools: {e}")
            finally:
                if server is not None:
                    server.close()
        for directory in self.mcp_dirs():
            if not os.path.isdir(directory): continue
            for filename in sorted(os.listdir(directory)):
                if not filename.endswith(".py"): continue
                if filename.startswith("_"): continue
                label = filename[:-len(".py")]
                if label in seen_labels: continue
                seen_labels.add(label)
                path = os.path.join(directory, filename)
                server = None
                try:
                    server = LocalMCPServer([sys.executable, path],
                                            label,
                                            sandbox=self.sandbox_for(label),
                                            scratch=scratch)
                    for tool in server.list_tools():
                        names.append(f"{label}__{tool['name']}")
                except Exception as e:
                    self.report_error(f"MCP server {path} failed listing its tools: {e}")
                finally:
                    if server is not None:
                        server.close()
