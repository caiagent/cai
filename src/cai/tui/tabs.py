"""tui.tabs: vim-like tabs - one served agent, Screen and set of threads per
tab over a shared Environment - the tab line, cloning a session into a new tab
(Ctrl-W T, :checkout). cai.commands.Tabs is the face of these a `:`-command
gets (ctx.tabs); :merge, a bundled extension, is written against it.

Also where a new agent comes from once the TUI is up. An agent behind a
socket never turns into another one: leaving a session for a fresh one
(:new), for a saved one (:load, :sessions) or for a branch of itself (a
checkpoint, :checkout) all LAUNCH a new agent - its own name, socket, session
file and scratch directory - from a session file, and point a tab at it. A
branch's file is the source agent's own save (the wire's 'save' op), reshaped
by the caller's overrides; nothing else is read from the source, so it works
the same on an agent this process serves and on one served elsewhere."""
import collections
import copy
import logging
import os
import shutil
import tempfile
import threading

from cai.origin import origin_of
from cai.screen import Screen
from cai.tui.transcript import _replay_messages
from cai.tui.client import AgentClient, _Jobs, _Worker
from cai.tui.status import (
    _AgentChips,
    _Pending,
    _PollLoop,
    _Status,
    _StatusLoop,
    _StatusPanel,
    _clip_head,
)
from cai.tui.commands import _Command


log = logging.getLogger("cai")


def _clone_point(messages):
    """the conversation a tab cloned mid-run starts from: a snapshot cut back
    to before an assistant message whose tool calls have not all been
    answered yet. the tools are still running in the original tab; the copy
    must not carry half a tool exchange (the api refuses one) nor run those
    calls a second time."""
    messages = copy.deepcopy(list(messages))
    for i in range(len(messages) - 1, -1, -1):
        message = messages[i]
        if message.get("role") == "tool": continue
        if message.get("role") != "assistant": break
        calls = message.get("tool_calls") or []
        if len(calls) > len(messages) - 1 - i:
            return messages[:i]
        break
    return messages


# a branch spec key -> the session-file setting it overrides ('messages' is
# the conversation itself, handled apart). the names an Agent.clone takes.
_BRANCH_SETTINGS = {}
_BRANCH_SETTINGS["model"] = "model"
_BRANCH_SETTINGS["system_prompt"] = "system_prompt_base"
_BRANCH_SETTINGS["tools"] = "selected_tools"
_BRANCH_SETTINGS["skills"] = "skills"
_BRANCH_SETTINGS["reasoning_effort"] = "reasoning_effort"
_BRANCH_SETTINGS["temperature"] = "temperature"
_BRANCH_SETTINGS["max_steps"] = "max_steps"


def _branch_payload(payload, overrides, busy):
    """the session file a branch is launched from, made from its source's
    saved `payload`. overrides is the branch spec: a key present wins - even
    with a None/empty value - and an absent key inherits; an unknown key
    raises ValueError. the conversation is the source's, cut back to its last
    finished step when the source is `busy` (see _clone_point), unless the
    spec gives one. the composed system message is dropped (a loading agent
    derives its own), and the branch starts with no sub-agents of its own."""
    overrides = overrides or {}
    for key in overrides:
        if key == "messages" or key in _BRANCH_SETTINGS: continue
        raise ValueError(f"branch override {key!r} is not one of "
                         f"{('messages',) + tuple(_BRANCH_SETTINGS)}")
    messages = []
    for message in (payload.get("messages") or []):
        if message.get("role") == "system" and not messages: continue
        messages.append(message)
    if "messages" in overrides:
        messages = list(overrides["messages"] or [])
    elif busy:
        messages = _clone_point(messages)
    settings = dict(payload.get("settings") or {})
    for key, setting in _BRANCH_SETTINGS.items():
        if key not in overrides: continue
        value = overrides[key]
        if key in ("tools", "skills"):
            value = list(value or [])
        settings[setting] = value
    branch = {}
    branch["version"] = payload.get("version")
    branch["messages"] = messages
    branch["children"] = []
    branch["settings"] = settings
    return branch


def _branch_agent(client, shared, overrides=None):
    """launch a branch of the agent behind `client`: a new agent built from
    that agent's own save, reshaped by `overrides` (see _branch_payload).
    the save is a throwaway file - the branch writes its own session on its
    first turn, not at the moment it is forked. raises ValueError for a bad
    spec, OSError when the source could not be saved or read."""
    from cai.agent import _new_name
    from cai.session import SessionsRegistry

    busy = bool(client.get_info().get("busy"))
    directory = tempfile.mkdtemp(prefix="cai-branch-")
    try:
        # the file's stem is the name the loading agent takes.
        path = os.path.join(directory, f"{_new_name()}.flow")
        if not client.save(path):
            raise OSError("the agent could not be saved")
        payload = SessionsRegistry.read_flow(path)
        SessionsRegistry.write_flow(path, _branch_payload(payload, overrides, busy))
        return _agent_from_session(shared, path)
    finally:
        shutil.rmtree(directory, ignore_errors=True)


def _agent_from_session(shared, path):
    """a new agent for this TUI, loaded from the session file at `path`: its
    name is the file's stem, so it autosaves back to a session of that name.
    it is built the way the TUI's first agent is - the shared env, the TUI's
    hooks - and gets a scratch directory of its own."""
    from cai.agent import Agent

    agent = Agent(name=os.path.splitext(os.path.basename(path))[0],
                  env=shared.env,
                  hooks=shared.hooks,
                  tool_result_max_chars=shared.env.settings.tool_result_max_chars)
    try:
        agent.load(path)
    except Exception:
        agent.close()
        raise
    return agent


def _serve(agent):
    """serve an agent this process built on its own socket."""
    from cai.wired_agent import UnixWiredAgent

    server = UnixWiredAgent(agent)
    threading.Thread(target=server.serve, daemon=True, name="cai-tui-serve").start()
    return server


def _retire(server):
    """stop serving an agent this process owns, and close it."""
    server.close()
    try:
        server.agent.close()
    except Exception:
        log.exception("closing agent %r failed", server.agent.name)


# the tab line's colours, after vim's: the current tab stands out on the
# terminal's own background, the others and the unused width sit on a bar.
_TAB_CURRENT = '\033[1;38;5;45m'


_TAB_OTHER = '\033[38;5;250;48;5;238m'


_TAB_FILL = '\033[48;5;238m'


# the longest label a tab shows before it is cut.
_TAB_LABEL_WIDTH = 24


def _tab_label(display_name, prompt, fallback):
    """what a tab is called on the tab line: the name the user gave its
    agent (:name - get_info 'display_name'), else the start of the first
    prompt typed in its conversation (get_info 'first_prompt'), else
    fallback (the agent's id) for a conversation that has neither yet."""
    if display_name:
        return _clip_head(display_name, _TAB_LABEL_WIDTH)
    if not prompt:
        return fallback
    return _clip_head(prompt, _TAB_LABEL_WIDTH)


def _tab_line_cells(labels, states, current):
    """the tab line as (text, sgr) segments, one per tab: ' N label ' with
    the current tab highlighted. states is one marker per tab - '' idle,
    '…' running, '?' waiting for an answer, '+' finished since it was last
    looked at - shown after the number, where vim shows its '+'."""
    cells = []
    for i, label in enumerate(labels):
        sgr = _TAB_OTHER
        if i == current:
            sgr = _TAB_CURRENT
        cells.append((f" {i + 1}{states[i]} {label} ", sgr))
    return cells


class _Tab:
    """one tab: a client of one served agent - its own connections to the
    agent's socket, its own Screen (conversation, input draft, scroll
    position) and the threads that feed it. tabs share nothing but the
    terminal, the env and the models registry, so a tab in the background
    keeps running and its screen keeps filling - it just is not painted until
    it comes to the front.

    a tab is built from a socket path and reaches its agent only over the
    wire, so the agent may live anywhere. `server` is the UnixWiredAgent this
    tab owns - an agent this process built for it (see serving), closed with
    the tab - or None for an agent served elsewhere, which outlives the tab:
    closing such a tab only disconnects. a tab that attaches to another agent
    (attach - :agents) hands the one it owned to `tabs`, which keeps serving
    it until the TUI quits."""

    def __init__(self, path, shared, tabs, server=None):
        self.shared = shared
        self.tabs = tabs
        self.server = server
        self.client = AgentClient(path, tab=self)
        try:
            self.screen = Screen()
        except OSError:
            self.client.close()
            raise
        self.screen.set_palette_commands(shared.palette, shared.arg_commands)
        self.screen.set_cmd_completions(shared.completions)
        self.jobs = _Jobs()
        self.stop = threading.Event()
        info = self.client.get_info()
        self.model = info.get("model", "")
        # what the tab line calls this tab; kept current by the poll loop.
        self.label = ""
        self.note_info(info)
        self.status = _Status(self.screen, self.model, shared.registry, shared.fallback_limit)
        self.status.refresh()   # initial idle paint, before the status thread takes over
        self.screen.set_interrupt_handler(self._on_interrupt)
        self.screen.set_recall_handler(self._on_recall)
        self.pending = _Pending(self.screen)
        self.worker = _Worker(self.client, self.screen, self.jobs, self.stop, self.status,
                              shared.env.settings, self.pending)
        # an agent served elsewhere may be mid-turn: the stream only announces
        # what happens next, so the turn already in flight is taken up here.
        if info.get("busy"):
            self.worker.adopt_running(info)
        self.worker.start()
        self.status_loop = _StatusLoop(self.status, self.stop)
        self.status_loop.start()
        self.status_panel = _StatusPanel(self.screen, self.client, self.pending)
        self.poll_loop = _PollLoop(self.screen, self.client, self.stop, self.pending,
                                   _AgentChips(self.screen), self.status_panel, tabs,
                                   tab=self)
        # the tab bar's markers: a run seen in flight on the last tick, and a
        # run that finished while the tab was in the background.
        self.was_busy = False
        self.unseen = False
        # work a background thread hands to the main thread (see call_soon).
        self.todo = collections.deque()

    @classmethod
    def serving(cls, agent, shared, tabs):
        """a tab over an agent this process built: serve it on its own socket
        and open the tab on that. the tab owns the server and closes it."""
        server = _serve(agent)
        try:
            return cls(server.path, shared, tabs, server=server)
        except Exception:
            server.close()
            raise

    def _move_to(self, path, server):
        """point this tab at the agent served at `path` - `server` when this
        process serves it, None when it is served elsewhere - and let go of
        the one it was on: an agent the tab owned is closed, one served
        elsewhere runs on. the client object stays the same, so everything
        holding it (the threads, a command's ctx.client) follows."""
        self.client.move(path)
        old = self.server
        self.server = server
        if old is not None:
            _retire(old)
        self.note_info(self.client.get_info())

    def attach(self, name):
        """point this tab at the live agent `name`, making it a full client
        of it: its conversation, prompts and steers typed here, its run
        interrupted with Ctrl-C, its questions answered, :messages / :tools
        and the rest. the agent the tab was on is only let go of, never
        closed: one this process serves is handed to the tabs, which keep it
        running - whatever it was doing - until the TUI quits, and it is taken
        back (owned by this tab again) when the tab attaches to it later.
        raises OSError, the tab staying where it was, when nobody serves
        `name`."""
        from cai.agents_registry import AgentsRegistry

        path = AgentsRegistry.sock_path(name)
        if self.client.path == path:
            return
        self.client.move(path)
        left = self.server
        self.server = self.tabs.take(path)
        if left is not None:
            self.tabs.keep(left)
        info = self.client.get_info()
        self.note_info(info)
        self.model = info.get("model", "")
        self.status.set_model(self.model)
        self.status.set_tokens(info.get("tokens", 0))
        self.screen.clear_buffer()
        _replay_messages(self.screen, self.client.get_messages(), self.shared.env.settings)
        note = f"[attached to {name} — :q detaches, the agent runs on]\n"
        if self.server is not None:
            note = f"[attached to {name}]\n"
        self.screen.write(note, kind=Screen.META, block=True)

    def _leaving_a_run(self):
        """whether moving this tab now would kill a run: leaving an agent the
        tab owns closes it, so that waits until it is idle. an agent served
        elsewhere runs on without the tab and can be left at any time."""
        if self.server is None:
            return False
        if not self.server.agent.busy():
            return False
        log.warning("agent %r is mid-run: not leaving it", self.server.agent.name)
        return True

    def branch(self, overrides=None):
        """leave this tab's agent for a fresh branch of it (AgentClient.clone
        - :new, a checkpoint). returns the branch's info ({'name': ...}), or
        None when it could not be launched, the tab staying where it was -
        as it does while its own agent is mid-run (see _leaving_a_run)."""
        if self._leaving_a_run():
            return None
        try:
            agent = _branch_agent(self.client, self.shared, overrides)
        except Exception:
            log.exception("branching the session failed")
            return None
        server = _serve(agent)
        try:
            self._move_to(server.path, server)
        except OSError:
            log.exception("moving to the branch failed")
            _retire(server)
            return None
        info = {}
        info["name"] = agent.name
        return info

    def open_session(self, path):
        """leave this tab's agent for the session saved at `path`
        (AgentClient.load - :load, :sessions, --continue). a session's name
        is its file's stem, and a name has one live agent at most: when that
        session is already being served - by another tab, a headless process
        - the tab attaches to that agent instead of launching a second one
        to write the same file. returns whether the tab moved; it does not
        while its own agent is mid-run (see _leaving_a_run)."""
        from cai.agents_registry import AgentsRegistry

        if self._leaving_a_run():
            return False
        name = os.path.splitext(os.path.basename(path))[0]
        if self.client.get_info().get("name") == name:
            return True     # already on that session
        live = AgentsRegistry.sock_path(name)
        try:
            self._move_to(live, None)
            return True
        except OSError:
            pass            # nobody serves it: launch it
        try:
            agent = _agent_from_session(self.shared, path)
        except Exception:
            log.exception("loading session %r failed", path)
            return False
        server = _serve(agent)
        try:
            self._move_to(server.path, server)
        except OSError:
            log.exception("moving to session %r failed", path)
            _retire(server)
            return False
        return True

    def note_info(self, info):
        """take what a get_info reply says about how this tab is labelled.
        an empty reply (the agent did not answer) leaves the label alone."""
        if not info: return
        self.label = _tab_label(info.get("display_name"),
                                info.get("first_prompt", ""),
                                info.get("name", ""))

    def call_soon(self, fn):
        """run fn on the main thread the next time this tab is in front: a
        blocked prompt() is woken for it, and one not yet entered returns at
        once. how a background thread gets at the terminal (the editor). a
        tab closed first never runs it."""
        self.todo.append(fn)
        self.screen.abort_prompt()

    def _on_interrupt(self):
        # Ctrl-C on an empty prompt: cancel an in-flight run if there is one,
        # and tell the screen we consumed the interrupt so it skips its quit
        # double-tap. otherwise let the default handling run.
        if self.screen.busy:
            self.worker.mark_interrupted()
            self.client.interrupt()
            return True
        return False

    def _on_recall(self):
        # Ctrl-X: take back the last user prompt (e.g. one just Ctrl-C'd before
        # the model answered). only when idle and the conversation actually ends
        # on a plain user message - an interrupted turn that left a partial
        # assistant reply, or a mid-run conversation, is left untouched. returns
        # the text for the screen to drop into the input box; None does nothing.
        if self.screen.busy:
            return None
        msgs = self.client.get_messages()
        if not msgs:
            return None
        last = msgs[-1]
        if last.get("role") != "user":
            return None
        if origin_of(last) is not None:
            return None     # a sub-agent's report, not a prompt the user typed
        content = last.get("content")
        if not isinstance(content, str):
            return None
        self.client.set_messages(msgs[:-1])
        return content

    def marker(self):
        """the tab bar marker for this tab's state."""
        if self.screen.awaiting_answer:
            return "?"
        if self.screen.busy:
            return "…"
        if self.unseen:
            return "+"
        return ""

    def close(self, restore_terminal):
        """stop the tab's threads and connections and close its screen. an
        agent this tab owns is closed by the caller (_Tabs) once the threads
        are down; one served elsewhere is only disconnected from and runs
        on."""
        self.stop.set()
        self.jobs.put(None)
        if self.server is not None:
            self.server.close()
        self.worker.join(timeout=2)
        self.status_loop.join(timeout=2)
        self.poll_loop.join(timeout=2)
        self.client.close()
        self.screen.close(restore_terminal=restore_terminal)


class _Tabs:
    """the open tabs and which one is in front. every switch happens on the
    main thread, between two prompt() calls; the poll loops only read (the
    tab bar), under the lock."""

    def __init__(self):
        self._lock = threading.Lock()
        self._items = []
        self._index = 0
        self._painted = None   # (screen, cells) of the last tab line painted
        # socket path -> server: the agents this process serves that no tab
        # owns any more (see keep).
        self._kept = {}

    def keep(self, server):
        """take over an agent a tab owned and left for another (_Tab.attach):
        it stays served, and running, until the TUI quits or a tab attaches
        to it again and takes it back."""
        self._kept[server.path] = server

    def take(self, path):
        """hand back the kept agent served at `path` to a tab that attached
        to it, or None when this process keeps no such agent."""
        return self._kept.pop(path, None)

    @property
    def current(self):
        return self._items[self._index]

    def count(self):
        return len(self._items)

    def at(self, index):
        """the tab at index (0-based), or None."""
        if 0 <= index < len(self._items):
            return self._items[index]
        return None

    def all(self):
        """the open tabs in tab line order (a copy)."""
        with self._lock:
            return list(self._items)

    def number(self, tab):
        """tab's 1-based number on the tab line, or 0 once it is closed."""
        if tab in self._items:
            return self._items.index(tab) + 1
        return 0

    def add(self, tab):
        """put tab right after the current one and bring it to the front. its
        Screen was just created, so it already owns the terminal."""
        with self._lock:
            if self._items:
                self._index += 1
            self._items.insert(self._index, tab)
        self.refresh_bar()

    def leave(self):
        """send the current tab to the background, ahead of a switch or of a
        new tab's Screen taking the terminal."""
        tab = self.current
        tab.status_panel.hide()
        tab.was_busy = tab.screen.busy
        tab.screen.background()

    def switch(self, delta):
        """go delta tabs right (wrapping), like gt / gT."""
        if len(self._items) < 2: return
        self.leave()
        with self._lock:
            self._index = (self._index + delta) % len(self._items)
        self._arrive()

    def _arrive(self):
        tab = self.current
        tab.unseen = False
        self.refresh_bar()
        tab.screen.foreground()

    def close_current(self):
        """close the tab in front and land on its neighbour. the last tab is
        closed too (the terminal is restored) - the caller is quitting."""
        tab = self.current
        last = len(self._items) == 1
        tab.close(restore_terminal=last)
        with self._lock:
            self._items.remove(tab)
            if self._index >= len(self._items):
                self._index = max(0, len(self._items) - 1)
        self._close_agent(tab)
        if last:
            self._retire_kept()
            return
        self._arrive()

    def close(self, tab):
        """close a tab in the background (ctx.tabs.close - :merge); the tab in
        front stays in front and keeps the terminal. the tab in front goes
        through close_current."""
        front = self.current
        if tab is front:
            self.close_current()
            return
        tab.close(restore_terminal=False)
        with self._lock:
            self._items.remove(tab)
            self._index = self._items.index(front)
        self._close_agent(tab)
        self.refresh_bar()

    def close_all(self):
        """quit: close the background tabs, then the one in front, which
        gives the terminal back."""
        front = self.current
        for tab in list(self._items):
            if tab is front: continue
            tab.close(restore_terminal=False)
        front.close(restore_terminal=True)
        tabs = self._items
        with self._lock:
            self._items = []
        for tab in tabs:
            self._close_agent(tab)
        self._retire_kept()

    def _retire_kept(self):
        """the TUI is quitting: close the agents it kept serving with no tab
        on them (see keep)."""
        kept = list(self._kept.values())
        self._kept.clear()
        for server in kept:
            _retire(server)

    def _close_agent(self, tab):
        """close a closed tab's agent, when the tab owned one (an agent
        served elsewhere is not this process's to close). its scratch
        directory goes with it: every agent has its own, a branch included."""
        if tab.server is None: return
        tab.server.agent.close()

    def refresh_bar(self):
        """repaint the tab line on the tab in front, when it changed. like
        vim's, it takes the top row only while there is more than one tab;
        with one tab the screen is as it always was. also where a background
        tab's finished run is noticed (the '+' marker)."""
        with self._lock:
            if not self._items: return
            states = []
            for i, tab in enumerate(self._items):
                if i != self._index:
                    busy = tab.screen.busy
                    if tab.was_busy and not busy:
                        tab.unseen = True
                    tab.was_busy = busy
                states.append(tab.marker())
            screen = self._items[self._index].screen
            cells = None
            if len(self._items) > 1:
                labels = []
                for tab in self._items:
                    # what each tab's own poll loop last read (note_info): no
                    # wire round trip here, under the lock.
                    labels.append(tab.label)
                cells = _tab_line_cells(labels, states, self._index)
            if self._painted == (screen, cells): return
            self._painted = (screen, cells)
            screen.set_tabline(cells, _TAB_FILL)


class _Shared:
    """what every tab is built from: the env, the models registry, the
    command palette, the store the :requests view reads, and the hooks every
    agent this TUI launches is constructed with (autosave, request records)."""

    def __init__(self, env, registry, fallback_limit, palette, arg_commands, completions,
                 requests, hooks=None):
        self.env = env
        self.hooks = list(hooks or [])
        self.registry = registry
        self.fallback_limit = fallback_limit
        self.palette = palette
        self.arg_commands = arg_commands
        self.completions = completions
        self.requests = requests


def _open_clone_tab(tabs):
    """Ctrl-W T / :checkout: branch the current tab's agent - conversation,
    model, skills, tools - into a new agent in a new tab, and bring it to
    the front. the branch is its own session (its own name, autosave file
    and scratch directory) from here on. a tab branched mid-run gets the
    conversation as of the last finished step; the run carries on in the
    original tab."""
    source = tabs.current
    info = source.client.get_info()
    try:
        branch = _branch_agent(source.client, source.shared)
    except Exception as e:
        log.exception("branching the session failed")
        source.screen.write(f"[error: could not open a tab: {type(e).__name__}: {e}]\n",
                            kind=Screen.ERROR, block=True)
        return
    tabs.leave()
    try:
        tab = _Tab.serving(branch, source.shared, tabs)
    except Exception as e:
        log.exception("opening a tab failed")
        branch.close()
        source.screen.foreground()
        source.screen.write(f"[error: could not open a tab: {type(e).__name__}: {e}]\n",
                            kind=Screen.ERROR, block=True)
        return
    tabs.add(tab)
    _replay_messages(tab.screen, tab.client.get_messages(), source.shared.env.settings)
    tab.status.set_tokens(info.get("tokens", 0))
    tab.screen.write(f"[tab {tabs.count()} — cloned from {info.get('name', '')}]\n",
                     kind=Screen.META, block=True)
    tab.poll_loop.start()


def _close_tab(ctx):
    """:tabclose - and :q / :quit, which leave the TUI from the last tab."""
    if ctx.tabs.count() > 1:
        ctx.tabs.close_current()
        return False
    if ctx.head == "tabclose":
        ctx.note("the last tab — :q to quit")
        return False
    return True


# the tab commands, in palette order after the session's (cai.tui.commands).
_TAB_COMMANDS = [
    _Command("checkout", "branch this session into a new tab (Ctrl-W T)",
             lambda ctx: _open_clone_tab(ctx.tabs)),
    _Command("tabnext", "go to the next tab (gt)", lambda ctx: ctx.tabs.switch(1)),
    _Command("tabprev", "go to the previous tab (gT)", lambda ctx: ctx.tabs.switch(-1)),
    _Command("tabclose", "close this tab", _close_tab),
    _Command("quit", "close this tab; exit when it is the last one", _close_tab, aliases=("q",)),
    _Command("qa", "exit, closing every tab", lambda ctx: True, aliases=("qall",)),
]
