"""session: the on-disk conversation format behind Agent.save / Agent.load.

A ".flow" file is a small JSON document - the same shape the reference frontend
uses - holding a conversation plus the settings needed to resume it:

    {
      "version": 3,
      "messages": [ {"role": "system", ...}, {"role": "user", ...}, ... ],
      "children": [ <name>, ... ],           # ids of the sub-agents this one launched
      "display_name": <str|null>,            # what the user called the agent (:name)
      "settings": {
        "system_prompt_base": <str|null>,   # the user-supplied base prompt
        "skills":           [<name>, ...],
        "selected_tools":   [<name>, ...],   # names only; callables don't serialise
        "model":            <str|null>,
        "reasoning_effort": <str|null>,
        "temperature":      <float|null>,
        "max_steps":        <int|null>
      }
    }

A child's id is its own '<name>.flow' stem, so the saved sessions form a tree:
the :sessions picker links each flow to the children it declares (see
tui._session_tree_nodes). Only the downward edge is stored - a child does not
record its parent.

The leading system message is the *composed* prompt (base + skills) for a
portable, human-readable record; on load it is dropped and the prompt is
re-derived from system_prompt_base + skills, so the base stays the single source
of truth. Files live in ~/.config/cai/sessions/ named by the agent's id
('<name>.flow', the reference's '<run_id>.flow' convention) - but any path may be
given.

SessionsRegistry is a static class (no instances): it owns the sessions folder
and the flow format, so its methods read like SessionsRegistry.session_path(name)
- the same shape as AgentsRegistry.
"""
import os
import json
import logging
from datetime import datetime

from cai import config


log = logging.getLogger("cai")


class SessionsRegistry:
    """manages ~/.config/cai/sessions/ and the .flow format. all methods are
    static; the class is a namespace, not a value."""

    FLOW_VERSION = 3

    @staticmethod
    def sessions_dir():
        return os.path.join(config.config_dir(), "sessions")

    @staticmethod
    def session_path(name):
        """the flow path for an agent, named by its id - '<name>.flow' under the
        sessions dir (the reference's '<run_id>.flow' convention, no timestamp).
        a stable per-agent file, so re-saving the same agent overwrites its own."""
        return os.path.join(SessionsRegistry.sessions_dir(), f"{name}.flow")

    @staticmethod
    def prune(max_mb):
        """delete the oldest .flow files until the sessions dir is at or under
        max_mb. a non-positive cap disables pruning; the newest sessions are
        always kept, so the session that just saved survives."""
        if not max_mb or max_mb <= 0:
            return
        cap = max_mb * 1024 * 1024
        total = 0
        for path in SessionsRegistry.list_sessions():
            try:
                size = os.path.getsize(path)
            except OSError:
                continue
            total += size
            if total <= cap:
                continue
            try:
                os.remove(path)
            except OSError:
                pass

    @staticmethod
    def has_real_messages(messages):
        """True when messages holds anything worth saving (a non-system turn)."""
        for message in messages:
            if message.get("role") != "system":
                return True
        return False

    @staticmethod
    def flow_payload(messages,
                     system_prompt,
                     system_prompt_base,
                     skills,
                     selected_tools,
                     model,
                     reasoning_effort=None,
                     temperature=None,
                     max_steps=None,
                     children=None,
                     display_name=None):
        """build the flow JSON payload. system_prompt (the composed prompt) is
        prepended as a leading system message when set; system_prompt_base is
        what actually round-trips. children is the ids of the sub-agents this
        agent launched, stored so the :sessions picker can rebuild the tree.
        display_name is what the user called the agent (None when nothing):
        the picker shows it in the session's label."""
        full = list(messages)
        if system_prompt:
            lead = {}
            lead["role"] = "system"
            lead["content"] = system_prompt
            full = [lead] + full

        settings = {}
        settings["system_prompt_base"] = system_prompt_base
        settings["skills"] = list(skills)
        settings["selected_tools"] = list(selected_tools)
        settings["model"] = model
        settings["reasoning_effort"] = reasoning_effort
        settings["temperature"] = temperature
        settings["max_steps"] = max_steps

        payload = {}
        payload["version"] = SessionsRegistry.FLOW_VERSION
        payload["messages"] = full
        payload["children"] = list(children or [])
        payload["display_name"] = display_name
        payload["settings"] = settings
        return payload

    @staticmethod
    def write_flow(path, payload):
        """write payload to path atomically (tmp + replace), creating the dir."""
        directory = os.path.dirname(path)
        if directory:
            os.makedirs(directory, exist_ok=True)
        tmp = path + ".tmp"
        with open(tmp, "w") as f:
            json.dump(payload, f, indent=2)
        os.replace(tmp, path)

    @staticmethod
    def read_flow(path):
        """parse a .flow file into its payload dict."""
        with open(path) as f:
            return json.load(f)

    @staticmethod
    def list_sessions():
        """saved .flow paths under the sessions dir, newest first."""
        try:
            names = os.listdir(SessionsRegistry.sessions_dir())
        except OSError:
            return []
        paths = []
        for name in names:
            if not name.endswith(".flow"): continue
            paths.append(os.path.join(SessionsRegistry.sessions_dir(), name))
        paths.sort(key=os.path.getmtime, reverse=True)
        return paths

    @staticmethod
    def session_stamp(path):
        """the date half of a picker label, from the file's mtime."""
        try:
            return datetime.fromtimestamp(os.path.getmtime(path)).strftime("%Y-%m-%d %H:%M")
        except OSError:
            return os.path.basename(path)

    @staticmethod
    def session_label(path, payload=None):
        """one-line picker label: '<date>  (<n> msgs)  <first user snippet>',
        the snippet preceded by '<display name> - ' for a session the user
        named (:name). payload is the parsed flow when the caller already
        holds it (the sessions index reads each file once); else it is read
        here."""
        stamp = SessionsRegistry.session_stamp(path)
        if payload is None:
            try:
                payload = SessionsRegistry.read_flow(path)
            except (OSError, ValueError):
                return stamp

        convo = []
        for message in (payload.get("messages") or []):
            if message.get("role") == "system": continue
            convo.append(message)

        first_user = ""
        for message in convo:
            if message.get("role") != "user": continue
            if message.get("_origin"): continue      # a sub-agent report
            first_user = str(message.get("content", ""))
            break

        snippet = " ".join(first_user.split())[:60]
        display_name = payload.get("display_name")
        if display_name:
            snippet = f"{display_name} - {snippet}".rstrip(" -")
        return f"{stamp}  ({len(convo)} msgs)  {snippet}".rstrip()


def autosave_hooks(settings):
    """the (event, fn) hooks that persist an agent to its '<name>.flow' on
    every conversation change - what a long-lived agent (a TUI tab, a
    `cai --headless` agent) is constructed with, so its session survives it.

    AFTER_RUN (the final answer landed) and MESSAGES_MUTATED (tool results
    appended mid-run, plus out-of-run edits like a :history fork) together
    cover every change a run makes: a no-tool turn ends in AFTER_RUN; a tool
    step appends results and fires MESSAGES_MUTATED. loading a session fires
    MESSAGES_LOADED, not MESSAGES_MUTATED, so a plain load - whose messages
    came straight off disk - is not written back and does not bump the file's
    mtime. the agent comes through ctx.data, and the hook runs on the thread
    driving the run, so it sees a consistent conversation.

    `settings` is the live cai.settings: auto_save_sessions is read on every
    save, so flipping it in :config takes effect at once."""
    from cai.hooks import HookEvent

    def _autosave(ctx):
        if not settings.auto_save_sessions: return
        saved = (ctx.data or {}).get("agent")

        if saved is None: return
        if not SessionsRegistry.has_real_messages(saved.get_messages()): return

        try:
            saved.save()
            SessionsRegistry.prune(settings.max_sessions_mb)
        except OSError:
            pass

    hooks = []
    hooks.append((HookEvent.AFTER_RUN, _autosave))
    hooks.append((HookEvent.MESSAGES_MUTATED, _autosave))
    return hooks
