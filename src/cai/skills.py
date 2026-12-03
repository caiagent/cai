"""skills: load skill files into a SkillsRegistry that layers prompt fragments
and tools onto an existing ToolsRegistry.

A skill is a markdown file <name>.md, resolved from the Environment's skill
dirs - each extension's skills/ dir first, then the builtins shipped with cai
(builtins/skills/ inside the package). Everything before the first '---' line is
a header of 'key: value' lines; everything after is the prompt body. Header
fields:

  name:   <skill name>             the added first field, naming the skill
  tools:  <tool>, <tool>, ...      MCP tool refs to expose ('<mcp>__<tool>')
  skills: <skill>, <skill>, ...    other skills to activate first (recursive)

Activating a skill unions its tools into the ToolsRegistry it was built against
and appends its prompt body to the combined system prompt. `skills:` are
activated first (foundation-first), and each skill loads at most once. The
install-wide catalogue (which skills exist) is the env's:
env.available_skills() lists it.

A skill body may carry {{name}} slots - holes filled fresh on every read of
system_prompt (once per turn), so a skill can push live state to the model
instead of making it act to fetch it. A few names are builtin: {{tools}} (the
currently selected tools' signatures), {{allowed_paths}} (the
CAI_ALLOWED_PATHS grants, one per line, "(none)" without any), and
{{python_sandbox}} (whether the python tool runs behind a sandbox
registered with cai.sandbox, and what that means for a snippet); any other name
resolves to a filler registered via the cai.slot decorator, called with a
SlotContext:

    @cai.slot
    def notes(ctx):
        return read_store()          # -> fills {{memory__notes}}

A filler registered while an extension loads is namespaced
'<extension>__<name>' like a tool. It should be fast - it runs every turn. An
unknown slot fills empty (warned); a filler that raises fills with an error
marker (logged) - one bad slot never breaks the turn."""
from __future__ import annotations

import os
import re
import logging
from dataclasses import dataclass

from cai import paths
from cai.environment import Environment


log = logging.getLogger("cai")


# a {{name}} hole in a skill body: a builtin ({{tools}}, {{allowed_paths}},
# {{python_sandbox}}) or a cai.slot filler.
_SLOT_RE = re.compile(r"\{\{([A-Za-z0-9_]+)\}\}")


@dataclass(frozen=True)
class SlotContext:
    """passed to every slot filler. `agent` is the live Agent whose prompt is
    being built (messages, model, scratch, env are all reachable from it), or
    None for a registry built without one; `skill` is the name of the skill
    whose body carries the slot."""
    agent: object
    skill: str


def slot(fn):
    """decorator: register a skill-body slot filler on the current Environment,
    e.g.

        @cai.slot
        def notes(ctx):
            \"\"\"fills {{notes}} ({{<extension>__notes}} in a bundle).\"\"\"
            return "\\n".join(read_store())

    the slot's name is the function's __name__ (namespaced
    '<extension>__<name>' when an extension is being loaded). it lands on the
    env being load()ed - else the process default - so once Environment.load()
    imports the extensions, any skill body on that env can carry the
    {{name}} hole. called with a SlotContext on every system_prompt read."""
    Environment.target().register_slot(fn)
    return fn


@dataclass
class Skill:
    name: str
    tools: list
    skills: list
    body: str


def _allowed_paths_slot():
    """fills {{allowed_paths}}: the working directory by its real path, then
    the CAI_ALLOWED_PATHS grants labelled as extras on top of it, then the
    CAI_DISALLOWED_PATHS denies - realpath'd, the same lists safe_path
    honours. naming the cwd keeps the model from mistaking a grant
    for its working directory."""
    lines = [f"working directory (relative paths resolve here): {os.path.realpath(os.getcwd())}"]
    granted = paths.allowed_paths()
    if not granted:
        lines.append("extra granted paths: (none)")
    else:
        lines.append("extra granted paths, in addition to the working directory (not your cwd):")
        for root in granted:
            lines.append(f"- {root}")
    denied = paths.disallowed_paths()
    if not denied:
        lines.append("denied paths: (none)")
    else:
        lines.append("denied paths (never touch, even inside the above):")
        for root in denied:
            lines.append(f"- {root}")
    return "\n".join(lines)


# what the python skill tells the model about where a snippet runs. that is
# decided by the sandbox registered for the python tool (cai.sandbox), which
# cai cannot see into - hence a slot, filled on every read, that says only
# what cai knows: whether there is one.
_PYTHON_SANDBOXED = """\
- A snippet - and any program it runs (`subprocess` & co) - runs inside a
  sandbox the user set up. Which files exist, which are writable and whether
  there is network are whatever that sandbox allows: a missing file, a
  permission error or a failed connection is most likely the sandbox and not
  a bug in your code. Report it; do not try to get around it.
- Relative paths resolve in the working directory: {cwd}
- Scratch (`os.environ['CAI_SCRATCH']`, also `TMPDIR`) is there for
  intermediates and for passing state between calls.
- To change or perform anything the sandbox does not allow - use the
  provided dedicated tools."""

_PYTHON_UNSANDBOXED = """\
- No sandbox: a snippet runs as an ordinary process of the user's. It may read
  and write any file the user can, use the network, and run any program
  (`subprocess` & co) - nothing is confined.
- Relative paths resolve in the working directory: {cwd}
- Scratch (`os.environ['CAI_SCRATCH']`, also `TMPDIR`) is there for
  intermediates and for passing state between calls."""


def _python_sandbox_slot(env):
    """fills {{python_sandbox}}: the python skill's rules about where a
    snippet runs - behind the sandbox `env` has registered for the python
    tool, or as a plain process when it has none."""
    text = _PYTHON_UNSANDBOXED
    if env.sandbox_for("python") is not None:
        text = _PYTHON_SANDBOXED
    return text.format(cwd=os.path.realpath(os.getcwd()))


def _skill_path(name, dirs):
    """resolve <name>.md to a source file, searching `dirs` in order (the env's
    skill dirs: extensions first, then the bundled builtins). None when no dir
    has it."""
    filename = name + ".md"
    for directory in dirs:
        path = os.path.join(directory, filename)
        if os.path.exists(path):
            return path
    return None


def _split_csv(value):
    items = []
    for part in value.split(","):
        part = part.strip()
        if not part: continue
        items.append(part)
    return items


def _parse_skill(text):
    """split a skill file into its header fields and prompt body. a file with no
    '---' line is all body, declaring no tools and no uses."""
    lines = text.splitlines()
    sep_index = None
    for i, line in enumerate(lines):
        if line.strip() != "---": continue
        sep_index = i
        break

    header = {}
    body = text
    if sep_index is not None:
        body = "\n".join(lines[sep_index + 1:])
        for line in lines[:sep_index]:
            if ":" not in line: continue
            key, value = line.split(":", 1)
            header[key.strip()] = value.strip()

    return Skill(name=header.get("name", ""),
                 tools=_split_csv(header.get("tools", "")),
                 skills=_split_csv(header.get("skills", "")),
                 body=body)


def _read_skill(name, dirs):
    path = _skill_path(name, dirs)
    if path is None:
        return None
    with open(path) as f:
        text = f.read()
    return _parse_skill(text)


class SkillsRegistry:
    """The skills activated for an Agent/Run: their combined prompt plus the
    tools they pull into the ToolsRegistry they were built against. Like
    ToolsRegistry, but it always works on a ToolsRegistry passed in - activating a
    skill extends that same registry object in place. Skill files resolve
    against the env's skill dirs."""

    def __init__(self, tools_registry, env=None, agent=None):
        self.env = env or Environment.default()
        self.tools_registry = tools_registry
        # the Agent whose prompt this registry feeds, handed to slot fillers
        # via SlotContext. None for a registry built without one (tests,
        # embedders) - fillers must tolerate that.
        self.agent = agent
        # the active skill names, in activation order: this registry is the
        # single source of truth for which skills are on. dependency skills
        # (pulled via a `skills:` header) and unresolved names are kept too, so
        # names() round-trips through set_skills.
        self._names = []
        # name -> Skill for the resolved skills, foundation-first by insertion
        # (a skill is recorded after its dependencies), for the combined prompt
        # and for knowing which tools to drop on remove().
        self._skills = {}

    @classmethod
    def for_skills(cls, skills=None, *, tools_registry, env=None, agent=None):
        """activate `skills` (recursively, via each skill's `skills:` header)
        against `tools_registry`, which is extended in place with every tool the
        skills declare. returns the SkillsRegistry holding the activated skills."""
        registry = cls(tools_registry, env, agent)
        if not skills:
            return registry
        for name in skills:
            registry.add(name)
        return registry

    def names(self):
        """the active skill names, in activation order. includes dependency
        skills and names that resolved to no file, so the list round-trips
        through set_skills."""
        return list(self._names)

    def tools_by_skill(self):
        """{skill name: [the tools its header declares]} for the active
        skills, in activation order. a name that resolved to no file maps
        to an empty list."""
        grouped = {}
        for name in self._names:
            skill = self._skills.get(name)
            if skill is None:
                grouped[name] = []
                continue
            grouped[name] = list(skill.tools)
        return grouped

    def add(self, name):
        """activate a skill (and, first, the skills it builds on), unioning its
        tools into the tool registry. an already-active name is a no-op."""
        if name in self._names:
            return
        self._names.append(name)
        self._activate(name)

    def _activate(self, name):
        """register a skill's tools and record its prompt, after first activating
        the skills it builds on. an unresolved name is warned and skipped, but
        stays in names() (mirroring set_skills's input)."""
        skill = _read_skill(name, self.env.skill_dirs())
        if skill is None:
            self.tools_registry.report_error(f"skill {name!r} not found")
            return
        # foundation first: activate everything this skill builds on, then it.
        for used in skill.skills:
            if used in self._names: continue
            self._names.append(used)
            self._activate(used)
        # select the skill's tools, registering an MCP tool on demand. a tool
        # already registered (e.g. an Agent's sub-agent tools) is just selected.
        for tool_name in skill.tools:
            try:
                self.tools_registry.select(tool_name)
            except ValueError as e:
                self.tools_registry.report_error(f"skill {name!r}: bad tool {tool_name!r}: {e}")
        self._skills[name] = skill

    def remove(self, name):
        """deactivate a skill: drop its name, its prompt, and deselect the tools
        it declared - even one also selected by hand, but not one a skill that
        is still active declares too: that skill keeps working. the tools stay
        registered; dependency skills it pulled in stay active."""
        if name in self._names:
            self._names.remove(name)
        skill = self._skills.pop(name, None)
        if skill is None:
            return
        still_declared = set()
        for other in self._skills.values():
            still_declared.update(other.tools)
        for tool_name in skill.tools:
            if tool_name in still_declared: continue
            self.tools_registry.deselect(tool_name)

    @property
    def system_prompt(self):
        """the activated skills' prompt bodies, foundation-first, slots filled,
        joined - or None when no skill contributed a prompt. each body is led by
        a 'skill: <name>' line, so the model knows the registry name it grants a
        sub-agent by. slots resolve fresh on every read (the loop reads once per
        model call), so a filler's latest state reaches the model without any
        tool call."""
        parts = []
        for name, skill in self._skills.items():
            body = skill.body.strip()
            if not body: continue
            parts.append(f"skill: {name}\n" + self._fill_slots(body, name))
        if not parts:
            return None
        return "\n\n".join(parts)

    def _fill_slots(self, body, skill_name):
        """replace every {{name}} hole in one skill's body: {{tools}} with the
        currently selected tools' signatures, {{allowed_paths}} with the
        CAI_ALLOWED_PATHS grants, {{python_sandbox}} with where the python
        tool runs its snippets, anything else with its cai.slot filler's
        result. an unknown name fills empty (warned); a filler that
        raises fills with an error marker (logged), so one bad slot never
        breaks the turn. a multi-line result inherits the indentation of the
        line carrying the hole, so a list slotted into a markdown bullet stays
        inside the bullet."""
        def fill(match):
            name = match.group(1)
            line_start = body.rfind("\n", 0, match.start()) + 1
            indent = body[line_start:match.start()]
            if indent.strip():
                indent = ""
            return _resolve(name).replace("\n", "\n" + indent)

        def _resolve(name):
            if name == "tools":
                return self.tools_registry.signatures()
            if name == "allowed_paths":
                return _allowed_paths_slot()
            if name == "python_sandbox":
                return _python_sandbox_slot(self.env)
            filler = self.env.slot(name)
            if filler is None:
                self.tools_registry.report_error(f"skill {skill_name!r}: no slot filler for {{{{{name}}}}}")
                return ""
            try:
                result = filler(SlotContext(agent=self.agent, skill=skill_name))
            except Exception as e:
                log.exception("skill %r: slot %r raised", skill_name, name)
                self.tools_registry.report_error(
                    f"skill {skill_name!r}: slot {name!r} raised: {type(e).__name__}: {e}")
                return f"[slot {name!r} failed]"
            if result is None:
                return ""
            return str(result)
        return _SLOT_RE.sub(fill, body)
