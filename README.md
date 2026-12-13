# cai

A small LLM agent, built from scratch layer by layer. One package gives you a
CLI, a full-screen TUI, and a Python SDK — over any OpenAI-compatible endpoint.

```
Layer 0: cai.api    - the OpenAI-compatible HTTP client (the LLM call)
Layer 1: cai.llm    - the core agentic loop (call_llm)
Layer 2: cai.agent  - Agent (persistent conversation) + Run (one-shot execution)
Entry:   cai.cli    - the `cai` command; drops into the TUI (cai.tui) when interactive
```

## Install

```sh
make install        # pip install .
make dev            # pip install -e .[dev]
```

Requires Python >= 3.11.

### Shell completion

```sh
cai completion install      # bash and zsh, whichever you use
cai completion uninstall
```

`install` detects your shells (the login shell, and any whose rc file exists),
writes the completion hook to `~/.config/cai/completion.sh` and adds one line
sourcing it to `~/.bashrc` / `~/.zshrc`, printing each step. Running it again
changes nothing; `--shell bash` names a shell instead of detecting.

## Configuration

Everything lives under `~/.config/cai/`. Two files are required:

```sh
cat > ~/.config/cai/config.json <<'EOF'
{"base_url": "https://openrouter.ai/api/v1", "model": "anthropic/claude-sonnet-4"}
EOF
echo "sk-..." > ~/.config/cai/api_key
```

Nothing is defaulted: a missing or incomplete config stops cai with a clear
message. If `~/.config/cai/SYSTEM.md` or `./SYSTEM.md` exist, they are appended
to the system prompt (then `--system-prompt`, when given).

`config.json` may also carry `reasoning_effort` (a provider's level, e.g.
`"high"`), `temperature` and `max_steps`: the defaults an agent starts with,
the way `model` is. `--reasoning-effort` / `--temperature` / `--max-steps`
override them for a run, and a loaded session keeps the values it was saved
with. `cai.settings` attributes of the same names (see *init.py* below) win
over the file. Left out, no reasoning effort or temperature is sent and a run
has no step limit.

### Themes

`:theme` (also in the Ctrl-P palette) picks the TUI's colour theme: each one is
previewed as you move over it, Enter keeps it and saves it as `"theme"` in
`config.json`, Esc puts the previous one back. `:config` has the same choice as
a row. `default` is your terminal's own colours; the themes that ship with cai
are in `src/cai/builtins/themes/` (dracula, gruvbox, catppuccin, tokyonight,
kanagawa and others).

Your own themes are `~/.config/cai/themes/<name>.json` (a file named like a
shipped theme replaces it). Every key is optional:

```json
{
  "background": "#282A36", "foreground": "#F8F8F2", "cursor": "#F8F8F2",
  "ansi":   {"black": "#21222C", "red": "#FF5555", "bright_black": "#6272A4"},
  "ui":     {"accent": "#BD93F9", "bar_background": "#44475A", "tab_text": "#F8F8F2",
             "chip_pink": "#FF79C6", "chip_yellow": "#F1FA8C", "chip_green": "#50FA7B"},
  "syntax": {"comment": "#6272A4", "keyword": "#FF79C6", "string": "#F1FA8C",
             "number": "#FFB86C", "function": "#8BE9FD", "builtin": "#8BE9FD",
             "deleted": "#FF5555", "code_text": "#F8F8F2"}
}
```

`ansi` takes the eight colour names and their `bright_` forms. `syntax` colours
the markdown extension's code blocks; there `number` is also inline code and
`function` is also links.

A theme works by redefining the terminal's colours (OSC 4/10/11/12) while cai
runs, and restoring them on exit - so it changes what cai's "cyan" looks like,
not which parts are cyan. It needs a terminal that supports those sequences
(iTerm2, kitty, ghostty, WezTerm, tmux 3.3+; not Apple Terminal). Inside tmux
only cai's pane is recoloured.

### init.py

`~/.config/cai/init.py` is optional Python imported on every load, after the
extensions — so its registrations win. Everything the SDK registers works
here: MCP servers, sandboxes, settings, tools, hooks, commands, renderers.

```python
import cai

# MCP servers - local (spawned stdio subprocess) or remote (URL)
cai.mcp_server("github",
               command=["npx", "-y", "@modelcontextprotocol/server-github"],
               env={"GITHUB_TOKEN": "..."})
cai.mcp_server("linear",
               url="https://mcp.linear.app/mcp",
               headers={"Authorization": "Bearer ..."})

# sandboxes - the command a tool process runs behind (see "Sandboxing tool
# processes"): the python tool, an MCP server by name, or "*" for the rest
cai.sandbox("python", ["bwrap", "--ro-bind", "/", "/", "--bind", "{scratch}", "{scratch}",
                       "--tmpfs", "{tokens}", "--unshare-pid", "--proc", "/proc"])

# settings - the same object the TUI's :config overlay edits
cai.settings.show_reasoning = False
cai.settings.tool_result_max_chars = 20_000
cai.settings.auto_save_sessions = True
cai.settings.skills.append("fs")                  # auto-activated on CLI runs
cai.settings.tools.append("github__search_issues")

# run defaults - what an agent starts with unless a flag
# (--reasoning-effort / --temperature / --max-steps) says otherwise. the same
# three keys can be set in config.json instead.
cai.settings.reasoning_effort = "high"
cai.settings.temperature = 0.2
cai.settings.max_steps = 50

# any config.json field can be shadowed from here: a non-None cai.settings
# attribute of the same name wins over the file (model, base_url, ssl_verify,
# default_context_size, python_base, python_venv).
cai.settings.model = "anthropic/claude-sonnet-4"
cai.settings.python_venv = "~/.pyenv/versions/cai-tools"  # run the python tool
                                                          # under your own env

# tools / hooks / commands - same decorators as the SDK
@cai.tool
def shout(text: str) -> str:
    """upper-case text."""
    return text.upper()

@cai.hook("after_turn")
def log_turn(ctx):
    print(f"turn done, {len(ctx.messages)} messages")

@cai.command(name="clear", help="wipe the conversation")
def clear(ctx):
    ctx.client.set_messages([])
```

## CLI

```sh
cai -- explain this error            # prompt after '--'
git diff | cai -- write a commit message   # piped stdin becomes context
cai --file main.py -- find the bug
cai --skill fs -- rename foo to bar in src/
cai -t fs__read_file -- summarize /etc/hosts
cai --strict-format json -- list the planets as a JSON array
```

The prompt goes after `--` (or via `-p`) so `--skill`/`--tool` can take several
values without swallowing it. When stdout is piped, progress goes to stderr and
only the clean answer is printed. LLM knobs: `--model`, `--reasoning-effort`,
`--temperature`, `--max-steps`, `--non-streaming`, `--cwd`. `--base-url` and
`--api-key` override `config.json` / `~/.config/cai/api_key` for that run
only — a one-off test of another provider without touching the config.
`--allowed-paths p1 p2` grants tools access to files or directories beyond the
working directory — one or more paths, space-separated like `--skill` — a
directory grants its subtree, a file just that file
(published as `CAI_ALLOWED_PATHS`, which `cai.safe_path` and the fs tools
honor; the python tool does not — see
[Sandboxing tool processes](#sandboxing-tool-processes)).
`--disallowed-paths p1 p2` is the mirror image: files or directories tools may
never touch, even inside the working directory or a grant — a deny always
wins (published as `CAI_DISALLOWED_PATHS`). Both lists can be changed mid-session: `:allow p1,p2` /
`:disallow p1,p2` replace a list (comma-separated there, since a command
takes one argument), bare `:allow` shows it, `:allow -` clears it — tool
servers restart under the new policy between turns.

Three stream modes ride the same flags:

```sh
cai --tail worker            # follow a live agent's conversation, read-only
cai --tail                   # no id: pick a live agent from the :agents view
tail -f app.log | cai --watch -- what broke?   # run the prompt on each settle
cat urls.txt | cai --line-by-line --cores 4 -- is this site up?  # map over lines
```

`cai --headless ID` is the other end of those sockets: it builds an agent from
the usual flags (`--model`, `--skill`, `--tool`, `--system-prompt`, ...),
serves it headless at `~/.config/cai/agents/ID.sock` (bare `--headless`
generates the id) and takes every prompt over the wire, from any number of
clients. It autosaves its session like the TUI does and runs until it is
killed - the wire's `kill` op, SIGTERM or Ctrl-C - removing its socket on the
way out. A turn it is running is its own: a client that submitted a prompt and
disconnected does not end it.

`--name TEXT` gives the agent a display name from the start - in the TUI, a
one-shot run or `--headless` alike; `:name` changes it later. It is a label
only: an agent is always pointed at by its id, which is what `--headless`,
`--attach`, `--tail` and `--child-of` take.

`cai --attach ID` opens the TUI on such an agent - or on any other that is
being served - without launching one of its own; quitting only detaches. Bare
`cai --attach` opens the `:agents` view to pick one, and exits if none is
picked; bare `cai --tail` picks the same way.

A one-shot run (`cai -p ...`) serves its agent on a socket too, for as long as
it runs: it shows in `:agents`, can be attached to, and can launch sub-agents.
Its questions still go to its own terminal. The socket is removed when the run
ends.

### Access to a served agent

Every served agent writes a token of its own to `~/.config/cai/tokens/ID`,
beside the `agents` folder its socket is in, and takes a connection only from
a client that presents it. There are no roles: a process that can read that
folder can do everything to every agent - read its conversation, prompt it,
change its tools and paths, answer its questions, kill it - and a process
that cannot, can do nothing to any. `--attach`, `--tail`, the TUI and an
agent's own sub-agents read the folder, so nothing changes for you; the
token is removed with the socket.

- A tool is kept out by its sandbox, and only by that: see `{tokens}` under
  "Sandboxing tool processes". A tool with no sandbox reads the folder like
  any process of yours. The built-in file tools refuse the folder whatever
  paths are allowed.
- A local MCP server is handed the token of the agent that spawned it - that
  one only - as `CAI_AGENT_TOKEN`, so it can reach its agent from inside a
  sandbox that hides the folder.
- An agent whose token is out of reach shows in `:agents` as `locked`, by its
  id alone; picking it, or `--attach ID` / `--tail ID`, says `no access to
  the agent`.
- An agent started by an earlier cai has no token: restart it to attach.

`CAI_REGISTRY=DIR` moves both folders (`DIR/agents`, `DIR/tokens`) for a cai
and everything it starts - its sub-agents and tools. Agents in one registry
do not see those in another. When the folders cannot be used - cai running
inside a sandbox that shows `~/.config/cai` read-only - the TUI and a
one-shot run make a private registry in a temp folder, say so, and remove it
on the way out: their sub-agents work, and no `cai --attach` elsewhere
reaches them unless it is given the same `CAI_REGISTRY`. `--headless` does
not fall back - a headless agent nobody can reach is no use - and neither
does a `CAI_REGISTRY` you set yourself; both fail saying why. A socket path
is limited to 107 bytes, so the folder has to be a short one.

`--tail` attaches to a served agent's unix socket (`~/.config/cai/agents/`)
and prints the conversation as it happens — the backlog first, then the live
stream; it never sends, so the agent can't be driven from a tail. `--watch`
holds the prompt until piped stdin goes quiet for `--watch-settle-after` seconds,
then runs it as a one-shot agent over the last `--watch-window` bytes of the
stream; up to `--cores` runs may be in flight at once (default 1) — spawning
past the limit kills the oldest run — and EOF triggers one final run over any
unprocessed data and exits with the newest run's status. `--line-by-line` maps the prompt over each non-blank line of
`--file` or piped stdin — one one-shot agent per line, up to `--cores` in
flight at once (default 1), consuming the input as a stream (work starts on
the first line, not at EOF) and printing the answers to stdout in input
order, each prefixed by its source line (tab-separated), so every output
carries its own reference.

## TUI

`cai` with no prompt (and a terminal attached) opens the full-screen
interactive TUI; `-i` forces it. It is vim-modal, with `:`-commands for the
session: `:models`, `:messages`, `:requests` (the HTTP requests sent to the
model server - status, timing, headers, body - kept in memory only, for
troubleshooting; `cai.settings.keep_requests` sets how many, default 200, 0
for none; only the agents this TUI launched itself are covered - a sub-agent
or an attached `cai --headless` agent sends its requests from its own
process), `:history`, `:sessions`, `:save`, `:load`,
`:name` (give the agent a display name: `:name login fix` sets it, bare
`:name` shows it, `:name -` removes it. the name labels its tab, leads its row
in `:agents` and `:sessions` - where it is searchable - and is saved in its
session file as `display_name`; the agent's id, socket and file name do not
change, and a `:new` session or a cloned tab starts without one),
`:tools`, `:skills`, `:pwd` (print the agent's working directory),
`:agents` (the live agents as a tree - this session, its sub-agents, any
`cai --headless` agent, any one-shot run in flight - with a preview of each
conversation; Enter attaches the current tab to one: the tab now shows that
agent, so you can read it, prompt it, steer it with `!text`, Ctrl-C its run,
answer its questions and use `:messages` / `:tools` / `:skills` on it. the
agent the tab was on is not closed: it keeps running whatever it was doing,
stays in the tree to come back to, and ends when the TUI quits. `:q` on an
agent served elsewhere only detaches and the agent runs on; Ctrl-K in the
tree interrupts one. a finished agent opens as its saved transcript,
read-only),
`:status` (Tab: a framed status window in the middle of the
conversation - model, working directory, each active skill with the MCP
servers behind its tools, the sandbox each server runs behind (or `no
sandbox`) and the tools under it, live sub-agents, path grants, pending
counts - kept current while shown; any key closes it),
`:checkout` (Ctrl-W T in normal mode: branch the session - conversation,
model, skills, tools - into a new tab, a session of its own from there on;
`gt` / `gT` or `:tabnext` / `:tabprev` move between tabs, `:tabclose` or
`:q` closes one, `:qa` quits with every tab; every tab keeps running in the background. as in vim,
a tab line takes the top row only while more than one tab is open; it
names each tab by its first prompt and marks one that is running `…`,
waiting for an answer `?`, or finished since you last looked `+`),
`:merge N` (as in git, merge tab N into the tab you are on: summarise what
tab N did beyond what this tab already has - the summary streams into the
view as it is written, and Ctrl-C cancels it - review it in your editor,
emptying it to cancel, and take it into this tab like a prompt: a running
tab picks it up at its next step, an idle one starts a turn on it.
one way: tab N is then closed and you stay where you are. refused while
tab N is running. `:merge` is a bundled extension - see *Extensions* - so
an installed bundle registering its own `merge` replaces it),
`:pending` (Ctrl-Q: the steers and queued prompts
waiting behind the running turn - Ctrl-K removes one before it runs, Tab
switches one between queued and steer; opens
only when something is pending), `:new` (leave this session and start a
fresh one in its place, keeping the model, tools and skills; the one you
left stays in `:sessions`), `:redraw` (repaint the view from the
conversation, e.g. after flipping *show reasoning* in `:config`).

```sh
cai                 # new interactive session
cai -c              # resume the most recent saved session
cai --sessions      # pick a saved session to resume
```

Sessions are saved as `.flow` files — a small JSON document holding the
conversation plus the settings needed to resume it.

The TUI reads keys from stdin whenever stdin is a terminal; `/dev/tty` is
opened only behind a piped stdin (`git diff | cai -i`), so a sandbox that
passes a pty on stdin but has no reachable `/dev/tty` still runs it.

Wherever the TUI opens an editor it runs `$VISUAL`, else `$EDITOR`, else the
first of nvim / vim / vi / nano installed. The value is a command line
(`EDITOR="emacs -nw"`); cai appends the file and waits for the editor to exit.
For the editors it knows - vim, nvim, nano, emacs, helix, kakoune, micro, VS
Code and its forks, Sublime Text, Zed, TextMate, gedit, kate - it also adds
the editor's own flags for waiting until the file is closed, read-only views
and opening at the cursor, so `EDITOR=code` works as is.

## Skills, tools, sub-agents

- **Function tools** are plain Python callables registered with `@cai.tool`.
  One that needs the agent it runs for (its name, messages, scratch dir)
  reads `cai.current_agent()` inside the call, the way `cai.current_ui()`
  and `cai.scratch_dir()` work; an MCP server, being another process, gets
  the agent's name as `CAI_AGENT` and the token its socket takes as
  `CAI_AGENT_TOKEN` instead - that one agent's, and no other's.
- **MCP tools** come from MCP servers, named `<server>__<tool>` so two
  servers can each expose a `search` without colliding. `fs` ships built in.
  A server is either a `mcps/*.py` MCPServer stdio script (mcp >= 2), or declared with
  `cai.mcp_server` (see [Configuration](#initpy)) — local or remote.
- **Skills** are markdown files: a small header (`tools:`, `skills:`) plus a
  prompt body. Activating one unions its tools into the registry and appends
  its body to the system prompt. Built in: `fs`, `fs-read-only`, `python`, `subagents`.
- A skill body may carry `{{name}}` **slots** — holes re-filled at the start
  of every turn, so a skill can *push* live state into the system prompt
  instead of making the model call a tool to fetch it. `{{tools}}` is built in
  (the selected tools' signatures); register your own filler with `@cai.slot`
  (namespaced `<extension>__<name>` in a bundle, like a tool). The filler gets
  a `SlotContext` (`ctx.agent`, `ctx.skill`) and should be fast — it runs
  every turn, and content that changes between turns invalidates prompt-prefix
  caching. See `examples/extensions/memory` for the pattern.
- The `subagents` skill gives the agent launch / wait / list / kill tools.
  Each child is an agent in a process of its own - `cai --headless ID
  --child-of PARENT_ID`, served on its own unix socket like any other, so `:agents`
  and `--tail` attach to it - with a reduce-only subset of the parent's tools
  and skills, handed over by name: a tool that exists only as a Python
  callable passed to `Agent(tools=[...])` cannot cross and is reported
  dropped. The child uses the parent's endpoint, working directory, path
  grants (as they stand at launch) and scratch directory, loads the install's
  hooks itself, and exits once the parent agent is gone (so only a served
  agent - the TUI's, a `cai --headless` one, a one-shot run - can launch
  sub-agents; an SDK `Agent` nobody serves cannot); the parent can kill it at
  any time. A finished child's answer is steered into the parent as a
  `user` message carrying a local `_origin` key (`"subagent:<name>"`): the
  key never reaches the provider - the model reads the content wrapped in a
  `[sub-agent report]` envelope instead - while the TUI, `--tail`, and your
  hooks (`cai.origin_of(message)`) can tell a report from a prompt you typed.
- The `python` skill gives the agent a `python(code, timeout=60)` tool that
  runs a snippet in a subprocess of a cai-managed virtualenv
  (`~/.config/cai/venv/`, created on first use, empty by default — stdlib only;
  manage its packages with `cai python install|uninstall|list-packages`).
  Point it at a different base interpreter with the optional `python_base` key
  in `config.json`, or run it under an existing virtualenv of your own (e.g. a
  `pyenv` one) with `python_venv` — cai never builds, rebuilds or deletes a
  user-supplied env. Either key can also be set from `init.py`
  (`cai.settings.python_venv = "…"`), which shadows `config.json`.
  The snippet gets a `tool_call(name, **kwargs)` builtin that dispatches the
  agent's *own* selected tools in-process — through the same
  `before_tool_call` gates — so a script can read a large tool result, reduce
  it in Python, and return only the answer, the intermediate data never
  entering model context.
- There is one python tool and it has no modes: **what a snippet may read,
  write and reach is decided by the sandbox you run it behind**, and by
  nothing else. With none, a snippet is an ordinary process of yours — the
  whole filesystem, the network, your other processes — and
  `--allowed-paths` / `--disallowed-paths` (the fs tools' policy) do not
  restrict it. See [Sandboxing tool processes](#sandboxing-tool-processes).

### Sandboxing tool processes

`cai.sandbox(name, command)` in `init.py` (yours or an extension's) runs a
tool process behind a command of your choice — any wrapper that takes the
command to run as its last arguments (`bwrap`, `firejail`,
`docker run …`):

```python
# the python tool: everything read-only, the scratch directory writable,
# the agents' tokens hidden, other processes out of sight
cai.sandbox("python", ["bwrap", "--ro-bind", "/", "/", "--bind", "{scratch}", "{scratch}",
                       "--tmpfs", "{tokens}", "--unshare-pid", "--proc", "/proc"])
# one MCP server
cai.sandbox("github", ["firejail", "--profile=tools"])
# every other tool process: read-only, no network
cai.sandbox("*", ["bwrap", "--ro-bind", "/", "/", "--unshare-net"])
# this one: no sandbox
cai.sandbox("fs", None)
```

- `name` is `python`, the name of a local MCP server (a `mcps/<name>.py` file
  or a `cai.mcp_server` command), or `*` for every tool process without a
  registration of its own. A later registration of a name wins, so your
  top-level `init.py` overrides what an extension set.
- `{scratch}` and `{cwd}` in an argument become the agent's scratch directory
  and the working directory — the two paths a wrapper usually has to be told
  to show.
- `{tokens}` becomes the folder holding the token of every served agent
  (see "Access to a served agent"). A process that can read it can drive all
  of your agents, the one that runs it included - change its tools, its
  paths, answer its questions - so a sandbox meant to confine a tool mounts
  something empty over it (`"--tmpfs", "{tokens}"`). That is only half of
  it: through `/proc`, a process sees the environment and the files of every
  other process of yours, so the tool also needs a process view of its own
  (`"--unshare-pid", "--proc", "/proc"`). A sandbox without both keeps a
  tool away from nothing here. To keep the ids of your agents from a tool as
  well, hide the `agents` folder beside it the same way.
- `{python}` and `{python_base}` become the Python installation cai itself
  runs from (`sys.prefix` and `sys.base_prefix` — the same directory unless
  cai is installed in a venv). A `mcps/<name>.py` server is run by cai's
  interpreter, so a sandbox that hides it cannot start the server:
  `["bwrap", …, "--ro-bind", "{python}", "{python}"]` shows exactly that
  installation (one pyenv version, not all of `~/.pyenv`). `init.py` is
  Python, so the fragment can be written once and shared:
  `PY = ["--ro-bind", "{python}", "{python}"]`, then `[…] + PY` per sandbox.
  A server that should not see cai's installation at all can be declared
  with an interpreter of its own:
  `cai.mcp_server("adb", command=["/usr/bin/python3", "/path/adb.py"])`.
- A wrapper may start its command with a clean environment, so cai does not
  count on the inherited one: its own `CAI_*` variables (and a declared
  server's `env=`) are handed over through `env(1)`, placed between your
  command and the tool's. Anything else the process needs from the
  environment, and every path it needs to see (the interpreter, the venv),
  is for the wrapper's own flags.
- One variable never goes that way: `CAI_AGENT_TOKEN`, the secret a local MCP
  server reaches its own agent with. A command line can be read by every
  user of the machine, so the token is only in the environment the wrapper
  inherits. `bwrap` passes it on unless told `--clearenv`; a wrapper that
  keeps a list of variables needs this key on it
  (`sudo --preserve-env=CAI_AGENT_TOKEN`). Never restate its value in the
  wrapper's own arguments. A server that does not get the key cannot reach
  its agent, and nothing else changes for it.
- The unit is a **process**. All tools of one MCP server share its sandbox;
  function tools (`@cai.tool`) run inside cai and remote servers (`url=`) run
  elsewhere, so neither can have one.
- A sandbox that would cover nothing is an error, not a silent no-op: once
  everything is loaded, a name that is not `python`, `*` or a local MCP
  server - a misspelling, a function tool, a remote server, a single tool of
  a server - stops cai at startup with a message saying which it is. The
  order inside `init.py` does not matter; a server may be declared after
  the line that sandboxes it.
- `:status` (Tab) shows, under each skill, every MCP server and the python
  tool with the sandbox command it runs behind.
- `tool_call()` crosses the python sandbox on purpose: the pipes it uses are
  inherited, so a sandboxed snippet can still have cai run any tool the agent
  has selected — outside the sandbox, under that tool's own rules. Select
  only tools you would let the sandboxed code use.
- The `python` skill tells the model whether its snippets are sandboxed, not
  how; describe the sandbox in a skill of your own if the model should know.

## Extensions

An extension is a self-contained bundle directory carrying any of
`skills/*.md`, `tools/*.py`, `mcps/*.py`, `init.py`, `hooks/init.py`,
`commands/init.py`, and a `README.md` - its Python registering tools, hooks,
commands, slots and renderers through the `cai.*` decorators. Installing drops it under
`~/.config/cai/extensions/<name>/`, where `Environment.load()` discovers it.

A command's handler gets a `cai.CommandContext`, laid out the way the TUI
is: `ctx.args`, `ctx.tab` - the tab the command was typed in - and
`ctx.tabs`, all the open ones. A `cai.Tab` has its own `client` (that tab's
agent, over the wire) and `screen` (its view), its `number`, `busy`, and
`call_soon(fn)`, which runs `fn` on the main thread the next time that tab
is in front (how a background thread gets to open the editor). `ctx.client`
and `ctx.screen` are short for `ctx.tab.client` and `ctx.tab.screen`.
`ctx.tabs.at(N)` is the tab numbered N on the tab line, iterating gives them
all, and `ctx.tabs.close(tab)` closes one. `@cai.command(takes_arg=True)` makes the
palette pre-fill the command instead of running it; `idle=True` refuses it
while the agent is running.

cai ships extensions of its own in `src/cai/builtins/extensions/`, loaded
before the installed ones (so yours win on a name clash) and not managed by
`cai extend`. `:merge` is one: `builtins/extensions/merge/init.py` is the
worked example of a command that spans two tabs.

```sh
cai extend ./my-bundle              # install a folder, .zip, or http(s) URL
cai extend --list
cai extend --remove my-bundle
```

See `examples/extensions/` (its `README.md` maps every hook event and agent
mutation to an example):

- `veto` — `before_tool_call` gates with `HookResult.veto`: a deny list, and a
  `ctx.ui.confirm` on protected paths.
- `judge` — the same gate decided by `cai.decide` (System One), fail closed.
- `stuck` — `after_turn` hooks that end the run with `HookResult.finish` on a
  repeated call or a turn budget.
- `route` — a `before_turn` hook picking the model per call through
  `cai.current_agent().set_model`, plus `:route` as the command-side twin.
- `footer` — `on_final_response` rewriting the answer with `HookResult.answer`.
- `nudge` — an `after_turn` observer appending a reminder to the live
  conversation.
- `focus` — a `before_turn` hook narrowing the tool selection.
- `compact` — context compaction as a `:compact` command plus an `after_turn`
  auto-compact hook, in one `init.py`.
- `checkpoint` — `:checkpoint`, a session checkpoint: save the session, then
  leave it for a fresh branch of itself - a new agent - and keep going.
- `summarize` — `:summarize`, branch and continue reduced: checkpoint, branch,
  and carry forward only a one-message summary of the session.
- `memory` — a persistent note store the model reads for free: a
  `{{memory__notes}}` slot pushes the latest entries into the system prompt
  each turn; tools only mutate the store.
- `markdown` — a `cai.renderer` for the `response` kind: the TUI paints the
  assistant's markdown as styled terminal text, live as it streams.

### Renderers

The TUI paints plain text; a **renderer** is how an extension reshapes a
block before it is painted. Register one per text kind (`user`, `response`,
`reasoning`, `tool`, `meta`, `error`), the same way as a hook or a command:

```python
@cai.renderer("response")
def markdown(ctx: cai.RenderContext):
    return md_to_ansi(ctx.text, width=ctx.width, base=ctx.style)
```

The transcript calls it with the **whole** block so far (`ctx.text`) - on
every streamed chunk with `ctx.done` False, and once more with `ctx.done`
True when the block ends - and repaints the block in place with what it
returns (ANSI allowed; `None` leaves the text alone). Renderers of a kind
chain in registration order, so your `init.py` has the last word; one that
raises is logged and skipped. They are a display concern only: the
conversation, saved sessions and `--tail` keep the raw text.

## SDK

```python
import cai

# one-shot
run = cai.Run(messages=[{"role": "user", "content": "hello"}])
print(run.wait().text)

# persistent conversation, streaming, with tools
agent = cai.Agent(skills=["fs"])
for event in agent.run("what's in ./src?"):
    if event.type == cai.EventType.CONTENT:
        print(event.text, end="", flush=True)
agent.save("session.flow")
```

Tools are explicit: `tools=` takes Python callables or MCP tool-name strings;
`skills=` takes skill names; `hooks=` takes `(event, fn)` pairs. A hook returns
nothing to observe, or a `cai.HookResult` to act: `HookResult.veto(reason)` on
`before_tool_call` skips the tool (the model reads the reason),
`HookResult.answer(text)` on `on_final_response` replaces the answer, and
`HookResult.finish(text)` on `after_turn` ends the run with that answer. The
other events observe; they act by mutating the agent, reached the way a tool
reaches it, `cai.current_agent()` — a `before_turn` hook (fired ahead of every
model call) that calls `cai.current_agent().set_model(...)` picks the model
for that call. Only what you pass is
sent to the model. An `Agent` is constructed against an `Environment`
(`env=`), so two agents in one process can see two different installs — and a
test builds a private empty one instead of resetting globals.

```python
@cai.tool
def word_count(text: str) -> int:
    """count the words in text."""
    return len(text.split())

@cai.hook("before_tool_call")
def veto(ctx):
    if ctx.tool_call.name == "fs__write_file":
        return cai.HookResult.veto("writes are off in this session")

@cai.command
def stats(ctx):
    ctx.write(f"{len(ctx.client.get_messages())} messages")
```

Typed decisions go through `cai.decide` — the System One call (model from the
config's `system_one_model`, endpoint from `system_one_base_url` and key from
`~/.config/cai/system_one_api_key`, each falling back to the agent's own;
pass `model=`/`api=` to bypass it). Questions and answers are the wire
shapes: `noul` (yes/no probability), `choice`, `score`.

```python
answers, usage = cai.decide(
    "rm -rf ~/projects",
    {"risky": {"type": "noul",
               "instructions": "Would this shell command destroy user data?"}})
if answers["risky"]["noul"] > 0.8:
    ...
```

## Development

```sh
make test           # pytest -q
make clean
```

Logs go to `cai.log` under the platform temp dir (`tempfile.gettempdir()`, so
`TMPDIR`/`TEMP`/`TMP` are honoured; `/tmp/cai.log` on a stock Linux). Set
`CAI_LOG_FILE` to name the file outright. If the target cannot be opened,
logging falls back to stderr instead of failing the import. The resolved
path is `cai.LOG_FILE`.
