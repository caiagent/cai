"""cli: the command-line entry point.

A one-shot driver: build a standalone Run from the flags + config and stream its
answer. Tools/skills come from --tool/--skill; the LLM knobs (--model,
--system-prompt, --reasoning-effort, --temperature, --max-steps, --non-streaming)
are forwarded to the run. The base system prompt is composed by appending, in
order, whichever of ~/.config/cai/SYSTEM.md, ./SYSTEM.md and --system-prompt
exist. base_url/model/api_key come from cai.config. Tab
completion lists every available tool/skill via the registries themselves.

With no prompt to act on (no -p/'--', no --file, no piped stdin) and a terminal
attached, cai drops into the interactive full-screen TUI (cai.tui); -i forces it.

Two stream modes ride the same flags: --tail follows a live served agent's
conversation read-only over its unix socket (cai.tail), and --watch runs the
prompt as a one-shot agent each time piped stdin settles (cai.watch).

--headless ID runs no turn of its own: it serves one agent headless on its unix
socket until it is killed, driven entirely over the wire (cai.headless).

--attach ID opens the TUI on an agent that is already being served, without
launching one of its own; bare --attach picks the agent from the :agents view,
as bare --tail does.

An agent is always pointed at by its id - --headless, --attach, --tail and
--child-of all take one. --name is a label, never a way to reach an agent.

A one-shot run serves its agent on a socket too, for as long as it runs: that
is what lets it launch sub-agents, and what lets a TUI attach to watch it.

--name TEXT gives the agent a display name: what the tab line, :agents and
:sessions call it, saved in its session file. Its id is not changed.

`cai decide` runs no agent at all: the prompt is one typed question for a
System One decision model (cai.api.SystemOneApi, model from the config's
`system_one_model`), piped stdin or --file is the state it judges, and the
answer prints as one line - the value, a tab, the confidence. --choice / --score
pick the question type (neither: a yes/no noul); --line-by-line asks it of
every input line.

The prompt is given via -p/--prompt or after a '--' separator (so --skill/--tool
can each take several values without swallowing it): `cai --skill fs -- fix x`.

stdin/stdout behaviour:
- piped stdin (cai is in a pipeline) is read and prepended as context.
- when stdout is a TTY the answer streams there live; when stdout is piped, dim
  progress goes to stderr and the clean answer is printed to stdout once at the
  end - so `cai ... | tool` gets exactly the result."""
import os
import argparse
import sys
import threading
from importlib.metadata import version, PackageNotFoundError

# tab completion. argcomplete is a dependency, but the shell still has to be
# told about cai once: `cai completion install` (see cai.completion).
# the import stays guarded so an editable install that predates the dependency
# keeps running (without completion) until it is reinstalled.
try:
    import argcomplete
except ImportError:
    argcomplete = None


_STDOUT_TTY = sys.stdout.isatty()
_STDERR_TTY = sys.stderr.isatty()
_DIM = "\033[2m"
_RESET = "\033[0m"


def _diag(text):
    """progress/diagnostic line to stderr, dimmed, only when stderr is a TTY."""
    if not _STDERR_TTY:
        return
    sys.stderr.write(_DIM + text + _RESET + "\n")
    sys.stderr.flush()


def _stream_out(chunk):
    """write streamed model output: to stdout when a human is watching it there,
    else dimmed to stderr (the clean result is printed to stdout once at the
    end). when stdout is piped and stderr is not a TTY, progress is dropped."""
    if _STDOUT_TTY:
        sys.stdout.write(chunk)
        sys.stdout.flush()
    elif _STDERR_TTY:
        sys.stderr.write(_DIM + chunk + _RESET)
        sys.stderr.flush()


def _skill_completer(prefix, **kwargs):
    # the on-disk view without importing any extension Python - a completion
    # request should stay cheap.
    from cai.environment import Environment, list_extensions

    matching = []
    for name in Environment(list_extensions()).available_skills():
        if not name.startswith(prefix): continue
        matching.append(name)
    return matching


def _tool_completer(prefix, **kwargs):
    from cai.environment import Environment, list_extensions

    matching = []
    for name in Environment(list_extensions()).available_tools():
        if not name.startswith(prefix): continue
        matching.append(name)
    return matching


def _agent_completer(prefix, **kwargs):
    # the live served agents, straight off their sockets - a completion
    # request pays no config or LLM imports.
    from cai.tail import live_names

    matching = []
    for name in live_names():
        if not name.startswith(prefix): continue
        matching.append(name)
    return matching


def _path_completer(prefix, **kwargs):
    """filesystem-path completer for `cai extend <source>` and the
    --allowed-paths / --disallowed-paths flags."""
    directory = os.path.dirname(prefix) or "."
    matching = []
    try:
        entries = os.listdir(directory)
    except OSError:
        return matching
    for name in entries:
        full = os.path.join(directory, name)
        if not full.startswith(prefix): continue
        if os.path.isdir(full):
            full = full + os.sep
        matching.append(full)
    return matching


def _add_extend_subparser(sub):
    """`cai extend` - install / list / remove extension bundles. a first-class
    subcommand so it shows in `cai --help` and tab-completes; its handler lives
    in cai.extend, dispatched from main() before the heavy LLM imports."""
    from cai.extend import _extension_completer

    extend_parser = sub.add_parser(
        "extend",
        help="install, list, or remove extension bundles, then exit.",
        description="manage cai extension bundles under ~/.config/cai/extensions/. "
                    "install a folder, .zip file, or http(s) URL; or --list / "
                    "--remove the installed ones.")
    source_arg = extend_parser.add_argument(
        "source",
        nargs="?",
        metavar="PATH_OR_URL",
        help="folder, .zip file, or http(s) URL of the bundle to install.")
    source_arg.completer = _path_completer
    extend_parser.add_argument("--replace",
                               action="store_true",
                               help="overwrite the extension if it is already installed.")
    extend_parser.add_argument("--list",
                               action="store_true",
                               help="list the installed extensions and exit.")
    remove_arg = extend_parser.add_argument("--remove",
                                            default=None,
                                            metavar="NAME",
                                            help="uninstall the named extension and exit.")
    remove_arg.completer = _extension_completer


def _add_python_subparser(sub):
    """`cai python` - manage the managed virtualenv the python tool runs
    snippets in. a sandbox the tool runs behind may have no network, so
    packages are installed from out here."""
    python_parser = sub.add_parser(
        "python",
        help="manage the python tool's virtualenv, then exit.",
        description="manage the cai-managed virtualenv the python tool runs "
                    "snippets in (~/.config/cai/venv/). packages are installed "
                    "from here, outside any sandbox the tool runs behind.")
    python_sub = python_parser.add_subparsers(dest="python_command", required=True)
    install_parser = python_sub.add_parser(
        "install",
        help="pip-install packages into the managed virtualenv.",
        description="pip-install packages into the managed virtualenv "
                    "(created first if needed).")
    install_parser.add_argument("packages",
                                nargs="+",
                                metavar="PACKAGE",
                                help="pip requirement specifiers "
                                     "(e.g. requests, 'numpy>=2').")
    uninstall_parser = python_sub.add_parser(
        "uninstall",
        help="pip-uninstall packages from the managed virtualenv.",
        description="pip-uninstall packages from the managed virtualenv "
                    "(no confirmation prompt).")
    uninstall_parser.add_argument("packages",
                                  nargs="+",
                                  metavar="PACKAGE",
                                  help="package names to remove.")
    python_sub.add_parser(
        "list-packages",
        help="list the packages installed in the managed virtualenv.",
        description="list the packages installed in the managed virtualenv "
                    "(created first if needed).")


def _add_decide_subparser(sub):
    """`cai decide` - ask a System One decision model one typed question; no
    agent runs. the flags it shares with the top level (the question, the
    state, the endpoint) keep the top level's names and meanings, and are
    left unset here unless given (SUPPRESS), so one given before `decide`
    still counts."""
    decide_parser = sub.add_parser(
        "decide",
        help="ask a System One decision model one typed question, then exit.",
        description="ask a System One decision model (config `system_one_model`) "
                    "one typed question instead of running an agent: the prompt "
                    "is the question, piped stdin or --file is the state it "
                    "judges. prints the answer, a tab, and the confidence. "
                    "neither --choice nor --score: a yes/no question, answered "
                    "with its probability.",
        epilog="examples:  git diff | cai decide -- is this change risky?    "
               "cai decide --file log.txt --choice ok warn fail -- how did it go?")
    decide_parser.add_argument("-p", "--prompt",
                               default=argparse.SUPPRESS,
                               help="the question (or pass it after '--')")
    decide_parser.add_argument("--choice",
                               nargs="+",
                               default=None,
                               metavar="NAME[=DESCRIPTION]",
                               help="pick one of these named options (a choice "
                                    "question); '=' adds the option's description")
    decide_parser.add_argument("--score",
                               nargs="+",
                               default=None,
                               metavar="LEVEL",
                               help="rate on this ordered scale, lowest level "
                                    "first (a score question); each item "
                                    "describes its level")
    decide_parser.add_argument("--file",
                               default=argparse.SUPPRESS,
                               metavar="PATH",
                               help="the state to judge (default: piped stdin)")
    decide_parser.add_argument("--line-by-line",
                               action="store_true",
                               default=argparse.SUPPRESS,
                               help="ask the question of each line of the input "
                                    "and print the answers in input order")
    decide_parser.add_argument("--cores",
                               type=int,
                               default=argparse.SUPPRESS,
                               metavar="NUM",
                               help="with --line-by-line: how many questions are "
                                    "asked in parallel (default 1)")
    decide_parser.add_argument("--cwd",
                               default=argparse.SUPPRESS,
                               metavar="DIR",
                               help="run from this directory, so --file is "
                                    "relative to it")
    decide_parser.add_argument("--model",
                               default=argparse.SUPPRESS,
                               help="decision model id (default: the "
                                    "`system_one_model` field in config.json)")
    decide_parser.add_argument("--base-url",
                               default=argparse.SUPPRESS,
                               metavar="URL",
                               help="System One API base URL for this run only")
    decide_parser.add_argument("--api-key",
                               default=argparse.SUPPRESS,
                               metavar="KEY",
                               help="System One API key for this run only")


def _add_completion_subparser(sub):
    """`cai completion` - set up shell tab completion (see cai.completion)."""
    completion_parser = sub.add_parser(
        "completion",
        help="install or remove shell tab completion, then exit.",
        description="set up tab completion for bash and zsh. `install` writes "
                    "the completion hook to ~/.config/cai/completion.sh and "
                    "sources it from the rc file of each shell it detects.")
    completion_sub = completion_parser.add_subparsers(dest="completion_command",
                                                      required=True)
    install_parser = completion_sub.add_parser(
        "install",
        help="install completion for the shells detected (bash, zsh).",
        description="install tab completion for every shell detected - the "
                    "login shell ($SHELL) and any whose rc file exists - and "
                    "print each step. safe to run again.")
    install_parser.add_argument("--shell",
                                action="append",
                                choices=("bash", "zsh"),
                                default=None,
                                help="install for this shell instead of the "
                                     "detected ones (repeatable).")
    completion_sub.add_parser(
        "uninstall",
        help="remove completion from the rc files and delete the hook.",
        description="take the cai line out of ~/.bashrc and ~/.zshrc and "
                    "delete ~/.config/cai/completion.sh.")


def cai_version():
    """the installed cai version from the package metadata (pyproject's
    `version`), or 'unknown' for a bare checkout on sys.path."""
    try:
        return version("cai")
    except PackageNotFoundError:
        return "unknown"


def build_parser():
    parser = argparse.ArgumentParser(
        prog="cai",
        description="Send a prompt to an LLM and stream the answer.")
    parser.add_argument("--version",
                        action="version",
                        version=f"cai {cai_version()}")
    parser.add_argument("-p", "--prompt",
                        default=None,
                        help="the prompt to send (or pass it after '--')")
    parser.add_argument("-i", "--interactive",
                        action="store_true",
                        help="launch the full-screen interactive TUI")
    parser.add_argument("-c", "--continue",
                        dest="continue_session",
                        action="store_true",
                        help="resume the most recent saved session (implies -i)")
    parser.add_argument("--sessions",
                        action="store_true",
                        help="pick a saved session to resume (implies -i)")
    parser.add_argument("--system-prompt",
                        default=None,
                        help="system prompt text (appended after "
                             "~/.config/cai/SYSTEM.md and ./SYSTEM.md, "
                             "when those exist)")
    skill_arg = parser.add_argument("--skill",
                                    nargs="+",
                                    default=[],
                                    metavar="SKILL",
                                    help="skills to activate (one or more)")
    skill_arg.completer = _skill_completer
    tool_arg = parser.add_argument("-t", "--tool",
                                   nargs="+",
                                   default=[],
                                   metavar="TOOL",
                                   help="tools to enable ('<server>__<tool>', one or more)")
    tool_arg.completer = _tool_completer
    parser.add_argument("--file",
                        default=None,
                        metavar="PATH",
                        help="include a file's contents as context")
    parser.add_argument("--cwd",
                        default=None,
                        metavar="DIR",
                        help="run from this directory, so --file, tools and the LLM "
                             "see paths relative to it")
    allowed_arg = parser.add_argument("--allowed-paths",
                                      nargs="+",
                                      default=None,
                                      metavar="PATH",
                                      help="extra files or directories (one or more) "
                                           "tools may access beyond the working "
                                           "directory")
    allowed_arg.completer = _path_completer
    disallowed_arg = parser.add_argument("--disallowed-paths",
                                         nargs="+",
                                         default=None,
                                         metavar="PATH",
                                         help="files or directories (one or more) tools "
                                              "may never access, even inside the "
                                              "working directory")
    disallowed_arg.completer = _path_completer
    parser.add_argument("--model",
                        default=None,
                        help="model id (default: the `model` field in config.json)")
    parser.add_argument("--base-url",
                        default=None,
                        metavar="URL",
                        help="API base URL for this run only (overrides the "
                             "`base_url` field in config.json), to try another "
                             "LLM provider without editing the config")
    parser.add_argument("--api-key",
                        default=None,
                        metavar="KEY",
                        help="API key for this run only (overrides "
                             "~/.config/cai/api_key, which then need not exist)")
    parser.add_argument("--non-streaming",
                        action="store_true",
                        help="wait for the full response instead of streaming")
    parser.add_argument("--reasoning-effort",
                        default=None,
                        metavar="LEVEL",
                        help="reasoning effort (e.g. low/medium/high), provider-dependent "
                             "(default: `reasoning_effort` in config.json or "
                             "cai.settings, else none is sent)")
    parser.add_argument("--temperature",
                        type=float,
                        default=None,
                        help="sampling temperature (default: `temperature` in "
                             "config.json or cai.settings, else none is sent)")
    parser.add_argument("--max-steps",
                        type=int,
                        default=None,
                        help="max agentic turns before giving up (default: "
                             "`max_steps` in config.json or cai.settings, else "
                             "no limit)")
    parser.add_argument("--strict-format",
                        default=None,
                        metavar="FORMAT",
                        help="constrain the answer's shape: 'json', 'regex:<pat>' or "
                             "'regex-each-line:<pat>' (retries until it matches)")
    tail_arg = parser.add_argument("--tail",
                                   nargs="?",
                                   const="",
                                   default=None,
                                   metavar="ID",
                                   help="follow a live served agent's conversation "
                                        "read-only (bare --tail picks one from the :agents "
                                        "view, as bare --attach does), "
                                        "then exit")
    tail_arg.completer = _agent_completer
    parser.add_argument("--headless",
                        nargs="?",
                        const="",
                        default=None,
                        metavar="ID",
                        help="serve one agent headless on its own socket "
                             "(~/.config/cai/agents/ID.sock; bare --headless "
                             "generates an id) until it is killed; clients "
                             "drive it over the wire")
    attach_arg = parser.add_argument("--attach",
                                     nargs="?",
                                     const="",
                                     default=None,
                                     metavar="ID",
                                     help="open the TUI attached to a served "
                                          "agent, launching none of its own; "
                                          "quitting only detaches (bare "
                                          "--attach picks one from the :agents "
                                          "view, and exits if none is picked)")
    attach_arg.completer = _agent_completer
    parser.add_argument("--name",
                        default=None,
                        metavar="TEXT",
                        help="a display name for the agent: shown on the tab "
                             "line, in :agents and in :sessions, and saved in "
                             "its session file (its id and socket do not "
                             "change; :name sets it later)")
    parser.add_argument("--child-of",
                        default=None,
                        metavar="ID",
                        help="with --headless: serve as a sub-agent of the "
                             "agent whose id is ID - exit when that agent is "
                             "gone, and take exactly the --tool/--skill/"
                             "--system-prompt given (no SYSTEM.md, no "
                             "cai.settings activations). what launch_agent "
                             "passes")
    parser.add_argument("--scratch",
                        default=None,
                        metavar="DIR",
                        help="with --headless: use DIR as the scratch directory "
                             "instead of creating one; it is never deleted by "
                             "this agent (a sub-agent shares its parent's)")
    parser.add_argument("--watch",
                        action="store_true",
                        help="watch piped stdin: each time the stream settles, run "
                             "the prompt as a one-shot agent over its tail; "
                             "spawning past --cores kills the oldest in-flight run")
    parser.add_argument("--watch-settle-after",
                        type=float,
                        default=2.0,
                        metavar="SECONDS",
                        help="quiet time on stdin that counts as settled "
                             "(default 2)")
    parser.add_argument("--watch-window",
                        type=int,
                        default=65536,
                        metavar="BYTES",
                        help="sliding window: a triggered run sees the last BYTES "
                             "of the stream (default 64KiB)")
    parser.add_argument("--line-by-line",
                        action="store_true",
                        help="run the prompt as a one-shot agent over each line of "
                             "the input (--file, or piped stdin) and print the "
                             "answers in input order")
    parser.add_argument("--cores",
                        type=int,
                        default=1,
                        metavar="NUM",
                        help="how many agents run in parallel (default 1): "
                             "--line-by-line workers, or in-flight --watch runs "
                             "(spawning past the limit kills the oldest)")

    # subcommands. the prompt is pulled out before argparse (see _split_dashdash)
    # so the top level keeps no free positional that would clash with these.
    sub = parser.add_subparsers(dest="command")
    _add_extend_subparser(sub)
    _add_python_subparser(sub)
    _add_completion_subparser(sub)
    _add_decide_subparser(sub)
    return parser


def _split_dashdash(argv):
    """split argv at the first '--': tokens after it are the prompt (joined),
    tokens before it go to argparse. the prompt lives after '--' (not as a bare
    positional) so --skill/--tool can take several values without swallowing it.
    returns (argv_before, prompt_after_or_None)."""
    if "--" not in argv:
        return argv, None
    index = argv.index("--")
    tail = argv[index + 1:]
    prompt = None
    if tail:
        prompt = " ".join(tail)
    return argv[:index], prompt


def _resolve_prompt(args, dashdash_prompt, parser):
    if args.prompt is not None and dashdash_prompt is not None:
        parser.error("provide the prompt via -p/--prompt OR after '--', not both")
    if args.prompt is not None:
        return args.prompt
    return dashdash_prompt


def _resolve_system_prompt(args, parser):
    """compose the base system prompt from, in order: ~/.config/cai/SYSTEM.md,
    ./SYSTEM.md, --system-prompt. each part that exists is appended; None when
    none do. a CLI-only convenience - SDK callers pass Agent(system_prompt=...)
    themselves and never read these files."""
    from cai import config
    parts = []
    for path in (os.path.join(config.config_dir(), "SYSTEM.md"), "SYSTEM.md"):
        if not os.path.isfile(path): continue
        try:
            with open(path) as f:
                content = f.read().strip()
        except OSError as e:
            parser.error(f"cannot read {path}: {e}")
        if content:
            parts.append(content)
    if args.system_prompt is not None:
        parts.append(args.system_prompt)
    if not parts:
        return None
    return "\n\n".join(parts)


def _open_line_source(args, parser):
    """the input --line-by-line iterates: --file's lines when given (the file
    IS the input, not context), else piped stdin's - consumed as a stream, so
    runs start on the first line while the producer is still writing."""
    if not args.file:
        return sys.stdin
    try:
        return open(args.file)
    except OSError as e:
        parser.error(f"cannot read --file: {e}")


def _nonblank_lines(source):
    for raw in source:
        line = raw.rstrip("\r\n")
        if not line.strip(): continue
        yield line


def _system_one_question(args, prompt):
    """the one wire question the flags describe: --choice makes it a choice
    (NAME=DESCRIPTION options, a bare NAME sends no description), --score a
    score (ordered level descriptions), neither a noul. the prompt is its
    instructions."""
    question = {}
    if args.choice is not None:
        criteria = {}
        for option in args.choice:
            name, sep, description = option.partition("=")
            if not sep:
                description = None
            criteria[name] = description
        question['type'] = "choice"
        question['instructions'] = prompt
        question['criteria'] = criteria
        return question
    if args.score is not None:
        question['type'] = "score"
        question['instructions'] = prompt
        question['criteria'] = list(args.score)
        return question
    question['type'] = "noul"
    question['instructions'] = prompt
    return question


def _system_one_answer_line(answer):
    """one output line per answer: the value, a tab, the confidence. a noul
    has no separate confidence - its value IS the probability - so it prints
    alone."""
    kind = answer.get('type')
    if kind == "noul":
        return f"{answer.get('noul')}"
    if kind == "choice":
        return f"{answer.get('choice')}\t{answer.get('confidence')}"
    if kind == "score":
        return f"{answer.get('score')}\t{answer.get('confidence')}"
    return str(answer)


class SystemOneRun:
    """the slice of a Run that lines.run drives, over one System One call:
    iterating it makes the request (yielding no events - there is no stream),
    after which .text is the answer line. interrupt and close exist for the
    contract; a single short POST has nothing to wind down."""

    def __init__(self, decide, state):
        self.decide = decide
        self.state = state
        self.text = ""
        self.interrupt = threading.Event()

    def __iter__(self):
        self.text = self.decide(self.state)
        return iter(())

    def close(self):
        return


def _run_system_one(args, prompt, parser):
    """`cai decide`: one question, built from the flags, asked of the
    state - every input line in turn under --line-by-line (lines.run schedules
    the calls, --cores at a time), else the whole of --file or piped stdin.
    the call is cai.decide's; its model and api are resolved once, up front,
    so a missing `system_one_model` fails before any line is read. here
    --base-url / --api-key target the System One stack, beating its
    `system_one_*` settings."""
    from cai import decision
    from cai.api import ApiError

    model = args.model
    if model is None:
        try:
            model = decision.default_model()
        except ValueError as e:
            parser.error(f"{e} or pass --model")
    api = decision.default_api(base_url=args.base_url, api_key=args.api_key)
    questions = {}
    questions['answer'] = _system_one_question(args, prompt)

    def _decide(state):
        answers, usage = decision.decide(state, questions, model=model, api=api)
        answer = answers.get('answer')
        if answer is None:
            raise ApiError("the model returned no answer to the question")
        return _system_one_answer_line(answer)

    if args.line_by_line:
        from cai import lines

        source = _open_line_source(args, parser)

        def _make_run(line):
            return SystemOneRun(_decide, line)

        try:
            return lines.run(_make_run,
                             _nonblank_lines(source),
                             cores=args.cores,
                             show_reasoning=False)
        finally:
            if source is not sys.stdin:
                source.close()

    if args.file:
        try:
            with open(args.file) as f:
                state = f.read()
        except OSError as e:
            parser.error(f"cannot read --file: {e}")
    else:
        state = sys.stdin.read()
    try:
        line = _decide(state)
    except ApiError as e:
        print(e, file=sys.stderr)
        return 1
    sys.stdout.write(line + "\n")
    sys.stdout.flush()
    return 0


def _build_messages(args, prompt, parser):
    """assemble the run's starting conversation: piped stdin, then the --file
    contents, then the prompt - each a user turn."""
    messages = []

    if not sys.stdin.isatty():
        stdin_content = sys.stdin.read()
        if stdin_content:
            messages.append({"role": "user", "content": stdin_content})

    if args.file:
        try:
            with open(args.file) as f:
                content = f.read()
        except OSError as e:
            parser.error(f"cannot read --file: {e}")
        block = f"<file_content path={args.file!r}>\n{content}\n</file_content>"
        messages.append({"role": "user", "content": block})

    if prompt:
        messages.append({"role": "user", "content": prompt})

    return messages


def _diag_tool_call(tool_name, tool_args):
    """the '-> tool(...)' diagnostic line, rendered like the TUI transcript
    (render_tool_call): short values inline, long ones as labelled blocks
    under the line, python code syntax-colored, never truncated. the block
    lines carry their own styling, so they bypass _diag's dimming."""
    from cai.screen.render import render_tool_call

    header, block = render_tool_call(tool_name, tool_args)
    _diag("  " + header)
    if not block or not _STDERR_TTY:
        return
    for text in block.splitlines():
        sys.stderr.write("  " + text + "\n")
    sys.stderr.flush()


def _serve_run(run):
    """serve a one-shot run's agent on its socket for as long as it runs: it
    shows in :agents, a TUI can attach to it, and - being served - it can
    launch sub-agents (cai.subagent), which follow their parent over that
    socket. the agent keeps its own UI: its human is at this terminal.
    returns the server to close when the run is over, or None when the socket
    could not be bound (the run then goes on unserved)."""
    import threading

    from cai.agents_registry import AgentsRegistry
    from cai.wired_agent import UnixWiredAgent

    try:
        private = AgentsRegistry.prepare(private_ok=True)
        server = UnixWiredAgent(run.agent, keep_ui=True)
    except OSError as e:
        _diag(f"[not served on a socket: {e}]")
        return None
    if private is not None:
        _diag(f"[the agents registry is not usable: serving privately at {private}]")
    threading.Thread(target=server.serve, daemon=True, name="cai-run-serve").start()
    return server


def _drive_served(run, show_reasoning=True):
    """_drive, with the run's agent served on its socket meanwhile."""
    server = _serve_run(run)
    if server is None:
        return _drive(run, show_reasoning=show_reasoning)
    try:
        return _drive(run, show_reasoning=show_reasoning, wired=server.wired)
    finally:
        server.close()


def _drive(run, show_reasoning=True, wired=None):
    """consume the run, routing output, and print the final answer. returns the
    process exit code. a run that fails for good (ApiError after the loop's
    retries, or an LLMError like max_steps / strict-format exhaustion) prints
    one error line to stderr and exits 1 - never a silent empty answer.
    `wired` is the WiredAgent the run's agent is served by (_serve_run): each
    event and the final answer are relayed to the clients attached there."""
    from cai.api import ApiError
    from cai.events import EventType
    from cai.llm import LLMError

    try:
        for event in run:
            if wired is not None:
                wired.relay_event(event)
            if event.type == EventType.CONTENT:
                _stream_out(event.text or "")
            elif event.type == EventType.REASONING:
                if show_reasoning:
                    _stream_out(event.text or "")
            elif event.type == EventType.TOOL_CALL:
                _diag_tool_call(event.tool_name, event.tool_args)
            elif event.type == EventType.TOOL_RESULT:
                _diag(f"  <- {event.tool_name}: {len(event.tool_result or '')} chars")
            elif event.type == EventType.RETRY:
                # not gated on a tty like the other diagnostics: a piped run
                # waiting out a rate limit should say so in its stderr log.
                print(f"[{event.text}]", file=sys.stderr, flush=True)
    except KeyboardInterrupt:
        run.interrupt.set()
        _diag("[interrupted]")
        return 130
    except (ApiError, LLMError) as e:
        print(f"[!] {e}", file=sys.stderr)
        return 1

    content = run.text
    if wired is not None:
        wired.relay_result(content)
    if run.stream and _STDOUT_TTY:
        # the live stream already wrote the answer to stdout; just end the line.
        sys.stdout.write("\n")
        sys.stdout.flush()
    else:
        if run.stream and _STDERR_TTY:
            sys.stderr.write("\n")
            sys.stderr.flush()
        print(content)
    return 0


def _publish_paths(flag, var, spec):
    """export a path flag's entries under its env var via cai.paths.publish;
    False (with the reason on stderr) when an entry does not exist. `spec` is
    the flag's list of paths (nargs="+"), or a comma-separated string."""
    from cai import paths
    try:
        paths.publish(var, spec)
    except ValueError as e:
        print(f"{flag} {e}", file=sys.stderr)
        return False
    return True


def _publish_allowed_paths(spec):
    """--allowed-paths -> CAI_ALLOWED_PATHS (extra roots beyond the cwd)."""
    return _publish_paths("--allowed-paths", "CAI_ALLOWED_PATHS", spec)


def _publish_disallowed_paths(spec):
    """--disallowed-paths -> CAI_DISALLOWED_PATHS (paths denied everywhere,
    even inside the cwd or a grant)."""
    return _publish_paths("--disallowed-paths", "CAI_DISALLOWED_PATHS", spec)


def main(argv=None):
    if argv is None:
        argv = sys.argv[1:]
    argv, dashdash_prompt = _split_dashdash(argv)

    parser = build_parser()
    if argcomplete is not None:
        argcomplete.autocomplete(parser)
    args = parser.parse_args(argv)

    # subcommands run before the heavy LLM bootstrap (they need neither config
    # nor an API key) and after argcomplete so a completion request never runs
    # them.
    if args.command == "extend":
        from cai import extend
        return extend.run(args, parser)
    if args.command == "completion":
        if argcomplete is None:
            parser.error("completion needs argcomplete: pip install argcomplete")
        from cai import completion
        if args.completion_command == "install":
            return completion.install(args.shell)
        return completion.uninstall()
    if args.command == "python":
        from cai import pytool
        if args.python_command == "install":
            return pytool.install(args.packages)
        if args.python_command == "uninstall":
            return pytool.uninstall(args.packages)
        return pytool.list_packages()
    if args.tail is not None:
        from cai import tail
        return tail.run(args.tail)
    # `cai decide` is a subcommand in name only: it shares the bootstrap
    # below (config, --cwd, the prompt) with a one-shot run.
    deciding = args.command == "decide"

    # --headless preconditions: a headless mode with no input of its own - every
    # prompt arrives over its socket.
    if args.headless is not None:
        if args.interactive or args.continue_session or args.sessions:
            parser.error("--headless cannot combine with -i/--continue/--sessions")
        if args.watch or args.line_by_line or deciding:
            parser.error("--headless cannot combine with --watch/--line-by-line/decide")
        if args.prompt is not None or dashdash_prompt is not None:
            parser.error("--headless takes no prompt: submit it over the agent's socket")
        if args.file is not None or args.strict_format is not None:
            parser.error("--headless cannot combine with --file/--strict-format")
    elif args.child_of is not None or args.scratch is not None:
        parser.error("--child-of and --scratch only apply to --headless")

    # --attach preconditions: the TUI as a client of an agent that exists
    # already, so nothing that would shape or start one applies.
    if args.attach is not None:
        if args.headless is not None:
            parser.error("--attach cannot combine with --headless")
        if args.continue_session or args.sessions:
            parser.error("--attach cannot combine with --continue/--sessions")
        if args.watch or args.line_by_line or deciding:
            parser.error("--attach cannot combine with --watch/--line-by-line/decide")
        if args.prompt is not None or dashdash_prompt is not None:
            parser.error("--attach takes no prompt: type it once attached")
        if args.file is not None or args.strict_format is not None:
            parser.error("--attach cannot combine with --file/--strict-format")
        if args.model or args.tool or args.skill or args.system_prompt is not None:
            parser.error("--attach cannot combine with --model/--tool/--skill/"
                         "--system-prompt: the agent already exists")

    # --name preconditions: it names the one agent this run launches.
    if args.name is not None:
        if not args.name.strip():
            parser.error("--name needs some text")
        if args.attach is not None:
            parser.error("--name cannot combine with --attach: the agent already "
                         "exists (name it with :name once attached)")
        if args.watch or args.line_by_line:
            parser.error("--name cannot combine with --watch/--line-by-line: "
                         "they launch an agent per trigger")
        if deciding:
            parser.error("--name cannot combine with decide: it runs no agent")

    # --watch preconditions, checked before any bootstrap so a bad invocation
    # fails fast: it is a headless stdin-driven mode, and the prompt IS the
    # task each settle triggers.
    if args.watch:
        if args.interactive or args.continue_session or args.sessions:
            parser.error("--watch cannot combine with -i/--continue/--sessions")
        if args.prompt is None and dashdash_prompt is None:
            parser.error("--watch needs a prompt (-p/--prompt or after '--'): "
                         "it is the task each settle triggers")
        if sys.stdin.isatty():
            parser.error("--watch reads piped stdin, but stdin is a terminal")
        if args.cores < 1:
            parser.error("--cores must be >= 1")

    # --line-by-line preconditions, same early-fail treatment as --watch.
    if args.line_by_line:
        if args.interactive or args.continue_session or args.sessions:
            parser.error("--line-by-line cannot combine with -i/--continue/--sessions")
        if args.watch:
            parser.error("--line-by-line cannot combine with --watch")
        if args.prompt is None and dashdash_prompt is None:
            parser.error("--line-by-line needs a prompt (-p/--prompt or after '--'): "
                         "it is the task run against each line")
        if args.file is None and sys.stdin.isatty():
            parser.error("--line-by-line reads --file or piped stdin, "
                         "but stdin is a terminal and no --file was given")
        if args.cores < 1:
            parser.error("--cores must be >= 1")

    # `cai decide` preconditions, same early-fail treatment: a headless mode
    # whose prompt IS the question and whose input IS the state.
    if deciding:
        if args.interactive or args.continue_session or args.sessions:
            parser.error("decide cannot combine with -i/--continue/--sessions")
        if args.watch:
            parser.error("decide cannot combine with --watch")
        if args.prompt is None and dashdash_prompt is None:
            parser.error("decide needs a question (-p/--prompt or after '--')")
        if args.choice is not None and args.score is not None:
            parser.error("--choice and --score are mutually exclusive")
        if args.score is not None and len(args.score) < 2:
            parser.error("--score needs at least two levels")
        if args.file is None and sys.stdin.isatty():
            parser.error("decide reads --file or piped stdin as the state, "
                         "but stdin is a terminal and no --file was given")

    # --cwd: move the whole process before any config/file/tool work, so --file,
    # the fs tool sandbox (which resolves against os.getcwd()) and every other
    # tool see paths relative to the requested directory.
    if args.cwd is not None:
        try:
            os.chdir(args.cwd)
        except OSError as e:
            print(f"cannot change to --cwd {args.cwd!r}: {e}", file=sys.stderr)
            return 1

    # --allowed-paths / --disallowed-paths: publish the roots as
    # CAI_ALLOWED_PATHS / CAI_DISALLOWED_PATHS after the --cwd chdir (so
    # relative entries resolve against it). cai.safe_path reads the vars
    # in-process, and every spawned MCP server inherits them through
    # os.environ.
    if args.allowed_paths is not None:
        if not _publish_allowed_paths(args.allowed_paths):
            return 1
    if args.disallowed_paths is not None:
        if not _publish_disallowed_paths(args.disallowed_paths):
            return 1

    # heavy imports happen only here - after argcomplete has short-circuited, so
    # tab completion never pays for them.
    import threading

    from cai import config
    from cai.environment import Environment
    from cai.agent import Run
    from cai.api import OpenAiApi
    from cai.ui import TerminalUI

    # --base-url / --api-key: registered before the first load_config /
    # load_api_key call so every consumer in the process - this bootstrap, the
    # TUI's models registry, sub-agents falling back to config - sees them.
    # CAI_BASE_URL / CAI_API_KEY are the same two overrides handed over in the
    # environment - how launch_agent gives a child process its parent's
    # endpoint without the key showing in a process listing. popped, so no
    # tool process this one spawns inherits the key.
    env_base_url = os.environ.pop("CAI_BASE_URL", None)
    env_api_key = os.environ.pop("CAI_API_KEY", None)
    config.set_override("base_url", args.base_url or env_base_url)
    config.set_override("api_key", args.api_key or env_api_key)

    try:
        cfg = config.load_config()
        api_key = config.load_api_key()
    except (FileNotFoundError, ValueError) as e:
        print(e, file=sys.stderr)
        return 1

    prompt = _resolve_prompt(args, dashdash_prompt, parser)
    if deciding:
        return _run_system_one(args, prompt, parser)
    system_prompt = _resolve_system_prompt(args, parser)

    if args.headless is not None:
        from cai import headless
        if args.child_of is not None:
            # a sub-agent's prompt is exactly what its parent composed.
            system_prompt = args.system_prompt
        return headless.run(args.headless or None,
                            display_name=args.name,
                            model=args.model,
                            system_prompt=system_prompt,
                            tools=args.tool,
                            skills=args.skill,
                            reasoning_effort=args.reasoning_effort,
                            temperature=args.temperature,
                            max_steps=args.max_steps,
                            child_of=args.child_of,
                            scratch=args.scratch)

    if args.attach is not None:
        from cai import tui
        return tui.run(attach=args.attach)

    # resume flags. --continue resolves the most recent saved session up front;
    # --sessions defers the choice to a picker shown once the TUI is up. both
    # imply interactive and resume the chosen session in place (autosave writes
    # back to it). they are mutually exclusive.
    if args.continue_session and args.sessions:
        parser.error("--continue and --sessions are mutually exclusive")
    resume_path = None
    pick_session = False
    if args.continue_session:
        from cai.session import SessionsRegistry
        saved = SessionsRegistry.list_sessions()
        if saved:
            resume_path = saved[0]
        else:
            _diag("[no saved sessions to continue — starting fresh]")
        args.interactive = True
    elif args.sessions:
        pick_session = True
        args.interactive = True

    # interactive TUI: explicit (-i / a resume flag), or the default when cai is
    # run on a terminal with no prompt to act on (no -p/'--', no --file, no
    # piped stdin).
    interactive = args.interactive
    if not interactive and prompt is None and not args.file and sys.stdin.isatty():
        interactive = True
    if interactive:
        from cai import tui
        return tui.run(model=args.model,
                       system_prompt=system_prompt,
                       tools=args.tool,
                       skills=args.skill,
                       reasoning_effort=args.reasoning_effort,
                       temperature=args.temperature,
                       max_steps=args.max_steps,
                       resume_path=resume_path,
                       pick_session=pick_session,
                       initial_prompt=prompt,
                       display_name=args.name)

    model = args.model or cfg.model
    try:
        env = Environment.default().load()
    except ValueError as e:
        # a cai.sandbox that covers nothing: see Environment.check_sandboxes.
        parser.error(str(e))
    # the cai.settings skills / tools are auto-activated on every CLI run, merged
    # in on top of any --skill / --tool the user passed.
    tools = Environment.merge_activations(args.tool, env.settings.tools)
    skills = Environment.merge_activations(args.skill, env.settings.skills)
    api = OpenAiApi(cfg.base_url,
                    api_key,
                    ssl_verify=config.load_optional("ssl_verify", True))

    def _driver(run):
        # the settings flag the TUI honors gates the headless stream too.
        return _drive_served(run, show_reasoning=env.settings.show_reasoning)

    def _spawn(messages):
        return Run(messages,
                   model,
                   api,
                   env=env,
                   system_prompt=system_prompt,
                   tools=tools,
                   skills=skills,
                   ui=TerminalUI(),
                   interrupt=threading.Event(),
                   reasoning_effort=args.reasoning_effort,
                   temperature=args.temperature,
                   max_steps=args.max_steps,
                   tool_result_max_chars=env.settings.tool_result_max_chars,
                   stream=not args.non_streaming,
                   strict_format=args.strict_format,
                   display_name=args.name)

    if args.watch:
        from cai import watch

        # the static turns every trigger shares - the --file block (read once,
        # up front, so a bad path fails now and not mid-watch) and the prompt.
        # per trigger the settled window text is prepended, mirroring the
        # stdin/file/prompt order of a normal piped run.
        base_messages = []
        if args.file:
            try:
                with open(args.file) as f:
                    file_content = f.read()
            except OSError as e:
                parser.error(f"cannot read --file: {e}")
            block = f"<file_content path={args.file!r}>\n{file_content}\n</file_content>"
            base_messages.append({"role": "user", "content": block})
        base_messages.append({"role": "user", "content": prompt})

        def _make_run(text):
            messages = []
            messages.append({"role": "user", "content": text})
            for message in base_messages:
                messages.append(message)
            return _spawn(messages)

        return watch.run(_make_run,
                         _driver,
                         settle_after=args.watch_settle_after,
                         window=args.watch_window,
                         max_concurrents=args.cores)

    if args.line_by_line:
        from cai import lines

        source = _open_line_source(args, parser)

        def _make_line_run(line):
            messages = []
            messages.append({"role": "user", "content": line})
            messages.append({"role": "user", "content": prompt})
            return _spawn(messages)

        try:
            return lines.run(_make_line_run,
                             _nonblank_lines(source),
                             cores=args.cores,
                             show_reasoning=env.settings.show_reasoning)
        finally:
            if source is not sys.stdin:
                source.close()

    messages = _build_messages(args, prompt, parser)
    if not messages:
        parser.error("no prompt: pass -p/--prompt, a prompt after '--', --file, or piped stdin")

    return _driver(_spawn(messages))
