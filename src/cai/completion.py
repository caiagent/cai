"""completion: `cai completion install|uninstall` - shell tab completion.

Tab completion is argcomplete's: the shell runs `cai` itself to ask what fits
at the cursor (cli.main hands the parser to argcomplete.autocomplete). The
shell only has to be told to do that, and this module is the one way to tell
it:

    cai completion install

writes argcomplete's hook to ~/.config/cai/completion.sh (one script, it
serves bash and zsh alike) and adds one marked line that sources it to the rc
file of every shell detected. A shell counts as detected when it is the login
shell ($SHELL) or its rc file already exists - cai never creates the rc file
of a shell the user does not use. `--shell` names the shells instead.

Every step is printed: what was detected and why, each file written, and
what was already in place. Installing twice changes nothing; `uninstall`
takes the line back out of the rc files and deletes the script."""
import os
import shlex

import argcomplete

from cai import config


SHELLS = ("bash", "zsh")

# ends the line cai adds to an rc file, and is how that line is found again
MARKER = "# cai completion"

# zsh only knows `compdef` once its completion system is up; a .zshrc that
# never ran compinit gets it started here, ahead of argcomplete's hook.
_ZSH_COMPINIT = """\
if [ -n "${ZSH_VERSION-}" ] && ! whence compdef >/dev/null; then
    autoload -Uz compinit && compinit
fi
"""


def script_path():
    return os.path.join(config.config_dir(), "completion.sh")


def rc_path(shell):
    if shell == "zsh":
        return os.path.join(os.environ.get("ZDOTDIR") or os.path.expanduser("~"), ".zshrc")
    return os.path.expanduser("~/.bashrc")


def rc_line():
    path = shlex.quote(script_path())
    return f"[ -r {path} ] && . {path}  {MARKER}"


def detect_shells():
    """[(shell, why)] for each shell in use: the login shell, and any whose
    rc file exists."""
    login = os.path.basename(os.environ.get("SHELL", ""))
    detected = []
    for shell in SHELLS:
        reasons = []
        if shell == login:
            reasons.append(f"login shell, $SHELL={os.environ['SHELL']}")
        if os.path.exists(rc_path(shell)):
            reasons.append(f"{_short(rc_path(shell))} exists")
        if reasons:
            detected.append((shell, "; ".join(reasons)))
    return detected


def _short(path):
    """the path with the home directory written as ~, for messages."""
    home = os.path.expanduser("~")
    if path == home or path.startswith(home + os.sep):
        return "~" + path[len(home):]
    return path


def _read_lines(path):
    if not os.path.exists(path):
        return []
    with open(path) as f:
        return f.read().splitlines()


def _write_lines(path, lines):
    with open(path, "w") as f:
        f.write("".join(line + "\n" for line in lines))


def _is_ours(line):
    return line.rstrip().endswith(MARKER)


def _write_script():
    script = ("# written by `cai completion install` - run it again to refresh.\n"
              + _ZSH_COMPINIT
              + argcomplete.shellcode(["cai"], shell="bash"))
    path = script_path()
    previous = None
    if os.path.exists(path):
        with open(path) as f:
            previous = f.read()
    if previous == script:
        print(f"script: {_short(path)} is already up to date")
        return
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w") as f:
        f.write(script)
    verb = "wrote" if previous is None else "updated"
    print(f"script: {verb} {_short(path)} (the completion hook, for bash and zsh)")


def _install_rc(shell):
    path = rc_path(shell)
    lines = _read_lines(path)
    wanted = rc_line()
    if wanted in lines:
        print(f"{shell}: {_short(path)} already sources the script - left as is")
        return
    stale = [line for line in lines if _is_ours(line)]
    lines = [line for line in lines if not _is_ours(line)]
    existed = os.path.exists(path)
    _write_lines(path, lines + [wanted])
    if stale:
        print(f"{shell}: replaced the old cai line in {_short(path)} with:")
    elif existed:
        print(f"{shell}: appended one line to {_short(path)}:")
    else:
        print(f"{shell}: created {_short(path)} with one line:")
    print(f"    {wanted}")


def install(shells=None):
    """install completion for `shells` (default: the detected ones)."""
    if shells:
        targets = list(dict.fromkeys(shells))
        print("shells: " + ", ".join(targets) + " (named with --shell)")
    else:
        detected = detect_shells()
        if not detected:
            print("no bash or zsh detected: $SHELL is "
                  f"{os.environ.get('SHELL') or 'unset'} and neither "
                  f"{_short(rc_path('bash'))} nor {_short(rc_path('zsh'))} exists.\n"
                  "name one: cai completion install --shell bash")
            return 1
        print("detected shells:")
        for shell, why in detected:
            print(f"    {shell} ({why})")
        for shell in SHELLS:
            if shell not in [name for name, _ in detected]:
                print(f"    {shell} not detected - skipped")
        targets = [shell for shell, _ in detected]

    _write_script()
    for shell in targets:
        _install_rc(shell)
    print("done. open a new shell to use it, or load it into this one:")
    print(f"    . {shlex.quote(script_path())}")
    return 0


def uninstall():
    """take the cai line out of every rc file and delete the script."""
    for shell in SHELLS:
        path = rc_path(shell)
        lines = _read_lines(path)
        kept = [line for line in lines if not _is_ours(line)]
        if len(kept) == len(lines):
            print(f"{shell}: no cai line in {_short(path)} - nothing to remove")
            continue
        _write_lines(path, kept)
        print(f"{shell}: removed the cai line from {_short(path)}")
    path = script_path()
    if os.path.exists(path):
        os.remove(path)
        print(f"script: deleted {_short(path)}")
    else:
        print(f"script: {_short(path)} does not exist - nothing to delete")
    print("done. shells already open keep completion until they are closed.")
    return 0
