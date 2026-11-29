"""Tests for cai.completion - the `cai completion install|uninstall`
subcommand: which shells are detected, what lands in the rc files, that a
second install changes nothing, and that uninstall takes it all back. Each
test gets its own home via HOME."""
import os
import subprocess

import pytest

from cai import cli
from cai import completion


@pytest.fixture(autouse=True)
def _isolate_home(tmp_path, monkeypatch):
    home = tmp_path / "home"
    home.mkdir()
    monkeypatch.setenv("HOME", str(home))
    monkeypatch.delenv("ZDOTDIR", raising=False)
    monkeypatch.setenv("SHELL", "/bin/bash")


def _read(path):
    with open(path) as f:
        return f.read()


def _write(path, text):
    with open(path, "w") as f:
        f.write(text)


def test_install_detects_login_shell_only(capsys):
    assert cli.main(["completion", "install"]) == 0
    out = capsys.readouterr().out
    assert "bash (login shell, $SHELL=/bin/bash)" in out
    assert "zsh not detected - skipped" in out
    assert "created ~/.bashrc" in out
    assert _read(completion.rc_path("bash")) == completion.rc_line() + "\n"
    assert os.path.exists(completion.script_path())
    assert not os.path.exists(completion.rc_path("zsh"))


def test_install_detects_a_shell_by_its_rc_file(capsys):
    _write(completion.rc_path("zsh"), "export FOO=1\n")
    assert cli.main(["completion", "install"]) == 0
    out = capsys.readouterr().out
    assert "zsh (~/.zshrc exists)" in out
    assert "zsh: appended one line to ~/.zshrc" in out
    assert _read(completion.rc_path("zsh")) == "export FOO=1\n" + completion.rc_line() + "\n"


def test_zsh_rc_follows_zdotdir(tmp_path, monkeypatch):
    monkeypatch.setenv("ZDOTDIR", str(tmp_path / "zdot"))
    assert completion.rc_path("zsh") == str(tmp_path / "zdot" / ".zshrc")


def test_install_twice_changes_nothing(capsys):
    cli.main(["completion", "install"])
    before = _read(completion.rc_path("bash"))
    capsys.readouterr()
    assert cli.main(["completion", "install"]) == 0
    out = capsys.readouterr().out
    assert "already up to date" in out
    assert "already sources the script" in out
    assert _read(completion.rc_path("bash")) == before


def test_install_replaces_a_stale_line(capsys):
    _write(completion.rc_path("bash"), f"alias x=y\n. /old/place  {completion.MARKER}\n")
    cli.main(["completion", "install"])
    assert "replaced the old cai line" in capsys.readouterr().out
    assert _read(completion.rc_path("bash")) == "alias x=y\n" + completion.rc_line() + "\n"


def test_install_keeps_an_rc_file_without_a_final_newline():
    _write(completion.rc_path("bash"), "alias x=y")
    cli.main(["completion", "install"])
    assert _read(completion.rc_path("bash")) == "alias x=y\n" + completion.rc_line() + "\n"


def test_shell_flag_overrides_detection(capsys):
    assert cli.main(["completion", "install", "--shell", "zsh"]) == 0
    assert "zsh (named with --shell)" in capsys.readouterr().out
    assert os.path.exists(completion.rc_path("zsh"))
    assert not os.path.exists(completion.rc_path("bash"))


def test_install_with_no_shell_detected(monkeypatch, capsys):
    monkeypatch.setenv("SHELL", "/usr/bin/fish")
    assert cli.main(["completion", "install"]) == 1
    assert "no bash or zsh detected" in capsys.readouterr().out
    assert not os.path.exists(completion.script_path())


def test_uninstall_takes_it_all_back(capsys):
    _write(completion.rc_path("bash"), "alias x=y\n")
    cli.main(["completion", "install"])
    capsys.readouterr()
    assert cli.main(["completion", "uninstall"]) == 0
    out = capsys.readouterr().out
    assert "bash: removed the cai line from ~/.bashrc" in out
    assert "zsh: no cai line in ~/.zshrc" in out
    assert "script: deleted" in out
    assert _read(completion.rc_path("bash")) == "alias x=y\n"
    assert not os.path.exists(completion.script_path())
    assert not os.path.exists(completion.rc_path("zsh"))


def test_installed_script_registers_cai_in_bash():
    cli.main(["completion", "install"])
    result = subprocess.run(
        ["bash", "--norc", "-c", f". {completion.rc_path('bash')}; complete -p cai"],
        capture_output=True, text=True)
    assert "_python_argcomplete cai" in result.stdout
