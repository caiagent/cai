"""Tests for `cai --headless` - one agent, headless, in a process of its own.

Each test starts a real `python -m cai --headless` process against a private
~/.config/cai (HOME is a tmp dir) and talks to it only over its unix socket.
No model is ever called: the tests drive the control plane (get_info, kill)
and the process's lifetime, so the config's base_url points nowhere.
"""
import json
import os
import signal
import subprocess
import sys
import time

import pytest

from cai.agents_registry import AgentsRegistry
from cai.wire import Wire
from cai.wired_agent import WiredAgent


@pytest.fixture
def home(tmp_path, monkeypatch):
    """a private ~/.config/cai holding the two files cai requires, shared by
    this process (which resolves socket paths) and the served one."""
    monkeypatch.setenv("HOME", str(tmp_path))
    config_dir = tmp_path / ".config" / "cai"
    config_dir.mkdir(parents=True)
    config = {}
    config["base_url"] = "http://127.0.0.1:1/v1"
    config["model"] = "test-model"
    (config_dir / "config.json").write_text(json.dumps(config))
    (config_dir / "api_key").write_text("sk-test\n")
    return tmp_path


def _headless(home, *args):
    env = dict(os.environ)
    env["HOME"] = str(home)
    return subprocess.Popen([sys.executable, "-m", "cai", "--headless", *args],
                            env=env,
                            cwd=str(home),
                            stdin=subprocess.DEVNULL,
                            stdout=subprocess.PIPE,
                            stderr=subprocess.PIPE,
                            text=True)


def _wait_socket(proc, name, timeout=20.0):
    """block until the served agent's socket accepts a connection; fail with
    the process's stderr if it exits first."""
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if proc.poll() is not None:
            pytest.fail(f"headless exited {proc.returncode}: {proc.stderr.read()}")
        try:
            return AgentsRegistry.connect(name)
        except OSError:
            time.sleep(0.05)
    proc.kill()
    pytest.fail("headless never bound its socket")


def _stop(proc):
    if proc.poll() is None:
        proc.kill()
    proc.wait(timeout=10)
    proc.stdout.close()
    proc.stderr.close()


def test_headless_answers_control_ops_over_its_socket(home):
    proc = _headless(home, "worker", "--model", "other-model")
    try:
        channel = _wait_socket(proc, "worker")
        ok, info, _error = Wire(channel).control("get_info")
        channel.close()
        assert ok
        assert info["name"] == "worker"
        assert info["model"] == "other-model"
        assert "worker" in AgentsRegistry.list_names()
    finally:
        _stop(proc)


def test_kill_op_ends_the_process_and_removes_the_socket(home):
    proc = _headless(home, "worker")
    try:
        channel = _wait_socket(proc, "worker")
        ok, _value, _error = Wire(channel).control("kill")
        channel.close()
        assert ok
        assert proc.wait(timeout=10) == 0
        assert not os.path.exists(AgentsRegistry.sock_path("worker"))
    finally:
        _stop(proc)


def test_sigterm_ends_the_process_and_removes_the_socket(home):
    proc = _headless(home, "worker")
    try:
        _wait_socket(proc, "worker").close()
        proc.send_signal(signal.SIGTERM)
        assert proc.wait(timeout=10) == 0
        assert not os.path.exists(AgentsRegistry.sock_path("worker"))
    finally:
        _stop(proc)


def test_bare_headless_generates_a_name(home):
    proc = _headless(home)
    try:
        deadline = time.monotonic() + 20.0
        names = []
        while not names and time.monotonic() < deadline:
            assert proc.poll() is None, proc.stderr.read()
            names = AgentsRegistry.list_names()
            time.sleep(0.05)
        assert len(names) == 1
        channel = AgentsRegistry.connect(names[0])
        ok, info, _error = Wire(channel).control("get_info")
        channel.close()
        assert ok
        assert info["name"] == names[0]
    finally:
        _stop(proc)


def test_headless_refuses_a_name_that_is_already_served(home):
    first = _headless(home, "worker")
    try:
        _wait_socket(first, "worker").close()
        second = _headless(home, "worker")
        try:
            assert second.wait(timeout=20) == 1
            assert "already being served" in second.stderr.read()
        finally:
            _stop(second)
        # the live agent kept its socket.
        channel = AgentsRegistry.connect("worker")
        ok, info, _error = Wire(channel).control("get_info")
        channel.close()
        assert ok
        assert info["name"] == "worker"
    finally:
        _stop(first)


def test_headless_refuses_a_name_with_a_slash(home):
    proc = _headless(home, "a/b")
    try:
        assert proc.wait(timeout=20) == 1
        assert "cannot contain '/'" in proc.stderr.read()
    finally:
        _stop(proc)


def test_headless_takes_no_prompt(home):
    proc = _headless(home, "worker", "-p", "hello")
    try:
        assert proc.wait(timeout=20) == 2
        assert "--headless takes no prompt" in proc.stderr.read()
    finally:
        _stop(proc)


class _IdleAgent:
    """the least a WiredAgent touches without running a turn."""

    def set_ui(self, ui):
        self.ui = ui

    def stop(self):
        pass


def test_wait_closed_reports_the_end_of_serving():
    wired = WiredAgent(_IdleAgent())
    assert wired.wait_closed(timeout=0.01) is False
    wired.shutdown()
    assert wired.wait_closed(timeout=1) is True


# --------------------------------------------------------------------------
# --child-of: the process as a sub-agent of another agent (what launch_agent starts)
# --------------------------------------------------------------------------

def test_a_child_exits_when_its_parent_agent_stops_being_served(home):
    # the parent is an agent, not a process: here its process is asked to stop
    # serving (kill op), and the child - a process of its own, started by this
    # test - notices over the parent's socket and leaves too.
    parent = _headless(home, "boss")
    child = None
    try:
        _wait_socket(parent, "boss").close()
        child = _headless(home, "worker", "--child-of", "boss")
        _wait_socket(child, "worker").close()
        time.sleep(1.0)
        assert child.poll() is None           # it lives while its parent does
        channel = AgentsRegistry.connect("boss")
        Wire(channel).control("kill")
        channel.close()
        assert child.wait(timeout=20) == 0
        assert not os.path.exists(AgentsRegistry.sock_path("worker"))
    finally:
        _stop(parent)
        if child is not None:
            _stop(child)


def test_a_child_exits_when_its_parents_process_dies(home):
    parent = _headless(home, "boss")
    child = None
    try:
        _wait_socket(parent, "boss").close()
        child = _headless(home, "worker", "--child-of", "boss")
        _wait_socket(child, "worker").close()
        parent.kill()                         # no goodbye: the child must notice
        assert child.wait(timeout=20) == 0
        assert not os.path.exists(AgentsRegistry.sock_path("worker"))
    finally:
        _stop(parent)
        if child is not None:
            _stop(child)


def test_child_of_an_agent_nobody_serves_is_refused(home):
    proc = _headless(home, "worker", "--child-of", "nobody")
    try:
        assert proc.wait(timeout=20) == 1
        assert "no agent of that id is being served" in proc.stderr.read()
    finally:
        _stop(proc)


def test_a_child_takes_exactly_what_it_is_given(home):
    # the install activates a skill and carries a SYSTEM.md: a plain headless
    # agent picks both up, a sub-agent gets only what its parent passed.
    config_dir = home / ".config" / "cai"
    (config_dir / "init.py").write_text("import cai\ncai.settings.skills = ['fs']\n")
    (config_dir / "SYSTEM.md").write_text("INSTALL PROMPT\n")
    plain = _headless(home, "plain", "--system-prompt", "GIVEN")
    child = None
    try:
        channel = _wait_socket(plain, "plain")
        _ok, plain_info, _error = Wire(channel).control("get_info")
        channel.close()
        child = _headless(home, "child", "--system-prompt", "GIVEN", "--child-of", "plain")
        channel = _wait_socket(child, "child")
        _ok, child_info, _error = Wire(channel).control("get_info")
        channel.close()
        assert "fs" in plain_info["skills"]
        assert "INSTALL PROMPT" in plain_info["system_prompt_base"]
        assert child_info["skills"] == []
        assert child_info["system_prompt_base"] == "GIVEN"
    finally:
        _stop(plain)
        if child is not None:
            _stop(child)


def test_a_given_scratch_directory_is_never_deleted(home, tmp_path):
    scratch = tmp_path / "shared-scratch"
    scratch.mkdir()
    proc = _headless(home, "worker", "--scratch", str(scratch))
    try:
        channel = _wait_socket(proc, "worker")
        ok, _value, _error = Wire(channel).control("kill")
        channel.close()
        assert ok
        assert proc.wait(timeout=10) == 0
        assert scratch.is_dir()
    finally:
        _stop(proc)


def test_child_of_only_applies_to_headless(home):
    env = dict(os.environ)
    env["HOME"] = str(home)
    proc = subprocess.run([sys.executable, "-m", "cai", "--child-of", "boss", "-p", "hi"],
                          env=env,
                          cwd=str(home),
                          stdin=subprocess.DEVNULL,
                          capture_output=True,
                          text=True,
                          timeout=30)
    assert proc.returncode == 2
    assert "only apply to --headless" in proc.stderr
