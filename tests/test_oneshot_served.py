"""A one-shot `cai -p` run serves its agent on a socket while it runs - what
lets it launch sub-agents and be attached to - and `cai --attach` opens the
TUI on an agent that is already served.

Real `python -m cai` processes against a private ~/.config/cai (HOME is a tmp
dir). No network: the install's init.py replaces the model call with one that
waits for a `release` file, then answers.
"""
import json
import os
import subprocess
import sys
import time

import pytest

from cai.agents_registry import AgentsRegistry
from cai.wire import Wire


_INIT = '''
import os
import time

from cai.api import OpenAiApi

_HOME = os.path.expanduser("~")


def _chat(self, messages, model, **kwargs):
    def gen():
        while not os.path.exists(os.path.join(_HOME, "release")):
            time.sleep(0.01)
        yield ("the answer", None, None, {})
    return gen()


OpenAiApi.chat = _chat
'''


@pytest.fixture
def home(tmp_path, monkeypatch):
    monkeypatch.setenv("HOME", str(tmp_path))
    config_dir = tmp_path / ".config" / "cai"
    config_dir.mkdir(parents=True)
    config = {}
    config["base_url"] = "http://config.invalid/v1"
    config["model"] = "test-model"
    (config_dir / "config.json").write_text(json.dumps(config))
    (config_dir / "api_key").write_text("sk-test\n")
    (config_dir / "init.py").write_text(_INIT)
    return tmp_path


def _cai(home, *args):
    env = dict(os.environ)
    env["HOME"] = str(home)
    return subprocess.Popen([sys.executable, "-m", "cai", *args],
                            env=env,
                            cwd=str(home),
                            stdin=subprocess.DEVNULL,
                            stdout=subprocess.PIPE,
                            stderr=subprocess.PIPE,
                            text=True)


def _served_names(proc, timeout=20.0):
    """wait for the process to serve an agent; the names being served."""
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        assert proc.poll() is None, proc.stderr.read()
        names = AgentsRegistry.list_names()
        if names:
            return names
        time.sleep(0.05)
    proc.kill()
    pytest.fail("the run never served its agent")


def test_a_one_shot_run_is_served_while_it_runs_and_cleans_up(home):
    proc = _cai(home, "-p", "the question")
    try:
        names = _served_names(proc)
        assert len(names) == 1
        # any client can reach it, like any other agent, mid-run.
        channel = AgentsRegistry.connect(names[0])
        wire = Wire(channel)
        ok, info, _error = wire.control("get_info")
        assert ok
        assert info["name"] == names[0]
        assert info["busy"] is True
        assert info["first_prompt"] == "the question"
        # ... and sees the turn it did not submit: the events, then the result.
        (home / "release").write_text("")
        channel.settimeout(20)
        result = None
        while result is None:
            messages = wire.recv()
            assert messages is not None
            for msg in messages:
                if msg.get("type") != Wire.RESULT: continue
                result = msg.get("text")
        channel.close()
        assert result == "the answer"
        out, _err = proc.communicate(timeout=20)
        assert proc.returncode == 0
        assert out.strip() == "the answer"
        assert not os.path.exists(AgentsRegistry.sock_path(names[0]))
    finally:
        if proc.poll() is None:
            proc.kill()
            proc.wait(timeout=10)


def test_a_one_shot_run_keeps_its_own_terminal_ui(home):
    # served, yet a hook's question still goes to the run's own terminal UI,
    # not out over the wire: the human of a one-shot run is at its terminal.
    from cai.agent import Agent
    from cai.environment import Environment
    from cai.ui import BaseUI
    from cai.wired_agent import UnixWiredAgent

    class _Api:
        def chat(self, messages, model, **kwargs):
            return iter(())

    ui = BaseUI()
    agent = Agent(model="m", api=_Api(), env=Environment(), ui=ui)
    server = UnixWiredAgent(agent, keep_ui=True)
    try:
        assert agent._ui is ui
    finally:
        server.close()
        agent.close()


def test_attach_to_an_agent_nobody_serves_is_refused(home):
    proc = _cai(home, "--attach", "nobody")
    out, err = proc.communicate(timeout=30)
    assert proc.returncode == 1
    assert "no agent of that id is being served" in err


def test_attach_takes_no_prompt_and_shapes_no_agent(home):
    proc = _cai(home, "--attach", "x", "-p", "hi")
    _out, err = proc.communicate(timeout=30)
    assert proc.returncode == 2
    assert "--attach takes no prompt" in err
    proc = _cai(home, "--attach", "x", "--model", "m")
    _out, err = proc.communicate(timeout=30)
    assert proc.returncode == 2
    assert "the agent already exists" in err
