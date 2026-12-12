"""Tests for the run defaults: reasoning_effort, temperature and max_steps as
config - config.json keys, cai.settings attributes - that a run falls back to
when its agent was told nothing more specific."""
import json

import pytest

from cai import config
from cai.agent import Agent
from cai.environment import Environment, Settings
from cai.llm import MaxStepsReached


class _Api:
    """answers every turn with 'ok' and keeps what each request asked for."""

    def __init__(self):
        self.asked = []

    def chat(self, messages, model, **kwargs):
        self.asked.append((kwargs.get("reasoning_effort"), kwargs.get("temperature")))

        def gen():
            yield ("ok", None, None, {})
        return gen()


@pytest.fixture
def home(tmp_path, monkeypatch):
    """an empty install: HOME with a config.json the test fills in."""
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.delenv("XDG_CONFIG_HOME", raising=False)
    directory = tmp_path / ".config" / "cai"
    directory.mkdir(parents=True)

    def write(**keys):
        data = {"base_url": "http://x", "model": "m"}
        data.update(keys)
        (directory / "config.json").write_text(json.dumps(data))
        return directory
    write()
    return write


def _agent(env, **kwargs):
    return Agent(model="m", api=_Api(), env=env, **kwargs)


# --- the settings ------------------------------------------------------------

def test_nothing_is_set_by_default():
    settings = Settings()
    assert settings.reasoning_effort is None
    assert settings.temperature is None
    assert settings.max_steps is None


def test_load_takes_the_keys_from_config_json(home):
    home(reasoning_effort="high", temperature=0.2, max_steps=40)
    settings = Environment().load().settings
    assert settings.reasoning_effort == "high"
    assert settings.temperature == 0.2
    assert settings.max_steps == 40


def test_load_leaves_them_unset_without_the_keys(home):
    settings = Environment().load().settings
    assert settings.reasoning_effort is None
    assert settings.temperature is None
    assert settings.max_steps is None


def test_init_py_wins_over_config_json(home):
    directory = home(reasoning_effort="low", temperature=0.9, max_steps=5)
    (directory / "init.py").write_text("import cai\n"
                                       "cai.settings.reasoning_effort = 'high'\n"
                                       "cai.settings.max_steps = 70\n")
    settings = Environment().load().settings
    assert settings.reasoning_effort == "high"
    assert settings.max_steps == 70
    assert settings.temperature == 0.9      # init.py said nothing: the file's


@pytest.mark.parametrize("keys", [{"reasoning_effort": 3},
                                  {"reasoning_effort": "  "},
                                  {"temperature": "warm"},
                                  {"temperature": -1},
                                  {"temperature": True},
                                  {"max_steps": 0},
                                  {"max_steps": 2.5},
                                  {"max_steps": "ten"}])
def test_a_value_that_cannot_be_used_stops_the_load(home, keys):
    home(**keys)
    with pytest.raises(ValueError) as error:
        Environment().load()
    assert list(keys)[0] in str(error.value)


def test_the_checks_pass_good_values_through():
    assert config.check_reasoning_effort(" high ") == "high"
    assert config.check_temperature(1) == 1.0
    assert config.check_temperature(0) == 0.0
    assert config.check_max_steps(1) == 1
    assert config.check_reasoning_effort(None) is None
    assert config.check_temperature(None) is None
    assert config.check_max_steps(None) is None


# --- the agent ---------------------------------------------------------------

def test_an_agent_starts_with_the_env_defaults():
    env = Environment()
    env.settings.reasoning_effort = "high"
    env.settings.temperature = 0.2
    env.settings.max_steps = 40
    agent = _agent(env)
    assert (agent.reasoning_effort, agent.temperature, agent.max_steps) == ("high", 0.2, 40)
    agent.run("hi").wait()
    assert agent.api.asked == [("high", 0.2)]


def test_the_callers_own_values_win():
    env = Environment()
    env.settings.reasoning_effort = "high"
    env.settings.temperature = 0.2
    env.settings.max_steps = 40
    agent = _agent(env, reasoning_effort="low", temperature=0, max_steps=3)
    assert agent.max_steps == 3
    agent.run("hi").wait()
    assert agent.api.asked == [("low", 0)]


def test_an_agent_without_defaults_sends_nothing():
    agent = _agent(Environment())
    agent.run("hi").wait()
    assert agent.api.asked == [(None, None)]
    assert agent.max_steps is None


def test_the_default_step_limit_ends_a_run():
    class _Looping:
        def chat(self, messages, model, **kwargs):
            def gen():
                call = {"id": "c1", "type": "function",
                        "function": {"name": "nope", "arguments": "{}"}}
                yield (None, None, [call], {})
            return gen()

    env = Environment()
    env.settings.max_steps = 2
    agent = Agent(model="m", api=_Looping(), env=env)
    with pytest.raises(MaxStepsReached):
        agent.run("go").wait()


def test_the_value_is_saved_with_the_session_like_the_model(tmp_path):
    env = Environment()
    env.settings.reasoning_effort = "high"
    agent = _agent(env)
    agent.run("hi").wait()
    path = agent.save(str(tmp_path / "s.flow"))
    assert json.loads(open(path).read())["settings"]["reasoning_effort"] == "high"


def test_a_loaded_sessions_value_wins_over_the_default(tmp_path):
    source = _agent(Environment(), reasoning_effort="low")
    source.run("hi").wait()
    path = source.save(str(tmp_path / "s.flow"))
    env = Environment()
    env.settings.reasoning_effort = "high"
    agent = _agent(env)
    agent.load(path)
    assert agent.reasoning_effort == "low"


def test_a_session_saved_without_a_value_keeps_the_default(tmp_path):
    source = _agent(Environment())
    source.run("hi").wait()
    path = source.save(str(tmp_path / "s.flow"))
    env = Environment()
    env.settings.reasoning_effort = "high"
    agent = _agent(env)
    agent.load(path)
    assert agent.reasoning_effort == "high"
