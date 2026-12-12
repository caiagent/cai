"""Tests for an agent's display name: what the user calls it (:name, --name),
kept beside its id, saved in its session file and told to every client."""
import json
import socket
import threading

import pytest

from cai import cli
from cai.agent import Agent
from cai.environment import Environment
from cai.session import SessionsRegistry, autosave_hooks
from cai.sessions_index import SessionsIndex
from cai.wire import Wire
from cai.wired_agent import WiredAgent


class _Api:
    """answers every turn with 'ok'."""

    def chat(self, messages, model, **kwargs):
        def gen():
            yield ("ok", None, None, {})
        return gen()


@pytest.fixture(autouse=True)
def _home(tmp_path, monkeypatch):
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.delenv("XDG_CONFIG_HOME", raising=False)


def _agent(**kwargs):
    return Agent(model="m", api=_Api(), env=Environment(), **kwargs)


def _turns():
    return [{"role": "user", "content": "fix the login bug"},
            {"role": "assistant", "content": "done"}]


# --- the agent ---------------------------------------------------------------

def test_an_agent_has_no_display_name_unless_given_one():
    assert _agent().display_name is None
    assert _agent(display_name="  login   fix\n").display_name == "login fix"
    assert _agent(display_name="   ").display_name is None


def test_set_display_name_keeps_the_id():
    agent = _agent(name="abc1234")
    assert agent.set_display_name("login fix") == "login fix"
    assert agent.display_name == "login fix"
    assert agent.name == "abc1234"
    assert agent.set_display_name("") is None
    assert agent.display_name is None


def test_the_display_name_round_trips_through_the_session_file(tmp_path):
    agent = _agent(display_name="login fix")
    agent.set_messages(_turns())
    path = agent.save(str(tmp_path / "abc1234.flow"))
    assert json.loads(open(path).read())["display_name"] == "login fix"

    other = _agent(display_name="something else")
    other.load(path)
    assert other.display_name == "login fix"
    assert other.name == "abc1234"


def test_loading_a_session_without_a_display_name_clears_it(tmp_path):
    path = str(tmp_path / "old.flow")
    payload = SessionsRegistry.flow_payload(_turns(), None, None, [], [], "m")
    del payload["display_name"]          # a file written before names existed
    SessionsRegistry.write_flow(path, payload)
    agent = _agent(display_name="mine")
    agent.load(path)
    assert agent.display_name is None


def test_naming_an_idle_agent_is_autosaved_at_once():
    env = Environment()
    agent = Agent(name="abc1234",
                  model="m",
                  api=_Api(),
                  env=env,
                  hooks=autosave_hooks(env.settings))
    agent.set_messages(_turns())
    agent.set_display_name("login fix")
    payload = SessionsRegistry.read_flow(SessionsRegistry.session_path("abc1234"))
    assert payload["display_name"] == "login fix"


def test_a_clone_does_not_carry_the_display_name():
    agent = _agent(display_name="login fix")
    assert agent.clone().display_name is None


# --- the session picker ------------------------------------------------------

def test_the_session_label_leads_with_the_display_name():
    payload = SessionsRegistry.flow_payload(_turns(), None, None, [], [], "m",
                                            display_name="login fix")
    path = SessionsRegistry.session_path("abc1234")
    SessionsRegistry.write_flow(path, payload)
    label = SessionsRegistry.session_label(path)
    assert "(2 msgs)  login fix - fix the login bug" in label


def test_a_session_is_found_by_its_display_name():
    payload = SessionsRegistry.flow_payload(_turns(), None, None, [], [], "m",
                                            display_name="quarterly")
    SessionsRegistry.write_flow(SessionsRegistry.session_path("abc1234"), payload)
    index = SessionsIndex()
    index.sync()
    assert index.search("quarterly") == ["abc1234"]


# --- over the wire -----------------------------------------------------------

@pytest.fixture
def wire():
    socks = []

    def _serve(agent):
        server_sock, client_sock = socket.socketpair()
        socks.append(server_sock)
        socks.append(client_sock)
        threading.Thread(target=WiredAgent(agent, server_sock).serve, daemon=True).start()
        return Wire(client_sock)

    yield _serve
    for sock in socks:
        sock.close()


def test_a_client_sets_and_reads_the_display_name(wire):
    agent = _agent(name="abc1234")
    client = wire(agent)
    assert client.control("get_info")[1]["display_name"] is None
    assert client.control("set_display_name", " login  fix ") == (True, "login fix", None)
    info = client.control("get_info")[1]
    assert info["display_name"] == "login fix"
    assert info["name"] == "abc1234"
    assert client.control("set_display_name", None) == (True, None, None)
    assert agent.display_name is None


# --- the tab line ------------------------------------------------------------

def test_a_tab_is_labelled_by_the_display_name_first():
    from cai.tui import _tab_label

    assert _tab_label("login fix", "some first prompt", "abc1234") == "login fix"
    assert _tab_label(None, "some first prompt", "abc1234") == "some first prompt"
    assert _tab_label(None, "", "abc1234") == "abc1234"


# --- :name -------------------------------------------------------------------

class _Client:
    def __init__(self, display_name=None):
        self.display_name = display_name

    def get_info(self):
        return {"name": "abc1234", "display_name": self.display_name}

    def set_display_name(self, display_name):
        self.display_name = display_name
        return display_name


class _Screen:
    def __init__(self):
        self.out = []

    def write(self, text, kind=None, block=False):
        self.out.append(text)


def test_bare_name_shows_it_and_changes_nothing():
    from cai.tui import _name_command

    screen = _Screen()
    assert _name_command(screen, _Client(), "") is None
    assert _name_command(screen, _Client("login fix"), "") is None
    assert screen.out == ["[no name - id abc1234; :name <text> sets one]\n",
                          "[login fix (id abc1234)]\n"]


def test_name_with_text_sets_it_and_dash_removes_it():
    from cai.tui import _name_command

    screen = _Screen()
    client = _Client()
    assert _name_command(screen, client, "login fix")["display_name"] == "login fix"
    assert _name_command(screen, client, "-")["display_name"] is None
    assert screen.out == ["[named login fix]\n", "[name removed - id abc1234]\n"]


# --- the command line --------------------------------------------------------

@pytest.mark.parametrize("argv", [["--name", "x", "--attach", "abc1234"],
                                  ["--name", "x", "--watch", "-p", "p"],
                                  ["--name", "x", "--line-by-line", "-p", "p"],
                                  ["--name", "x", "decide", "-p", "p"],
                                  ["--name", "  ", "-p", "p"]])
def test_name_is_refused_where_it_names_no_single_agent(argv):
    with pytest.raises(SystemExit):
        cli.main(argv)
