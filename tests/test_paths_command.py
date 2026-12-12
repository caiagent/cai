"""Tests for the :allow / :disallow TUI commands: bare shows the live list,
a comma list replaces it, '-' clears it, a bad entry is reported."""
from cai.tui import _paths_command


class FakeClient:
    def __init__(self):
        self.allowed = []
        self.disallowed = []
        self.calls = []
        self.queued = False

    def get_paths(self):
        return {"allowed": list(self.allowed), "disallowed": list(self.disallowed)}

    def set_paths(self, allowed=None, disallowed=None):
        self.calls.append((allowed, disallowed))
        if allowed == "/nope":
            return "entry does not exist: '/nope'", False
        if allowed is not None:
            self.allowed = []
            if allowed:
                self.allowed = [allowed]
        if disallowed is not None:
            self.disallowed = []
            if disallowed:
                self.disallowed = [disallowed]
        return None, self.queued


class FakeScreen:
    def __init__(self):
        self.out = []

    def write(self, text, kind=None, block=False):
        self.out.append(text)


def test_bare_shows_none():
    client = FakeClient()
    screen = FakeScreen()
    _paths_command(screen, client, "allow", "")
    assert screen.out == ["[allowed: (none)]\n"]
    assert client.calls == []


def test_spec_replaces_and_shows_the_list():
    client = FakeClient()
    screen = FakeScreen()
    _paths_command(screen, client, "allow", "/data")
    assert client.calls == [("/data", None)]
    assert screen.out == ["[allowed:]\n/data\n"]


def test_dash_clears_that_side_only():
    client = FakeClient()
    client.allowed = ["/data"]
    client.disallowed = ["/secret"]
    screen = FakeScreen()
    _paths_command(screen, client, "disallow", "-")
    assert client.calls == [(None, "")]
    assert client.allowed == ["/data"]
    assert screen.out == ["[disallowed: (none)]\n"]


def test_bad_entry_is_reported_and_changes_nothing():
    client = FakeClient()
    screen = FakeScreen()
    _paths_command(screen, client, "allow", "/nope")
    assert screen.out == ["[:allow entry does not exist: '/nope']\n"]
    assert client.allowed == []


# --- :pwd -------------------------------------------------------------------

class InfoClient:
    def __init__(self, info):
        self.info = info

    def get_info(self):
        if self.info is None:
            raise OSError("agent gone")
        return self.info


def test_pwd_prints_the_agents_cwd():
    from cai.tui import _pwd_command
    screen = FakeScreen()
    _pwd_command(screen, InfoClient({"cwd": "/srv/work"}))
    assert screen.out == ["[/srv/work]\n"]


def test_pwd_reports_a_wire_failure():
    from cai.tui import _pwd_command
    screen = FakeScreen()
    _pwd_command(screen, InfoClient(None))
    assert screen.out == ["[:pwd agent gone]\n"]


def test_pwd_is_in_the_palette():
    from cai import tui
    names = []
    for name, _help in tui._PALETTE_COMMANDS:
        names.append(name)
    assert "pwd" in names


def test_a_change_queued_behind_a_turn_says_so_instead_of_listing():
    client = FakeClient()
    client.queued = True
    screen = FakeScreen()
    _paths_command(screen, client, "allow", "/data")
    assert screen.out == ["[:allow: the change applies when the running turn ends]\n"]


# --- :tools / :skills opened while a turn runs ---------------------------------

class _ViewScreen(FakeScreen):
    """a screen whose overlays hand back what the test picked."""

    def __init__(self, picked):
        FakeScreen.__init__(self)
        self.picked = picked

    def prompt_tools_overlay(self, entries, active):
        return self.picked

    def prompt_skills_overlay(self, available, active):
        return self.picked


class _ViewClient:
    def __init__(self, queued):
        self.queued = queued
        self.sent = None

    def get_selected_tools(self):
        return []

    def get_available_tools(self):
        return ["fs__read", "fs__write"]

    def set_selected_tools(self, names):
        self.sent = names
        return self.queued

    def get_selected_skills(self):
        return []

    def get_available_skills(self):
        return ["fs"]

    def set_selected_skills(self, names):
        self.sent = names
        return self.queued

    def drain_errors(self):
        return []


def test_a_tools_change_queued_behind_a_turn_is_announced():
    from cai.tui.pickers import _open_tools

    screen = _ViewScreen({"fs__read"})
    client = _ViewClient(queued=True)
    _open_tools(screen, client, None)
    assert client.sent == ["fs__read"]
    assert screen.out == ["[tools: the change applies when the running turn ends]\n"]


def test_a_tools_change_on_an_idle_agent_says_nothing():
    from cai.tui.pickers import _open_tools

    screen = _ViewScreen({"fs__read"})
    client = _ViewClient(queued=False)
    _open_tools(screen, client, None)
    assert screen.out == []


def test_a_skills_change_queued_behind_a_turn_is_announced():
    from cai.tui.pickers import _open_skills

    screen = _ViewScreen({"fs"})
    client = _ViewClient(queued=True)
    _open_skills(screen, client, None)
    assert client.sent == ["fs"]
    assert screen.out == ["[skills: the change applies when the running turn ends]\n"]


def test_the_views_are_not_refused_while_busy():
    from cai.tui import _SESSION_COMMANDS

    gated = []
    for command in _SESSION_COMMANDS:
        if command.idle:
            gated.append(command.name)
    assert gated == ["continue", "load", "clear", "new", "redraw"]
