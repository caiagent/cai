"""config: where cai reads its bootstrap settings.

Two files under ~/.config/cai/:
  config.json - required; must define at least `base_url` and `model`.
  api_key     - required; the bearer token for `base_url`.

config.json is parsed into a Config dataclass so its fields are typed and
discoverable (cfg.base_url, cfg.model) rather than string dict keys. Nothing is
defaulted: a missing or incomplete config stops cai with a clear message.

Optional keys (read via load_optional, never required) may also appear:
  ssl_verify           - false to skip TLS certificate verification on the api
                         layer, for self-signed/internal endpoints; default true.
  default_context_size - the context-size fallback the TUI uses for models it
                         does not recognize.
  python_base          - base interpreter the python tool's managed venv is
                         built from (default: cai's own interpreter).
  python_venv          - path to an EXISTING virtualenv (e.g. a pyenv one) the
                         python tool runs snippets under, instead of the managed
                         ~/.config/cai/venv. cai never builds, rebuilds or
                         deletes a user-supplied env.
  system_one_model     - the System One decision model `cai decide`
                         and cai.decide ask (e.g. "jev-latest"), served at `base_url` +
                         /systemone - or, when `base_url` is on openrouter.ai,
                         at its Decisions endpoint (model "~typesafe/jev-latest").
                         no default: both refuse to run without it (the CLI
                         also takes --model).
  system_one_base_url  - the endpoint System One calls go to, when it is not
                         `base_url` (default: `base_url`).
  reasoning_effort     - the reasoning effort a run asks for when nothing
                         more specific says (--reasoning-effort, a loaded
                         session): a provider-dependent level such as "low",
                         "medium" or "high". default: none is sent.
  temperature          - the sampling temperature, on the same terms
                         (--temperature). default: none is sent.
  max_steps            - the most agentic turns a run takes before giving up,
                         on the same terms (--max-steps). default: no limit.
  theme                - the TUI colour theme: the name of a <name>.json in
                         ~/.config/cai/themes/ or one shipped with cai (see
                         cai.theme). written by :theme; default "default".

A third file, system_one_api_key, is the bearer token for System One calls when
it differs from the chat one (default: the api_key file).

Every field, required or optional, can be SHADOWED from init.py: a cai.settings
attribute of the same name that is not None wins over the config.json value
(see Settings in cai.environment). config stays layer 0 - the environment is
looked up in sys.modules, never imported, so plain SDK use without an
Environment never pays for it.

Above everything sit runtime overrides (set_override), registered by the CLI's
--base-url / --api-key flags for one-off runs against another provider."""
import os
import sys
import shutil
import json
import logging
import dataclasses
from dataclasses import dataclass


log = logging.getLogger("cai")


# runtime overrides registered by the CLI (--base-url / --api-key): the
# highest-precedence layer, above both the cai.settings shadow and the files.
# lets a single run target another provider without editing config.json or
# the api_key file.
_overrides = {}


def set_override(key, value):
    """register a runtime override for a config field or 'api_key'. a None
    value is ignored, so CLI args can be passed through unconditionally."""
    if value is None:
        return
    _overrides[key] = value


@dataclass
class Config:
    base_url: str
    model: str


# the config.json keys cai requires - sourced from Config so the dataclass is
# the single place fields are declared.
REQUIRED_FIELDS = tuple(f.name for f in dataclasses.fields(Config))


def config_dir():
    return os.path.expanduser("~/.config/cai")


def config_path():
    return os.path.join(config_dir(), "config.json")


def themes_dir():
    return os.path.join(config_dir(), "themes")


def api_key_path():
    return os.path.join(config_dir(), "api_key")


def system_one_api_key_path():
    return os.path.join(config_dir(), "system_one_api_key")


def _settings_value(key):
    """the live cai.settings value for key when the environment layer is loaded
    and init.py (or an extension) set it - None otherwise. sys.modules lookup,
    never an import: config must not pull the environment in."""
    module = sys.modules.get("cai.environment")
    if module is None:
        return None
    settings = module.Environment.target().settings
    return getattr(settings, key, None)


def venv_dir():
    """the virtualenv the python tool runs snippets under. by default the
    cai-managed one - separate from cai's own interpreter so its package
    surface is well-defined (empty by default), materialized lazily by
    cai.pytool, not here. a `python_venv` setting redirects it to a
    user-supplied env, which cai treats as read-only (never built or rebuilt)."""
    custom = load_optional("python_venv")
    if custom:
        return os.path.expanduser(custom)
    return os.path.join(config_dir(), "venv")


def venv_python():
    """the python interpreter inside the managed venv."""
    if os.name == "nt":
        return os.path.join(venv_dir(), "Scripts", "python.exe")
    return os.path.join(venv_dir(), "bin", "python")


def load_config():
    """read ~/.config/cai/config.json into a Config. it must exist and must
    define every required field."""
    path = config_path()
    if not os.path.exists(path):
        raise FileNotFoundError(
            f"no config found at {path}\n"
            f'create it with at least:  {{"base_url": "https://openrouter.ai/api/v1", "model": "..."}}')
    with open(path) as f:
        try:
            data = json.load(f)
        except ValueError as e:
            raise ValueError(f"config {path} is not valid JSON: {e}")

    values = {}
    for field in REQUIRED_FIELDS:
        value = _overrides.get(field)
        if value is None:
            value = _settings_value(field)
        if value is None:
            value = data.get(field)
        if not value:
            raise ValueError(f"config {path} is missing required field '{field}'")
        values[field] = value
    return Config(**values)


def load_optional(key, default=None):
    """read an optional key from config.json - one that is not part of the
    required Config set - returning default when the file or key is absent or
    unreadable. for opt-in settings (e.g. default_context_size) that must never
    make an existing config invalid. a non-None cai.settings attribute of the
    same name shadows the file."""
    value = _settings_value(key)
    if value is not None:
        return value
    path = config_path()
    if not os.path.exists(path):
        return default
    try:
        with open(path) as f:
            data = json.load(f)
    except (OSError, ValueError):
        return default
    value = data.get(key)
    if value is None:
        return default
    return value


def check_reasoning_effort(value):
    """`value` as a reasoning-effort default (None: there is none), or
    ValueError saying what is wrong with it."""
    if value is None:
        return None
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"reasoning_effort must be a level name such as \"high\", "
                         f"not {value!r}")
    return value.strip()


def check_temperature(value):
    """`value` as a temperature default (None: there is none), or ValueError
    saying what is wrong with it."""
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, (int, float)) or value < 0:
        raise ValueError(f"temperature must be a number, 0 or more, not {value!r}")
    return float(value)


def check_max_steps(value):
    """`value` as a max-steps default (None: there is none), or ValueError
    saying what is wrong with it."""
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, int) or value < 1:
        raise ValueError(f"max_steps must be a whole number, 1 or more, not {value!r}")
    return value


def load_api_key():
    """read the API key from ~/.config/cai/api_key, or raise with a message
    telling the user how to create it. an --api-key override wins outright -
    the file does not need to exist."""
    override = _overrides.get("api_key")
    if override is not None:
        return override
    path = api_key_path()
    if not os.path.exists(path):
        raise FileNotFoundError(
            f"no API key found at {path}\n"
            f"create it with:  mkdir -p {config_dir()} && echo 'sk-or-...' > {path}")
    with open(path) as f:
        key = f.read().strip()
    if not key:
        raise ValueError(f"API key file {path} is empty")
    return key


def load_system_one_api_key():
    """the System One bearer token: a cai.settings `system_one_api_key`, else
    ~/.config/cai/system_one_api_key, else the chat key (load_api_key) - so a
    config without a separate System One stack keeps working unchanged."""
    value = _settings_value("system_one_api_key")
    if value is not None:
        return value
    path = system_one_api_key_path()
    if not os.path.exists(path):
        return load_api_key()
    with open(path) as f:
        key = f.read().strip()
    if not key:
        raise ValueError(f"API key file {path} is empty")
    return key


def save_optional(key, value):
    """write one optional key into config.json, leaving every other key as it
    is. the file is rewritten whole through a temp file, so a crash mid-write
    never leaves it truncated. raises ValueError when the existing file is not
    valid JSON - it is not overwritten."""
    # the real file: a config.json that is a symlink (a dotfiles repo) keeps
    # being one, and the file it points at is the one rewritten.
    path = os.path.realpath(config_path())
    data = {}
    exists = os.path.exists(path)
    if exists:
        with open(path) as f:
            try:
                data = json.load(f)
            except ValueError as e:
                raise ValueError(f"config {path} is not valid JSON: {e}")
        if not isinstance(data, dict):
            raise ValueError(f"config {path} must be a JSON object")
    data[key] = value
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp = path + ".tmp"
    with open(tmp, "w") as f:
        json.dump(data, f, indent=2)
        f.write("\n")
    if exists:
        shutil.copymode(path, tmp)
    os.replace(tmp, path)
