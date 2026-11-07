"""Credential writing: the one place a secret lands in credentials.yaml.

``coco secret set`` goes through here, so encryption, the merged rewrite and
the 0600 mode live in one place. The chat add-model form writes configuration
only: the user stores the key with ``coco secret set``.
"""

from coco.api.errors import ConfigError
from coco.core.crypto import encrypt, load_or_create_keyfile
from coco.core.paths import credentials_file, keyfile
from coco.core.yaml import read_yaml, write_yaml


def load() -> dict[str, str]:
    """Read credentials.yaml as a name -> secret map.

    Every value must be a YAML string: a bare number or boolean is a
    configuration mistake, not a secret. Rejecting it names the entry instead
    of silently rewriting its text.
    """
    table: dict[str, str] = {}
    for key, value in read_yaml(credentials_file(), what="credentials").items():
        if not isinstance(value, str):
            raise ConfigError(f"credential {key!r} must be a string")
        table[key] = value
    return table


def store(name: str, value: str) -> None:
    """Encrypt `value` under the machine keyfile and merge it into
    credentials.yaml, keeping every other entry and the file at 0600."""
    table = load()
    table[name] = encrypt(value, load_or_create_keyfile(keyfile()))
    write_yaml(credentials_file(), table)
    credentials_file().chmod(0o600)
