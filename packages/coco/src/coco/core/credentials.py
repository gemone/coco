"""Credential writing: the one place a secret lands in credentials.toml.

Both writers of credentials -- `coco secret set` and the chat front's
add-model form -- go through here, so encryption, the merged rewrite and
the 0600 mode cannot drift apart.
"""

from coco.core.crypto import encrypt, load_or_create_keyfile
from coco.core.paths import credentials_file, keyfile
from coco.core.toml import read_toml, write_toml


def store(name: str, value: str) -> None:
    """Encrypt `value` under the machine keyfile and merge it into
    credentials.toml, keeping every other entry and the file at 0600."""
    table = {str(k): str(v) for k, v in read_toml(credentials_file(), what="credentials").items()}
    table[name] = encrypt(value, load_or_create_keyfile(keyfile()))
    write_toml(credentials_file(), table)
    credentials_file().chmod(0o600)
