"""Guard against accidental launches without an explicit experiment profile."""


def get_config():
    raise ValueError("Select a release profile using python scripts/train.py --list and scripts/train.py PROFILE.")
