"""Create an online SQLite snapshot without overwriting existing files."""

import argparse
import os
import sqlite3
from contextlib import closing
from pathlib import Path


def backup(source, target):
    if target.suffix != ".db":
        raise ValueError("Choose a new filename ending in .db")
    with closing(
        sqlite3.connect(source.resolve().as_uri() + "?mode=ro", uri=True)
    ) as src:
        src.execute("select id from runs limit 1")
        target.touch(mode=0o600, exist_ok=False)
        try:
            with closing(sqlite3.connect(target)) as dst:
                src.backup(dst)
                if dst.execute("pragma integrity_check").fetchall() != [("ok",)]:
                    raise RuntimeError("Snapshot failed integrity check")
        except Exception:
            target.unlink(missing_ok=True)
            raise


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("destination", type=Path)
    args = parser.parse_args()
    try:
        backup(Path(os.getenv("FORGE_DB", "forge.db")), args.destination)
    except (ValueError, OSError, sqlite3.Error, RuntimeError) as error:
        parser.error(str(error))
    print("Verified snapshot", args.destination)
