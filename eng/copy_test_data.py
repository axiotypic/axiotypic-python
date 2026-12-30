"""Copy the test data named in a source.json from a checkout of the repository that owns it.

A file goes in a folder with the name of its family, the first part of its path there.

Usage: uv run eng/copy_test_data.py ../axiotypic-dotnet origin/main
"""

import json
import subprocess
import sys
from pathlib import Path


def main(checkout: str, ref: str) -> None:
    folder = Path(__file__).parents[1] / "test-data" / "axiotypic-dotnet"

    def git(*arguments: str) -> bytes:
        return subprocess.run(["git", "-C", checkout, *arguments], check=True, capture_output=True).stdout

    source = json.loads((folder / "source.json").read_text(encoding="utf-8"))
    source["commit"] = git("rev-parse", "--verify", f"{ref}^{{commit}}").decode().strip()
    for path in source["files"]:
        copy = folder / path.split("/")[0] / Path(path).name
        copy.parent.mkdir(exist_ok=True)
        copy.write_bytes(git("show", f"{source['commit']}:{path}"))
    text = json.dumps(source, indent=2) + "\n"
    (folder / "source.json").write_text(text, encoding="utf-8", newline="\n")


if __name__ == "__main__":
    if len(sys.argv) != 3:
        sys.exit(__doc__)
    main(*sys.argv[1:])
