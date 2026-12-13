"""H23: rebuild the small scale's 10 % split, navtrain_small.yaml, inside a built tree.

The file is 119 log names (navtrain_small_head.yaml, the seeded draw) followed by navtrain's own 103,288 scene
tokens, so only the names are kept here. The tokens come from the tree's navtrain.yaml, and the result must match
the sha256 of the file the small runs trained with; anything else is refused.

    python navtrain_small.py <built tree>
"""

from __future__ import annotations

import hashlib
import re
import sys
from pathlib import Path

AS_RUN = "609c599e45629452d0e1ace635a715abb05ad6a4289a7e93913a6a75a8e08322"
FILTERS = "navsim_v1/navsim/planning/script/config/common/train_test_split/scene_filter"


def item(token: str) -> str:
    """One list item as PyYAML wrote it: quoted only where YAML 1.1 would read the token as an integer."""
    return f"- '{token}'\n" if re.fullmatch(r"0[0-7]+|[1-9][0-9]*", token) else f"- {token}\n"


def build(tree: Path) -> Path:
    head = (Path(__file__).parent / "navtrain_small_head.yaml").read_text()
    navtrain = (tree / FILTERS / "navtrain.yaml").read_text()
    listed = navtrain.split("\ntokens:", 1)[1]
    text = head + "tokens:\n" + "".join(item(t) for t in re.findall(r"- '(\w+)'", listed))
    got = hashlib.sha256(text.encode()).hexdigest()
    if got != AS_RUN:
        raise SystemExit(f"rebuilt split is {got}, the runs used {AS_RUN}: is the tree at da-wam 2a97caf?")
    out = tree / FILTERS / "navtrain_small.yaml"
    out.write_text(text)
    return out


if __name__ == "__main__":
    print(build(Path(sys.argv[1])))
