"""
How good is the app at telling true statements from false ones?

    python benchmark/run.py                  both sets of papers, with the model
    python benchmark/run.py --set unseen     only the papers never used for tuning
    python benchmark/run.py --rules          the old rules, without the model
    python benchmark/run.py --show           also list every mistake

Each statement goes through the app's own code twice: as a matrix cell backed by
its quote (verify_extraction) and as a chat sentence that cites the abstract it
came from (verify_answer). See benchmark/README.md for how the set was made.
"""

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE.parent))

from grounding import verify_answer, verify_extraction  # noqa: E402


def load(which: str = "all") -> list[dict]:
    """Statements with the abstract they belong to."""
    papers = {p["doi"]: p for p in json.loads((HERE / "papers.json").read_text(encoding="utf-8"))}
    with (HERE / "statements.jsonl").open(encoding="utf-8") as lines:
        rows = [json.loads(line) for line in lines]
    return [
        {**row, "abstract": papers[row["doi"]]["abstract"]}
        for row in rows
        if which in ("all", row["set"])
    ]


def accepted_in_matrix(row: dict, judge) -> bool:
    raw = {"Results": [{"claim": row["statement"], "quote": row["source"], "page": 1}]}
    _, evidence, _ = verify_extraction(raw, [(1, row["abstract"])], judge=judge)
    return bool(evidence["Results"])


def accepted_in_chat(row: dict, judge) -> bool:
    sentence = f"{row['statement'].rstrip('.')} [E1]."
    answer, _ = verify_answer(sentence, {"E1": row["abstract"]}, 1, judge=judge)
    return sentence in answer


PATHS = {"matrix": accepted_in_matrix, "chat": accepted_in_chat}


def score(rows: list[dict], path: str, judge) -> tuple[dict, list[dict]]:
    """({group: [right, total]}, the statements it got wrong)."""
    tally, wrong = defaultdict(lambda: [0, 0]), []
    for row in rows:
        right = PATHS[path](row, judge) == row["true"]
        side = "true" if row["true"] else "false"
        for group in (side, f"{side}: {row['kind']}"):
            tally[group][0] += right
            tally[group][1] += 1
        if not right:
            wrong.append(row)
    return dict(tally), wrong


def share(tally: dict, group: str) -> float:
    right, total = tally[group]
    return right / total


def main() -> None:
    options = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    options.add_argument("--set", choices=("all", "tuning", "unseen"), default="all")
    options.add_argument("--path", choices=("both", *PATHS), default="both")
    options.add_argument("--rules", action="store_true", help="without the model")
    options.add_argument("--show", action="store_true", help="list the mistakes")
    chosen = options.parse_args()

    judge = None
    if not chosen.rules:
        import entail

        judge = entail.load()
        if judge is None:
            sys.exit("The model could not be loaded; use --rules to test without it.")
    rows = load(chosen.set)
    for path in PATHS if chosen.path == "both" else (chosen.path,):
        tally, wrong = score(rows, path, judge)
        print(
            f"\n{path}: true statements kept {share(tally, 'true'):.1%}, "
            f"false statements blocked {share(tally, 'false'):.1%}"
        )
        for group in sorted(g for g in tally if ":" in g):
            right, total = tally[group]
            print(f"   {group:18} {right:3} of {total}")
        if chosen.show:
            for row in wrong:
                print(f"   {'DELETED BUT TRUE' if row['true'] else 'SHOWN BUT FALSE'} ({row['kind']}): {row['statement']}")


if __name__ == "__main__":
    main()
