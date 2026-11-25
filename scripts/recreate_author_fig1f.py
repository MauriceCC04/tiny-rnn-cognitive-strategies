"""Combine author-exported GRU scores and Bartolo behavior for Fig. 1f (left)."""

import argparse
from pathlib import Path
import sys


sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from monkey_reversal.paper_fig1f import (PAPER_SCORES, aligned_curves,
                                         load_author_scores, ordered_blocks, save)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--outputs", type=Path, required=True,
                        help="The output root passed to configure_author_checkout.py")
    parser.add_argument("--figure-dir", type=Path, required=True)
    args = parser.parse_args()
    paths = {who: args.outputs / "analysis" / PAPER_SCORES[who] for who in ("V", "W")}
    for path in paths.values():
        if not path.is_file():
            raise FileNotFoundError(f"Export the authors' Fig. 1f scores first: {path}")
    blocks, scores = [], []
    for who in ("V", "W"):
        current = ordered_blocks(args.data, who)
        blocks.extend(current)
        scores.extend(load_author_scores(paths[who], current))
    result = aligned_curves(blocks, scores)
    save(result, args.figure_dir, paths)
    print(f"Saved author-method Fig. 1f curve using {result['n_blocks']} Bartolo blocks")


if __name__ == "__main__":
    main()
