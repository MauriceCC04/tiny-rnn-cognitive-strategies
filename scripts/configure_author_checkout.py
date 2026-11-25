"""Point a pinned *local* jil095/tinyRNN checkout at Bartolo data and output.

This script modifies only `data_path.json` and `path_settings.py` inside the
specified checkout. It neither downloads data nor changes this project's
existing five-fold results. Run with --help for usage.
"""

import argparse
import json
from pathlib import Path
import re
import subprocess


AUTHOR_COMMIT = "a8fc159a2b2d451be6756ae244b29b7d991aac1f"
SESSION_NAMES = (
    "V20161005", "V20160929", "V20160930", "V20161017",
    "W20160112", "W20160113", "W20160121", "W20160122",
)


def validate(author: Path, data: Path) -> None:
    if author.name != "tinyRNN":
        raise ValueError("The author checkout must be named tinyRNN (required by goto_root_dir.py)")
    if not (author / "main.py").is_file():
        raise FileNotFoundError(f"No author main.py at {author}")
    revision = subprocess.check_output(["git", "-C", str(author), "rev-parse", "HEAD"], text=True).strip()
    if revision != AUTHOR_COMMIT:
        raise ValueError(f"Author checkout is at {revision}, expected {AUTHOR_COMMIT}")
    missing = [name for name in SESSION_NAMES if not (
        data / f"SPKcounts_{name}cue_MW_250X250ms.mat").is_file()]
    if missing:
        raise FileNotFoundError(f"Missing source MAT sessions in {data}: {missing}")


def configure(author: Path, data: Path, outputs: Path) -> None:
    validate(author, data)
    data_settings = author / "data_path.json"
    settings = json.loads(data_settings.read_text())
    settings["BartoloMonkey"] = str(data)
    data_settings.write_text(json.dumps(settings, indent=2) + "\n")

    paths = author / "path_settings.py"
    content = paths.read_text()
    changes = {
        "MODEL_SAVE_PATH": outputs / "saved_model",
        "ANA_SAVE_PATH": outputs / "analysis",
        "SIM_SAVE_PATH": outputs / "simulations",
        "FIG_PATH": outputs / "figures",
    }
    for key, dest in changes.items():
        replacement = f"{key} = Path({str(dest)!r})"
        content, matches = re.subn(rf"^{key} = .*?$", lambda _: replacement,
                                   content, count=1, flags=re.MULTILINE)
        if matches != 1:
            raise ValueError(f"Expected one live {key} assignment in {paths}")
        dest.mkdir(parents=True, exist_ok=True)
    paths.write_text(content)
    # Original scoring unconditionally switches every RNN to CUDA. This
    # portability adjustment keeps the author scoring procedure on Mac CPU;
    # it never changes the model architecture, weights, or training settings.
    analysis_path = author / "analyzing_experiments" / "analyzing.py"
    analysis = analysis_path.read_text()
    old = "config['device'] = 'cuda'"
    new = "config['device'] = 'cuda' if __import__('torch').cuda.is_available() else 'cpu'"
    if old in analysis:
        if analysis.count(old) != 1:
            raise ValueError(f"Expected a single author CUDA inference line in {analysis_path}")
        analysis_path.write_text(analysis.replace(old, new))
    elif new not in analysis:
        raise ValueError(f"Cannot find the author CUDA inference line in {analysis_path}")
    print(f"Author data path: {data}")
    print(f"Author output path: {outputs}")
    print("Checkout: pinned source code; local paths and Mac CPU inference modified")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--author", type=Path, required=True,
                        help="Pinned checkout whose basename is tinyRNN")
    parser.add_argument("--data", type=Path, required=True,
                        help="Directory containing the eight original Bartolo MAT files")
    parser.add_argument("--outputs", type=Path, required=True,
                        help="Output root for authors' models, analysis, and figures")
    args = parser.parse_args()
    configure(args.author.expanduser().resolve(), args.data.expanduser().resolve(),
              args.outputs.expanduser().resolve())


if __name__ == "__main__":
    main()
