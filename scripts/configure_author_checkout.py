"""Point a pinned *local* jil095/tinyRNN checkout at Bartolo data and output.

This script modifies the data/output paths and three portability lines inside
the specified author checkout. It neither downloads data nor changes this
project's existing five-fold results. It is safe to rerun after an interrupted
training job. Run with --help for usage.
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


def author_macos_path_fix(content: str) -> str:
    """Make the author's Windows/Linux pickle-path loader accept macOS."""
    old = "elif sys.platform == 'linux':"
    new = "elif sys.platform in ('linux', 'darwin'):"
    if content.count(new) == 1 and content.count(old) == 0:
        return content
    if content.count(old) != 1 or new in content:
        raise ValueError("Expected a single original set_os_path_auto Linux branch")
    return content.replace(old, new, 1)


def author_cpu_inference_fix(content: str) -> str:
    """Keep CPU inference; also repair repeated older non-idempotent patches."""
    suffix = " if __import__('torch').cuda.is_available() else 'cpu'"
    pattern = r"^        config\['device'\] = 'cuda'(?:" + re.escape(suffix) + r")*\n"
    if len(re.findall(pattern, content, flags=re.MULTILINE)) != 1:
        raise ValueError("Expected a single original author CUDA inference line")
    replacement = "        config['device'] = 'cuda'" + suffix + "\n"
    return re.sub(pattern, lambda _: replacement, content, count=1, flags=re.MULTILINE)


def author_numba_integer_fix(content: str) -> str:
    """Use Bartolo's concrete int64 choice dtype in the JIT likelihood check.

    NumPy 2 no longer turns the abstract ``np.integer`` class into a dtype;
    Numba encounters it while compiling the authors' ``isinstance`` call.
    BartoloMonkeyDataset explicitly casts choices to int64. The remaining
    Python/int32/uint8 cases in the authors' original check stay unchanged.
    """
    original = "if isinstance(c, (int, np.integer, np.uint8, np.int32)):"
    replacement = "if isinstance(c, (int, np.int64, np.uint8, np.int32)):"
    if content.count(replacement) == 1 and content.count(original) == 0:
        return content
    if content.count(original) != 1 or replacement in content:
        raise ValueError("Expected one original cognitive choice-scalar check")
    return content.replace(original, replacement, 1)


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
    # Rerunning setup after an interruption must preserve previously saved
    # checkpoints. These changes affect file portability and scoring device,
    # never the original training settings or model architecture.
    utils_path = author / "utils" / "__init__.py"
    utils = utils_path.read_text()
    utils_patched = author_macos_path_fix(utils)
    if utils != utils_patched:
        utils_path.write_text(utils_patched)
    analysis_path = author / "analyzing_experiments" / "analyzing.py"
    analysis = analysis_path.read_text()
    analysis_patched = author_cpu_inference_fix(analysis)
    if analysis != analysis_patched:
        analysis_path.write_text(analysis_patched)
    cog_core_path = author / "agents" / "RTS_RL_agents_v1" / "core.py"
    cog_core = cog_core_path.read_text()
    cog_core_patched = author_numba_integer_fix(cog_core)
    if cog_core != cog_core_patched:
        cog_core_path.write_text(cog_core_patched)
    print(f"Author data path: {data}")
    print(f"Author output path: {outputs}")
    print("Checkout: pinned source code; macOS/CPU and cognitive-model NumPy/Numba portability configured")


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
