"""Compare our Fig. 1f trace to the *rendered vector paths* in the paper PDF.

The attached 22-page Nature PDF stores Fig. 1f left as two 40-point vector
paths. Their coordinates, calibrated using the panel's own 0-to-1 y-axis,
permit a numerical comparison to within PDF plotting precision. These are
digitized plotted coordinates, NOT the authors' unpublished source arrays.

Requires PyMuPDF (`python -m pip install pymupdf`).
Example: python scripts/compare_fig1f_paper_pdf.py --pdf jin.pdf \
    --csv reports/data/paper_fig1f_author_190.csv --output-dir reports/data
"""

import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np


def extract_vector_points(pdf_file: Path) -> dict[str, np.ndarray]:
    import fitz

    with fitz.open(pdf_file) as pdf:
        if len(pdf) < 2:
            raise ValueError("Expected the full paper PDF, with Fig. 1 on page 2")
        drawings = pdf[1].get_drawings()

    curves: dict[str, np.ndarray] = {}
    axis = []
    ci_band = []
    for drawing in drawings:
        rect = drawing["rect"]
        items = drawing["items"]
        if (len(items) == 1 and drawing["width"] == 0.25 and
                253 < rect.x0 < 254 and rect.x0 == rect.x1 and
                360 < rect.y0 < 365 and 402 < rect.y1 < 403):
            axis.append((float(rect.y1), float(rect.y0)))
        if (len(items) == 80 and drawing["fill"] is not None and
                260 < rect.x0 < 262 and 319 < rect.x1 < 322 and
                max(abs(v - 0.498) for v in drawing["fill"]) < 0.005):
            ci_band.append(np.array([[item[1].x, item[1].y] for item in items]))
        if (len(items) != 39 or drawing["width"] != 1.5 or
                not (260 < rect.x0 < 262 and 319 < rect.x1 < 322) or
                drawing["color"] is None):
            continue
        r, g, b = drawing["color"]
        if max(abs(v - 0.498) for v in (r, g, b)) < 0.005:
            name = "paper_observed"
        elif (abs(r - 0.122) < 0.005 and abs(g - 0.467) < 0.005 and
              abs(b - 0.706) < 0.005):
            name = "paper_gru"
        else:
            continue
        if name in curves or any(item[0] != "l" for item in items):
            raise ValueError(f"Expected one simple 40-point {name} vector path")
        xy = np.array([[items[0][1].x, items[0][1].y]] +
                      [[item[2].x, item[2].y] for item in items])
        if not np.all(np.diff(xy[:, 0]) > 0):
            raise ValueError(f"Published {name} x coordinates are not ordered")
        curves[name] = xy

    if (len(axis) != 1 or len(ci_band) != 1 or
            set(curves) != {"paper_observed", "paper_gru"}):
        raise ValueError("Could not identify the Fig. 1f axis, CI band and both curves")
    if not np.allclose(curves["paper_observed"][:, 0],
                       curves["paper_gru"][:, 0], atol=0.001):
        raise ValueError("The two vector curves have different trial coordinates")
    y0, y1 = axis[0]
    probabilities = {name: (y0 - xy[:, 1]) / (y0 - y1) for name, xy in curves.items()}
    low, high = [], []
    for x, _ in curves["paper_observed"]:
        edges = ci_band[0][np.abs(ci_band[0][:, 0] - x) < 0.01]
        if len(edges) != 2:
            raise ValueError(f"Expected two 95% CI vertices at PDF x={x}")
        high.append((y0 - np.min(edges[:, 1])) / (y0 - y1))
        low.append((y0 - np.max(edges[:, 1])) / (y0 - y1))
    probabilities["paper_ci_low"] = np.asarray(low)
    probabilities["paper_ci_high"] = np.asarray(high)
    return probabilities


def compare(pdf_file: Path, csv_file: Path, output_dir: Path) -> dict:
    paper = extract_vector_points(pdf_file)
    with csv_file.open(newline="") as f:
        local_rows = list(csv.DictReader(f))
    offsets = np.array([int(row["trial_from_reversal"]) for row in local_rows])
    if offsets.tolist() != list(range(-20, 20)):
        raise ValueError("Expected 40 original reversal-aligned trial offsets")
    local = {
        "observed": np.array([float(row["data_probability"]) for row in local_rows]),
        "gru": np.array([float(row["author_gru_probability"]) for row in local_rows]),
        "ci_low": np.array([float(row["data_ci_low"]) for row in local_rows]),
        "ci_high": np.array([float(row["data_ci_high"]) for row in local_rows]),
    }
    measures = {}
    for name in ("observed", "gru", "ci_low", "ci_high"):
        difference = local[name] - paper[f"paper_{name}"]
        measures[name] = {
            "mae": float(np.mean(np.abs(difference))),
            "max_absolute_difference": float(np.max(np.abs(difference))),
            "bias_local_minus_rendered": float(difference.mean()),
        }
    # The observed data provide an independent sanity check for identifying
    # the exact vector paths and y-axis. This is an error tolerance for the
    # PDF's tiny line/axis coordinate offsets, not an uncertainty interval.
    if measures["observed"]["max_absolute_difference"] > 0.0001:
        raise ValueError("The observed curve does not match the PDF Fig. 1f panel")

    output_dir.mkdir(parents=True, exist_ok=True)
    with (output_dir / "paper_fig1f_pdf_vector_comparison.csv").open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(("trial_from_reversal", "published_pdf_observed_approx",
                         "published_pdf_gru_approx", "published_pdf_ci_low_approx",
                         "published_pdf_ci_high_approx", "local_observed", "local_gru",
                         "local_ci_low", "local_ci_high", "observed_local_minus_pdf",
                         "gru_local_minus_pdf"))
        for i, offset in enumerate(offsets):
            writer.writerow((offset, paper["paper_observed"][i], paper["paper_gru"][i],
                             paper["paper_ci_low"][i], paper["paper_ci_high"][i],
                             local["observed"][i], local["gru"][i],
                             local["ci_low"][i], local["ci_high"][i],
                             local["observed"][i]-paper["paper_observed"][i],
                             local["gru"][i]-paper["paper_gru"][i]))
    summary = {
        "status": "approximate vector coordinate comparison of rendered Fig. 1f left",
        "paper_pdf_filename": pdf_file.name,
        "paper_pdf_sha256": hashlib.sha256(pdf_file.read_bytes()).hexdigest(),
        "n_points": 40, "n_blocks": 190,
        "calibration": "0-to-1 y-axis endpoints extracted from page 2 vector drawing",
        "fig1f_measures": measures,
        "limits": "PDF vector path coordinates are rounded; original numerical figure data and trained weights have not been provided.",
    }
    (output_dir / "paper_fig1f_pdf_vector_comparison.json").write_text(
        json.dumps(summary, indent=2) + "\n")
    print(f"PDF vector versus locally refitted GRU: "
          f"MAE {measures['gru']['mae']:.8g}, "
          f"max |difference| {measures['gru']['max_absolute_difference']:.8g}")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pdf", required=True, type=Path)
    parser.add_argument("--csv", required=True, type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)
    args = parser.parse_args()
    compare(args.pdf, args.csv, args.output_dir)


if __name__ == "__main__":
    main()
