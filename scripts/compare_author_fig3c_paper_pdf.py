"""Match locally trained Fig. 3c portraits against the printed paper panel.

Requires PyMuPDF, Pillow, numpy and scipy. This compares the four rasterized
color traces embedded inside the PDFs, without claiming checkpoint identity.

Example:
    python scripts/compare_author_fig3c_paper_pdf.py --paper ../jin.pdf \
        --outputs results/paper-author-runs \
        --destination reports/data/paper_fig3c_pdf_raster_comparison.csv
"""

import argparse
import csv
from hashlib import sha256
from io import BytesIO
from pathlib import Path

import fitz
import numpy as np
from PIL import Image
from scipy.ndimage import distance_transform_edt


# Matplotlib's named colors in the authors' original plot and the published
# panel. Only full-color marker interiors are used; blended edges are ignored.
COLORS = {
    "a1_rewarded": (0, 0, 205),          # mediumblue
    "a1_unrewarded": (100, 149, 237),   # cornflowerblue
    "a2_unrewarded": (255, 99, 71),     # tomato
    "a2_rewarded": (178, 34, 34),       # firebrick
}


def raster_from_pdf(path: Path, *, paper: bool) -> np.ndarray:
    with fitz.open(path) as document:
        page = document[4 if paper else 0]
        images = []
        for image in page.get_images(full=True):
            xref, width, height = image[0], image[2], image[3]
            rectangles = page.get_image_rects(xref)
            if paper:
                # Fig. 3c is the image in the upper-right panel of page 5.
                if width < 450 or height < 300 or not any(
                    box.x0 > page.rect.width * .70 and box.y0 < page.rect.height * .23
                    for box in rectangles
                ):
                    continue
            images.append((xref, width, height))
        if len(images) != 1:
            raise ValueError(f"Expected one Fig. 3c plot raster in {path}; found {len(images)}")
        pix = document.extract_image(images[0][0])
    with Image.open(BytesIO(pix["image"])) as image:
        return np.asarray(image.convert("RGB"))


def mask_scores(paper: np.ndarray, candidate: np.ndarray) -> dict[str, float]:
    height, width = paper.shape[:2]
    with Image.fromarray(candidate).resize((width, height), Image.Resampling.NEAREST) as resized:
        fitted = np.asarray(resized)
    results: dict[str, float] = {}
    for label, color in COLORS.items():
        reference = np.all(paper == color, axis=2)
        reproduction = np.all(fitted == color, axis=2)
        if reference.sum() < 100 or reproduction.sum() < 100:
            raise ValueError(f"Missing full-color pixels for {label}")
        distance_to_reference = distance_transform_edt(~reference)
        distance_to_reproduction = distance_transform_edt(~reproduction)
        for radius in (1, 2):
            precision = float(np.mean(distance_to_reference[reproduction] <= radius))
            recall = float(np.mean(distance_to_reproduction[reference] <= radius))
            results[f"{label}_f1_{radius}px"] = 2 * precision * recall / (precision + recall)
        results[f"{label}_paper_to_candidate_q95_px"] = float(
            np.percentile(distance_to_reproduction[reference], 95)
        )
    for radius in (1, 2):
        results[f"mean_f1_{radius}px"] = float(np.mean([
            results[f"{label}_f1_{radius}px"] for label in COLORS
        ]))
    return results


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--paper", type=Path, required=True, help="Publisher's PDF of the 2025 article")
    parser.add_argument("--outputs", type=Path, default=Path("results/paper-author-runs"))
    parser.add_argument("--destination", type=Path, default=Path(
        "reports/data/paper_fig3c_pdf_raster_comparison.csv"))
    args = parser.parse_args()

    paper = raster_from_pdf(args.paper, paper=True)
    csv_path = args.outputs / "analysis/exp_monkeyV/fig3c_one_unit_candidates.csv"
    with csv_path.open(newline="") as stream:
        candidates = list(csv.DictReader(stream))
    folds = [int(item["outer_fold"]) for item in candidates]
    if sorted(folds) != list(range(10)) or any(item["monkey"] != "V" for item in candidates):
        raise ValueError("Expected the ten selected monkey V outer folds, exactly once")

    results = []
    for item in candidates:
        path = args.outputs / "figures" / item["model_path"] / "2d_logits.pdf"
        portrait = raster_from_pdf(path, paper=False)
        results.append({
            "outer_fold": int(item["outer_fold"]),
            "model_path": item["model_path"],
            "test_nll": item["test_nll"],
            "figure_sha256": sha256(path.read_bytes()).hexdigest(),
            "paper_width_px": paper.shape[1],
            "paper_height_px": paper.shape[0],
            **mask_scores(paper, portrait),
        })
    results.sort(key=lambda record: record["outer_fold"])
    args.destination.parent.mkdir(parents=True, exist_ok=True)
    with args.destination.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(results[0]))
        writer.writeheader()
        writer.writerows(results)
    best = max(results, key=lambda record: record["mean_f1_1px"])
    print(f"Compared {len(results)} candidates to the {paper.shape[1]}×{paper.shape[0]} "
          f"published Fig. 3c raster in {args.paper}")
    print(f"Closest: {best['model_path']}; mean four-color F1 within 1 px = "
          f"{best['mean_f1_1px']:.5f}, within 2 px = {best['mean_f1_2px']:.5f}")
    print(f"Comparison table: {args.destination}")


if __name__ == "__main__":
    main()
