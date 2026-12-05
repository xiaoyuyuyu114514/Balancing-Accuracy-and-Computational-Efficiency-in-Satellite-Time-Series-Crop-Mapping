"""Evaluate a five-fold soft vote on prepared external Sentinel-2 patches."""

import argparse
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch

from boundaries import BoundaryMetrics
from cv_models import PAPER_MODELS
from evaluate_outages import ensemble, external_metrics, read, score_external
from experiment import save


CALIBRATION = Path(__file__).resolve().parents[1] / "results/latest/external_ten_regions/calibration.json"


def selected_dates(record, quality_filtered):
    dates = record["previous_dates"] if quality_filtered else record["dates"]
    if dates != sorted(set(dates)) or not set(dates) <= set(record["dates"]):
        raise ValueError(f"Invalid selected dates in {record['file']}")
    return dates


def read_region(root, records, calendar, bands, *, quality_filtered=False):
    indexes = {day: index for index, day in enumerate(calendar)}
    samples = []
    for record in records:
        h, w = record["shape"]
        with np.load(root / record["file"], allow_pickle=False) as chip:
            dates = chip["dates"].tolist()
            if dates != record["dates"] or dates != sorted(set(dates)) or chip["bands"].tolist() != bands:
                raise ValueError(f"Invalid dates or bands in {record['file']}")
            raw = chip["s2"]
            audited = record.get("audited_label_file")
            labels = np.load(root / audited, allow_pickle=False) if audited else chip["labels"]
        if raw.shape != (len(dates), 10, 128, 128) or labels.shape != (128, 128):
            raise ValueError(f"Unexpected input shape in {record['file']}")
        if not np.all(labels[h:, :] == 19) or not np.all(labels[:, w:] == 19):
            raise ValueError(f"Padding must have void labels in {record['file']}")
        chosen = selected_dates(record, quality_filtered)
        if chosen != dates:
            by_date = {day: i for i, day in enumerate(dates)}
            raw = raw[[by_date[day] for day in chosen]]
        samples.append((raw, np.array([indexes[day] for day in chosen]), labels, (h, w)))
    return samples


def scores(matrix, boundary, count):
    values = external_metrics(matrix, boundary)
    values.update(boundary.value())
    return dict(patches=count, **values, confusion=matrix.cpu().tolist())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True, choices=PAPER_MODELS)
    parser.add_argument("--manifest", required=True, type=Path,
                        help="Manifest with patch paths, dates, regions and unpadded shapes")
    parser.add_argument("--calibration", default=CALIBRATION, type=Path)
    parser.add_argument("--minimum-dates", type=int, default=1)
    parser.add_argument("--quality-filtered", action="store_true",
                        help="Use each patch's published previous_dates to reproduce quality screening")
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    if args.minimum_dates < 1:
        parser.error("--minimum-dates must be positive")
    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        parser.error("Published evaluation uses CUDA and BF16")
    torch.set_num_threads(4)
    torch.cuda.set_per_process_memory_fraction(.8)

    patches = defaultdict(list)
    for record in read(args.manifest)["patches"]:
        if "file" in record and len(selected_dates(record, args.quality_filtered)) >= args.minimum_dates:
            patches[record["region"]].append(record)
    if not patches:
        parser.error("The manifest contains no patches with enough dates")

    calibration = read(args.calibration)
    members = ensemble(args.model)
    pool = torch.zeros((20, 20), dtype=torch.long, device="cuda")
    pooled_boundaries = BoundaryMetrics("cuda")
    regional = {}
    for region, records in patches.items():
        region_calibration = calibration["regions"][region]
        calendar = sorted(region_calibration)
        coefficient = torch.tensor([region_calibration[day] for day in calendar],
                                   dtype=torch.float32, device="cuda")
        observations = read_region(args.manifest.parent, records, calendar, calibration["bands"],
                                   quality_filtered=args.quality_filtered)
        matrix, boundary = score_external(members, (observations, coefficient), calendar, ())
        regional[region] = scores(matrix, boundary, len(records))
        pool += matrix
        pooled_boundaries.counts += boundary.counts
        del observations
        print(f"{region}: {len(records)} patches", flush=True)
    combined = scores(pool, pooled_boundaries, sum(map(len,patches.values())))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    save(args.output, dict(model=PAPER_MODELS[args.model], minimum_dates=args.minimum_dates,
                           observation_protocol="quality-filtered" if args.quality_filtered else "manifest dates",
                           regions=regional, combined=combined))


if __name__ == "__main__":
    main()
