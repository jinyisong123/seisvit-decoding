"""Full-precision paper rows and the unweighted mean over the three archived seeds."""
import argparse
import csv
from pathlib import Path
from statistics import mean


EPOCHS = {"parihaka": {3407: 57, 1557: 59, 2025: 55}, "f3": {3407: 45, 1557: 35, 2025: 35}}
SPLITS = {"parihaka": ("ID", "OOD"), "f3": ("TestAll",)}
MINORITY = {"parihaka": ((2, "MTD_IoU"), (4, "Valley_IoU")), "f3": ((4, "Scruff_IoU"), (5, "Zechstein_IoU"))}
REGIONAL = ("mIoU", "FWIoU", "BF1", "MCA")
COMPONENT = ("CMD_Near", "CMD_Inter", "CMD_Large")


def paper_row(dataset, split, miou, fwiou, bf1, mca, iou, cmd):
    return dict(dataset=dataset, split=split, mIoU=miou, FWIoU=fwiou, BF1=bf1, MCA=mca,
                **{name:iou[c] for c,name in MINORITY[dataset]},
                **{"CMD_"+k: v if v is not None else "NA" for k,v in cmd.macro().items()})


def write_rows(path, rows):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    keys = list(dict.fromkeys(key for row in rows for key in row))
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=keys)
        writer.writeheader()
        writer.writerows(rows)


def summarize(folder):
    rows = []
    for ds, seeds in EPOCHS.items():
        groups = {split: [] for split in SPLITS[ds]}
        for seed, epoch in seeds.items():
            with (folder / f"{ds}_seed{seed}.csv").open(encoding="utf-8") as f:
                run = list(csv.DictReader(f))
            expected = f"SDP_{'Parihaka' if ds == 'parihaka' else 'F3'}_seed{seed}_epoch{epoch}.pth"
            if len(run) != len(groups) or {r["split"] for r in run} != set(groups):
                raise ValueError(f"{ds} seed {seed}: missing or duplicate paper splits")
            for r in run:
                if r["dataset"] != ds or r["checkpoint"] != expected:
                    raise ValueError(f"Expected {expected}; observed {r['checkpoint']}")
                metrics = (*REGIONAL, *(name for _, name in MINORITY[ds]), *COMPONENT)
                fields = {k: "NA" if k in COMPONENT and r[k] == "NA" else float(r[k]) for k in metrics}
                groups[r["split"]].append(fields)
                rows.append(dict(dataset=ds, split=r["split"], seed=seed, epoch=epoch, **fields))
        for split, group in groups.items():
            averages = {}
            for key in group[0]:
                values = [r[key] for r in group]
                averages[key] = "NA" if "NA" in values else mean(values)
            rows.append(dict(dataset=ds, split=split, seed="mean", epoch="", **averages))
    return rows


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path, help="Directory of six <dataset>_seed<seed>.csv files")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    write_rows(args.output, summarize(args.folder))
