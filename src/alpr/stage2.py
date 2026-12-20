"""Stage-2 training data (M4): US train + UC3M-LP authors' train split, one packed tar with a held-out validation slice.

CLI:
    python -m alpr.stage2 build US_TAR UC3M_TAR UC3M_LABELS_CSV EXCLUDE_CSV OUT_TAR [--fraction 0.1] [--seed 0]
UC3M part: the authors' train split minus the exclusion list (M1b-7), then about `fraction` of the rest held out as validation,
by whole groups of images that share a plate (wildcard-aware text match, k = 5 visible positions, as in M1b-7; groups chain), so
one vehicle never sits on both sides. US part: the train and val folders as they are (test is never read). Test images of any set
are never read. uc3m_labels.csv holds partial plate text: it is read in memory only; nothing printed or written contains text.
Output layout: images|labels / train, val_us, val_uc3m (files prefixed us_ / uc3m_), data.yaml (val = both val folders),
data_val_us.yaml, data_val_uc3m.yaml (no `path:` key), and OUT_TAR.split.csv (image, source, split, group; no text).
"""
import argparse
import csv
import io
import random
import tarfile
from collections import defaultdict
from pathlib import Path, PurePosixPath

from PIL import Image

from alpr import ccpd, uc3m

K_SHARED = 5  # visible positions that must agree for two plates to count as the same plate (M1b-7)
_YAML = "train: images/train\nval:{val}\nnames:\n  0: plate\n"
YAMLS = {
    "data.yaml": _YAML.format(val="\n  - images/val_us\n  - images/val_uc3m"),
    "data_val_us.yaml": _YAML.format(val=" images/val_us"),
    "data_val_uc3m.yaml": _YAML.format(val=" images/val_uc3m"),
}


def read_exclusions(path: str | Path) -> set[str]:
    """Image ids (file stems) from the exclusion CSV (header `name`, entries like 'train/<file>[.jpg]')."""
    with open(path, newline="", encoding="utf-8") as f:
        r = csv.DictReader(f)
        if r.fieldnames != ["name"]:
            raise ValueError(f"{path}: expected the single column 'name'")
        return {PurePosixPath(row["name"]).stem for row in r if row["name"]}


def shared_plate_groups(plates: dict[str, list[str]], k: int = K_SHARED) -> list[list[str]]:
    """Group image ids that share a plate (uc3m.plate_matches at k, chains join). Sorted, so the result is deterministic."""
    ids = sorted(plates)
    flat = [(i, lp) for i in ids for lp in plates[i]]
    parent = {i: i for i in ids}

    def find(x: str) -> str:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    lps = [lp for _, lp in flat]
    for a, b, _ in uc3m.plate_matches(lps, lps, k):
        ia, ib = find(flat[a][0]), find(flat[b][0])
        if ia != ib:
            parent[max(ia, ib)] = min(ia, ib)
    out: dict[str, list[str]] = defaultdict(list)
    for i in ids:
        out[find(i)].append(i)
    return sorted(out.values())


def pick_val(groups: list[list[str]], fraction: float, seed: int = 0) -> set[str]:
    """Whole groups, in a seeded random order, while the total stays within round(fraction * images). A group that would overshoot is
    skipped. Raises if nothing fits."""
    if not 0 < fraction < 1:
        raise ValueError("fraction must be between 0 and 1")
    target = round(fraction * sum(map(len, groups)))
    order = list(groups)
    random.Random(seed).shuffle(order)
    val: set[str] = set()
    for g in order:
        if len(val) + len(g) <= target:
            val.update(g)
    if not val:
        raise ValueError(f"no group fits the validation target of {target} images")
    return val


def _train_plates(labels_csv: str | Path) -> dict[str, list[str]]:
    out: dict[str, list[str]] = defaultdict(list)
    with open(labels_csv, newline="", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            if r["split"] == "train":
                out[r["image_id"]].append(r["lp_id"])
    if not out:
        raise ValueError(f"{labels_csv}: no train plates")
    return dict(out)


def _check(name: str, jpg: bytes, label: bytes) -> None:
    """Header-only image check and a strict label check (class 0, normalised box, at least one line). No content in the messages."""
    try:
        with Image.open(io.BytesIO(jpg)) as im:
            if min(im.size) < 1:
                raise ValueError
    except Exception as e:  # Pillow raises many types for broken files
        raise ValueError(f"{name}: unreadable image") from e
    lines = label.decode("ascii", "replace").split("\n")
    lines = [ln for ln in lines if ln.strip()]
    try:
        ok = bool(lines) and all(
            len(p := ln.split()) == 5 and p[0] == "0" and all(0 <= float(v) <= 1 for v in p[1:]) and float(p[3]) > 0 and float(p[4]) > 0 for ln in lines
        )
    except ValueError:
        ok = False
    if not ok:
        raise ValueError(f"{name}: bad label file")


def _members(tar: tarfile.TarFile, split: str) -> dict[str, str]:
    """stem -> member name of the images in images/<split>/ (exactly three path parts)."""
    out: dict[str, str] = {}
    for n in tar.getnames():
        p = PurePosixPath(n)
        if len(p.parts) == 3 and p.parts[:2] == ("images", split) and p.suffix.lower() in (".jpg", ".jpeg", ".png"):
            if p.stem in out:
                raise ValueError(f"{split}: two images with the stem {p.stem}")
            out[p.stem] = n
    return out


def _add(dst: tarfile.TarFile, name: str, data: bytes) -> None:
    info = tarfile.TarInfo(name)
    info.size = len(data)
    dst.addfile(info, io.BytesIO(data))


def _copy(src: tarfile.TarFile, dst: tarfile.TarFile, split_in: str, stems: dict[str, str], prefix: str, split_out: str) -> None:
    for stem in sorted(stems):
        member = stems[stem]
        suffix = PurePosixPath(member).suffix
        jpg = src.extractfile(member).read()
        try:
            label = src.extractfile(f"labels/{split_in}/{stem}.txt").read()
        except KeyError as e:
            raise ValueError(f"{split_in}/{stem}: no label file") from e
        _check(f"{split_in}/{stem}", jpg, label)
        _add(dst, f"images/{split_out}/{prefix}{stem}{suffix}", jpg)
        _add(dst, f"labels/{split_out}/{prefix}{stem}.txt", label)


def build(us_tar: str | Path, uc3m_tar: str | Path, labels_csv: str | Path, exclude_csv: str | Path, out_tar: str | Path,
          fraction: float = 0.1, seed: int = 0) -> dict[str, int]:
    """Write out_tar (via .part) and out_tar.split.csv. Returns counts: us_train, us_val, uc3m_excluded, uc3m_train, uc3m_val, uc3m_groups,
    uc3m_val_groups. Raises ValueError on any mismatch between the labels file, the exclusion list and the tar."""
    out_tar = Path(out_tar)
    plates, excl = _train_plates(labels_csv), read_exclusions(exclude_csv)
    with tarfile.open(uc3m_tar) as uc, tarfile.open(us_tar) as us:
        uc_train = _members(uc, "train")
        if set(plates) != set(uc_train):
            raise ValueError("the labels file and the UC3M tar disagree on the train images")
        if not excl <= set(uc_train):
            raise ValueError(f"{len(excl - set(uc_train))} excluded names are not UC3M train images")
        keep = {i: p for i, p in plates.items() if i not in excl}
        groups = shared_plate_groups(keep)
        val = pick_val(groups, fraction, seed)
        gid = {i: n for n, g in enumerate(groups) for i in g}
        us_train, us_val = _members(us, "train"), _members(us, "val")
        if not us_train or not us_val:
            raise ValueError("the US tar has no train or val images")
        part = out_tar.with_name(out_tar.name + ".part")
        try:
            with tarfile.open(part, "w") as dst:
                _copy(us, dst, "train", us_train, "us_", "train")
                _copy(us, dst, "val", us_val, "us_", "val_us")
                _copy(uc, dst, "train", {i: uc_train[i] for i in keep if i not in val}, "uc3m_", "train")
                _copy(uc, dst, "train", {i: uc_train[i] for i in sorted(val)}, "uc3m_", "val_uc3m")
                for n, y in YAMLS.items():
                    _add(dst, n, y.encode())
        except Exception:
            part.unlink(missing_ok=True)
            raise
    rows = [(f"us_{s}", "us", "train", "") for s in us_train] + [(f"us_{s}", "us", "val_us", "") for s in us_val]
    rows += [(f"uc3m_{i}", "uc3m", "val_uc3m" if i in val else "train", gid[i]) for i in sorted(keep)]
    csv_part = Path(str(out_tar) + ".split.csv.part")
    with open(csv_part, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["image", "source", "split", "group"])
        w.writerows(rows)
    csv_part.replace(Path(str(out_tar) + ".split.csv"))
    part.rename(out_tar)
    return {"us_train": len(us_train), "us_val": len(us_val), "uc3m_excluded": len(excl), "uc3m_train": len(keep) - len(val),
            "uc3m_val": len(val), "uc3m_groups": len(groups), "uc3m_val_groups": len({gid[i] for i in val})}


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(prog="alpr.stage2")
    sub = p.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("build")
    for a in ("us_tar", "uc3m_tar", "labels_csv", "exclude_csv", "out_tar"):
        b.add_argument(a)
    b.add_argument("--fraction", type=float, default=0.1)
    b.add_argument("--seed", type=int, default=0)
    a = p.parse_args(argv)
    if Path(a.out_tar).exists():
        print(f"{a.out_tar} exists, skipping")
        return
    counts = build(a.us_tar, a.uc3m_tar, a.labels_csv, a.exclude_csv, a.out_tar, a.fraction, a.seed)
    print(counts)
    print(f"{a.out_tar}: MD5 {ccpd.file_md5(a.out_tar)}")


if __name__ == "__main__":
    main()
