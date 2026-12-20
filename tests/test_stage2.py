import csv
import io
import tarfile
from pathlib import Path

import pytest
from PIL import Image

from alpr import stage2

LABEL = b"0 0.5 0.5 0.2 0.1\n"


def jpg() -> bytes:
    b = io.BytesIO()
    Image.new("RGB", (8, 6), (10, 20, 30)).save(b, "JPEG")
    return b.getvalue()


def make_tar(path: Path, files: dict[str, bytes]) -> Path:
    with tarfile.open(path, "w") as t:
        for n, d in files.items():
            i = tarfile.TarInfo(n)
            i.size = len(d)
            t.addfile(i, io.BytesIO(d))
    return path


# synthetic plates: 7 positions, 2 masked; same visible characters and mask = the same plate
PLATES = {
    "a1": "AD-12*45*7", "a2": "AD-12*45*7",                    # group A
    "b1": "AD-98*76*5", "b2": "AD-98*76*5", "b3": "AD-98*76*5",  # group B
    "c1": "AD-3A*B6*C", "d1": "AD-4D*E7*F", "e1": "AD-5G*H8*J", "f1": "AD-6K*L9*M", "g1": "AD-7N*P1*Q",
    "x1": "AD-1B*C2*D",  # excluded below
    "x2": "AD-12*45*7",  # shares plate A but is excluded: it must not join group A
}


@pytest.fixture
def data(tmp_path: Path) -> dict:
    uc = {f"images/train/{i}.jpg": jpg() for i in PLATES} | {f"labels/train/{i}.txt": LABEL for i in PLATES}
    uc |= {"images/test/t1.jpg": jpg(), "labels/test/t1.txt": LABEL}
    us = {"images/train/u1.jpg": jpg(), "labels/train/u1.txt": LABEL, "images/val/v1.jpg": jpg(), "labels/val/v1.txt": LABEL,
          "images/test/z1.jpg": jpg(), "labels/test/z1.txt": LABEL}
    with open(tmp_path / "labels.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["image_id", "split", "plate_index", "lp_id"])
        w.writerows([i, "train", 0, lp] for i, lp in PLATES.items())
        w.writerow(["t1", "test", 0, "AD-12*45*7"])
    (tmp_path / "excl.csv").write_text("name\ntrain/x1.jpg\ntrain/x2\n")
    return dict(us=make_tar(tmp_path / "us.tar", us), uc=make_tar(tmp_path / "uc.tar", uc), labels=tmp_path / "labels.csv",
                excl=tmp_path / "excl.csv", out=tmp_path / "s2.tar", tmp=tmp_path)


def run(d: dict, **kw) -> dict:
    return stage2.build(d["us"], d["uc"], d["labels"], d["excl"], d["out"], **kw)


def test_read_exclusions_accepts_names_with_and_without_extension(data: dict) -> None:
    assert stage2.read_exclusions(data["excl"]) == {"x1", "x2"}


def test_groups_chain_plates_and_keep_singletons() -> None:
    g = stage2.shared_plate_groups({k: [v] for k, v in PLATES.items() if k not in ("x1", "x2")})
    assert sorted(map(sorted, g)) == [["a1", "a2"], ["b1", "b2", "b3"], ["c1"], ["d1"], ["e1"], ["f1"], ["g1"]]


def test_pick_val_whole_groups_seeded_and_bounded() -> None:
    groups = [["a1", "a2"], ["b1", "b2", "b3"], ["c1"], ["d1"], ["e1"], ["f1"], ["g1"]]
    v = stage2.pick_val(groups, 0.3, seed=0)
    assert len(v) <= 3 and v == stage2.pick_val(groups, 0.3, seed=0)
    assert all(set(g) <= v or not set(g) & v for g in groups)
    with pytest.raises(ValueError):
        stage2.pick_val([["a", "b", "c"]], 0.1)


def test_build_layout_split_and_no_leak(data: dict) -> None:
    n = run(data, fraction=0.3)
    assert n["us_train"] == 1 and n["us_val"] == 1 and n["uc3m_excluded"] == 2 and n["uc3m_train"] + n["uc3m_val"] == 10
    with tarfile.open(data["out"]) as t:
        names = t.getnames()
        assert not any("test" in x for x in names)  # no test image of either set is copied
        assert not any(x.endswith(("x1.jpg", "x2.jpg")) for x in names)  # excluded images are gone
        assert t.extractfile("data.yaml").read().decode() == "train: images/train\nval:\n  - images/val_us\n  - images/val_uc3m\nnames:\n  0: plate\n"
        assert "val: images/val_us\n" in t.extractfile("data_val_us.yaml").read().decode()
        for n_ in names:
            if n_.startswith("images/"):
                assert f"labels/{n_.split('/', 1)[1].rsplit('.', 1)[0]}.txt" in names
    rows = list(csv.DictReader(open(str(data["out"]) + ".split.csv")))
    assert set(rows[0]) == {"image", "source", "split", "group"}
    side = {}
    for r in rows:
        if r["source"] == "uc3m":
            side.setdefault(r["group"], set()).add(r["split"])
    assert all(len(s) == 1 for s in side.values())  # a group is never on both sides


def test_build_is_deterministic(data: dict) -> None:
    run(data, fraction=0.3)
    first = open(str(data["out"]) + ".split.csv").read()
    data["out"].unlink()
    run(data, fraction=0.3)
    assert open(str(data["out"]) + ".split.csv").read() == first


def test_build_rejects_mismatches_and_bad_files(data: dict) -> None:
    (data["tmp"] / "excl.csv").write_text("name\ntrain/nope.jpg\n")
    with pytest.raises(ValueError, match="not UC3M train images"):
        run(data)
    assert not data["out"].exists() and not Path(str(data["out"]) + ".part").exists()
    (data["tmp"] / "excl.csv").write_text("name\ntrain/x1.jpg\n")
    bad = make_tar(data["tmp"] / "bad.tar", {"images/train/u1.jpg": jpg(), "labels/train/u1.txt": b"1 0.5 0.5 0.2 0.1\n",
                                              "images/val/v1.jpg": jpg(), "labels/val/v1.txt": LABEL})
    with pytest.raises(ValueError, match="bad label file"):
        stage2.build(bad, data["uc"], data["labels"], data["excl"], data["out"])
    assert not data["out"].exists() and not Path(str(data["out"]) + ".part").exists()
