"""Make small copies of the cryo-ET tomograms that keep only the centre slices.

Notebook 1 averages the centre 21 slices (centre +/- 10) of each tomogram into the "centre slab",
and the later notebooks work from that slab. So by default this keeps exactly those 21 slices
(of 407-450), unchanged as float32: about 5% of the original size, e.g. 1.8 GB -> 88 MB.

Notebook 3-B's noise test needs slices further from the centre (centre +/- 31), so it is skipped
with these copies. Use --half-width 31 to keep enough for it (~260 MB per file).

The values are copied exactly, in the same format as the originals (MRC mode 2, float32),
so any viewer that opens the originals opens the copies.

The header records where the crop came from, so the notebooks can report original slice numbers:

- nzstart = first kept slice in the original tomogram (0 in the originals);
- origin is shifted so the kept slices keep their physical z coordinates;
- a label line says what was kept, e.g. "crop_tomograms: z 196-216 of 0-411 (centre 206)".

Usage, from the repository folder (the one holding pyproject.toml):

    uv run python ET-search/scripts/crop_tomograms.py              # crop all of data/3D-cryo-ET-Data/Slab10
    uv run python ET-search/scripts/crop_tomograms.py --dry-run    # only print what would be done
    uv run python ET-search/scripts/crop_tomograms.py --overwrite  # replace copies made earlier

The originals are only read, never changed. Each output is written to a temporary file and renamed
when complete, so an interrupted run never leaves a half-written .mrc behind.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import mrcfile
import numpy as np
from numpy.typing import NDArray

ROOT: Path = next(
    (p for p in [Path.cwd(), *Path(__file__).resolve().parents] if (p / "pyproject.toml").exists()),
    Path.cwd(),
)
DEFAULT_IN: Path = ROOT / "data" / "3D-cryo-ET-Data" / "Slab10"
DEFAULT_OUT: Path = ROOT / "data" / "3D-cryo-ET-Data" / "Slab10-centre"
DEFAULT_HALF_WIDTH: int = 10  # centre +/- 10 slices = notebook 1's centre slab


def crop_range(nz: int, half_width: int) -> tuple[int, int]:
    """Slices [z0, z1) to keep. The centre is nz // 2, as in the notebooks.

    The crop is placed so that its own nz // 2 is the original centre, so code that uses
    "nz // 2" finds the same slice in the original and in the copy.
    """
    centre = nz // 2
    z0 = max(0, centre - half_width)
    z1 = min(nz, centre + half_width + 1)
    return z0, z1


def crop_one(src: Path, dst: Path, half_width: int) -> tuple[int, int, int]:
    """Write the centre slices of src to dst, unchanged. Returns (nz, z0, z1)."""
    with mrcfile.mmap(src, mode="r", permissive=True) as mrc:
        nz = int(mrc.data.shape[0])
        z0, z1 = crop_range(nz, half_width)
        data: NDArray[np.float32] = np.array(mrc.data[z0:z1], dtype=np.float32)  # reads only these slices
        voxel = mrc.voxel_size.copy()
        origin = mrc.header.origin.copy()
        nzstart = int(mrc.header.nzstart)
        labels = [bytes(lab).decode("ascii", "replace").rstrip() for lab in mrc.header.label[: int(mrc.header.nlabl)]]

    tmp = dst.with_name(dst.name + ".partial")
    with mrcfile.new(tmp, overwrite=True) as out:
        out.set_data(data)  # float32 -> MRC mode 2, as the originals; also sets size and min/max/mean
        out.voxel_size = voxel  # after set_data: the cell size is computed from the data shape
        out.header.nzstart = nzstart + z0
        # Physical z = index * voxel - origin (IMOD convention); keep it the same for the kept slices.
        out.header.origin = (float(origin.x), float(origin.y), float(origin.z) - z0 * float(voxel.z))
        for lab in labels[:9]:  # MRC files hold at most 10 labels; keep the old ones, add ours
            out.add_label(lab[:80])
        out.add_label(f"crop_tomograms: z {z0}-{z1 - 1} of 0-{nz - 1} (centre {nz // 2})"[:80])
    tmp.replace(dst)

    # Check: read the copy back; it must be identical to the original slices.
    with mrcfile.mmap(dst, mode="r", permissive=True) as check:
        if not np.array_equal(check.data, data):
            raise RuntimeError(f"{dst.name}: the copy differs from the original slices")
    return nz, z0, z1


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--in-dir", type=Path, default=DEFAULT_IN, help=f"folder of original .mrc files (default {DEFAULT_IN})")
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT, help=f"folder for the copies (default {DEFAULT_OUT})")
    parser.add_argument("--half-width", type=int, default=DEFAULT_HALF_WIDTH,
                        help="keep centre +/- this many slices (default 10 = notebook 1's slab; 31 for notebook 3-B's noise test)")
    parser.add_argument("--overwrite", action="store_true", help="replace copies that already exist")
    parser.add_argument("--dry-run", action="store_true", help="only print what would be done")
    args = parser.parse_args(argv)

    in_dir: Path = args.in_dir.resolve()
    out_dir: Path = args.out_dir.resolve()
    if in_dir == out_dir:
        parser.error("--out-dir must differ from --in-dir (the originals are never overwritten)")
    sources = sorted(in_dir.glob("*.mrc"))
    if not sources:
        print(f"No .mrc files in {in_dir}", file=sys.stderr)
        return 1

    out_dir.mkdir(parents=True, exist_ok=True)
    total_in = total_out = 0
    for src in sources:
        dst = out_dir / src.name
        size_in = src.stat().st_size
        if dst.exists() and not args.overwrite:
            print(f"{src.name}: exists, skipped (use --overwrite)")
            continue
        if args.dry_run:
            with mrcfile.mmap(src, mode="r", permissive=True) as mrc:
                nz, ny, nx = mrc.data.shape
            z0, z1 = crop_range(nz, args.half_width)
            est = (z1 - z0) * ny * nx * 4 + 1024
            print(f"{src.name}: would keep z {z0}-{z1 - 1} of {nz}: {size_in / 1e9:.2f} GB -> ~{est / 1e6:.0f} MB")
            continue
        nz, z0, z1 = crop_one(src, dst, args.half_width)
        size_out = dst.stat().st_size
        total_in += size_in
        total_out += size_out
        print(f"{src.name}: kept z {z0}-{z1 - 1} of {nz}; {size_in / 1e9:.2f} GB -> {size_out / 1e6:.0f} MB (identical values)")

    if total_in:
        print(f"Total {total_in / 1e9:.1f} GB -> {total_out / 1e9:.2f} GB ({1 - total_out / total_in:.0%} smaller), in {out_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
