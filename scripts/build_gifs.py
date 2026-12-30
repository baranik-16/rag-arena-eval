"""Stitch Playwright frame sequences into compact animated GIFs for README.md (UI v2)."""

from __future__ import annotations

import shutil
from pathlib import Path

from PIL import Image


def build_gif(frames_dir: Path, out_gif: Path, *, duration_ms: int = 420, width: int = 920) -> None:
    pngs = sorted(frames_dir.glob("frame_*.png"))
    if not pngs:
        raise FileNotFoundError(f"No frames found in {frames_dir}")

    imgs: list[Image.Image] = []
    for p in pngs:
        im = Image.open(p).convert("RGB")
        h = int(im.height * (width / im.width))
        im = im.resize((width, h), Image.Resampling.LANCZOS)
        imgs.append(im.quantize(colors=128, method=Image.Quantize.MEDIANCUT))

    durations = [duration_ms] * len(imgs)
    durations[0] = 750
    durations[-1] = 1000

    imgs[0].save(
        out_gif,
        save_all=True,
        append_images=imgs[1:],
        duration=durations,
        loop=0,
        optimize=True,
    )
    print(f"Saved {out_gif} ({out_gif.stat().st_size / 1024:.1f} KB, {len(imgs)} frames)")


def main() -> None:
    shots = Path("docs/screenshots")
    scrub_dir = shots / "_frames_scrub"
    river_dir = shots / "_frames_river"

    if scrub_dir.exists():
        build_gif(scrub_dir, shots / "scrub-chunking.gif", duration_ms=520, width=920)
        shutil.rmtree(scrub_dir)

    if river_dir.exists():
        build_gif(river_dir, shots / "rank-river-replay.gif", duration_ms=340, width=920)
        shutil.rmtree(river_dir)


if __name__ == "__main__":
    main()
