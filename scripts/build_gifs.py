"""Stitch Playwright frame sequences into compact animated GIFs for README.md."""

from __future__ import annotations

import shutil
from pathlib import Path

from PIL import Image


def build_gif(frames_dir: Path, out_gif: Path, *, duration_ms: int = 160, width: int = 960) -> None:
    pngs = sorted(frames_dir.glob("frame_*.png"))
    if not pngs:
        raise FileNotFoundError(f"No frames found in {frames_dir}")

    imgs: list[Image.Image] = []
    for p in pngs:
        im = Image.open(p).convert("RGB")
        h = int(im.height * (width / im.width))
        im = im.resize((width, h), Image.Resampling.LANCZOS)
        imgs.append(im.quantize(colors=128, method=Image.Quantize.MEDIANCUT))

    # Hold first & last frames slightly longer for clean loop readability
    durations = [duration_ms] * len(imgs)
    durations[0] = 650
    durations[-1] = 900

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
    wipe_dir = shots / "_frames_wipe"
    resort_dir = shots / "_frames_resort"

    if wipe_dir.exists():
        build_gif(wipe_dir, shots / "dark-mode-wipe.gif", duration_ms=110, width=900)
        shutil.rmtree(wipe_dir)

    if resort_dir.exists():
        build_gif(resort_dir, shots / "arena-resort.gif", duration_ms=260, width=900)
        shutil.rmtree(resort_dir)


if __name__ == "__main__":
    main()
