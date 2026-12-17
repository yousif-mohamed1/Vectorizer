"""Convert images without opening the window.

  python vectorize.py logo.png
  python vectorize.py drawings/ --type "line art" --centerline --format dxf --width 200
  python vectorize.py photos/ --type photo --colors 6 --format svg pdf --out results/
"""
import argparse
import os
import sys
from pathlib import Path

IMAGES = {".png", ".jpg", ".jpeg", ".bmp", ".webp", ".tif", ".tiff"}


def arguments(argv):
    p = argparse.ArgumentParser(description="Convert images to vector files.")
    p.add_argument("input", nargs="+", type=Path, help="image files or folders")
    p.add_argument("--out", type=Path, help="folder for the results (default: next to each image)")
    p.add_argument("--format", nargs="+", choices=["svg", "pdf", "eps", "png", "dxf"], default=["svg"])
    p.add_argument("--type", choices=["logo", "line art", "illustration", "photo"], default="logo")
    p.add_argument("--colors", type=int, help="maximum number of colors")
    p.add_argument("--denoise", type=int, help="0 to 10")
    p.add_argument("--smooth", type=int, help="0 to 10")
    p.add_argument("--speck", type=int, help="ignore spots smaller than this many pixels")
    p.add_argument("--width", type=float, default=100, help="width in mm (default 100)")
    p.add_argument("--corners", choices=["auto", "sharp", "round"], default="auto")
    p.add_argument("--radius", type=float, default=5, help="corner radius in pixels, with --corners round")
    p.add_argument("--centerline", action="store_true", help="single strokes instead of filled shapes")
    p.add_argument("--symmetry", action="store_true", help="make mirrored halves identical")
    p.add_argument("--no-background", action="store_true", help="remove a plain background, or any other one with AI")
    p.add_argument("--crop", type=int, nargs=4, metavar=("LEFT", "TOP", "WIDTH", "HEIGHT"), help="trace only this part, in pixels")
    p.add_argument("--outline", type=float, metavar="MM", help="draw borders as lines of this width instead of filled shapes")
    p.add_argument("--outline-color", default="000000", metavar="RRGGBB")
    p.add_argument("--side-by-side", action="store_true", help="cut shapes out of each other instead of stacking them")
    p.add_argument("--fill-gaps", action="store_true", help="with --side-by-side: hide hairline gaps")
    p.add_argument("--group", choices=["color", "parent", "none"], default="color", help="groups in SVG files")
    p.add_argument("--png-scale", type=float, default=4, help="PNG size compared with the original (default 4)")
    p.add_argument("--cut", choices=["laser", "vinyl", "cnc"], help="make cut lines for this machine (DXF always has them)")
    p.add_argument("--curves", choices=["lines", "arcs", "splines"], default="arcs", help="curve types in DXF files")
    p.add_argument("--overwrite", action="store_true", help="replace results that already exist")
    a = p.parse_args(argv)
    a.outline_color = a.outline_color.lstrip("#")
    if len(a.outline_color) != 6 or set(a.outline_color.lower()) - set("0123456789abcdef"):
        p.error("--outline-color needs six hex digits, such as ff0000")
    if min(a.width, a.png_scale, a.outline or 1) <= 0:
        p.error("sizes have to be larger than zero")
    return a


def convert(source, outputs, a):
    import engine
    import export
    import style
    kind = {"logo": "Logo / icon", "line art": "Line art", "illustration": "Illustration", "photo": "Photo"}[a.type]
    o = dict(engine.PRESETS[kind])
    o.update({k: v for k in ("colors", "denoise", "smooth", "speck") if (v := getattr(a, k)) is not None})
    image = engine.load_image(source)
    if a.crop:
        x, y, w, h = a.crop
        if min(x, y) < 0 or min(w, h) < 1 or x >= image.shape[1] or y >= image.shape[0]:
            raise ValueError("the crop box lies outside the image")
        image = image[y:y + h, x:x + w].copy()
    pixels = image.shape[1] * a.png_scale
    args = kind, o.pop("colors"), o.pop("denoise")
    plain = engine.plain_color(image) if a.no_background and kind != "Photo" else None
    if plain:
        seg = engine.segment_plain(image, plain, True, *args)
    else:
        seg = engine.segment(engine.remove_background(image) if a.no_background else image, *args)
    vec = engine.trace(seg, hidden={seg.paper} - {-1}, centerline=a.centerline, corners=a.corners, radius=a.radius,
                       symmetry=a.symmetry, **o)
    color = tuple(bytes.fromhex(a.outline_color))
    look = style.Look(a.outline is not None, a.outline or 0, color, a.side_by_side, a.fill_gaps, a.group)
    needs_cut = a.cut or "dxf" in a.format
    regions = engine.visible_regions(vec) if needs_cut or look.needs_regions() else None
    shown = style.apply(vec, regions, look, a.width)
    if needs_cut:
        machine = {"laser": "Laser", "vinyl": "Vinyl", "cnc": "CNC"}[a.cut or "laser"]
        cut = export.cut_layers(vec, regions, machine)
    for out in outputs:
        if out.suffix == ".dxf":
            export.cut_dxf(vec, cut, out, a.width, a.curves)
        elif out.suffix == ".pdf":
            export.print_pdf(shown, out, a.width)
        elif out.suffix == ".eps":
            export.print_eps(shown, out, a.width)
        elif out.suffix == ".png":
            export.print_png(shown, out, pixels, a.width)
        elif a.cut:
            export.cut_svg(vec, cut, out, a.width)
        else:
            export.print_svg(shown, out, a.width, a.group)


def main(argv=None):
    a = arguments(argv)
    files = []
    for p in a.input:
        files += sorted(f for f in p.iterdir() if f.suffix.lower() in IMAGES) if p.is_dir() else [p]
    if not files:
        sys.exit("No images found.")
    if a.out:
        a.out.mkdir(parents=True, exist_ok=True)
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    from PySide6.QtGui import QGuiApplication
    app = QGuiApplication.instance() or QGuiApplication([])  # PDF output needs it
    failed, taken, sources = 0, set(), {f.resolve() for f in files}
    for n, f in enumerate(files, 1):
        outputs = [(a.out or f.parent) / f"{f.stem}.{e}" for e in dict.fromkeys(a.format)]
        if taken & set(outputs):  # a.png and a.jpg in one folder
            outputs = [o.with_name(f"{f.stem}_{f.suffix[1:]}{o.suffix}") for o in outputs]
        # a PNG result must never land on the image it comes from, or on another one in the list
        outputs = [o.with_name(f"{o.stem}_vector{o.suffix}") if o.resolve() in sources else o for o in outputs]
        taken |= set(outputs)
        wanted = [o for o in outputs if a.overwrite or not o.exists()]
        print(f"[{n}/{len(files)}] {f.name}: ", end="", flush=True)
        if not wanted:
            print("skipped, result already exists (use --overwrite to replace it)")
            continue
        try:
            convert(f, wanted, a)
            print("saved " + ", ".join(o.name for o in wanted))
        except Exception as e:  # one bad file must not stop the rest
            failed += 1
            print(f"FAILED: {e or type(e).__name__}")
    del app
    return 1 if failed else 0


if __name__ == "__main__":
    for stream in (sys.stdout, sys.stderr):
        stream.reconfigure(errors="replace")  # file names the console cannot show
    sys.exit(main())
