"""Checks a built app from the inside: Vectorizer.exe --selftest FOLDER
Opens a sample, traces it, removes a background and saves every format. The outcome is in FOLDER/result.txt."""
import time
import traceback
from pathlib import Path


def run(app, window, samples, folder):
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)

    def wait():
        end = time.time() + 300
        while window.busy or window.timer.isActive():
            app.processEvents()
            time.sleep(0.01)
            if time.time() > end:
                raise TimeoutError("tracing took too long")

    def save(*kinds):
        for kind in kinds:
            ext = kind.split("*")[1].rstrip(")")
            window.export(str(folder / "logo"), kind)
            if not (folder / f"logo{ext}").stat().st_size:
                raise OSError(f"logo{ext} is empty")

    try:
        window.open(str(samples / "logo.png"))
        wait()
        if window.vec.counts()[0] != 5:
            raise ValueError(f"found {window.vec.counts()[0]} shapes instead of 5")
        save("SVG (*.svg)", "PDF (*.pdf)", "EPS (*.eps)", "PNG (*.png)")
        window.mode.setCurrentText("Cut")
        wait()
        save("DXF (*.dxf)")
        window.mode.setCurrentText("Print")
        window.open(str(samples / "emblem.png"))
        wait()
        window.bg_method.setCurrentText("AI")
        window.no_bg.setChecked(True)
        wait()
        if not window.no_bg.isChecked() or window.cutout is None:
            raise RuntimeError("background removal failed")
        window.grab().save(str(folder / "window.png"))
        text = "OK"
    except Exception:
        text = traceback.format_exc()
    (folder / "result.txt").write_text(text, encoding="utf-8")
    return int(text != "OK")
