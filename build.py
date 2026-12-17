"""Builds dist/Vectorizer/Vectorizer.exe, which runs without Python. Use "Build App.bat"."""
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).parent
NEW, LIVE = HERE / "build" / "new" / "Vectorizer", HERE / "dist" / "Vectorizer"


def make_icon():
    os.environ["QT_QPA_PLATFORM"] = "offscreen"
    from PIL import Image
    from PySide6.QtGui import QGuiApplication
    import theme
    app = QGuiApplication([])
    with tempfile.TemporaryDirectory() as d:
        picture = str(Path(d) / "icon.png")
        theme.picture("logo", 128, theme.C["accent"]).save(picture)  # drawn at double size: 256 px
        with Image.open(picture) as image:
            image.save(HERE / "assets" / "icon.ico", sizes=[(n, n) for n in (16, 24, 32, 48, 64, 128, 256)])
    app.quit()


def build():
    from PyInstaller.__main__ import run
    data = [f"--add-data={HERE / name}{os.pathsep}{name}" for name in ("assets", "samples", "fonts") if (HERE / name).exists()]
    run([str(HERE / "app.py"), "--name=Vectorizer", "--windowed", "--noconfirm", "--clean",
         f"--icon={HERE / 'assets' / 'icon.ico'}", *data,
         f"--distpath={NEW.parent}", f"--workpath={HERE / 'build'}", f"--specpath={HERE / 'build'}",
         "--collect-data=ezdxf", "--copy-metadata=rembg", "--copy-metadata=pymatting",
         *(f"--exclude-module={m}" for m in ("tkinter", "matplotlib", "vtracer", "PyInstaller", "pytest", "IPython"))])


def check():
    """Run the finished app on its own, without this Python in reach."""
    exe = NEW / "Vectorizer.exe"
    env = {k: v for k, v in os.environ.items() if not k.startswith(("PYTHON", "VIRTUAL_ENV", "QT_"))}
    env["PATH"] = os.path.join(os.environ["SystemRoot"], "System32")
    with tempfile.TemporaryDirectory() as d:
        subprocess.run([str(exe), "--selftest", d], env=env, timeout=600)
        result = Path(d) / "result.txt"
        text = result.read_text(encoding="utf-8") if result.exists() else "The app did not start."
    print(f"Self-test: {text}")
    return text == "OK"


def install():
    """Put the checked build in place of the old one."""
    if not NEW.exists():
        print("Nothing to install. Build first.")
        return False
    old = HERE / "build" / "old"
    shutil.rmtree(old, ignore_errors=True)
    LIVE.parent.mkdir(exist_ok=True)
    try:
        if LIVE.exists():
            LIVE.rename(old)
        NEW.rename(LIVE)
    except PermissionError:
        print("The old version is still open. Close Vectorizer, then run:  build.py --install")
        return False
    shutil.rmtree(HERE / "build", ignore_errors=True)
    return True


if __name__ == "__main__":
    if sys.argv[1:] != ["--install"]:
        make_icon()
        build()
        if not check():
            sys.exit(1)
    sys.exit(0 if install() else 1)
