# Vectorizer

Turn pictures into clean vector files for printing, laser cutting, vinyl and CNC. Vectorizer is a free Windows desktop app that runs on your own computer: your pictures are never uploaded.

**[⬇ Download for Windows](https://github.com/yousif-mohamed1/Vectorizer/releases/latest/download/Vectorizer-Windows.zip)**

![The main window: the original on the left, the vector result on the right](docs/main.png)

## Download

1. Download [**Vectorizer-Windows.zip**](https://github.com/yousif-mohamed1/Vectorizer/releases/latest/download/Vectorizer-Windows.zip).
2. Right-click the file and choose **Extract All**. The app does not work from inside the zip.
3. Open the `Vectorizer` folder and start **Vectorizer.exe**. Keep the exe together with its `_internal` folder.

You need 64-bit Windows 10 or 11. Python is not needed.

> **Windows shows a blue warning?** The app is not signed with a paid certificate, so Windows may not recognize it. Click **More info**, then **Run anyway**.

All versions are on the [releases page](https://github.com/yousif-mohamed1/Vectorizer/releases).

## What it can do

### Remove the background and keep the small details

A plain background is removed by its exact color. Photos and busy backgrounds use AI, which also runs on your computer. Thin strokes and small letters are found and kept.

![Background removal in the app](docs/background.png)

Up close, the original on the left and the traced result on the right:

![Small letters before and after tracing](docs/before-after.png)

### Compare and edit

Drag the divider to compare the result with the original. Hide, change or merge colors, or click a single shape to recolor or delete it. There is undo and redo, and a light and a dark theme.

![Split view in the dark theme](docs/dark.png)

### Get files ready for a machine

Set the real size in millimeters and pick a laser, a vinyl cutter or a CNC router. Places that are too small for your CNC tool are marked in magenta.

![Cutting mode with a CNC tool](docs/cut.png)

### All features

| | |
|---|---|
| **Picture types** | Logo / icon, line art, illustration, photo |
| **Tracing** | Number of colors, denoise, smoothness, ignore specks, sharp or round corners |
| **Precision** | Real circles, ellipses and rectangles, edges placed between pixels, mirror symmetry |
| **Centerline** | Drawings become single strokes instead of filled shapes |
| **Print** | Outline drawing, stacked or side-by-side shapes, gap filler, SVG groups |
| **Cutting** | Laser (cut and engrave layers), vinyl, CNC. DXF with lines, arcs or splines |
| **Files** | Opens PNG, JPG, WebP, BMP and TIFF. Saves SVG, PDF, EPS, PNG and DXF |

Each of the 23 tools explains itself in the app: what it does, how it works and when to use it.

## How to use it

1. Open a picture, drop it on the window, or paste it with <kbd>Ctrl</kbd>+<kbd>V</kbd>.
2. Choose the **Image type**. Use **Logo / icon** for logos and anything with small letters.
3. Adjust the tools on the left. The result updates by itself.
4. Click **Export…** and choose a format.

**For the best result,** start with the largest, sharpest picture you have, and prefer PNG to JPG for logos.

The first time you use AI background removal, the app downloads a model of about 170 MB. Everything else works offline.

## Run it from the source code

You need Windows and [Python](https://www.python.org/downloads/) 3.14.

```
git clone https://github.com/yousif-mohamed1/Vectorizer.git
cd Vectorizer
```

Then double-click **Start Vectorizer.bat**. The first start installs what it needs and takes a few minutes.

### Many pictures at once

Drop pictures or a folder onto **Convert (drop images here).bat**, or use the command line:

```
.venv\Scripts\python vectorize.py logo.png --no-background --format svg pdf
.venv\Scripts\python vectorize.py drawings --type "line art" --centerline --format dxf --width 200
```

`vectorize.py --help` lists all options.

### Tests and building the app

```
.venv\Scripts\python -m unittest
```

**Build App.bat** makes `dist\Vectorizer\Vectorizer.exe`. Pushing a version tag such as `v1.0.1` makes GitHub build the app and publish it as a new release.

## License

[MIT](LICENSE)
