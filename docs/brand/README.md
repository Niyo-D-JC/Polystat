# Polystat release artwork

The package description comes from the English [README](../../README.md).
The wordmark, four badges and two worked examples are generated locally.
The images use absolute URLs so the same Markdown works outside the repository.
Check that the files are publicly readable on the linked `master` branch before
publishing. The URLs follow that branch, so an older release can show newer
artwork. Use an immutable release tag in the URLs for an archived presentation.

## Reproduce the page

Use the repository root and a Python 3.11+ development environment with Polystat
importable from `src`. The artwork script uses Pillow, fontTools and Matplotlib.
The preview uses markdown-it-py, readme-renderer, beautifulsoup4 and Pygments.
The browser check uses Playwright with a locally installed Chromium, Chrome or
Edge. The scripts do not install dependencies or download browser binaries.

```bash
python scripts/release_art.py
python scripts/preview_pypi.py
python scripts/check_pypi_preview.py
```

1. Regenerate the artwork whenever the project version, minimum Python version
   or credit example changes. Keep the badge alternative text in the README
   consistent with `pyproject.toml`. The figures use synthetic observations
   with seed 102 and the time split in the [user guide](../user-guide.md).
2. Open `artifacts/polystat-pypi.html` locally. Its layout approximates the
   package page. It embeds all images and the [interactive calculator](../expected-loss.html).
   The Markdown links to the calculator as a separate download. Playback controls
   and the embedded calculator are specific to the local preview.
3. Check both viewport sizes in the screenshots under `artifacts/`. The browser
   test runs offline, checks the figures and controls, and rejects HTTP requests.
   The GIFs play once in under five seconds. Each has a PNG alternative, and
   the preview starts with still images when reduced motion is enabled.

The source archive contains the artwork and the calculator. Installing the
Python package does not require the preview tools.
