# PyInstaller build of the Windows desktop program:  pyinstaller desktop/ultiivs.spec --noconfirm
import sys
from pathlib import Path

from PyInstaller.utils.hooks import collect_all, collect_submodules

ROOT = Path(SPECPATH).parent
sys.path[:0] = [str(ROOT / "backend"), str(ROOT)]

datas = [
    (str(ROOT / "backend/app/glossary.json"), "app"),
    (str(ROOT / "backend/app/media_bridge.js"), "app"),
    (str(ROOT / "assets/avatars"), "assets/avatars"),
    (str(ROOT / "ui"), "ui"),
]
binaries = []
hiddenimports = collect_submodules("app") + collect_submodules("renderer") + collect_submodules("uvicorn")
# Packages with native libraries, model assets (Silero VAD) or a bundled driver (Playwright).
for pkg in ("faster_whisper", "ctranslate2", "onnxruntime", "av", "playwright", "edge_tts", "webview", "cv2"):
    try:
        d, b, h = collect_all(pkg)
    except Exception as exc:
        print(f"skip {pkg}: {exc}")
        continue
    datas += d
    binaries += b
    hiddenimports += h

a = Analysis(
    [str(ROOT / "desktop/ultiivs_desktop.py")],
    pathex=[str(ROOT / "backend"), str(ROOT)],
    datas=datas,
    binaries=binaries,
    hiddenimports=hiddenimports,
    excludes=["pytest", "IPython", "matplotlib", "pandas", "scipy", "uvloop", "tkinter.test"],
)
pyz = PYZ(a.pure)
exe = EXE(
    pyz,
    a.scripts,
    [],
    exclude_binaries=True,
    name="ULTIIVS",
    icon=str(ROOT / "desktop/ultiivs.ico"),
    console=False,
    upx=False,
)
coll = COLLECT(exe, a.binaries, a.datas, name="ULTIIVS", upx=False)
