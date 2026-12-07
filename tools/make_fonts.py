"""Make the report's static Rubik weights from the variable font (run once; needs fonttools).

    pip install fonttools
    python tools/make_fonts.py

Why: Chrome embeds a variable font used at a non-default weight as one drawing
per glyph, which tripled the PDF size. Static, Latin-subset instances embed as
normal fonts (about 26 KB each). Rubik is licensed under the SIL OFL (OFL.txt).
"""
from pathlib import Path

from fontTools import subset
from fontTools.ttLib import TTFont
from fontTools.varLib.instancer import instantiateVariableFont

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "tools/fonts/Rubik-Variable.ttf"
OUT = ROOT / "asbuilt/assets/fonts"
CHARS = "".join(chr(c) for c in range(0x20, 0x7F)) + "·–—…×±°≈≤≥↔→←Ø’‘“”√é•✓✗ "

for weight in (400, 500, 600):
    font = instantiateVariableFont(TTFont(SRC), {"wght": weight}, static=True)
    opts = subset.Options()
    opts.layout_features = ["kern", "liga", "tnum", "lnum"]
    opts.name_IDs = ["*"]
    opts.notdef_outline = True
    sub = subset.Subsetter(opts)
    sub.populate(text=CHARS)
    sub.subset(font)
    path = OUT / f"Rubik-{weight}.ttf"
    font.save(path)
    print(path, path.stat().st_size // 1024, "KB")
