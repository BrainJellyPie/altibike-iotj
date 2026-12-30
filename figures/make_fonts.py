"""Convert the installed Inter OpenType files to TrueType outlines so that PDF figures embed Type 42 fonts."""
import sys, os
from fontTools.ttLib import TTFont, newTable
from fontTools.pens.cu2quPen import Cu2QuPen
from fontTools.pens.ttGlyphPen import TTGlyphPen
S, O = sys.argv[1:3]
for st in ('Regular', 'Medium', 'SemiBold', 'Bold', 'Italic', 'MediumItalic', 'SemiBoldItalic'):
    f = TTFont(f'{S}/Inter-{st}.otf'); gs = f.getGlyphSet(); order = f.getGlyphOrder(); g = {}
    for n in order: p = TTGlyphPen(gs); gs[n].draw(Cu2QuPen(p, 1.0, reverse_direction=True)); g[n] = p.glyph()
    f['loca'] = newTable('loca'); t = f['glyf'] = newTable('glyf'); t.glyphOrder = order; t.glyphs = g; del f['CFF ']
    if 'VORG' in f: del f['VORG']
    m = f['maxp']; m.tableVersion = 0x00010000
    for k, v in dict(maxZones=1, maxTwilightPoints=0, maxStorage=0, maxFunctionDefs=0, maxInstructionDefs=0, maxStackElements=0, maxSizeOfInstructions=0, maxComponentElements=0, maxPoints=0, maxContours=0, maxCompositePoints=0, maxCompositeContours=0, maxComponentDepth=0).items(): setattr(m, k, v)
    t.compile(f); m.recalc(f); p = f['post']; p.formatType = 2.0; p.extraNames = []; p.mapping = {}; p.glyphOrder = order; f.sfntVersion = '\x00\x01\x00\x00'
    for r in f['name'].names:
        if r.nameID in (1, 16): r.string = 'InterTT'
        if r.nameID == 4: r.string = f'InterTT {st}'
        if r.nameID == 6: r.string = f'InterTT-{st}'
    f.save(f'{O}/InterTT-{st}.ttf'); print(st, os.path.getsize(f'{O}/InterTT-{st}.ttf'))
