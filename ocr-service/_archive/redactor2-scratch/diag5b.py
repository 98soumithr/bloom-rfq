import sys
sys.path.insert(0, "/app")
from redactor2.read import text_layer, _rotated_words
from redactor2.geom import vertical_lines
from redactor2.locate import blocks

# Get text_rot words from text layer on page 5
words, score, cid = text_layer("/app/elene_test.pdf", 5, 300)

rot_words = [w for w in words if getattr(w, 'source', '') == 'text_rot']
print(f"=== Page 5: {len(rot_words)} text_rot words (text layer) ===")
for w in rot_words:
    print(f"  idx={w.idx} text='{w.text}' x=({w.x0},{w.x1}) y=({w.y0},{w.y1})")

# vertical_lines
vlines = vertical_lines(words)
print(f"\n=== vertical_lines: {len(vlines)} groups ===")
for i, vl in enumerate(vlines):
    texts = [w.text for w in vl]
    print(f"  Group {i}: {texts}")
    for w in vl:
        print(f"    idx={w.idx} text='{w.text}' x=({w.x0},{w.x1}) y=({w.y0},{w.y1})")

# blocks
blks = blocks(rot_words)  # just text_rot words for clarity
print(f"\n=== blocks(rot_words): {len(blks)} blocks ===")
for i, blk in enumerate(blks):
    texts = [w.text for w in blk]
    print(f"  Block {i}: {texts}")
    for w in blk:
        print(f"    idx={w.idx} text='{w.text}' x=({w.x0},{w.x1}) y=({w.y0},{w.y1})")
