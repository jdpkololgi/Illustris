"""Check embedded fonts, physical width, line weights, images and proof."""
import hashlib
import json
from pathlib import Path
import sys

try:
    import pymupdf
except ImportError:
    # Existing NERSC installation, read-only.
    sys.path.insert(0,"/global/homes/d/dkololgi/book_chapter_dis_cdt_20260915/tools/python")
    import pymupdf

path=Path("manifest.json")
manifest=json.loads(path.read_text())
names=[]
for index,entry in manifest["figures"].items():
    pdf=Path(f"fig{index}.pdf")
    with pymupdf.open(pdf) as doc:
        assert len(doc)==1
        page=doc[0]
        assert abs(page.rect.width-508*72/72.27)<.01
        fonts=page.get_fonts()
        assert fonts and all(doc.extract_font(f[0])[3] for f in fonts)
        strokes=[g["width"] for g in page.get_drawings() if g["type"] in ("s","fs")]
        assert min(strokes)>=.3
        dpi=[]
        for image in page.get_image_info():
            box=pymupdf.Rect(image["bbox"])
            dpi.extend([72*image["width"]/box.width,72*image["height"]/box.height])
        assert all(value>=400 for value in dpi)
        entry["artwork_check"]=dict(width_mm=round(page.rect.width*25.4/72,3),
                                    minimum_stroke_pt=round(min(strokes),3),
                                    effective_dpi=round(min(dpi),1) if dpi else None,
                                    embedded_fonts=[f[3] for f in fonts],
                                    sha256=hashlib.sha256(pdf.read_bytes()).hexdigest())
        names.append(pdf.name)
with pymupdf.open("proof.pdf") as doc:
    forms=[box for page in doc for _,_,parent,box in page.get_xobjects() if parent==0]
    assert len(forms)==len(names) and all(abs(pymupdf.Rect(box).width-508*72/72.27)<.01 for box in forms)
    manifest["proof"]=dict(pages=len(doc),figures=len(forms),documentclass="mnras")
path.write_text(json.dumps(manifest,indent=2)+"\n")
