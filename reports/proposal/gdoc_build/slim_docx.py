"""Make the .docx smaller for upload: drop template parts the document does not use.

Removes word/stylesWithEffects.xml, word/webSettings.xml, customXml/*, docProps/thumbnail.jpeg and the
latent-style list in styles.xml, and fixes [Content_Types].xml and the .rels files to match.
Usage: python slim_docx.py in.docx out.docx
"""

import re
import sys
import zipfile

DROP = {"word/stylesWithEffects.xml", "word/webSettings.xml", "docProps/thumbnail.jpeg",
        "customXml/item1.xml", "customXml/_rels/item1.xml.rels", "customXml/itemProps1.xml"}

src, dst = sys.argv[1], sys.argv[2]
zin = zipfile.ZipFile(src)
zout = zipfile.ZipFile(dst, "w", zipfile.ZIP_DEFLATED, compresslevel=9)
for item in zin.infolist():
    if item.filename in DROP:
        continue
    data = zin.read(item.filename)
    if item.filename == "[Content_Types].xml":
        s = data.decode("utf-8")
        for part in DROP:
            s = re.sub(r'<Override PartName="/%s"[^>]*/>' % re.escape(part), "", s)
        s = re.sub(r'<Default Extension="jpeg"[^>]*/>', "", s)
        data = s.encode("utf-8")
    elif item.filename.endswith(".rels"):
        s = data.decode("utf-8")
        s = re.sub(r'<Relationship [^>]*Target="[^"]*(stylesWithEffects|webSettings|thumbnail|customXml)[^"]*"[^>]*/>',
                   "", s)
        data = s.encode("utf-8")
    elif item.filename == "word/styles.xml":
        s = data.decode("utf-8")
        s = re.sub(r"<w:latentStyles.*?</w:latentStyles>", "", s, flags=re.S)
        data = s.encode("utf-8")
    zout.writestr(item.filename, data, compress_type=zipfile.ZIP_DEFLATED, compresslevel=9)
zout.close()

# sanity: every relationship target that remains must exist
z = zipfile.ZipFile(dst)
names = set(z.namelist())
for rel in [n for n in names if n.endswith(".rels")]:
    base = rel.replace("_rels/", "").replace(".rels", "")
    folder = base.rsplit("/", 1)[0] + "/" if "/" in base else ""
    for t, mode in re.findall(r'Target="([^"]+)"(?: TargetMode="(\w+)")?', z.read(rel).decode()):
        if mode == "External":
            continue
        path = t.lstrip("/") if t.startswith("/") else (folder + t if rel != "_rels/.rels" else t)
        assert path in names, f"{rel}: missing target {path}"
print("ok", sum(i.compress_size for i in z.infolist()), "bytes compressed;", len(open(dst, "rb").read()), "file bytes")
