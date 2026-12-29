"""Assemble the reading copy, resolving citations within their own paper."""
from pathlib import Path
import pymupdf as pdf

parts = [
    ("The Science of Consequence", "prologue.pdf"),
    ("I   What Random Tests Miss", "01-drift/what-random-tests-miss.pdf"),
    ("II   Move the Frame", "02-frame/move-the-frame.pdf"),
    ("III   Keep the State", "03-state/keep-the-state.pdf"),
]
toc, links, texts = [], [], []
book = pdf.open()
for title, name in parts:
    with pdf.open(name) as src:
        base = len(book)
        toc.append([1,title,base+1])
        toc.extend([lvl+1, heading, base+page] for lvl, heading, page in src.get_toc())
        book.insert_pdf(src, links=False)
        for page in src:
            texts.append(page.get_text())
            for link in page.get_links():
                if link["kind"] == pdf.LINK_URI:
                    target = dict(kind=pdf.LINK_URI, uri=link["uri"])
                else:
                    assert 0 <= link["page"] < len(src)
                    target = dict(kind=pdf.LINK_GOTO, page=link["page"]+base,
                                  to=link.get("to",pdf.Point(0,0)))
                target["from"] = link["from"]
                links.append((base + page.number,target))
for page, target in links:
    book[page].insert_link(target)
book.set_toc(toc, collapse=1)
book.set_metadata(dict(title="The Science of Consequence", author="Felix Huber",
                       subject="Three papers on reliable neural computation"))
output = Path("the-science-of-consequence.pdf")
book.save(output, deflate=True)
with pdf.open(output) as check:
    assert check.get_toc() == toc and [page.get_text() for page in check] == texts
    def signature(page, link):
        return page, link["kind"], link.get("page",-1), link.get("uri","")
    assert sorted(signature(i,l) for i,l in links) == sorted(
        signature(p.number,l) for p in check for l in p.get_links())
    print(len(check), "pages,",len(toc),"bookmarks,",len(links),"links verified")
