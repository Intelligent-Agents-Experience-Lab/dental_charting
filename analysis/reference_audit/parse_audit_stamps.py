"""Read the returned reference-audit PDF: one tick stamp per quadrant row (Correct / Wrong / Cannot tell) and free-text
corrections. Page 1 = instructions; page k+1 = case k in form order. Rows: upper right, upper left, lower left, lower right."""
import csv, sys
from collections import defaultdict, OrderedDict, Counter
from pypdf import PdfReader
pdf, form_in, form_out = sys.argv[1:4]
OPT = [(555.5, "correct"), (613.7, "wrong"), (667.5, "cannot tell")]
ROWY = [142.2, 104.7, 67.2, 29.7]          # bottom of the four checkbox rows (PDF coordinates)
rows = list(csv.DictReader(open(form_in, encoding="utf-8")))
vcol = next(c for c in rows[0] if c.startswith("verdict")); ccol = next(c for c in rows[0] if c.startswith("correct numbering"))
cases = OrderedDict()
for r in rows: cases.setdefault(r["case"], []).append(r)
rd = PdfReader(pdf); rep = defaultdict(list); authors = Counter()
for pi, (case, qrows) in enumerate(cases.items(), start=2):
    page = rd.pages[pi - 1]; ticks = defaultdict(list); notes = []
    for a in (page.get("/Annots") or []):
        o = a.get_object(); st = o.get("/Subtype")
        if st == "/Stamp":
            authors[str(o.get("/T"))] += 1
            x0, y0, x1, y1 = [float(v) for v in o["/Rect"]]
            k = min(range(4), key=lambda j: abs(y0 - ROWY[j]))
            if abs(y0 - ROWY[k]) > 18: rep["stamp far from row"].append((case, round(x0), round(y0))); continue
            ticks[k].append(min(OPT, key=lambda t: abs(x0 - t[0]))[1])
        elif st == "/FreeText":
            t = str(o.get("/Contents") or "").strip()
            if t: notes.append((round(float(o["/Rect"][1])), round(float(o["/Rect"][0])), t))
    for k, qr in enumerate(qrows):
        t = ticks.get(k, [])
        qr[vcol] = t[0] if len(set(t)) == 1 else ""
        if len(set(t)) > 1: rep["multiple ticks"].append((case, qr["quadrant"], t))
        if not t: rep["no tick (quadrant without teeth: not applicable)"].append((case, qr["quadrant"]))
    if notes:                                  # free-text corrections are written below the chart: case-level comments
        qrows[0]["comment"] = " | ".join(t for _, _, t in sorted(notes, key=lambda n: n[1]))
w = csv.DictWriter(open(form_out, "w", newline="", encoding="utf-8"), fieldnames=list(rows[0].keys())); w.writeheader(); w.writerows(rows)
print("stamp authors", dict(authors))
for k, v in rep.items(): print(k, len(v), v[:30])
print(Counter(r[vcol] for r in rows))
