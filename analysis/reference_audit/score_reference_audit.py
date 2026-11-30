"""Score the blinded reference audit: inter-reviewer agreement and reference-error rates."""
import csv, sys
from collections import defaultdict
from pathlib import Path
from scipy.stats import beta

HERE = Path(__file__).resolve().parent
KEY = HERE / "key_DO_NOT_SEND" / "reference_audit_key.csv"


def norm(v):
    v = (v or "").strip().lower()
    return {"c": "correct", "w": "wrong", "?": "cannot tell"}.get(v, v)


def load(path):
    out = {}
    with open(path, newline="", encoding="utf-8-sig") as f:
        for r in csv.DictReader(f):
            out[(r["case"].zfill(3), r["quadrant"])] = norm(r[[k for k in r if k.startswith("verdict")][0]])
    return out


def cp(k, n):
    lo = beta.ppf(0.025, k, n - k + 1) if k else 0.0
    hi = beta.ppf(0.975, k + 1, n - k) if k < n else 1.0
    return lo, hi


def kappa(a, b):
    keys = [k for k in a if a[k] and b.get(k)]
    cats = sorted({a[k] for k in keys} | {b[k] for k in keys})
    n = len(keys)
    po = sum(a[k] == b[k] for k in keys) / n
    pe = sum((sum(a[k] == c for k in keys) / n) * (sum(b[k] == c for k in keys) / n) for c in cats)
    return n, po, (po - pe) / (1 - pe) if pe < 1 else float("nan")


key = {}
with open(KEY, newline="", encoding="utf-8") as f:
    for r in csv.DictReader(f):
        key[r["case"].zfill(3)] = "duplicate" if r["duplicate_numbers"].strip() else "control"

forms = [load(p) for p in sys.argv[1:]]
if len(forms) >= 2:
    n, po, k = kappa(forms[0], forms[1])
    print(f"quadrant agreement reviewer1 vs reviewer2: n={n}, observed {po:.3f}, kappa {k:.3f}")
final = forms[2] if len(forms) >= 3 else forms[0]
label = "consensus" if len(forms) >= 3 else "reviewer1 (no consensus file given)"
img = defaultdict(set)
for (case, q), v in final.items():
    img[case].add(v)
print(f"\nreference-error rate per radiograph ({label}):")
for grp in ("duplicate", "control"):
    cases = [c for c in img if key.get(c) == grp and img[c] - {""}]
    k = sum("wrong" in img[c] for c in cases)
    unclear = sum("cannot tell" in img[c] and "wrong" not in img[c] for c in cases)
    if cases:
        lo, hi = cp(k, len(cases))
        print(f"  {grp:9s}: {k}/{len(cases)} with >=1 wrong quadrant = {k/len(cases):.3f} "
              f"[{lo:.3f}, {hi:.3f}]; {unclear} only 'cannot tell'")
