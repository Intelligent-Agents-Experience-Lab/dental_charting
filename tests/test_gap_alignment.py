import itertools
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from opg_radchart.models.anatomy_decoder import gap_alignment as ga  # noqa: E402


def random_jaw(m, seed, jaw=0):
    g = torch.Generator().manual_seed(seed)
    r = lambda *s: torch.randn(*s, generator=g, dtype=torch.float64)
    return {"jaw": jaw, "slots": list(range(16 * jaw, 16 * jaw + 16)), "tokens": list(range(m)),
            "ptr": r(m, 16), "fdi": r(m, 16), "occ_present": r(16), "absent": r(16), "space": r(m, m)}


def all_alignments(m):
    for k in range(m + 1):
        for teeth in itertools.combinations(range(m), k):
            for positions in itertools.combinations(range(16), k):
                yield dict(zip(teeth, positions))


def test_forward_and_viterbi_equal_brute_force():
    P = ga.init_params(w_gap=0.4, w_end=-0.2)
    for m, seed, jaw in ((0, 0, 0), (1, 1, 1), (3, 2, 0)):
        J = random_jaw(m, seed, jaw)
        scores = torch.tensor([float(ga.gold_score(J, P, a)) for a in all_alignments(m)], dtype=torch.float64)
        logz, _ = ga._lattice(J, P)
        best, _ = ga._lattice(J, P, semiring="max")
        assert torch.isclose(logz, torch.logsumexp(scores, 0), atol=1e-6)
        assert torch.isclose(best, scores.max(), atol=1e-9)


def test_marginals_equal_brute_force():
    P = ga.init_params(w_gap=0.4)
    J = random_jaw(3, 7)
    aligns = list(all_alignments(3))
    scores = torch.tensor([float(ga.gold_score(J, P, a)) for a in aligns], dtype=torch.float64)
    w = (scores - torch.logsumexp(scores, 0)).exp()
    brute = torch.zeros(3, 16, dtype=torch.float64)
    for a, p in zip(aligns, w):
        for i, pos in a.items():
            brute[i, pos] += p
    off = torch.zeros(3, 16, dtype=torch.float64, requires_grad=True)
    logz, _ = ga._lattice(J, P, offset=off)
    (g,) = torch.autograd.grad(logz, off)
    assert torch.allclose(g, brute, atol=1e-7)


def test_batched_nll_equals_loop():
    P = ga.init_params(w_gap=0.3)
    prepared = []
    for seed, m in ((3, 4), (4, 2), (5, 5)):
        J = random_jaw(m, seed, jaw=seed % 2)
        a = {i: 2 * i + 1 for i in range(m)}                       # a monotone reference
        prepared.append((J, a))
    loop = ga.nll_prepared(prepared, P)
    batch = ga.nll_batch(ga.prepare_batch(prepared), P)
    assert torch.isclose(loop, batch, atol=1e-8)


def test_decoded_chart_is_ordered_and_one_to_one():
    m = 6
    J = random_jaw(m, 11)
    P = ga.init_params(w_gap=0.4)
    _, (best, back, mm) = ga._lattice(J, P, semiring="max")
    matched = {}
    if best < mm * 16:
        i, p = divmod(best, 16)
        while True:
            matched[i] = p
            k = int(back[i][p])
            if k == 0:
                break
            i, p = divmod(k - 1, 16)
    pairs = sorted(matched.items())
    assert all(b[1] > a[1] for a, b in zip(pairs, pairs[1:]))    # order preserved
    assert len({p for _, p in pairs}) == len(pairs)                 # one tooth per position
