"""verify/architecture_checks.py - the model is what the paper says it is.

Fails (exit 1) unless all of these hold:
  * input (batch, 13, 23, 11) gives output (batch, 10)
  * parameter count equals config.EXPECTED_PARAMS (35,909 for the canonical model)
  * a padded teammate slot gets logit about -1e9 and probability 0
  * shuffling teammates permutes the outputs and changes nothing else
  * edge attention ON: changing the edge MLP weights changes the output
  * edge attention OFF: changing the edge MLP weights changes nothing
  * a padded (absent) ball token cannot influence teammate logits

Run:  python verify/architecture_checks.py
"""

import sys

import vutil  # noqa: F401
import torch

import config as C
from step8_model import PassReceiverNet, count_params

results = []


def check(name, ok, detail=""):
    results.append((name, bool(ok)))
    print(f"  [{'PASS' if ok else 'FAIL'}] {name}{('   ' + detail) if detail else ''}")


def batch(b=4):
    x = torch.randn(b, C.N_STEPS, C.N_OBJECTS, C.N_FEATURES)
    x[:, :, :, C.IDX_PRESENT] = 1.0
    return x


if __name__ == "__main__":
    vutil.banner("Architecture checks")
    torch.manual_seed(0)
    m = PassReceiverNet(edge_attention=True).eval()
    x = batch()

    with torch.no_grad():
        out = m(x)
    check("input shape (batch, 13, 23, 11)",
          tuple(x.shape[1:]) == (13, 23, 11) == (C.N_STEPS, C.N_OBJECTS, C.N_FEATURES),
          str(tuple(x.shape)))
    check("output shape (batch, 10)", tuple(out.shape) == (4, C.N_TEAMMATES),
          str(tuple(out.shape)))
    n = count_params(m)
    check(f"parameter count == {C.EXPECTED_PARAMS}", n == C.EXPECTED_PARAMS, f"{n:,}")

    x2 = x.clone()
    x2[2, :, 5, C.IDX_PRESENT] = 0.0            # teammate index 4 absent
    with torch.no_grad():
        o2 = m(x2)
    p2 = torch.softmax(o2, dim=1)
    check("masked teammate logit about -1e9", abs(o2[2, 4].item() + 1e9) < 1e3,
          f"{o2[2, 4].item():.3e}")
    check("masked teammate probability 0", p2[2, 4].item() < 1e-12)

    perm = torch.randperm(C.N_TEAMMATES)
    x3 = x.clone()
    x3[:, :, 1:1 + C.N_TEAMMATES] = x[:, :, 1:1 + C.N_TEAMMATES][:, :, perm]
    with torch.no_grad():
        diff = (m(x)[:, perm] - m(x3)).abs().max().item()
    check("teammate permutation equivariance", diff < 1e-4, f"max diff {diff:.2e}")

    with torch.no_grad():
        base = m(x)
        for p in m.edge.parameters():
            p.add_(torch.randn_like(p))
        changed = (m(x) - base).abs().max().item()
    check("edge attention ON uses the edge MLP", changed > 1e-4, f"diff {changed:.2e}")

    m_off = PassReceiverNet(edge_attention=False).eval()
    check("edge attention OFF has the same parameter count",
          count_params(m_off) == n, f"{count_params(m_off):,}")
    with torch.no_grad():
        base = m_off(x)
        for p in m_off.edge.parameters():
            p.add_(torch.randn_like(p))
        unchanged = (m_off(x) - base).abs().max().item()
    check("edge attention OFF ignores the edge MLP", unchanged < 1e-6,
          f"diff {unchanged:.2e}")

    x4 = x.clone()
    x4[:, :, C.N_OBJECTS - 1, :] = 0.0          # ball token removed
    x5 = x4.clone()
    x5[:, :, C.N_OBJECTS - 1, :4] = torch.randn(4, C.N_STEPS, 4) * 5
    with torch.no_grad():
        d = (m_off(x4) - m_off(x5)).abs().max().item()
    check("absent ball token cannot influence logits (edge off)", d < 1e-4,
          f"diff {d:.2e}")
    m.edge_attention = True
    with torch.no_grad():
        d_on = (m(x4) - m(x5)).abs().max().item()
    check("absent ball token cannot influence logits (edge on)", d_on < 1e-3,
          f"diff {d_on:.2e}")

    failed = [r for r in results if not r[1]]
    print(f"\n{len(results) - len(failed)} of {len(results)} checks passed")
    sys.exit(1 if failed else 0)
