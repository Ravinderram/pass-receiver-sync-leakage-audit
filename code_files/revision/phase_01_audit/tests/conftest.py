import os
import sys
sys.dont_write_bytecode = True
sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "code"))
import pytest                                        # noqa: E402
import preprocessing as PP                           # noqa: E402

MATCHES = ["J03WN1", "J03WPY"]                       # one test match, one fit match


@pytest.fixture(scope="session", params=MATCHES)
def match(request):
    m = request.param
    raw = PP.load_raw(m); raw.pop("_match")
    return m, raw, PP.load_passes(m)


@pytest.fixture(scope="session")
def slices(match):
    m, raw, p = match
    use = PP.np.load(f"{PP.C.WORK}/dataset_{m}.npz", allow_pickle=True)["pass_row"]
    pick = PP.np.random.default_rng(3).choice(use, 12, replace=False)
    return [PP.PassSlice(raw, p.loc[i]) for i in pick]
