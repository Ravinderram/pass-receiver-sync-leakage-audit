"""verify/data_provenance.py - is the data in work/ the real dataset?

This is the gate that stops a synthetic or fixture run from being mistaken for a
real one. It checks the parsed matches in work/ against two independent
references that no fixture reproduces by accident.

Per match, against config.EXPECTED_FRAMES (Table 1 of the dataset paper):

  frames      total tracking frames must match exactly
  framerate   must be config.FRAMERATE (25 Hz)
  squads      both teamsheets must carry real DFL position codes (TW, IV, ...)
  events      the feed must contain the event identifiers the pipeline relies on

Across all seven matches, against reference/idsse_reference_counts.json, which
holds the authors' OWN executed output from data_summary.ipynb in the official
companion repository (github.com/spoho-datascience/idsse-data):

  1,002,644   total position frames
  11,137      total event rows (both teams, both halves, Delete included)
  5,241       Play_Pass, and 140 Play_Cross, i.e. 5,381 open-play passes
  207         unique player ids, across 10 teams

The aggregate check runs only when every configured match is parsed, since the
reference covers the full dataset.

Exit codes
  0  every configured match is present and matches the published values: REAL
  1  at least one match is missing, or present but inconsistent with the paper

In quick mode (PRX_QUICK=1) a mismatch is reported as a warning instead, because
quick mode exists precisely to run on the fixture. Nothing produced in quick mode
may be reported.

Run:  python verify/data_provenance.py
Out:  work/data_provenance.json
"""

import os
import sys

import vutil

import config as C
import provenance as P
from common import load_match

REAL_POSITION_CODES = {"TW", "IV", "LV", "RV", "DMI", "ZM", "OLM", "ORM", "STZ",
                       "LA", "RA", "HS", "MZ", "SPI", "LM", "RM", "ZO"}

REFERENCE = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                         "reference", "idsse_reference_counts.json")


def census(mids):
    """Dataset-wide counts, computed from the parsed matches."""
    from collections import Counter
    eid = Counter()
    frames, players, teams = 0, set(), set()
    for mid in mids:
        m = load_match(mid)
        frames += sum(len(m["xy"][h]["Home"]) for h in m["xy"])
        for half in m["events"]:
            for team in m["events"][half]:
                ev = m["events"][half][team].events
                if "eID" in ev.columns:
                    eid.update(str(v) for v in ev["eID"].dropna())
        for side in m["teamsheets"]:
            sheet = m["teamsheets"][side].teamsheet
            if "pID" in sheet.columns:
                players |= {str(v) for v in sheet["pID"].dropna()}
            if "team" in sheet.columns:
                teams |= {str(v) for v in sheet["team"].dropna()}
    return {"total_position_frames": frames, "total_event_rows": int(sum(eid.values())),
            "unique_player_ids": len(players), "unique_teams": len(teams),
            "event_id_counts": dict(eid)}


def check_census(mids):
    """Compare the parsed dataset with the authors' own published census."""
    ref = P.read_json(REFERENCE)
    if ref is None:
        return {"ran": False, "note": f"{REFERENCE} missing"}, ["reference file missing"]
    got = census(mids)
    problems, rows = [], []
    for key in ("total_position_frames", "total_event_rows", "unique_player_ids",
                "unique_teams"):
        ok = got[key] == ref[key]
        rows.append({"quantity": key, "measured": got[key], "reference": ref[key],
                     "match": ok})
        if not ok:
            problems.append(f"{key}: {got[key]} != {ref[key]} published by the authors")
    for eid in ("Play_Pass", "Play_Cross", "Delete"):
        measured = got["event_id_counts"].get(eid, 0)
        expected = ref["event_id_counts"][eid]
        ok = measured == expected
        rows.append({"quantity": f"eID {eid}", "measured": measured,
                     "reference": expected, "match": ok})
        if not ok:
            problems.append(f"{eid}: {measured} != {expected} published by the authors")
    return {"ran": True, "source": ref["_source"], "checks": rows,
            "measured": got}, problems


def check_match(mid):
    row = {"match": mid, "cached": False, "frames": None,
           "expected_frames": int(C.EXPECTED_FRAMES[mid]), "framerate": None,
           "position_codes": [], "event_ids": 0, "problems": []}
    cache = f"{C.WORK}/{mid}_parsed.pkl"
    if not os.path.isfile(cache):
        row["problems"].append("not parsed: run step1_load.py / reproduce_all --with-data")
        return row
    row["cached"] = True
    m = load_match(mid)

    total = sum(len(m["xy"][h]["Home"]) for h in m["xy"])
    row["frames"] = int(total)
    if total != row["expected_frames"]:
        row["problems"].append(
            f"frame count {total} != {row['expected_frames']} published in the "
            "dataset paper: this is NOT the real match")

    rates = {float(m["xy"][h][t].framerate) for h in m["xy"] for t in m["xy"][h]}
    row["framerate"] = sorted(rates)
    if rates != {float(C.FRAMERATE)}:
        row["problems"].append(f"framerate {sorted(rates)} != {C.FRAMERATE}")

    codes = set()
    for side in m["teamsheets"]:
        sheet = m["teamsheets"][side].teamsheet
        if "position" in sheet.columns:
            codes |= {str(v) for v in sheet["position"].dropna().unique()}
    row["position_codes"] = sorted(codes)
    if not (codes & REAL_POSITION_CODES):
        row["problems"].append("teamsheets carry no recognised DFL position codes")

    ids = set()
    for half in m["events"]:
        for team in m["events"][half]:
            ev = m["events"][half][team].events
            if "eID" in ev.columns:
                ids |= {str(v) for v in ev["eID"].dropna().unique()}
    row["event_ids"] = len(ids)
    missing = [e for e in C.OPEN_PLAY_EIDS if e not in ids]
    if missing:
        row["problems"].append(f"event feed is missing {missing}")
    return row


if __name__ == "__main__":
    vutil.banner("Data provenance - real dataset, or fixture?")
    import netguard
    netguard.arm()
    netguard.banner()
    print(f"data source: {P.data_source()}   local fingerprint: "
          f"{P.local_fingerprint()}\n")
    rows = [check_match(mid) for mid in C.MATCHES]
    for r in rows:
        state = "ok" if not r["problems"] else "PROBLEM"
        print(f"  {r['match']}  frames {r['frames']} / {r['expected_frames']}"
              f"   positions {len(r['position_codes'])}   event ids {r['event_ids']}"
              f"   {state}")
        for p in r["problems"]:
            print(f"      - {p}")

    bad = [r for r in rows if r["problems"]]

    cen, cen_problems = {"ran": False, "note": "not every match is parsed"}, []
    if all(r["cached"] for r in rows):
        print("\nagainst the authors' own census (reference/idsse_reference_counts.json):")
        cen, cen_problems = check_census(list(C.MATCHES))
        for c in cen.get("checks", []):
            print(f"  {c['quantity']:28s} {c['measured']:>9} vs {c['reference']:>9}"
                  f"   {'ok' if c['match'] else 'MISMATCH'}")
        for p in cen_problems:
            print(f"      - {p}")
    else:
        print("\nskipping the dataset-wide census: not every match is parsed")

    verdict = "REAL" if not bad and not cen_problems else "FIXTURE_OR_INCOMPLETE"
    P.write_json(f"{C.WORK}/data_provenance.json", P.base_metadata(
        "data_provenance", P.canonical_run_id(), verdict=verdict, matches=rows,
        census=cen, census_problems=cen_problems,
        data_source_checked=P.data_source(),
        local_fingerprint=P.local_fingerprint(),
        source="figshare doi 10.6084/m9.figshare.28196177 via "
               "floodlight.io.datasets.IDSSEDataset",
        reference="reference/idsse_reference_counts.json, from the authors' "
                  "executed data_summary.ipynb"))
    print(f"\nverdict: {verdict}")
    print(f"Saved -> {C.WORK}/data_provenance.json")

    if bad or cen_problems:
        if C.QUICK_MODE:
            print("\nQUICK MODE: continuing on non-real data. Nothing produced by "
                  "this run may be reported.")
            sys.exit(0)
        print("\nThe data in work/ is not the published dataset. Download it with")
        print("  python step1_load.py <match_id>      (floodlight fetches figshare)")
        print("and rerun. Do not report numbers from anything else.")
        sys.exit(1)
    print("\nEvery configured match matches the published frame counts, framerate,")
    print("position codes and event identifiers, and the dataset-wide totals match")
    print("the authors' own census. This is the real dataset.")
