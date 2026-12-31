"""The Phase 3 manifest must keep the outer test match out of every fitted step."""
import hashlib, json, os
import pandas as pd
import p2core as K
J = json.load(open(f"{K.ROOT}/phase_03_training_manifest.json", encoding="utf-8")); sha = lambda f: hashlib.sha256(open(f, "rb").read()).hexdigest()


def test_folds_are_separate():
    assert [f["test_match"] for f in J["outer_folds"]] == K.MATCHES
    for f in J["outer_folds"]:
        tr = f["training_matches"]; assert len({f["test_match"], f["early_stopping_match"], *tr}) == 7 and len(tr) == 5 and f["pretraining_matches"] == f["standardisation_fitted_on"] == tr and f == json.load(open(f"{K.CONF}/phase_03_fold_{f['fold']}.json", encoding="utf-8"))


def test_selected_offsets_match_the_frozen_file():
    s = pd.read_csv(f"{K.RES}/selections_frozen.csv"); s = s[(s.level == "outer") & (s.tolerance_pp == 0)]; assert len(s) == 7 and s.selected_frames.isna().all() and all(f["independently_selected_offset"] is None for f in J["outer_folds"])


def test_files_and_checksums():
    assert J["protocol"]["sha256"] == sha(f"{K.ROOT}/phase_02_protocol.json") and J["eligible_passes"]["sha256"] == sha(f"{K.CONF}/phase_03_eligible_passes.csv") and J["checksums"]["selections"] == sha(f"{K.RES}/selections_frozen.csv")
    for t in J["preprocessing"]["tensors"].values():
        for n, h in t["files_sha256"].items(): assert sha(os.path.join(os.path.dirname(os.path.dirname(K.ROOT)), t["folder"], n)) == h


def test_eligible_ids_and_no_weights():
    e = pd.read_csv(f"{K.CONF}/phase_03_eligible_passes.csv"); assert e.pass_id.is_unique and e.eligible_all_primary.sum() == 4226 == J["eligible_passes"]["counts"]["all_primary"] and sum(f["passes"]["test"] for f in J["outer_folds"]) == 4226
    assert all(f["fitted_weights"] is None for f in J["outer_folds"]) and J["preprocessing"]["primary"].startswith("causal9")
