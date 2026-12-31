"""The IDSSE adapter: the dataset this project is built on."""

import os

import config as C
import probes as PR
from .base import DatasetUnavailable, ProviderAdapter


class IdsseAdapter(ProviderAdapter):
    name = "idsse"

    def describe(self):
        return ("Bassek, Rein, Weber & Memmert (2025), seven Bundesliga matches, "
                "DFL event log plus 25 Hz tracking, CC-BY 4.0. Events are "
                "synchronised to tracking by step3_sync.py; the anchor is the "
                "frame that synchroniser emits, which is an estimate of the pass "
                "moment and not a ground-truth contact time.")

    def expected_input(self):
        return ["work/passes_synced.csv (step3)",
                "work/clean_<match>.npz (step4)",
                "work/dataset_<match>.npz at the canonical lead (step5)"]

    def available(self):
        return all(os.path.isfile(f"{C.WORK}/clean_{m}.npz") for m in C.MATCHES) \
            and os.path.isfile(f"{C.WORK}/passes_synced.csv")

    def matches(self):
        return list(C.MATCHES)

    def snapshot(self, match_id, lead_s):
        if not self.available():
            raise DatasetUnavailable("IDSSE arrays missing: run steps 1-5")
        import experiment as E
        sp = E.load_split([match_id], lead_s)
        return PR.snapshot_from_samples(sp["X"], sp["y"], t=-1)
