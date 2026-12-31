"""Provider adapters: turn one provider's event and tracking data into Snapshots.

A provider adapter yields probes.Snapshot objects, one per pass, at a chosen
offset before its own event anchor. Every probe in probes.py then runs unchanged,
which is what makes a cross-provider comparison possible at all.

  idsse   the dataset this project is built on (Bassek et al. 2025)
  pff     PFF FC World Cup 2022, IMPLEMENTED BUT NOT RUN HERE: the data are not
          in this environment. The adapter documents the exact input layout it
          expects and reports "dataset not available" rather than producing
          numbers.

Adapters must not invent data. If a required file is missing, raise
DatasetUnavailable; step29 catches it and records that the comparison was not run.
"""

from .base import DatasetUnavailable, ProviderAdapter, get_adapter, list_adapters

__all__ = ["DatasetUnavailable", "ProviderAdapter", "get_adapter", "list_adapters"]
