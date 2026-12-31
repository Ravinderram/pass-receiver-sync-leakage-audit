"""The provider interface every adapter implements."""

import abc


class DatasetUnavailable(RuntimeError):
    """Raised when a provider's data are not present. Never substitute numbers."""


class ProviderAdapter(abc.ABC):
    """Turn a provider's files into probes.Snapshot objects.

    Contract
      name            short identifier used in output files
      describe()      one paragraph: what data, what anchor, what units
      expected_input()what files must exist and in what layout
      available()     True only if those files are actually present
      matches()       identifiers that can be loaded
      snapshot(match_id, lead_s)
                      a probes.Snapshot for every usable pass of that match, at
                      the frame lead_s seconds before the provider's own event
                      anchor. Coordinates in metres, velocities in m/s, the
                      attacking direction normalised to +x, teammates ordered
                      arbitrarily but consistently with Snapshot.y.
    """

    name = "base"

    @abc.abstractmethod
    def describe(self):
        ...

    @abc.abstractmethod
    def expected_input(self):
        ...

    @abc.abstractmethod
    def available(self):
        ...

    @abc.abstractmethod
    def matches(self):
        ...

    @abc.abstractmethod
    def snapshot(self, match_id, lead_s):
        ...


def list_adapters():
    from .idsse import IdsseAdapter
    from .pff import PffAdapter
    return {a.name: a for a in (IdsseAdapter, PffAdapter)}


def get_adapter(name, **kw):
    adapters = list_adapters()
    if name not in adapters:
        raise SystemExit(f"unknown provider {name!r}; have {sorted(adapters)}")
    return adapters[name](**kw)
