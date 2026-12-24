from .base import GPUProvider, InstanceInfo
from .ssh import StaticSSHProvider
from .vast import VastProvider

PROVIDERS: dict[str, type[GPUProvider]] = {
    "vast": VastProvider,
    "ssh": StaticSSHProvider,
}


def make_provider(ptype: str, options: dict) -> GPUProvider:
    try:
        cls = PROVIDERS[ptype]
    except KeyError:
        raise ValueError(f"provider sconosciuto: {ptype!r} (disponibili: {', '.join(PROVIDERS)})")
    return cls(**options)


__all__ = ["GPUProvider", "InstanceInfo", "make_provider", "PROVIDERS"]
