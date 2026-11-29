"""Setup helper (Colab or any other GPU host): restart the kernel once after pip changed numpy/pandas (see requirements.txt)."""

from __future__ import annotations

import os
import sys
from importlib.metadata import version


def ensure_versions_or_restart(pins: dict) -> None:
    """Called only for full runs (Colab or CONTRASTLORA_ROOT set). If a pinned package ({"numpy": "2.5.5", "pandas": "3.0.6"}) is already
    imported in this kernel at a different version than pip just installed, print a message and kill
    the kernel (Colab and Jupyter restart it; the replication notebook's pattern). Then re-run the
    notebook from the top.
    Never imports numpy/pandas itself: Colab preloads numpy 2.x, and importing more of it after pip
    swapped the files mixes the two versions ("numpy.dtype size changed")."""
    on_disk = {k: version(k) for k in pins}
    bad = {k: v for k, v in on_disk.items() if v != pins[k]}
    assert not bad, f"pip did not install the pins {bad} (installed) vs {pins}; read the pip output above"
    stale = {k: sys.modules[k].__version__ for k in pins
             if k in sys.modules and sys.modules[k].__version__ != pins[k]}
    if stale:
        print("=" * 70 + f"\nVersion change {stale} (loaded) -> {pins} (installed).\n"
              "The runtime restarts now. When it reconnects: Runtime -> Run all AGAIN (once per fresh VM).\n"
              + "=" * 70, flush=True)
        os.kill(os.getpid(), 9)
