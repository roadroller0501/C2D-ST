"""c2dst._autoload (the .pth hook) in a fresh Python: the C2D-ST classes are in ESPnet's
choices as soon as espnet2.tasks.spk is imported.  Needs ESPnet."""
import importlib.util
import os
import subprocess
import sys

import pytest

pytestmark = pytest.mark.skipif(importlib.util.find_spec("espnet2") is None, reason="needs ESPnet")
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

NAMES = {"frontend": "melspec_torch_fix", "encoder": "redimnat1_encoder",
         "pooling": "chn_attn_stat_legacy", "loss": "sphereface2", "preprocessor": "spkfull"}
PRINT = f"""
import espnet2.tasks.spk as spk
from espnet2.tasks import abs_task
found = [k for k, n in {NAMES!r}.items() if n in getattr(spk, k + "_choices").classes]
if "cosineannealingwarmuprestartsfix" in abs_task.scheduler_classes:
    found.append("scheduler")
print("found:", *found)
"""
ALL = " ".join(["found:", *NAMES, "scheduler"])


def _python(code, **env):
    base = {k: v for k, v in os.environ.items() if k != "C2DST_AUTOLOAD"}
    path = os.pathsep.join(p for p in (ROOT, base.get("PYTHONPATH")) if p)
    r = subprocess.run([sys.executable, "-c", code + PRINT], capture_output=True, text=True,
                       env=dict(base, PYTHONPATH=path, **env), timeout=300)
    assert r.returncode == 0, r.stderr
    return r.stdout.splitlines()[-1], r.stderr


def test_import_registers():
    found, err = _python("import c2dst._autoload")
    assert found == ALL and "registration failed" not in err


def test_import_after_espnet_registers():
    assert _python("import espnet2.tasks.spk, c2dst._autoload")[0] == ALL


def test_switched_off():
    assert _python("import c2dst._autoload", C2DST_AUTOLOAD="0")[0] == "found:"


def test_failing_registration_does_not_break_the_import():
    found, err = _python("""
import c2dst._autoload, c2dst.espnet
def register():
    raise RuntimeError("boom")
c2dst.espnet.register = register
""")
    assert found == "found:"
    assert "[c2dst] ESPnet registration failed: RuntimeError('boom')" in err


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-q"]))
