"""Register the c2dst classes into ESPnet as soon as ESPnet's speaker task
is imported, in every process (also the ones ESPnet spawns for multi-GPU
training), so unmodified recipes (spk.sh -> python -m espnet2.bin.spk_train)
can use the custom models.

Installed as ``c2dst_autoload.pth`` (see ``python -m c2dst.install_pth``).
Disable with C2DST_AUTOLOAD=0.
"""
import importlib.abc
import os
import sys

_TARGET = "espnet2.tasks.spk"


class _Finder(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path, target=None):
        if fullname != _TARGET:
            return None
        for finder in sys.meta_path:
            if finder is self:
                continue
            spec = getattr(finder, "find_spec", lambda *a: None)(fullname, path, target)
            if spec is not None and spec.loader is not None:
                break
        else:
            return None
        loader = spec.loader
        orig_exec = loader.exec_module

        def exec_module(module):
            orig_exec(module)
            try:
                from c2dst.espnet import register

                register()
            except Exception as e:  # never break plain ESPnet
                print(f"[c2dst] ESPnet registration failed: {e!r}", file=sys.stderr)

        loader.exec_module = exec_module
        return spec


def install():
    if os.environ.get("C2DST_AUTOLOAD", "1") == "0":
        return
    if _TARGET in sys.modules:  # already imported: register now
        from c2dst.espnet import register

        register()
        return
    if not any(isinstance(f, _Finder) for f in sys.meta_path):
        sys.meta_path.insert(0, _Finder())


install()
