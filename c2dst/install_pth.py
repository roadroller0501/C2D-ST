"""Install / remove the autoload hook (a .pth file in site-packages).

    python -m c2dst.install_pth            # install into the current env
    python -m c2dst.install_pth --remove
"""
import argparse
import os
import sysconfig

NAME = "c2dst_autoload.pth"
LINE = "import c2dst._autoload\n"


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--remove", action="store_true")
    a = p.parse_args(argv)
    path = os.path.join(sysconfig.get_paths()["purelib"], NAME)
    if a.remove:
        if os.path.exists(path):
            os.remove(path)
            print(f"removed {path}")
        else:
            print(f"{path} does not exist; nothing to remove")
        return
    with open(path, "w") as f:
        f.write(LINE)
    print(f"wrote {path}")


if __name__ == "__main__":
    main()
