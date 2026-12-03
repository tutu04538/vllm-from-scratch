"""Run a benchmark script while making the upstream Python package unavailable."""

import importlib.abc
import runpy
import sys
from pathlib import Path


class NoUpstream(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        if fullname.split(".", 1)[0] == "vllm":
            raise ModuleNotFoundError(
                f"independent block validation blocked {fullname}", name=fullname
            )


def assert_isolated():
    modules = [m for m in sys.modules if m.split(".", 1)[0] == "vllm"]
    maps = Path("/proc/self/maps").read_text().splitlines()
    upstream_libs = [m for m in maps if "/vllm/" in m and ".so" in m]
    if modules or upstream_libs:
        raise RuntimeError((modules, upstream_libs))


if __name__ == "__main__":
    sys.meta_path.insert(0, NoUpstream())
    sys.argv.pop(0)
    runpy.run_path(sys.argv[0], run_name="__main__")
    assert_isolated()
