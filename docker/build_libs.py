"""Generate and compile the Caspar library defined in one of the authors' example scripts.

Usage: build_libs.py <example.py> <out_dir> <cuda_architectures>
"""

import runpy
import sys
import types
from pathlib import Path


def main() -> None:
    example, out, arch = sys.argv[1], Path(sys.argv[2]), sys.argv[3]
    # kernel_example imports torch at module level but uses it only in its main block.
    sys.modules.setdefault("torch", types.ModuleType("torch"))
    # Run by path: importing the script through its package would use epsilon before it is set.
    caslib = runpy.run_path(example, run_name="caspar_example")["caslib"]
    caslib.generate(out)
    caslib.compile(out, cuda_arch=arch, jobs=2)


if __name__ == "__main__":
    main()
