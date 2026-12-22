"""Regression near warp, block and multi-block reduction boundaries."""
import tempfile
from pathlib import Path

from check_field_probe import check


if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as folder:
        for n in (2, 4, 15, 32, 34, 62, 64, 512, 513, 16384, 16385, 16386, 65537):
            check((1,n,1), True, Path(folder))
