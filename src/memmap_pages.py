"""Drop the pages of a memory-mapped matrix from this process's working set (Windows).

Why: reading a column block of a row-major memory-mapped matrix touches every
page of the file, so the mapped pages pile up in the working set of the process
(5.4 GB for the training matrix, 7.5 GB for the benchmark matrix). Windows
counts them as in use until it trims them. A ``--final`` run maps both files,
which once took free RAM to 3.6 GB. Releasing the pages after each block moves
them to the standby list: they stay cached and count as available memory.

The values read do not change. On other systems, or for arrays that are not
memory-mapped, :func:`release_pages` does nothing.
"""

from __future__ import annotations

import ctypes
import sys

import numpy as np

if sys.platform == "win32":
    _unlock = ctypes.windll.kernel32.VirtualUnlock
    _unlock.argtypes = [ctypes.c_void_p, ctypes.c_size_t]
    _unlock.restype = ctypes.c_int


def release_pages(X) -> None:
    """Remove the resident pages of memory-mapped ``X`` from the working set.

    VirtualUnlock on pages that are not locked removes them from the working set
    (documented behavior); it then reports ERROR_NOT_LOCKED, which is expected.
    """
    if sys.platform != "win32" or not isinstance(X, np.memmap) or X.nbytes == 0:
        return
    _unlock(X.ctypes.data, X.nbytes)
