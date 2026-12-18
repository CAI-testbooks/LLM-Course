# Adapted from the supplied 知医 project, app/ranking.py. See SOURCES.md.
import numpy as np


def fuse(sparse, dense):
    """Normalize scores within the retrieval pool before weighted fusion."""
    def scale(x):
        return (x - np.min(x)) / max(float(np.ptp(x)), 1e-8)
    return 0.40 * scale(sparse) + 0.60 * scale(dense)
