"""Where faces are in a finished frame, through Apple Vision."""

from __future__ import annotations

import numpy as np


def find(rgb: np.ndarray) -> list[tuple[float, float, float, float]]:
    """Face boxes as x0, y0, x1, y1 in 0..1 from the top-left."""
    import objc
    import Vision
    from Foundation import NSData

    from .engine import jpeg

    with objc.autorelease_pool():
        raw = jpeg(rgb, 90)
        h = Vision.VNImageRequestHandler.alloc().initWithData_options_(NSData.dataWithBytes_length_(raw, len(raw)), None)
        q = Vision.VNDetectFaceRectanglesRequest.alloc().init()
        ok = h.performRequests_error_([q], None)
        if not (ok[0] if isinstance(ok, tuple) else ok):
            return []
        out = []
        for f in q.results() or []:
            b = f.boundingBox()
            if f.confidence() > 0.5:
                out.append((b.origin.x, 1 - b.origin.y - b.size.height, b.origin.x + b.size.width, 1 - b.origin.y))
        return out
