#!/usr/bin/env python3
"""Shared fixtures for the pixel-baseline test suites: the synthetic-piece
builder (bright disc on a background, optional dark holes and bars) and the
manifest-row stand-in, parameterized by each suite's geometry. Test stand-ins
only — no assertions here."""
import numpy as np
import pandas as pd


def piece_fixtures(size, crop, bbox):
    """The (manifest_row, piece_image) stand-ins for one geometry: `crop` is
    the (crop_x, crop_y, crop_w) rect, `bbox` the default (bbox_x, bbox_y,
    bbox_d) full-frame tuple — the piece is a bright (220) disc of radius
    bbox_d / 2 at the crop-coordinate center on a gray 180 background, plus
    dark (40) features (holes as (radius, x, y) discs, bars as
    (x0, x1, y0, y1) boxes, all in crop coordinates)."""
    crop_x, crop_y, crop_w = crop
    bx, by, bd = bbox
    cx = bx + bd / 2 - crop_x          # piece center in crop coords
    cy = by + bd / 2 - crop_y
    r = bd / 2

    def manifest_row(bbox=bbox):
        x, y, d = bbox
        return pd.Series({"bbox_x": x, "bbox_y": y, "bbox_d": d,
                          "crop_x": crop_x, "crop_y": crop_y, "crop_w": crop_w})

    def piece_image(holes=(), bars=()):
        yy, xx = np.mgrid[0:size, 0:size]
        img = np.full((size, size), 180, np.uint8)
        img[np.hypot(xx - cx, yy - cy) <= r] = 220
        for hr, hx, hy in holes:
            img[np.hypot(xx - hx, yy - hy) <= hr] = 40
        for x0, x1, y0, y1 in bars:
            img[y0:y1, x0:x1] = 40
        return img

    return manifest_row, piece_image
