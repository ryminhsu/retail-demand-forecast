"""Build a small GeoJSON of the lower 48 US states for the dashboard map.

Source: Natural Earth 1:110m admin-1 boundaries (public domain). Alaska and Hawaii are
dropped; coordinates are rounded to 0.05 degrees.
"""
import json

from common import RAW, ROOT


def simplify(ring):
    pts = []
    for x, y in ring:
        q = [round(round(x / 0.05) * 0.05, 2), round(round(y / 0.05) * 0.05, 2)]
        if not pts or q != pts[-1]:
            pts.append(q)
    if pts[0] != pts[-1]:
        pts.append(pts[0])
    return pts if len(pts) >= 4 else None


src = json.load(open(RAW / "ne110_states.geojson"))
features = []
for f in src["features"]:
    code = f["properties"]["postal"]
    if code in ("AK", "HI"):
        continue
    g = f["geometry"]
    polys = g["coordinates"] if g["type"] == "MultiPolygon" else [g["coordinates"]]
    out = []
    for poly in polys:
        rings = [r for r in (simplify(r) for r in poly) if r]
        if rings:
            out.append(rings)
    features.append({"type": "Feature", "properties": {"name": code},
                     "geometry": {"type": "MultiPolygon", "coordinates": out}})

dst = ROOT / "web/us_states.geojson"
json.dump({"type": "FeatureCollection", "features": features}, open(dst, "w"), separators=(",", ":"))
print(dst, dst.stat().st_size // 1024, "KB", len(features), "states")
