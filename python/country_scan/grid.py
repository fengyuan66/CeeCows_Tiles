"""
South Sudan ~10 km × 10 km tile grid with unique tile_id.
Used by the country-scan UI for selection and by the GEE scan to set AOI per tile.
"""
from __future__ import annotations

import json
from pathlib import Path

# South Sudan approximate bounds (decimal degrees)
# Source: typical bounding box 23.15–36.4 E, 3.2–12.7 N
WEST = 23.2
EAST = 36.4
SOUTH = 3.2
NORTH = 12.7

# ~10 km in degrees (1 deg lat ≈ 111.32 km; at ~8°N, 1 deg lon ≈ 110 km)
# 10 / 111.32 ≈ 0.0899; 10 / 110 ≈ 0.0909
DEG_PER_10KM_LAT = 10.0 / 111.32
# Use mean latitude ~8° for lon step: cos(8°) ≈ 0.99
DEG_PER_10KM_LON = 10.0 / (111.32 * 0.99)


def make_tile_id(row: int, col: int) -> str:
    """Unique tile identifier: SS_<row>_<col> (row 0 = south, col 0 = west)."""
    return f"SS_{row}_{col}"


def generate_grid() -> list[dict]:
    """
    Generate list of tile descriptors for South Sudan.
    Each item: {"tile_id": str, "west": float, "south": float, "east": float, "north": float}.
    """
    tiles = []
    row = 0
    south = SOUTH
    while south < NORTH:
        north = min(south + DEG_PER_10KM_LAT, NORTH)
        col = 0
        west = WEST
        while west < EAST:
            east = min(west + DEG_PER_10KM_LON, EAST)
            tiles.append({
                "tile_id": make_tile_id(row, col),
                "west": west,
                "south": south,
                "east": east,
                "north": north,
            })
            west = east
            col += 1
        south = north
        row += 1
    return tiles


def grid_to_geojson(tiles: list[dict] | None = None) -> dict:
    """
    Return a GeoJSON FeatureCollection of tile polygons for the minimap.
    Each feature has properties: tile_id, row, col.
    """
    if tiles is None:
        tiles = generate_grid()
    features = []
    for t in tiles:
        # GeoJSON: [lon, lat]; exterior ring closed (first = last)
        coords = [
            [t["west"], t["south"]],
            [t["east"], t["south"]],
            [t["east"], t["north"]],
            [t["west"], t["north"]],
            [t["west"], t["south"]],
        ]
        parts = t["tile_id"].split("_")
        row = int(parts[1]) if len(parts) > 2 else 0
        col = int(parts[2]) if len(parts) > 2 else 0
        features.append({
            "type": "Feature",
            "geometry": {"type": "Polygon", "coordinates": [coords]},
            "properties": {"tile_id": t["tile_id"], "row": row, "col": col},
        })
    return {"type": "FeatureCollection", "features": features}


def get_tile_by_id(tile_id: str) -> dict | None:
    """Return the tile descriptor for a given tile_id, or None."""
    for t in generate_grid():
        if t["tile_id"] == tile_id:
            return t
    return None
