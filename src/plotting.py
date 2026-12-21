"""Shared plotting helpers (consistent style + world basemap)."""
from __future__ import annotations

import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import seaborn as sns  # noqa: E402
from matplotlib.collections import PolyCollection  # noqa: E402

from . import config as C  # noqa: E402

sns.set_theme(style="whitegrid", context="notebook")
CONTINENT_ORDER = ["Africa", "Asia", "Europe", "North America", "South America", "Oceania"]
CONTINENT_PALETTE = dict(zip(CONTINENT_ORDER, sns.color_palette("Set2", 6)))


def save(fig, name: str) -> str:
    C.FIG_DIR.mkdir(parents=True, exist_ok=True)
    path = C.FIG_DIR / f"{name}.png"
    fig.savefig(path, dpi=130, bbox_inches="tight")
    plt.close(fig)
    return str(path.relative_to(C.ROOT))


def world_polygons():
    """Yield (properties, list_of_rings) for each Natural Earth country."""
    gj = json.loads(C.WORLD_GEOJSON.read_text())
    for feat in gj["features"]:
        geom = feat["geometry"]
        polys = geom["coordinates"] if geom["type"] == "MultiPolygon" else [geom["coordinates"]]
        yield feat["properties"], [p[0] for p in polys]


def draw_basemap(ax, face="#eeeeee", edge="#bbbbbb"):
    rings = [r for _, rs in world_polygons() for r in rs]
    ax.add_collection(PolyCollection(rings, facecolor=face, edgecolor=edge, linewidth=0.4, zorder=0))
    ax.set_xlim(-180, 180)
    ax.set_ylim(-60, 85)
    ax.set_aspect("equal")
    ax.set_xticks([])
    ax.set_yticks([])
    ax.grid(False)
