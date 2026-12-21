
from __future__ import annotations

from dataclasses import dataclass

from multiplex_graph import MultiplexGraph

DEFAULT_ALERT_THRESHOLD = 0.75


@dataclass
class FrontierEvaluation:
    station_id: str
    incoming_delay: float
    typical_boundary_buffer: float
    p_cross: float
    alert: bool


def identify_frontier_stations(mg: MultiplexGraph) -> dict[str, dict]:
    """Scans the graph for every station that has at least one outgoing
    zone-crossing SCHED_DEP or RS_DEP edge, and precomputes its
    typical_boundary_buffer (average buffer_time_mins across those edges).

    Only SCHED_DEP/RS_DEP are considered because those are the only edge
    types the cascade simulator actually propagates delay through — an
    INFRA edge that happens to cross a zone boundary isn't a "frontier" in
    the operational sense this detector cares about, since no simulated
    delay would ever reach it via this project's propagation model.
    """
    frontiers: dict[str, dict] = {}

    for station_id in mg.graph.nodes():
        crossing_buffers = [
            data["buffer_time_mins"]
            for _, _, data in mg.graph.out_edges(station_id, data=True)
            if data.get("edge_type") in ("SCHED_DEP", "RS_DEP") and data.get("zone_crossing")
        ]
        if not crossing_buffers:
            continue

        adjacent_zones = {
            mg.graph.nodes[dst].get("zone_id")
            for _, dst, data in mg.graph.out_edges(station_id, data=True)
            if data.get("edge_type") in ("SCHED_DEP", "RS_DEP") and data.get("zone_crossing")
        }

        frontiers[station_id] = {
            "typical_boundary_buffer": sum(crossing_buffers) / len(crossing_buffers),
            "crossing_edge_count": len(crossing_buffers),
            "adjacent_zones": adjacent_zones,
        }

    return frontiers


class CrossZoneFrontierDetector:
    def __init__(self, mg: MultiplexGraph, threshold: float = DEFAULT_ALERT_THRESHOLD):
        self.mg = mg
        self.threshold = threshold
        self.frontiers = identify_frontier_stations(mg)

    def is_frontier(self, station_id: str) -> bool:
        return station_id in self.frontiers

    def evaluate(self, station_id: str, incoming_delay: float) -> FrontierEvaluation | None:
        """Returns None if station_id isn't a frontier station at all
        (nothing to evaluate). Otherwise returns the full risk assessment."""
        info = self.frontiers.get(station_id)
        if info is None:
            return None

        buffer = info["typical_boundary_buffer"]
        p_cross = incoming_delay / buffer if buffer > 0 else 1.0

        return FrontierEvaluation(
            station_id=station_id,
            incoming_delay=incoming_delay,
            typical_boundary_buffer=round(buffer, 1),
            p_cross=round(p_cross, 3),
            alert=p_cross >= self.threshold,
        )