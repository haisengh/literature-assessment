"""Compute tension curve from anchors and edges."""
import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.signal import find_peaks

from ..models.anchor import Anchor
from ..models.edge import Edge
from ..models.tension import TensionCurve, TensionPoint, ProblemZone

N_POINTS = 500
ANCHOR_SIGMA = 0.02   # width of per-anchor Gaussian
BRIDGE_WEIGHT = 0.15  # edge-bridge contribution factor
LRD_WEIGHT = 0.25     # LRD resonance contribution factor
LRD_SIGMA = 0.015
SMOOTH_SIGMA = 8.0    # gaussian_filter1d smoothing
PEAK_PROMINENCE = 0.1
PEAK_MIN_DISTANCE = 20  # in sample points

PLATEAU_THRESHOLD = 0.25
PLATEAU_MIN_FRACTION = 0.10  # 10% of text length
SPIKE_JUMP_THRESHOLD = 0.60  # 60% jump = spike


class TensionCurveComputer:
    def compute(self, anchors: list[Anchor], edges: list[Edge]) -> TensionCurve:
        x = np.linspace(0.0, 1.0, N_POINTS)
        signal = np.zeros(N_POINTS)

        # Step 1: Per-anchor Gaussian contributions
        for anchor in anchors:
            pos = anchor.global_position
            signal += anchor.tension_score * np.exp(
                -0.5 * ((x - pos) / ANCHOR_SIGMA) ** 2
            )

        # Step 2: Edge bridge contributions
        for edge in edges:
            if edge.is_lrd:
                continue
            p1 = self._get_position(anchors, edge.source_id)
            p2 = self._get_position(anchors, edge.target_id)
            if p1 is None or p2 is None:
                continue
            p_min, p_max = min(p1, p2), max(p1, p2)
            if p_max <= p_min:
                continue
            mask = (x >= p_min) & (x <= p_max)
            if mask.any():
                normalized = (x[mask] - p_min) / (p_max - p_min)
                signal[mask] += edge.weight * BRIDGE_WEIGHT * np.sin(np.pi * normalized)

        # Step 3: LRD resonance peaks
        for edge in edges:
            if not edge.is_lrd:
                continue
            for anchor_id in [edge.source_id, edge.target_id]:
                pos = self._get_position(anchors, anchor_id)
                if pos is not None:
                    signal += edge.weight * LRD_WEIGHT * np.exp(
                        -0.5 * ((x - pos) / LRD_SIGMA) ** 2
                    )

        # Normalize raw signal to [0, 1]
        if signal.max() > 0:
            signal = signal / signal.max()

        # Step 4: Gaussian smoothing
        smoothed = gaussian_filter1d(signal, sigma=SMOOTH_SIGMA)
        if smoothed.max() > 0:
            smoothed = smoothed / smoothed.max()

        # Step 5: Peak and trough detection
        peak_indices, _ = find_peaks(smoothed, prominence=PEAK_PROMINENCE, distance=PEAK_MIN_DISTANCE)
        trough_indices, _ = find_peaks(-smoothed, prominence=PEAK_PROMINENCE, distance=PEAK_MIN_DISTANCE)

        peak_positions = [float(x[i]) for i in peak_indices]
        trough_positions = [float(x[i]) for i in trough_indices]

        # Step 6: Problem zone detection
        problem_zones = self._detect_problem_zones(x, smoothed)

        # Stats
        mean_tension = float(smoothed.mean())
        tension_variance = float(smoothed.var())
        oscillation_frequency = len(peak_positions) / 1.0  # peaks per unit length

        raw_points = [TensionPoint(position=float(x[i]), tension=float(signal[i])) for i in range(N_POINTS)]
        smoothed_points = [TensionPoint(position=float(x[i]), tension=float(smoothed[i])) for i in range(N_POINTS)]

        return TensionCurve(
            points=raw_points,
            smoothed_points=smoothed_points,
            peak_positions=peak_positions,
            trough_positions=trough_positions,
            mean_tension=mean_tension,
            tension_variance=tension_variance,
            oscillation_frequency=oscillation_frequency,
            problem_zones=problem_zones,
        )

    def _get_position(self, anchors: list[Anchor], anchor_id: str) -> float | None:
        for a in anchors:
            if a.id == anchor_id:
                return a.global_position
        return None

    def _detect_problem_zones(self, x: np.ndarray, smoothed: np.ndarray) -> list[ProblemZone]:
        zones = []
        n = len(x)
        min_plateau_samples = int(PLATEAU_MIN_FRACTION * n)

        # Plateau detection: sustained low tension
        in_plateau = False
        plateau_start = 0
        for i in range(n):
            if smoothed[i] < PLATEAU_THRESHOLD:
                if not in_plateau:
                    in_plateau = True
                    plateau_start = i
            else:
                if in_plateau:
                    length = i - plateau_start
                    if length >= min_plateau_samples:
                        severity = "high" if length >= min_plateau_samples * 2 else "medium"
                        zones.append(ProblemZone(
                            zone_type="plateau",
                            start=float(x[plateau_start]),
                            end=float(x[i - 1]),
                            severity=severity,
                            description=f"Sustained low tension (< {PLATEAU_THRESHOLD:.0%}) for {length/n:.0%} of text",
                        ))
                    in_plateau = False

        # Spike detection: sudden jump
        window = max(1, n // 50)
        for i in range(window, n - window):
            before = float(smoothed[i - window])
            after = float(smoothed[i + window])
            jump = abs(after - before)
            if jump > SPIKE_JUMP_THRESHOLD:
                zones.append(ProblemZone(
                    zone_type="spike",
                    start=float(x[max(0, i - window)]),
                    end=float(x[min(n - 1, i + window)]),
                    severity="medium",
                    description=f"Abrupt tension spike ({jump:.0%} jump) at position {float(x[i]):.2f}",
                ))

        return zones
