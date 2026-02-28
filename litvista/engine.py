"""NarrativeTensionEngine: top-level orchestration of the 5-stage pipeline."""
import logging
from collections import Counter

from .llm.client import AnthropicClient
from .llm.schema import GENERATE_RECOMMENDATIONS_TOOL
from .llm.prompts import RECOMMENDATION_SYSTEM_PROMPT, build_recommendation_user_message
from .pipeline.chunker import chunk_text
from .pipeline.anchor_extractor import AnchorExtractor
from .pipeline.role_classifier import RoleClassifier
from .pipeline.edge_builder import EdgeBuilder
from .pipeline.lrd_detector import LRDDetector
from .graph.builder import NarrativeGraphBuilder
from .graph.metrics import GraphMetricsCalculator
from .graph.tension_computer import TensionCurveComputer
from .models.result import AnalysisResult, Recommendation

logger = logging.getLogger(__name__)


class NarrativeTensionEngine:
    def __init__(self, api_key: str | None = None):
        self.client = AnthropicClient(api_key=api_key)
        self.extractor = AnchorExtractor(self.client)
        self.classifier = RoleClassifier(self.client)
        self.edge_builder = EdgeBuilder(self.client)
        self.lrd_detector = LRDDetector(self.client)
        self.graph_builder = NarrativeGraphBuilder()
        self.metrics_calc = GraphMetricsCalculator()
        self.tension_computer = TensionCurveComputer()

    def analyze(self, text: str, title: str = "Untitled") -> AnalysisResult:
        """
        Run the full 5-stage narrative tension analysis pipeline.

        Stages:
        1. Text chunking
        2. Anchor extraction (parallel)
        3. VISTA role classification (global)
        4a. Edge building (parallel sliding window)
        4b. LRD detection (global)
        5. Graph construction + metrics + tension curve
        6. Recommendation generation
        """
        total_chars = len(text)
        logger.info("Starting analysis of '%s' (%d chars)", title, total_chars)

        # Stage 1: Chunking
        logger.info("Stage 1: Chunking text...")
        chunks = chunk_text(text)
        logger.info("Created %d chunks", len(chunks))

        # Stage 2: Anchor extraction
        logger.info("Stage 2: Extracting anchors...")
        anchors = self.extractor.extract_from_chunks(chunks, total_chars)
        logger.info("Extracted %d anchors", len(anchors))

        if not anchors:
            raise ValueError("No anchors extracted from text. Text may be too short or non-narrative.")

        # Stage 3: VISTA role classification
        logger.info("Stage 3: Classifying VISTA roles...")
        anchors = self.classifier.classify(anchors, title)

        # Stage 4a: Edge building
        logger.info("Stage 4a: Building narrative edges...")
        edges = self.edge_builder.build(anchors)
        logger.info("Built %d edges", len(edges))

        # Stage 4b: LRD detection
        logger.info("Stage 4b: Detecting long-range dependencies...")
        lrd_edges = self.lrd_detector.detect(anchors, title)
        logger.info("Detected %d LRDs", len(lrd_edges))

        all_edges = edges + lrd_edges

        # Stage 5: Graph construction and analysis
        logger.info("Stage 5: Building graph and computing metrics...")
        graph_model, nx_graph = self.graph_builder.build(anchors, all_edges)
        metrics = self.metrics_calc.calculate(nx_graph)
        tension_curve = self.tension_computer.compute(anchors, all_edges)

        # Stage 6: Recommendations
        logger.info("Stage 6: Generating recommendations...")
        recommendations = self._generate_recommendations(title, metrics, tension_curve)

        # Role distribution
        role_distribution = dict(Counter(
            a.role.value for a in anchors if a.role
        ))

        result = AnalysisResult(
            title=title,
            total_chars=total_chars,
            chunk_count=len(chunks),
            anchor_count=len(anchors),
            edge_count=len(all_edges),
            graph=graph_model,
            metrics=metrics,
            tension_curve=tension_curve,
            recommendations=recommendations,
            role_distribution=role_distribution,
        )

        logger.info("Analysis complete. TDS=%.3f, HS=%.3f", metrics.topological_depth_score, metrics.homogeneity_score)
        return result

    def _generate_recommendations(self, title: str, metrics, tension_curve) -> list[Recommendation]:
        metrics_dict = {
            "density": metrics.density,
            "avg_clustering": metrics.avg_clustering,
            "lrd_ratio": metrics.lrd_ratio,
            "diameter": metrics.diameter,
            "topological_depth_score": metrics.topological_depth_score,
            "homogeneity_score": metrics.homogeneity_score,
            "role_entropy": metrics.role_entropy,
        }
        tension_stats = {
            "mean": tension_curve.mean_tension,
            "variance": tension_curve.tension_variance,
            "peak_count": len(tension_curve.peak_positions),
            "oscillation_frequency": tension_curve.oscillation_frequency,
        }
        problem_zones_dicts = [
            {
                "zone_type": z.zone_type,
                "start": z.start,
                "end": z.end,
                "severity": z.severity,
                "description": z.description,
            }
            for z in tension_curve.problem_zones
        ]

        raw = self.client.call_with_tool(
            tool_name="generate_recommendations",
            tool_definition=GENERATE_RECOMMENDATIONS_TOOL,
            system_prompt=RECOMMENDATION_SYSTEM_PROMPT,
            user_message=build_recommendation_user_message(
                title, metrics_dict, tension_stats, problem_zones_dicts, {}
            ),
        )

        recommendations = []
        for item in raw.get("recommendations", []):
            try:
                rec = Recommendation(
                    category=item["category"],
                    priority=item["priority"],
                    position_hint=item.get("position_hint"),
                    description=item["description"],
                    suggestion=item["suggestion"],
                )
                recommendations.append(rec)
            except Exception as e:
                logger.warning("Invalid recommendation data: %s", e)

        return recommendations
