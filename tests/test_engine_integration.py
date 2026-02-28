"""Integration test for the full engine with mocked LLM client."""
import pytest
from unittest.mock import MagicMock, patch
from pathlib import Path

from litvista.engine import NarrativeTensionEngine
from litvista.models import AnalysisResult


SAMPLE_TEXT = Path(__file__).parent / "fixtures" / "sample.txt"


def _make_mock_client():
    """Build a mock AnthropicClient that returns plausible fixture data."""
    mock = MagicMock()

    call_counter = {"n": 0}

    def call_with_tool(tool_name, tool_definition, system_prompt, user_message, **kwargs):
        call_counter["n"] += 1

        if tool_name == "extract_anchors":
            return {
                "anchors": [
                    {
                        "text_span": "Elena stared at the transmission log",
                        "anchor_type": "event",
                        "tension_score": 0.4,
                        "characters_involved": ["Elena"],
                        "char_offset": 5,
                    },
                    {
                        "text_span": "The signal was back",
                        "anchor_type": "state_change",
                        "tension_score": 0.7,
                        "characters_involved": ["Elena"],
                        "char_offset": 80,
                    },
                    {
                        "text_span": "Marcus came running",
                        "anchor_type": "action_reference",
                        "tension_score": 0.5,
                        "characters_involved": ["Marcus"],
                        "char_offset": 150,
                    },
                    {
                        "text_span": "Seven survivors found shelter",
                        "anchor_type": "state_change",
                        "tension_score": 0.9,
                        "characters_involved": [],
                        "char_offset": 250,
                    },
                    {
                        "text_span": "We go ourselves",
                        "anchor_type": "action_reference",
                        "tension_score": 0.85,
                        "characters_involved": ["Elena"],
                        "char_offset": 400,
                    },
                ]
            }

        elif tool_name == "classify_anchors":
            roles = ["TENSION", "PULSE", "TRANSITION", "TENSION", "RESOLUTION"]
            # Dynamically classify whatever anchors were passed
            classifications = []
            import re
            ids = re.findall(r'\[anchor_\d+\]', user_message)
            for i, id_str in enumerate(ids[:5]):
                anchor_id = id_str.strip("[]")
                classifications.append({
                    "anchor_id": anchor_id,
                    "role": roles[i % len(roles)],
                    "tension_score": 0.5 + i * 0.1,
                })
            return {"classifications": classifications}

        elif tool_name == "build_edges":
            # Extract anchor IDs from message
            import re
            ids = re.findall(r'anchor_\d+', user_message)
            edges = []
            if len(ids) >= 2:
                edges.append({
                    "source_id": ids[0],
                    "target_id": ids[1],
                    "edge_type": "causal",
                    "weight": 0.8,
                })
            if len(ids) >= 3:
                edges.append({
                    "source_id": ids[1],
                    "target_id": ids[2],
                    "edge_type": "sequential",
                    "weight": 0.6,
                })
            return {"edges": edges}

        elif tool_name == "detect_lrds":
            import re
            ids = re.findall(r'anchor_\d+', user_message)
            if len(ids) >= 2:
                return {
                    "lrd_edges": [
                        {
                            "source_id": ids[0],
                            "target_id": ids[-1],
                            "lrd_type": "foreshadowing",
                            "weight": 0.85,
                            "description": "Early signal foreshadows final decision",
                        }
                    ]
                }
            return {"lrd_edges": []}

        elif tool_name == "generate_recommendations":
            return {
                "recommendations": [
                    {
                        "category": "tension_management",
                        "priority": "high",
                        "position_hint": 0.3,
                        "description": "Tension drops sharply in the middle section.",
                        "suggestion": "Add a complication at the 30% mark to maintain momentum.",
                    },
                    {
                        "category": "pacing",
                        "priority": "medium",
                        "position_hint": None,
                        "description": "Too many PAUSE anchors in sequence.",
                        "suggestion": "Interleave action beats between reflective moments.",
                    },
                    {
                        "category": "structure",
                        "priority": "low",
                        "position_hint": 0.5,
                        "description": "Graph density is low, suggesting linear plot.",
                        "suggestion": "Introduce subplot connections to increase narrative density.",
                    },
                    {
                        "category": "character_development",
                        "priority": "medium",
                        "position_hint": 0.7,
                        "description": "Character arc for secondary character is incomplete.",
                        "suggestion": "Add a resolution moment for Marcus near the climax.",
                    },
                    {
                        "category": "long_range_coherence",
                        "priority": "high",
                        "position_hint": 0.9,
                        "description": "Foreshadowing elements are not clearly resolved.",
                        "suggestion": "Ensure the signal mystery established at the start is fully explained.",
                    },
                ]
            }

        return {}

    mock.call_with_tool.side_effect = call_with_tool
    return mock


class TestEngineIntegration:
    @pytest.fixture
    def sample_text(self):
        return SAMPLE_TEXT.read_text(encoding="utf-8")

    def test_full_pipeline_with_mock_client(self, sample_text):
        engine = NarrativeTensionEngine.__new__(NarrativeTensionEngine)
        mock_client = _make_mock_client()

        from litvista.pipeline.anchor_extractor import AnchorExtractor
        from litvista.pipeline.role_classifier import RoleClassifier
        from litvista.pipeline.edge_builder import EdgeBuilder
        from litvista.pipeline.lrd_detector import LRDDetector
        from litvista.graph.builder import NarrativeGraphBuilder
        from litvista.graph.metrics import GraphMetricsCalculator
        from litvista.graph.tension_computer import TensionCurveComputer

        engine.client = mock_client
        engine.extractor = AnchorExtractor(mock_client)
        engine.classifier = RoleClassifier(mock_client)
        engine.edge_builder = EdgeBuilder(mock_client)
        engine.lrd_detector = LRDDetector(mock_client)
        engine.graph_builder = NarrativeGraphBuilder()
        engine.metrics_calc = GraphMetricsCalculator()
        engine.tension_computer = TensionCurveComputer()

        result = engine.analyze(sample_text, title="The Last Signal")

        # Validate result structure
        assert isinstance(result, AnalysisResult)
        assert result.title == "The Last Signal"
        assert result.total_chars == len(sample_text)
        assert result.anchor_count >= 1

        # All global positions must be in [0, 1]
        for anchor in result.graph.anchors:
            assert 0.0 <= anchor.global_position <= 1.0, (
                f"Anchor {anchor.id} has out-of-range position {anchor.global_position}"
            )

        # Tension curve has exactly N_POINTS
        from litvista.graph.tension_computer import N_POINTS
        assert len(result.tension_curve.points) == N_POINTS
        assert len(result.tension_curve.smoothed_points) == N_POINTS

        # At least 1 peak
        assert len(result.tension_curve.peak_positions) >= 1

        # Recommendations exist
        assert len(result.recommendations) >= 5

        # Pydantic validation passes (model_dump round-trip)
        dumped = result.model_dump()
        restored = AnalysisResult.model_validate(dumped)
        assert restored.title == result.title

    def test_result_serializable(self, sample_text):
        """Ensure result can be JSON-serialized."""
        import json

        engine = NarrativeTensionEngine.__new__(NarrativeTensionEngine)
        mock_client = _make_mock_client()

        from litvista.pipeline.anchor_extractor import AnchorExtractor
        from litvista.pipeline.role_classifier import RoleClassifier
        from litvista.pipeline.edge_builder import EdgeBuilder
        from litvista.pipeline.lrd_detector import LRDDetector
        from litvista.graph.builder import NarrativeGraphBuilder
        from litvista.graph.metrics import GraphMetricsCalculator
        from litvista.graph.tension_computer import TensionCurveComputer

        engine.client = mock_client
        engine.extractor = AnchorExtractor(mock_client)
        engine.classifier = RoleClassifier(mock_client)
        engine.edge_builder = EdgeBuilder(mock_client)
        engine.lrd_detector = LRDDetector(mock_client)
        engine.graph_builder = NarrativeGraphBuilder()
        engine.metrics_calc = GraphMetricsCalculator()
        engine.tension_computer = TensionCurveComputer()

        result = engine.analyze(sample_text, title="Test")
        serialized = json.dumps(result.model_dump(), default=str)
        assert len(serialized) > 100
