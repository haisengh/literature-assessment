"""JSON schemas for the 5 LLM tool definitions."""

EXTRACT_ANCHORS_TOOL = {
    "name": "extract_anchors",
    "description": (
        "Extract narrative anchors from a text chunk. "
        "Anchors are key narrative events, action references, or state changes "
        "that drive the story forward or mark important moments."
    ),
    "input_schema": {
        "type": "object",
        "properties": {
            "anchors": {
                "type": "array",
                "items": {
                    "type": "object",
                    "properties": {
                        "text_span": {
                            "type": "string",
                            "description": "The exact text excerpt representing this anchor (15–80 chars)",
                        },
                        "anchor_type": {
                            "type": "string",
                            "enum": ["event", "action_reference", "state_change"],
                            "description": "Type of narrative anchor",
                        },
                        "tension_score": {
                            "type": "number",
                            "minimum": 0.0,
                            "maximum": 1.0,
                            "description": "Narrative tension level at this anchor (0=calm, 1=maximum tension)",
                        },
                        "characters_involved": {
                            "type": "array",
                            "items": {"type": "string"},
                            "description": "Names of characters directly involved in this anchor",
                        },
                        "char_offset": {
                            "type": "integer",
                            "description": "Character offset of this anchor within the chunk text (not counting context prefix)",
                        },
                    },
                    "required": ["text_span", "anchor_type", "tension_score", "characters_involved", "char_offset"],
                },
                "description": "List of narrative anchors found in the chunk",
            }
        },
        "required": ["anchors"],
    },
}

CLASSIFY_ANCHORS_TOOL = {
    "name": "classify_anchors",
    "description": (
        "Classify narrative anchors into VISTA roles considering the full story arc. "
        "PULSE=high-energy action beats; PAUSE=reflection/description moments; "
        "TENSION=conflict/crisis escalation; RESOLUTION=conflict resolution/relief; "
        "TRANSITION=scene/time shifts and bridges."
    ),
    "input_schema": {
        "type": "object",
        "properties": {
            "classifications": {
                "type": "array",
                "items": {
                    "type": "object",
                    "properties": {
                        "anchor_id": {
                            "type": "string",
                            "description": "The anchor ID to classify",
                        },
                        "role": {
                            "type": "string",
                            "enum": ["PULSE", "PAUSE", "TENSION", "RESOLUTION", "TRANSITION"],
                            "description": "VISTA role assigned to this anchor",
                        },
                        "tension_score": {
                            "type": "number",
                            "minimum": 0.0,
                            "maximum": 1.0,
                            "description": "Refined tension score after considering global context",
                        },
                        "reasoning": {
                            "type": "string",
                            "description": "Brief reasoning for the classification (1–2 sentences)",
                        },
                    },
                    "required": ["anchor_id", "role", "tension_score"],
                },
                "description": "Classification results for each anchor",
            }
        },
        "required": ["classifications"],
    },
}

BUILD_EDGES_TOOL = {
    "name": "build_edges",
    "description": (
        "Identify narrative edges (relationships) between anchors in a sliding window. "
        "Edges represent causal, sequential, thematic, character, or contrastive connections."
    ),
    "input_schema": {
        "type": "object",
        "properties": {
            "edges": {
                "type": "array",
                "items": {
                    "type": "object",
                    "properties": {
                        "source_id": {
                            "type": "string",
                            "description": "ID of the source anchor",
                        },
                        "target_id": {
                            "type": "string",
                            "description": "ID of the target anchor",
                        },
                        "edge_type": {
                            "type": "string",
                            "enum": ["causal", "sequential", "thematic", "character", "contrastive"],
                            "description": "Type of narrative relationship",
                        },
                        "weight": {
                            "type": "number",
                            "minimum": 0.0,
                            "maximum": 1.0,
                            "description": "Strength of the relationship (0=weak, 1=strong)",
                        },
                    },
                    "required": ["source_id", "target_id", "edge_type", "weight"],
                },
                "description": "List of narrative edges between anchors",
            }
        },
        "required": ["edges"],
    },
}

DETECT_LRDS_TOOL = {
    "name": "detect_lrds",
    "description": (
        "Detect long-range dependencies (LRDs) in the narrative: thematic echoes, "
        "foreshadowing callbacks, character arc completions, and motif recurrences "
        "that span across widely separated parts of the story."
    ),
    "input_schema": {
        "type": "object",
        "properties": {
            "lrd_edges": {
                "type": "array",
                "items": {
                    "type": "object",
                    "properties": {
                        "source_id": {
                            "type": "string",
                            "description": "ID of the earlier anchor",
                        },
                        "target_id": {
                            "type": "string",
                            "description": "ID of the later anchor (must be ≥5 anchors away)",
                        },
                        "lrd_type": {
                            "type": "string",
                            "enum": ["foreshadowing", "callback", "character_arc", "motif_recurrence", "thematic_echo"],
                            "description": "Type of long-range dependency",
                        },
                        "weight": {
                            "type": "number",
                            "minimum": 0.0,
                            "maximum": 1.0,
                            "description": "Strength of the long-range connection",
                        },
                        "description": {
                            "type": "string",
                            "description": "Brief description of the long-range dependency",
                        },
                    },
                    "required": ["source_id", "target_id", "lrd_type", "weight", "description"],
                },
                "description": "List of detected long-range dependencies",
            }
        },
        "required": ["lrd_edges"],
    },
}

GENERATE_RECOMMENDATIONS_TOOL = {
    "name": "generate_recommendations",
    "description": (
        "Generate actionable narrative improvement recommendations based on "
        "graph metrics, tension curve analysis, and identified problem zones."
    ),
    "input_schema": {
        "type": "object",
        "properties": {
            "recommendations": {
                "type": "array",
                "minItems": 5,
                "maxItems": 8,
                "items": {
                    "type": "object",
                    "properties": {
                        "category": {
                            "type": "string",
                            "enum": [
                                "tension_management",
                                "pacing",
                                "structure",
                                "character_development",
                                "long_range_coherence",
                            ],
                            "description": "Category of the recommendation",
                        },
                        "priority": {
                            "type": "string",
                            "enum": ["high", "medium", "low"],
                            "description": "Priority level of this recommendation",
                        },
                        "position_hint": {
                            "type": ["number", "null"],
                            "minimum": 0.0,
                            "maximum": 1.0,
                            "description": "Narrative position (0–1) where this issue occurs, or null if global",
                        },
                        "description": {
                            "type": "string",
                            "description": "Clear description of the identified problem (1–2 sentences)",
                        },
                        "suggestion": {
                            "type": "string",
                            "description": "Specific, actionable suggestion to address the problem (2–3 sentences)",
                        },
                    },
                    "required": ["category", "priority", "description", "suggestion"],
                },
                "description": "List of 5–8 prioritized narrative improvement recommendations",
            }
        },
        "required": ["recommendations"],
    },
}

ALL_TOOLS = [
    EXTRACT_ANCHORS_TOOL,
    CLASSIFY_ANCHORS_TOOL,
    BUILD_EDGES_TOOL,
    DETECT_LRDS_TOOL,
    GENERATE_RECOMMENDATIONS_TOOL,
]
