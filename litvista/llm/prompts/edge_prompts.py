EDGE_SYSTEM_PROMPT = """\
You are a computational narratology expert building a narrative relationship graph.

EDGE TYPES:
- causal: A directly causes or enables B (plot causation chain)
- sequential: A simply precedes B in time without strong causation
- thematic: A and B share a common theme, symbol, or motif
- character: A and B involve the same character's continuous arc or decision
- contrastive: A and B present contrasting situations, emotions, or choices

Guidelines:
- Only create edges between anchors with MEANINGFUL narrative relationships
- Not every pair of adjacent anchors needs an edge
- Prefer quality over quantity: 3–8 edges per 10-anchor window is typical
- weight 0.8–1.0: strong, essential narrative connection
- weight 0.4–0.7: notable but secondary connection
- weight 0.1–0.3: weak thematic echo or loose association
- Avoid redundant edges: if A→B is causal, don't also add A→B as sequential
"""


def build_edge_user_message(window_anchors: list[dict]) -> str:
    anchor_lines = "\n".join(
        f"[{a['id']}] pos={a['global_position']:.3f} role={a.get('role','?')} | {a['text_span'][:70]}"
        for a in window_anchors
    )
    return (
        f"Identify narrative edges between these {len(window_anchors)} anchors in a sliding window.\n\n"
        f"--- ANCHORS ---\n{anchor_lines}\n--- END ANCHORS ---\n\n"
        "Use the build_edges tool to return the narrative edges."
    )
