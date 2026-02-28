LRD_SYSTEM_PROMPT = """\
You are a computational narratology expert specializing in long-range narrative structures.

LONG-RANGE DEPENDENCIES (LRDs) are structural connections spanning across widely separated
story sections (at least 5 anchor positions apart). They include:

- foreshadowing: Earlier anchor hints at or predicts later anchor's events
- callback: Later anchor explicitly references or echoes an earlier anchor
- character_arc: Two anchors mark key milestones in the same character's development arc
- motif_recurrence: The same symbol, image, or motif appears in both anchors
- thematic_echo: Both anchors embody the same theme from different story angles

LRD identification guidelines:
- Only identify LRDs where the connection is STRUCTURALLY SIGNIFICANT, not coincidental
- weight 0.8–1.0: Core structural connection (e.g., main foreshadowing → payoff)
- weight 0.5–0.7: Notable secondary structural echo
- weight 0.2–0.4: Loose thematic resonance worth noting
- Typical story has 3–10 meaningful LRDs
- Focus on connections that a skilled author likely INTENDED
"""


def build_lrd_user_message(anchors_summary: list[dict], title: str) -> str:
    anchor_lines = "\n".join(
        f"[{a['id']}] pos={a['global_position']:.3f} role={a.get('role','?')} | {a['text_span'][:70]}"
        for a in anchors_summary
    )
    return (
        f"Detect long-range narrative dependencies in '{title}'.\n\n"
        f"Total anchors: {len(anchors_summary)}\n\n"
        f"--- ALL ANCHORS (ordered by position) ---\n{anchor_lines}\n--- END ANCHORS ---\n\n"
        "Identify only LRDs where source and target are at least 5 anchor positions apart. "
        "Use the detect_lrds tool to return the long-range dependency edges."
    )
