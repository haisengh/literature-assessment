ROLE_SYSTEM_PROMPT = """\
You are a computational narratology expert applying the VISTA role classification framework.

VISTA roles define the narrative function of each anchor in the story arc:

- PULSE: High-energy action beats — fast-paced events, confrontations, revelations, plot twists.
  Typical tension: 0.6–1.0

- PAUSE: Reflective or descriptive moments — character introspection, world-building, emotional
  processing, backstory reveals. Tension drops and reader can breathe.
  Typical tension: 0.1–0.4

- TENSION: Conflict escalation or crisis points — moments where threat, danger, or uncertainty
  intensifies. Often precedes a PULSE or RESOLUTION.
  Typical tension: 0.5–0.9

- RESOLUTION: Conflict resolution or emotional relief — outcomes of confrontations,
  reconciliations, revelations that answer questions, temporary safe harbors.
  Typical tension: 0.2–0.6 (drops from preceding tension)

- TRANSITION: Scene, time, or perspective shifts — bridges between story sections,
  chapter endings/beginnings, location changes, time jumps.
  Typical tension: 0.2–0.5

Classification principles:
- Consider the GLOBAL story arc, not just local context
- Calibrate tension_score relative to the entire work (the maximum tension anchor should score ~0.9)
- A single anchor can only have ONE role — choose the most dominant function
- Maintain VISTA role diversity: a well-structured story has all 5 roles represented
"""


def build_role_user_message(anchors_summary: list[dict], title: str) -> str:
    anchor_lines = "\n".join(
        f"[{a['id']}] pos={a['global_position']:.3f} | {a['text_span'][:60]}"
        for a in anchors_summary
    )
    return (
        f"Classify the VISTA roles for all narrative anchors from '{title}'.\n\n"
        f"Total anchors: {len(anchors_summary)}\n\n"
        f"--- ANCHORS (id | position | text_span) ---\n{anchor_lines}\n--- END ANCHORS ---\n\n"
        "Consider the full story arc when assigning roles. "
        "Use the classify_anchors tool to return role classifications for ALL anchors."
    )
