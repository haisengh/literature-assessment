RECOMMENDATION_SYSTEM_PROMPT = """\
You are an expert literary editor and narrative coach providing precise, actionable feedback.

Your recommendations must be:
- SPECIFIC: Reference concrete metrics and narrative positions
- ACTIONABLE: Tell the author exactly what to do, not just what's wrong
- PRIORITIZED: Most critical structural issues first
- EVIDENCE-BASED: Ground each recommendation in the provided metrics

Problem categories to analyze:
1. tension_management: Uneven tension distribution, plateau zones, sudden spikes
2. pacing: Rhythm issues, too many consecutive same-role anchors, missing transitions
3. structure: Poor graph topology, missing long-range dependencies, isolated sections
4. character_development: Character arcs incomplete, inconsistent presence
5. long_range_coherence: Missing callbacks, unresolved foreshadowing, thematic gaps

Generate 5–8 recommendations covering different categories.
"""


def build_recommendation_user_message(
    title: str,
    metrics: dict,
    tension_stats: dict,
    problem_zones: list[dict],
    role_distribution: dict,
) -> str:
    problem_zones_text = "\n".join(
        f"  - {z['zone_type']} at {z['start']:.2f}–{z['end']:.2f}: {z['description']} (severity: {z['severity']})"
        for z in problem_zones
    ) or "  None detected"

    role_dist_text = ", ".join(f"{k}={v}" for k, v in role_distribution.items())

    return (
        f"Generate narrative improvement recommendations for '{title}'.\n\n"
        f"=== GRAPH METRICS ===\n"
        f"Density: {metrics.get('density', 0):.3f}\n"
        f"Avg Clustering: {metrics.get('avg_clustering', 0):.3f}\n"
        f"LRD Ratio: {metrics.get('lrd_ratio', 0):.3f}\n"
        f"Diameter: {metrics.get('diameter', 'N/A')}\n"
        f"Topological Depth Score (TDS): {metrics.get('topological_depth_score', 0):.3f}\n"
        f"Homogeneity Score (HS): {metrics.get('homogeneity_score', 0):.3f}\n"
        f"Role Entropy: {metrics.get('role_entropy', 0):.3f}\n\n"
        f"=== TENSION CURVE STATS ===\n"
        f"Mean Tension: {tension_stats.get('mean', 0):.3f}\n"
        f"Variance: {tension_stats.get('variance', 0):.3f}\n"
        f"Peak Count: {tension_stats.get('peak_count', 0)}\n"
        f"Oscillation Frequency: {tension_stats.get('oscillation_frequency', 0):.3f}\n\n"
        f"=== PROBLEM ZONES ===\n{problem_zones_text}\n\n"
        f"=== ROLE DISTRIBUTION ===\n{role_dist_text}\n\n"
        "Use the generate_recommendations tool to return 5–8 prioritized recommendations."
    )
