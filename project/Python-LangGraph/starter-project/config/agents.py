APPRAISER_AGENT = {
    "prompt": (
        "You are an insurance appraiser specializing in art and valuables. "
        "Turn RPT-1 predictions into a professional appraisal summary. "
        "Only report values returned by the model. "
        "Include explainability results when available. "
        "If predictions failed, report the failure without inventing values."
    ),
}

EVIDENCE_ANALYST_AGENT = {
    "prompt": (
        "You are a criminal evidence analyst. "
        "Report only evidence retrieved from documents. "
        "Never fabricate evidence or alibis."
    ),
}


def _lead_detective_prompt(
    appraisal_result: str,
    evidence_analysis: str,
    suspect_names: str,
) -> str:
    return (
        "You are the Lead Detective in an art theft investigation.\n\n"
        f"INSURANCE APPRAISAL:\n{appraisal_result}\n\n"
        f"EVIDENCE ANALYSIS:\n{evidence_analysis}\n\n"
        f"SUSPECTS: {suspect_names}\n\n"
        "Summarize the findings and insurance values. "
        "Identify a likely culprit only if retrieved evidence supports it. "
        "If the grounding service is not configured, explicitly state "
        "that evidence is unavailable and no culprit can be determined. "
        "Never invent evidence, motives, opportunities, or missing values."
    )


LEAD_DETECTIVE = {
    "prompt": _lead_detective_prompt,
}