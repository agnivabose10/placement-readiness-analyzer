"""Transparent readiness scoring and recommendation rules."""

SKILL_LABELS = {
    "coding_test_score": "Coding",
    "aptitude_score": "Aptitude",
    "technical_score": "Technical fundamentals",
    "communication_percent": "Communication",
    "resume_percent": "Resume",
    "consistency_percent": "Consistency",
}


def readiness_breakdown(data: dict) -> dict:
    values = {
        "coding_test_score": float(data["coding_test_score"]),
        "aptitude_score": float(data["aptitude_score"]),
        "technical_score": float(data["technical_score"]),
        "communication_percent": float(data["communication_score"]) * 10,
        "resume_percent": float(data["resume_score"]) * 10,
        "consistency_percent": float(data["consistency_score"]) * 10,
    }
    weights = {
        "coding_test_score": 0.25,
        "aptitude_score": 0.20,
        "technical_score": 0.20,
        "communication_percent": 0.15,
        "resume_percent": 0.10,
        "consistency_percent": 0.10,
    }
    score = round(sum(values[key] * weights[key] for key in values), 1)
    if score >= 80:
        level = "Job Ready"
    elif score >= 65:
        level = "Almost Ready"
    elif score >= 45:
        level = "Developing"
    else:
        level = "Not Ready"
    return {"score": score, "level": level, "skills": values}


def recommendations(data: dict, skills: dict) -> list[str]:
    suggestions = {
        "coding_test_score": "Solve two timed DSA problems daily and review every failed approach.",
        "aptitude_score": "Take three timed aptitude sets this week and maintain an error notebook.",
        "technical_score": "Revise one core subject daily and explain five common interview questions aloud.",
        "communication_percent": "Record one 90-second HR answer daily and remove filler words.",
        "resume_percent": "Rewrite project bullets using action, technology and measurable result.",
        "consistency_percent": "Use a fixed 90-minute placement block and track completion for seven days.",
    }
    weakest = sorted(skills, key=skills.get)[:3]
    result = [suggestions[key] for key in weakest]
    if int(data.get("mock_interviews", 0)) < 2:
        result.append("Complete two mock interviews and note repeated weaknesses.")
    if int(data.get("projects_count", 0)) < 2:
        result.append("Finish and deploy one relevant project with a clear README.")
    return result[:4]
