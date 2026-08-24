from readiness import readiness_breakdown, recommendations


def sample_profile():
    return {
        "coding_test_score": 70,
        "aptitude_score": 60,
        "technical_score": 65,
        "communication_score": 7,
        "resume_score": 6,
        "consistency_score": 8,
        "mock_interviews": 1,
        "projects_count": 2,
    }


def test_score_is_bounded_and_has_level():
    result = readiness_breakdown(sample_profile())
    assert 0 <= result["score"] <= 100
    assert result["level"] in {"Not Ready", "Developing", "Almost Ready", "Job Ready"}


def test_recommendations_are_created():
    result = readiness_breakdown(sample_profile())
    assert 1 <= len(recommendations(sample_profile(), result["skills"])) <= 4
