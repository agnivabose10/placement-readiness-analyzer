"""Generate a reproducible synthetic dataset for demonstration purposes."""

from pathlib import Path

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parent
DATA_PATH = ROOT / "data" / "student_data.csv"


def clipped_normal(rng, mean, std, low, high, size):
    return np.clip(rng.normal(mean, std, size), low, high)


def generate_dataset(rows: int = 800, seed: int = 42) -> pd.DataFrame:
    rng = np.random.default_rng(seed)

    df = pd.DataFrame({
        "student_id": [f"STU{i:04d}" for i in range(1, rows + 1)],
        "cgpa": np.round(clipped_normal(rng, 7.5, 1.0, 4.5, 10, rows), 2),
        "dsa_problems_solved": np.clip(rng.gamma(2.2, 70, rows), 0, 650).astype(int),
        "coding_test_score": np.round(clipped_normal(rng, 58, 20, 0, 100, rows), 1),
        "aptitude_score": np.round(clipped_normal(rng, 61, 17, 0, 100, rows), 1),
        "communication_score": np.round(clipped_normal(rng, 6.2, 1.8, 0, 10, rows), 1),
        "technical_score": np.round(clipped_normal(rng, 59, 18, 0, 100, rows), 1),
        "resume_score": np.round(clipped_normal(rng, 6.0, 1.6, 0, 10, rows), 1),
        "projects_count": np.clip(rng.poisson(2.0, rows), 0, 7),
        "internships_count": np.clip(rng.poisson(0.7, rows), 0, 3),
        "certifications_count": np.clip(rng.poisson(2.0, rows), 0, 8),
        "mock_interviews": np.clip(rng.poisson(2.0, rows), 0, 10),
        "study_hours_weekly": np.round(clipped_normal(rng, 15, 8, 0, 45, rows), 1),
        "consistency_score": np.round(clipped_normal(rng, 6.0, 2.0, 0, 10, rows), 1),
        "backlogs": np.clip(rng.poisson(0.35, rows), 0, 4),
    })

    # Synthetic outcome: intentionally includes noise so it resembles an imperfect process.
    logit = (
        -7.2
        + 0.32 * df["cgpa"]
        + 0.020 * df["coding_test_score"]
        + 0.012 * df["aptitude_score"]
        + 0.014 * df["technical_score"]
        + 0.12 * df["communication_score"]
        + 0.08 * df["resume_score"]
        + 0.18 * df["projects_count"]
        + 0.30 * df["internships_count"]
        + 0.04 * df["mock_interviews"]
        + 0.04 * df["consistency_score"]
        - 0.35 * df["backlogs"]
        + rng.normal(0, 0.8, rows)
    )
    probability = 1 / (1 + np.exp(-1.6 * logit))
    df["placement_status"] = np.where(rng.random(rows) < probability, "Placed", "Not Placed")
    return df


if __name__ == "__main__":
    DATA_PATH.parent.mkdir(parents=True, exist_ok=True)
    dataset = generate_dataset()
    dataset.to_csv(DATA_PATH, index=False)
    print(f"Created {len(dataset)} rows at {DATA_PATH}")
