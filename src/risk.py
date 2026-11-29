import pandas as pd
from src.risk_genai.Risk_genAI import (
    prepare_rule_flags,
    score_and_find_incidents,
)

def build_incidents(rule_flags, ml_scores):
    days = pd.to_datetime(
        ml_scores["timestamp"]
    ).dt.strftime("%Y-%m-%d")

    prepared_flags = prepare_rule_flags(rule_flags)

    _, incidents = score_and_find_incidents(
        ml_scores.assign(timestamp=days),
        prepared_flags,
    )

    return incidents
