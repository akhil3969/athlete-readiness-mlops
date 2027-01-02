"""Explain a low prediction with a simple "what if" test.

For each input we ask: what would the model predict if only this value
were normal? If the prediction goes up, that value is pulling it down.
This explains the model. It does not prove what makes a player tired.
"""
LOW_READINESS = 5   # explain predictions below this
SMALLEST_RISE = 0.1  # ignore changes smaller than this
MAX_REASONS = 3

LABELS = {
    "readiness": "Readiness today",
    "fatigue": "Fatigue score",
    "mood": "Mood score",
    "soreness": "Soreness score",
    "stress": "Stress score",
    "sleep_quality": "Sleep quality score",
    "sleep_duration": "Hours slept",
    "daily_load": "Training load today",
    "load_7d_avg": "Average load, last 7 days",
}


def find_reasons(day, normal, predict_day):
    """Return up to 3 short sentences, biggest effect first."""
    prediction = predict_day(day)
    if round(prediction, 1) >= LOW_READINESS:
        return []

    rises = []
    for column, label in LABELS.items():
        value = getattr(day, column)
        normal_value = type(value)(normal[column])  # keep whole numbers whole
        changed = day.model_copy(update={column: normal_value})
        rise = predict_day(changed) - prediction
        if rise >= SMALLEST_RISE:
            text = (f"{label} is {value:g} (normal: {normal_value:g}). "
                    f"With a normal value the prediction would be {rise:.1f} higher.")
            rises.append((rise, text))

    rises.sort(reverse=True)
    return [text for rise, text in rises[:MAX_REASONS]]
