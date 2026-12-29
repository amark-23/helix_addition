"""Read the model's answer from its text and compare it with the correct one digit by digit."""


def parse_answer(text):
    """The number at the start of the text, or None if it does not start with a digit."""
    text = text.lstrip()
    digits = []
    for ch in text:
        if ch in "0123456789":
            digits.append(ch)
        else:
            break
    return int("".join(digits)) if digits else None


def outcome(pred, correct):
    """Outcome category of one answer.

    units = answer mod 10, upper = answer // 10 (95 -> 9, 126 -> 12).
    N: nothing changed, U: units only, M: upper only, B: both, X: no number.
    """
    if pred is None or pred != pred:          # the second test catches NaN, as read from a CSV
        return "X"
    pred = int(pred)
    units_changed = pred % 10 != correct % 10
    upper_changed = pred // 10 != correct // 10
    if units_changed and upper_changed:
        return "B"
    if units_changed:
        return "U"
    if upper_changed:
        return "M"
    return "N"


def parse_answer_strict(text):
    """Like parse_answer, but the number must be followed by a newline or the end of the text,
    otherwise None. Used as a sensitivity check.
    """
    pred = parse_answer(text)
    if pred is None:
        return None
    t = text.lstrip()
    n_digits = len(t) - len(t.lstrip("0123456789"))      # the digits parse_answer read (leading zeros too)
    rest = t[n_digits:]
    return pred if rest == "" or rest.startswith("\n") else None
