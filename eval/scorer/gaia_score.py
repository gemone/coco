"""GAIA's official scorer, ported verbatim.

Source: https://huggingface.co/spaces/gaia-benchmark/leaderboard/blob/main/scorer.py
(fetched 2026-11-13). The only edits: the unused numpy import is dropped, the
``print`` calls stay (they are part of the official comparison trace), and two
entry points are added on top: ``score(question_answer, prediction)`` and the
``python eval/scorer/gaia_score.py`` self-test with the canonical examples.
Arg order matters: the official ``question_scorer(model_answer, ground_truth)``
compares normalized forms; ``score(qa, pred)`` flips it back so a driver can
write ``score(expected, prediction)``.
"""

import re
import string
import warnings


def normalize_number_str(number_str: str) -> float:
    # we replace these common units and commas to allow
    # conversion to float
    for char in ["$", "%", ","]:
        number_str = number_str.replace(char, "")
    try:
        return float(number_str)
    except ValueError:
        print(f"String {number_str} cannot be normalized to number str.")
        return float("inf")


def split_string(
    s: str,
    char_list: list[str] = [",", ";"],
) -> list[str]:
    pattern = f"[{''.join(char_list)}]"
    return re.split(pattern, s)


def question_scorer(
    model_answer: str,
    ground_truth: str,
) -> bool:
    def is_float(element) -> bool:
        try:
            float(element)
            return True
        except ValueError:
            return False

    if model_answer is None:
        model_answer = "None"

    # if gt is a number
    if is_float(ground_truth):
        print(f"Evaluating {model_answer} as a number.")
        normalized_answer = normalize_number_str(model_answer)
        return normalized_answer == float(ground_truth)

    # if gt is a list
    elif any(char in ground_truth for char in [",", ";"]):
        print(f"Evaluating {model_answer} as a comma separated list.")
        gt_elems = split_string(ground_truth)
        ma_elems = split_string(model_answer)

        # check length is the same
        if len(gt_elems) != len(ma_elems):
            warnings.warn(
                "Answer lists have different lengths, returning False.", UserWarning
            )
            return False

        # compare each element as float or str
        comparisons = []
        for ma_elem, gt_elem in zip(ma_elems, gt_elems):
            if is_float(gt_elem):
                normalized_ma_elem = normalize_number_str(ma_elem)
                comparisons.append(normalized_ma_elem == float(gt_elem))
            else:
                # we do not remove punct since comparisons can include punct
                comparisons.append(
                    normalize_str(ma_elem, remove_punct=False)
                    == normalize_str(gt_elem, remove_punct=False)
                )
        return all(comparisons)

    # if gt is a str
    else:
        print(f"Evaluating {model_answer} as a string.")
        return normalize_str(model_answer) == normalize_str(ground_truth)


def normalize_str(input_str, remove_punct=True) -> str:
    """
    Normalize a string by:
    - Removing all white spaces
    - Optionally removing punctuation (if remove_punct is True)
    - Converting to lowercase
    """
    no_spaces = re.sub(r"\s", "", input_str)
    if remove_punct:
        translator = str.maketrans("", "", string.punctuation)
        return no_spaces.lower().translate(translator)
    return no_spaces.lower()


def score(question_answer: str, prediction: str) -> bool:
    """The driver entry point: ``score(expected, prediction)``."""
    return question_scorer(prediction, question_answer)


_CANONICAL_CASES: list[tuple[bool, str, str, str]] = [
    # (expected, ground truth, prediction, label)
    (True, "1", "1.0", "number: 1.0 == 1"),
    (True, "50000", "$50,000", "number: $50,000 == 50000"),
    (True, "10000", "10,000", "number: comma group"),
    (True, "50", "50%", "number: percent suffix"),
    (True, "paris", "Paris.", "string: case and punctuation"),
    (True, "seagull", "sea gull", "string: spaces removed"),
    (True, "USA", "U.S.A.", "string: dotted abbreviation"),
    (True, "1; 2; 3", "1, 2, 3", "list: separator form"),
    (True, "1, 2, 3", "1, 2, 3", "list: exact"),
    (False, "1, 2, 3", "3, 2, 1", "list: order matters"),
    (False, "1, 2, 3", "1, 2", "list: length mismatch"),
    (False, "42", "The answer is 42.", "number: sentence wrapper rejected"),
    (False, "blue", "red", "string: different words"),
]


def _self_test() -> int:
    """Run the canonical examples; return the failure count."""
    failures = 0
    for expected, gt, pred, label in _CANONICAL_CASES:
        got = score(gt, pred)
        verdict = "ok  " if got == expected else "FAIL"
        if got != expected:
            failures += 1
        print(f"{verdict}  {label}: score({gt!r}, {pred!r}) -> {got}")
    if failures:
        print(f"{failures} case(s) failed")
    else:
        print(f"all {len(_CANONICAL_CASES)} canonical cases pass")
    return failures


if __name__ == "__main__":
    raise SystemExit(_self_test())
