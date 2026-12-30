"""Перевірка обґрунтованості відповіді (eval/citations.py)."""
from eval.citations import check_citations

OBS = ['<fragment source="[[409 Conflict і 412 Precondition Failed#Чим вони відрізняються]]" '
       'path="Коди стану/409 Conflict і 412 Precondition Failed.md" distance="0.2">...</fragment>']


def test_valid_citations_are_grounded():
    answer = ("412 означає хибну умову [[409 Conflict і 412 Precondition Failed#Чим вони відрізняються]], "
              "див. також [[409 Conflict і 412 Precondition Failed]].")
    assert check_citations(answer, OBS) == {"cited": 2, "valid": 2, "invalid": [], "grounded": True}


def test_citation_to_unseen_note_is_invalid():
    # посилання на нотатку, якої агент не отримував у спостереженнях
    result = check_citations("Факт [[Коди успіху 2xx#202 Accepted]].", OBS)
    assert result["invalid"] == ["Коди успіху 2xx#202 Accepted"] and result["grounded"] is False


def test_answer_without_citations_is_not_grounded():
    assert check_citations("У базі знань немає інформації.", OBS)["grounded"] is False


def test_lookalike_letters_are_not_valid():
    # модель може «зісковзнути» на кирилицю: «Пре» замість латинських «Pre»
    fake = "409 Conflict і 412 \u041f\u0440\u0435condition Failed#Чим вони відрізняються"
    result = check_citations(f"Факт [[{fake}]].", OBS)
    assert result["invalid"] == [fake] and result["grounded"] is False
