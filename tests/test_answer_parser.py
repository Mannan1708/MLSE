import pytest
from src.parsing.answer_parser import AnswerParser, ExtractedAnswer


def test_parser_exact_single_letter():
    res = AnswerParser.parse("B")
    assert res.choice == "B"
    assert res.confidence == 1.0


def test_parser_explicit_prefix():
    res = AnswerParser.parse("After careful thought, Answer: C")
    assert res.choice == "C"
    assert res.pattern_used.startswith("explicit_prefix")


def test_parser_concluding_statement():
    res = AnswerParser.parse("Analyzing the options... Therefore, (A).")
    assert res.choice == "A"
    assert res.pattern_used.startswith("concluding_statement")


def test_parser_markdown_bold():
    res = AnswerParser.parse("The most appropriate choice is **D**.")
    assert res.choice == "D"
    assert "bold_markdown" in res.pattern_used


def test_parser_multiline_cot():
    cot = (
        "Let's break down the problem:\n"
        "1. Option A is incorrect because...\n"
        "2. Option B is plausible.\n"
        "3. Option C has a contradiction.\n"
        "Thus, Choice B is the correct option."
    )
    res = AnswerParser.parse(cot)
    assert res.choice == "B"


def test_parser_unparseable():
    res = AnswerParser.parse("I don't know the answer to this question.")
    assert res.choice is None
    assert res.is_ambiguous is True
