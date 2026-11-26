import re
from dataclasses import dataclass
from typing import Optional, List


@dataclass
class ExtractedAnswer:
    choice: Optional[str]  # 'A', 'B', 'C', 'D' or None
    raw_text: str
    confidence: float  # 0.0 to 1.0
    pattern_used: str
    is_ambiguous: bool = False


class AnswerParser:
    """
    Robust multiple-choice response parser capable of extracting categorical
    answers ('A', 'B', 'C', 'D') from diverse model generation formats,
    handling Chain-of-Thought reasoning, markdown decoration, and edge cases.
    """

    PATTERNS = [
        # Explicit answer designation (highest confidence)
        (re.compile(r"(?:answer|correct answer|correct option|choice|option)\s*(?:is|:)?\s*[\(\[]?([A-D])[\)\]]?(?:\.|\b|$)", re.IGNORECASE), 1.0, "explicit_prefix"),
        
        # Concluding statements (e.g., "Therefore, B", "Hence, the answer is (C)")
        (re.compile(r"(?:therefore|thus|hence|in conclusion|so|consequently),?\s*(?:the answer is\s*)?[\(\[]?([A-D])[\)\]]?(?:\.|\b|$)", re.IGNORECASE), 0.95, "concluding_statement"),
        
        # Markdown highlighted letter (e.g., **A** or *B*)
        (re.compile(r"\*\*([A-D])\*\*", re.IGNORECASE), 0.90, "bold_markdown"),
        
        # Parenthesized option at line termination or isolated (e.g., "(C)")
        (re.compile(r"(?:^|\s)\(([A-D])\)(?:\.|\s|$)", re.IGNORECASE), 0.85, "parenthesized"),
        
        # Plain letter following colon or equals
        (re.compile(r"(?::|=)\s*([A-D])(?:\.|\s|$)", re.IGNORECASE), 0.80, "colon_letter"),
    ]

    @classmethod
    def parse(cls, text: str) -> ExtractedAnswer:
        if not text or not isinstance(text, str):
            return ExtractedAnswer(None, str(text), 0.0, "none", True)

        cleaned = text.strip()

        # Check if the entire response is just a single character
        if cleaned.upper() in ["A", "B", "C", "D"]:
            return ExtractedAnswer(cleaned.upper(), text, 1.0, "exact_single_char")

        # Prioritize matching in the final lines / conclusion of the model generation
        lines = [line.strip() for line in cleaned.splitlines() if line.strip()]
        search_targets = []
        if len(lines) > 1:
            # Check the last 3 lines first (where LLMs usually conclude)
            search_targets.append("\n".join(lines[-3:]))
        search_targets.append(cleaned)

        for target in search_targets:
            for pattern, conf, name in cls.PATTERNS:
                matches = pattern.findall(target)
                if matches:
                    unique_matches = list(set(m.upper() for m in matches))
                    if len(unique_matches) == 1:
                        return ExtractedAnswer(
                            choice=unique_matches[0],
                            raw_text=text,
                            confidence=conf,
                            pattern_used=name,
                            is_ambiguous=False
                        )
                    else:
                        # If multiple matches, prefer the very last occurrence in text
                        last_match = matches[-1].upper()
                        return ExtractedAnswer(
                            choice=last_match,
                            raw_text=text,
                            confidence=conf * 0.8,
                            pattern_used=f"{name}_multimatch",
                            is_ambiguous=True
                        )

        # Fallback: scan for any standalone capital A, B, C, or D in the last line
        if lines:
            last_line = lines[-1]
            last_tokens = re.findall(r"\b([A-D])\b", last_line)
            if len(set(last_tokens)) == 1:
                return ExtractedAnswer(
                    choice=last_tokens[0],
                    raw_text=text,
                    confidence=0.6,
                    pattern_used="last_line_fallback"
                )

        # Unparseable response
        return ExtractedAnswer(choice=None, raw_text=text, confidence=0.0, pattern_used="unparseable", is_ambiguous=True)
