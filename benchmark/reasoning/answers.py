"""Strict answer extraction and pass@k for the eight-completion protocol.

This is the scorer that produced the paper's AIME 2026 / GPQA Diamond pass@8 numbers; keep it
byte-for-byte in sync with the evaluation that generated published results."""

import math
import re



def _balanced_group(text, opening):
    """Return the contents and end of one LaTeX brace group, including nesting."""
    depth = 1
    position = opening + 1
    while position < len(text):
        char = text[position]
        if char == "\\":
            # Escaped braces are literal characters, not grouping delimiters.
            position += 2
            continue
        if char == "{":
            depth += 1
        elif char == "}":
            depth -= 1
            if depth == 0:
                return text[opening + 1 : position], position + 1
        position += 1
    return None


def _last_boxed(text):
    position, found, candidate = 0, False, None
    while match := re.search(r"\\boxed\s*\{", text[position:]):
        found = True
        opening = position + match.end() - 1
        group = _balanced_group(text, opening)
        if group is None:
            # An unfinished final box must not expose an earlier answer.
            return True, None
        candidate, position = group
        # Advance past the whole outer box, including any nested boxed command.
    return found, candidate


def _strip_scalar_formatting(candidate):
    candidate = candidate.strip()
    while candidate:
        previous = candidate
        if candidate.startswith("{"):
            group = _balanced_group(candidate, 0)
            if group is not None and group[1] == len(candidate):
                candidate = group[0].strip()
        else:
            wrapper = re.match(r"\\(?:text|mathrm|mathbf)\s*\{", candidate)
            if wrapper:
                group = _balanced_group(candidate, wrapper.end() - 1)
                if group is not None and group[1] == len(candidate):
                    candidate = group[0].strip()
        if candidate == previous:
            break
    return candidate


def _scalar_answer(candidate, kind):
    if candidate is None:
        return ""
    candidate = _strip_scalar_formatting(candidate)
    if kind == "gpqa":
        return candidate.upper() if re.fullmatch(r"[A-Da-d]", candidate) else ""
    return str(int(candidate)) if re.fullmatch(r"[0-9]{1,3}", candidate) else ""


def _leading_plain_answer(text, kind):
    """Accept one answer atom, never a prefix of a number or math expression."""
    text = text.lstrip().split("\n", 1)[0]
    dollar = text.startswith("$")
    if dollar:
        text = text[1:].lstrip()
    match = re.match(r"([A-Da-d]|[0-9]+)", text)
    if match is None:
        return ""
    candidate = match.group(1)
    remaining = text[match.end():]
    if remaining and (remaining[0].isalnum() or remaining[0] == "_"):
        return ""
    rest = remaining.lstrip()
    if dollar:
        if not rest.startswith("$"):
            return ""
        rest = rest[1:].lstrip()
    # Slashes, decimal points, thousands separators, and arithmetic continue the
    # value. Reject them rather than accepting an initial integer as the answer.
    if re.match(r"(?:[/÷∕⁄+\-*×^=%]|[.,:]\s*[0-9]|\\(?:frac|dfrac|tfrac|div|cdot)\b)", rest):
        return ""
    return _scalar_answer(candidate, kind)


def _gpqa_leading_letter(text):
    """Read an explicitly introduced option label, including Markdown emphasis."""
    value = text.lstrip()
    # These can close a bold Answer: label or open a bold answer value.
    value = re.sub(r"^(?:(?:\*{1,2}|_{1,2}|`)\s*)+", "", value)
    closing = None
    for opening, end in (("\\(", "\\)"), ("$", "$"), ("(", ")"), ("[", "]")):
        if value.startswith(opening):
            value = value[len(opening):].lstrip()
            closing = end
            break
    match = re.match(r"[A-Da-d]", value)
    if match is None:
        return ""
    answer, remainder = match.group().upper(), value[match.end():]
    if closing is not None:
        remainder = remainder.lstrip()
        if not remainder.startswith(closing):
            return ""
        remainder = remainder[len(closing):]
    # Remove closing emphasis before enforcing an actual lexical boundary.
    remainder = re.sub(r"^(?:\*{1,2}|_{1,2}|`)+", "", remainder)
    if remainder and (remainder[0].isalnum() or remainder[0] == "_"):
        return ""
    rest = remainder.lstrip()
    # A single option must not become the first item of a multiple-answer value.
    next_option = r"(?:\*{1,2}|_{1,2}|`|\$)*[A-D]\b"
    if re.match(r"(?:[/+*=^&]|or\b|and\s+" + next_option + r"|[,;]\s*" + next_option + r"|[-–—]\s*" + next_option + r")", rest, re.I):
        return ""
    # GPQA's C. 10 is a letter plus option text, not an AIME decimal number.
    return answer


def _extract_gpqa_answer(text):
    """Use the final response region and its last explicit answer declaration.

    Once R1 closes </think>, reasoning boxes cannot override the final response.
    Without that marker, extend a formal line label or explicit final-answer label;
    narrative reasoning keeps the previous strict extraction contract.
    A box stays scalar-strict, and labels within a box cannot rescue an invalid
    outer value. No option word, option-list row, or semantic answer is inferred.
    """
    has_final_region = "</think>" in text
    scope = text.rsplit("</think>", 1)[-1]
    events, box_spans = [], []
    extended_declaration = False
    position = 0
    while match := re.search(r"\\boxed\s*\{", scope[position:]):
        start = position + match.start()
        opening = position + match.end() - 1
        group = _balanced_group(scope, opening)
        candidate, end = group if group is not None else (None, len(scope))
        events.append((start, _scalar_answer(candidate, "gpqa")))
        box_spans.append((start, end))
        position = end
        if group is None:
            break

    label = r"(?<!\w)(?:\*{1,2}|_{1,2})*(?:final\s+answer|(?:correct\s+)?answer)(?![A-Za-z0-9])(?:[ \t]*(?:\*{1,2}|_{1,2}))*\s*(?:is\b\s*:?\s*|[:=]\s*)"
    for match in re.finditer(label, scope, re.I):
        if not any(start <= match.start() < end for start, end in box_spans):
            prefix = scope[scope.rfind("\n", 0, match.start()) + 1:match.start()]
            formal_label = re.fullmatch(r"[ \t]*(?:[#>*_`]+[ \t]*)*(?:The[ \t]+)?", prefix, re.I) is not None
            explicit_final_label = re.search(r"final\s+answer", match.group(), re.I) is not None
            if has_final_region or formal_label or explicit_final_label:
                answer = _gpqa_leading_letter(scope[match.end():])
                extended_declaration = True
            else:
                answer = _leading_plain_answer(scope[match.end():], "gpqa")
            events.append((match.start(), answer))

    # Preserve an unambiguous final standalone letter, not an earlier option list.
    stripped = scope.rstrip()
    if stripped:
        last_line_start = stripped.rfind("\n") + 1
        last_line = stripped[last_line_start:].strip()
        if re.fullmatch(r"(?:\*{1,2}|_{1,2}|`|\$)*[A-Da-d](?:\*{1,2}|_{1,2}|`|\$)*[.]?", last_line):
            if not any(start <= last_line_start < end for start, end in box_spans):
                events.append((last_line_start, _gpqa_leading_letter(last_line)))
                extended_declaration = True
    if not has_final_region and not extended_declaration:
        # Implicit R1 thinking at a length cap has no </think> marker. Do not
        # newly interpret a tentative C. 10 thousands of tokens before the cap.
        return _extract_existing_answer(text, "gpqa")
    return max(events, default=(0, ""), key=lambda item: item[0])[1]


def _extract_existing_answer(text, kind):
    found_box, boxed = _last_boxed(text)
    if found_box:
        # Even an invalid final box outranks every earlier box/plain answer.
        return _scalar_answer(boxed, kind)
    matches = []
    for match in re.finditer(r"\b(?:final\s+answer|answer)\s*(?:is|:|=)\s*", text, re.I):
        matches.append((match.start(), _leading_plain_answer(text[match.end():], kind)))
    # Preserve the existing standalone-answer form, but inspect the whole value.
    # Invalid standalone numeric expressions must not rescue an earlier answer.
    for match in re.finditer(r"^[ \t]*([^\n]+?)[ \t]*$", text, re.M):
        line = match.group(1).strip()
        if re.fullmatch(r"[A-Da-d][.]?|\$?[+-]?[0-9][0-9 \t.,/+*^eE-]*\$?", line):
            if line.endswith("."):
                line = line[:-1]
            if line.startswith("$") and line.endswith("$"):
                line = line[1:-1]
            matches.append((match.start(), _scalar_answer(line, kind)))
    return max(matches, default=(0, ""), key=lambda item: item[0])[1]


def extract_answer(text, kind):
    if kind == "gpqa":
        return _extract_gpqa_answer(text)
    return _extract_existing_answer(text, kind)


def pass_at_k(correct, n, k=8):
    if n < k:
        raise ValueError(f"pass@{k} requires at least {k} completions; got {n}")
    if not 0 <= correct <= n:
        raise ValueError("invalid correct count")
    return 1.0 if n - correct < k else 1.0 - math.comb(n - correct, k) / math.comb(n, k)


def score_questions(records, k=8):
    grouped = {}
    for row in records:
        grouped.setdefault(str(row["id"]), {})[row["sample_id"]] = bool(row["correct"])
    scores = [pass_at_k(sum(v.values()), len(v), k) for v in grouped.values()]
    if not scores:
        raise ValueError("no predictions")
    return {
        "metric": f"pass@{k}",
        "score": 100 * sum(scores) / len(scores),
        "questions": len(scores),
        "completions": sum(map(len, grouped.values())),
    }
