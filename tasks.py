"""Procedural tasks with short, exactly checkable answers.

Each task is a function (rng, level) -> (question, answer). Higher level = harder.
The answer is a short string; scoring is exact match after normalisation.
"""
import math
import random
import re
import string

ANSWER_INSTRUCTION = "Give the final answer inside <answer></answer> tags."


def _rand_word(rng, n):
    return "".join(rng.choice(string.ascii_lowercase) for _ in range(n))


def _add(rng, level):
    k, d = [(3, 2), (4, 3), (5, 4)][level]
    xs = [rng.randint(10 ** (d - 1), 10 ** d - 1) for _ in range(k)]
    return f"Compute {' + '.join(map(str, xs))}.", str(sum(xs))


def _mul(rng, level):
    da, db = [(2, 1), (2, 2), (3, 2)][level]
    a, b = rng.randint(10 ** (da - 1), 10 ** da - 1), rng.randint(10 ** (db - 1), 10 ** db - 1)
    return f"Compute {a} * {b}.", str(a * b)


def _sort(rng, level):
    n = [5, 8, 12][level]
    xs = [rng.randint(-99, 99) for _ in range(n)]
    return (f"Sort these numbers in ascending order, comma-separated: {', '.join(map(str, xs))}.",
            ",".join(map(str, sorted(xs))))


def _reverse(rng, level):
    w = _rand_word(rng, [5, 8, 12][level])
    return f"Write the string '{w}' backwards.", w[::-1]


def _count_char(rng, level):
    n = [12, 25, 45][level]
    c = rng.choice("abcde")
    s = "".join(rng.choice("abcdefgh") for _ in range(n))
    return f"How many times does the letter '{c}' appear in '{s}'?", str(s.count(c))


def _modular(rng, level):
    hi, m = [(30, 7), (200, 13), (2000, 37)][level]
    a, b, c = rng.randint(2, hi), rng.randint(2, hi), rng.randint(0, hi)
    return f"Compute ({a} * {b} + {c}) mod {m}.", str((a * b + c) % m)


def _binary(rng, level):
    x = rng.randint(*[(4, 31), (32, 255), (256, 4095)][level])
    return f"Convert {x} from decimal to binary (digits only, no prefix).", bin(x)[2:]


def _gcd(rng, level):
    hi = [60, 500, 5000][level]
    g = rng.randint(2, 12)
    a, b = g * rng.randint(2, hi // g + 2), g * rng.randint(2, hi // g + 2)
    return f"What is the greatest common divisor of {a} and {b}?", str(math.gcd(a, b))


def _caesar(rng, level):
    n, shift = [(4, 1), (6, 3), (8, 7)][level]
    w = _rand_word(rng, n)
    enc = "".join(chr((ord(ch) - 97 + shift) % 26 + 97) for ch in w)
    return f"Decode '{enc}', which was Caesar-shifted forward by {shift}.", w


def _digit_sum(rng, level):
    x = rng.randint(10 ** ([4, 8, 14][level] - 1), 10 ** [4, 8, 14][level] - 1)
    return f"What is the sum of the digits of {x}?", str(sum(map(int, str(x))))


def _second_largest(rng, level):
    n = [5, 9, 15][level]
    xs = rng.sample(range(-500, 500), n)
    return f"What is the second largest number in: {', '.join(map(str, xs))}?", str(sorted(xs)[-2])


def _vowel_strip(rng, level):
    w = _rand_word(rng, [6, 10, 15][level])
    return f"Remove all vowels (a, e, i, o, u) from '{w}'.", re.sub("[aeiou]", "", w) or "(empty)"


TASKS = {
    "add": _add, "mul": _mul, "sort": _sort, "reverse": _reverse, "count_char": _count_char,
    "modular": _modular, "binary": _binary, "gcd": _gcd, "caesar": _caesar,
    "digit_sum": _digit_sum, "second_largest": _second_largest, "vowel_strip": _vowel_strip,
}
LEVELS = (0, 1, 2)


def _trace_mul(m, ans):
    a, b = int(m[1]), int(m[2])
    hi, lo = a - a % 10, a % 10
    return f"{a} * {b} = {hi} * {b} + {lo} * {b} = {hi * b} + {lo * b} = {ans}."


def _trace_sort(m, ans):
    xs = sorted(int(x) for x in m[1].split(","))
    return "Going from smallest to largest: " + ", then ".join(map(str, xs)) + "."


def _trace_binary(m, ans):
    x, steps = int(m[1]), []
    while x:
        steps.append(f"{x} / 2 = {x // 2} remainder {x % 2}")
        x //= 2
    return "; ".join(steps) + f". Reading the remainders from last to first gives {ans}."


def _trace_digit_sum(m, ans):
    return " + ".join(m[1]) + f" = {ans}."


def _trace_count_char(m, ans):
    c, s = m[1], m[2]
    hits = [str(i + 1) for i, ch in enumerate(s) if ch == c]
    return (f"Scanning '{s}' for '{c}': found at positions {', '.join(hits)}." if hits
            else f"Scanning '{s}' for '{c}': not found.") + f" Count = {ans}."


def _trace_second_largest(m, ans):
    xs = sorted((int(x) for x in m[1].split(",")), reverse=True)
    return f"From largest to smallest: {', '.join(map(str, xs))}. The largest is {xs[0]}, the second largest is {xs[1]}."


TRACES = [  # (question pattern, worked-solution builder); only the tasks used by the calibrated schedule
    (r"Compute (\d+) \* (\d+)\.", _trace_mul),
    (r"ascending order, comma-separated: ([-\d, ]+)\.", _trace_sort),
    (r"Convert (\d+) from decimal to binary", _trace_binary),
    (r"sum of the digits of (\d+)\?", _trace_digit_sum),
    (r"letter '(\w)' appear in '(\w+)'", _trace_count_char),
    (r"second largest number in: ([-\d, ]+)\?", _trace_second_largest),
]


def worked_solution(question, answer):
    """Step-by-step target for SFT-with-reasoning: a templated derivation, then the tagged answer."""
    for pattern, trace in TRACES:
        m = re.search(pattern, question)
        if m:
            return f"Let's solve this step by step.\n{trace(m, answer)}\nThe answer is <answer>{answer}</answer>"
    raise ValueError(f"no worked-solution template for: {question[:60]}")


def make_split(task, level, n, seed, exclude=frozenset()):
    """n unique (question, answer) pairs, deterministic in seed, skipping questions in `exclude`."""
    rng = random.Random(f"{task}-{level}-{seed}")
    seen, out = set(exclude), []
    for _ in range(n * 50):
        q, a = TASKS[task](rng, level)
        if q not in seen:
            seen.add(q)
            out.append((f"{q}\n{ANSWER_INSTRUCTION}", a))
            if len(out) == n:
                break
    return out


def _normalise(s):
    return re.sub(r"\s+", "", s.strip().lower().strip(".'\""))


def extract_answer(text):
    found = re.findall(r"<answer>(.*?)</answer>", text, flags=re.S)
    return found[-1] if found else None


def score(completion, answer):
    """1.0 if the last <answer> tag in the completion matches the answer exactly, else 0.0."""
    pred = extract_answer(completion)
    return float(pred is not None and _normalise(pred) == _normalise(answer))
