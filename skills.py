"""
skills.py - things Eidith can DO, not just say: math, dice, coins, random numbers.

Math is solved safely: the sentence is turned into a formula ("12 times 7"
-> "12*7"), and Python's ast module checks that it only contains numbers
and + - * / ^ sqrt before calculating. We never use eval(), which would run
ANY code someone typed.
"""
import ast
import math
import operator
import random
import re

UNITS = {"zero": 0, "one": 1, "two": 2, "three": 3, "four": 4, "five": 5, "six": 6, "seven": 7, "eight": 8,
         "nine": 9, "ten": 10, "eleven": 11, "twelve": 12, "thirteen": 13, "fourteen": 14, "fifteen": 15,
         "sixteen": 16, "seventeen": 17, "eighteen": 18, "nineteen": 19}
TENS = {"twenty": 20, "thirty": 30, "forty": 40, "fifty": 50, "sixty": 60, "seventy": 70, "eighty": 80, "ninety": 90}
SCALES = {"hundred": 100, "thousand": 1000, "million": 1_000_000}


def words_to_numbers(text):
    """'twenty five plus a hundred' -> '25 plus 100'"""
    out, number, found = [], 0, False
    for word in re.findall(r"[a-z]+|\d+(?:\.\d+)?|\S", text.lower()):   # keep "20" whole
        # "three six" is two numbers, "twenty five" is one: a word only joins the number
        # before it if it's a smaller part of it (units after tens, or after hundreds)
        if found and (word in TENS and number % 100 or word in UNITS and number % 10 or
                      word in UNITS and UNITS[word] >= 10 and number % 100):
            out.append(str(number))
            number, found = 0, False
        if word in UNITS or word in TENS:
            number += UNITS.get(word, 0) + TENS.get(word, 0)
            found = True
        elif word in SCALES and (found or out and out[-1] == "a"):
            if not found:
                out.pop()          # "a hundred"
                number = 1
            number *= SCALES[word]
            found = True
        elif word == "and" and found:
            continue               # "one hundred and five"
        else:
            if found:
                out.append(str(number))
                number, found = 0, False
            out.append(word)
    if found:
        out.append(str(number))
    return " ".join(out)


# Phrases -> symbols. Order matters: longer phrases first.
MATH_WORDS = [
    (r"square root of\s*(\d+(?:\.\d+)?)", r"sqrt(\1)"),
    (r"\bsqrt(?: of)?\s+(\d+(?:\.\d+)?)", r"sqrt(\1)"),
    (r"half of\s*(\d+(?:\.\d+)?)", r"(\1/2)"),
    (r"double\s*(\d+(?:\.\d+)?)", r"(\1*2)"),
    (r"(\d+(?:\.\d+)?)\s*(?:percent|%)\s*of\s*(\d+(?:\.\d+)?)", r"(\1/100*\2)"),
    (r"add\s*(\d+(?:\.\d+)?)\s*(?:and|to|plus)\s*(\d+(?:\.\d+)?)", r"\1+\2"),
    (r"subtract\s*(\d+(?:\.\d+)?)\s*from\s*(\d+(?:\.\d+)?)", r"\2-\1"),
    (r"multiply\s*(\d+(?:\.\d+)?)\s*(?:by|and)\s*(\d+(?:\.\d+)?)", r"\1*\2"),
    (r"divide\s*(\d+(?:\.\d+)?)\s*by\s*(\d+(?:\.\d+)?)", r"\1/\2"),
    (r"(?<=\d)\s*multipl(?:y|e)(?: by)?\s*(?=\d)", "*"),         # "6 multiply 7", "9 multiple 3"
    (r"to the power of", "**"), (r"\bsquared\b", "**2"), (r"\bcubed\b", "**3"),
    (r"multiplied by", "*"), (r"\btimes\b", "*"), (r"divided by", "/"), (r"\bover\b", "/"),
    (r"\bplus\b", "+"), (r"\bminus\b", "-"), (r"(?<=\d)\s*x\s*(?=\d)", "*"), (r"\^", "**"),
]

OPERATORS = {ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul,
             ast.Div: operator.truediv, ast.Pow: operator.pow}


def _calculate(node):
    """Walk the formula tree. Anything that isn't a number or + - * / ** sqrt is refused."""
    if isinstance(node, ast.Expression):
        return _calculate(node.body)
    if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
        return node.value
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.USub):
        return -_calculate(node.operand)
    if isinstance(node, ast.BinOp) and type(node.op) in OPERATORS:
        left, right = _calculate(node.left), _calculate(node.right)
        if isinstance(node.op, ast.Pow) and (abs(right) > 100 or abs(left) > 1e6):
            raise ValueError("number too big")
        return OPERATORS[type(node.op)](left, right)
    if isinstance(node, ast.Call) and getattr(node.func, "id", None) == "sqrt" and len(node.args) == 1:
        return math.sqrt(_calculate(node.args[0]))
    raise ValueError("not allowed")


MATH_PREFIX = re.compile(
    r"^(?:(?:hey|so|ok|okay|um|eidith|quick|quickly|alright|now|and)[,\s]+)*"
    r"(?:whats|what(?:'s| is)?|how much is|how much|calculate|solve|compute|work out|"
    r"(?:can|could) you (?:calculate|solve|compute|do|tell me)|tell me|do you know)?\s*", re.IGNORECASE)
MATH_TOKEN = re.compile(r"\d+(?:\.\d+)?|[-+*/x^%()?.,!]|plus|minus|times|multiplied|divided|by|over|power|of|to|"
                        r"the|squared|cubed|square|root|half|double|percent|and|a|add|subtract|from|"
                        r"multiply|divide|" + "|".join(sorted(UNITS) + sorted(TENS) + sorted(SCALES)), re.IGNORECASE)


def is_math_question(text):
    """Is the WHOLE message a sum? ("what is one plus one", "whats 4 *8", "12 divided by 4?")
    Then she calculates it right away, whatever the classifier thinks."""
    if check_math(text):
        return True                    # "is 5 plus 5 ten?"
    rest = MATH_PREFIX.sub("", text.strip())
    if not rest or MATH_TOKEN.sub("", rest).strip():
        return False                   # other words left over: not just a sum
    try:
        return solve_math(rest) is not None
    except ZeroDivisionError:
        return True                    # "10 divided by 0" IS a sum (brain.py says why it can't be done)


CLAIM = re.compile(r"^(?:(?:is|does|so)\s+(.+?)\s+(?:equals?\s+(?:to\s+)?|=\s*|makes?\s+|is\s+)?|(.+?)\s*(?:=|equals?|makes)\s*)"
                   r"(-?\d+(?:\.\d+)?)\s*(?:,?\s*(?:right|correct|yes|no|true))?\s*\??$",
                   re.IGNORECASE)


def check_math(text):
    """'is 5 plus 5 ten?' -> ('5 + 5', 10, 10): the sum, its result, and the number they said.
    None if it isn't that kind of question."""
    match = CLAIM.match(words_to_numbers(text).replace(" ?", "?"))
    if not match:
        return None
    try:
        solved = solve_math(match.group(1) or match.group(2))
    except ZeroDivisionError:
        return None                    # "is 10 divided by 0 five?": answered as a normal sum (math_zero)
    if not solved:
        return None
    claimed = float(match.group(3))
    return solved[0], solved[1], int(claimed) if claimed.is_integer() else claimed


def solve_math(text):
    """'what is 12 times 7' -> ('12 × 7', 84). Returns None if there's no math in it.
    Raises ZeroDivisionError for division by zero."""
    formula = words_to_numbers(text)
    for pattern, symbol in MATH_WORDS:
        formula = re.sub(pattern, symbol, formula)
    # spaces kept between tokens: "5 + 5 10" is an error, not "5 + 510"
    formula = " ".join(re.findall(r"sqrt|\*\*|\d+(?:\.\d+)?|[-+*/()]", formula))
    if not re.search(r"\d", formula) or not re.search(r"sqrt|[-+*/]", formula):
        return None
    try:
        result = _calculate(ast.parse(formula, mode="eval"))
    except (SyntaxError, ValueError, TypeError, OverflowError, RecursionError):
        return None                    # (OverflowError: "1000000.5 to the power of 100" is too big for a float)
    if isinstance(result, float):
        result = int(result) if result.is_integer() else round(result, 4)
    formula = formula.replace(" ", "")
    shown = formula.replace("**", "^").replace("*", " × ").replace("/", " ÷ ").replace("+", " + ")
    shown = re.sub(r"(?<=\d)-", " - ", shown).replace("sqrt", "√")
    while shown.startswith("(") and shown.endswith(")") and _balanced(shown[1:-1]):
        shown = shown[1:-1]                    # "(9 ÷ 2)" -> "9 ÷ 2" (her lines add their own brackets)
    return shown, result


def _balanced(text):
    depth = 0
    for char in text:
        depth += {"(": 1, ")": -1}.get(char, 0)
        if depth < 0:
            return False
    return depth == 0


def flip_coin():
    return random.choice(["heads", "tails"])


def roll_dice(text):
    """'roll a d20' -> one 20-sided die; 'roll two dice' -> two 6-sided dice."""
    text = words_to_numbers(text)
    sides = re.search(r"\bd(\d+)\b|(\d+)[\s-]*sided", text)
    sides = int(sides.group(1) or sides.group(2)) if sides else 6
    count = re.search(r"(\d+)\s*(?:dice|die)\b", text)
    count = min(int(count.group(1)), 10) if count else 1
    rolls = [random.randint(1, max(sides, 2)) for _ in range(max(count, 1))]
    if len(rolls) == 1:
        return str(rolls[0])
    return f"{', '.join(map(str, rolls))} (that's {sum(rolls)} total)"


def pick_number(text):
    """'pick a number between 1 and 100' -> a random number in that range (default 1-10)."""
    text = words_to_numbers(text)
    found = re.search(r"(?:between|from)\s*(-?\d+)\s*(?:and|to|-)\s*(-?\d+)", text)
    low, high = (int(found.group(1)), int(found.group(2))) if found else (1, 10)
    low, high = min(low, high), max(low, high)
    return random.randint(low, high)
