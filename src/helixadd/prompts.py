"""Addition prompts, operand pairs and the carry."""
import random

# Four solved examples shown before every question.
PREFIX = (
    "calc: 31+45=76\n"
    "calc: 17+29=46\n"
    "calc: 52+86=138\n"
    "calc: 63+78=141\n"
)

def make_prompt(a, b, few_shot=True):
    """The prompt for a + b, with the four-example prefix or without it."""
    question = f"calc: {a}+{b}="
    if few_shot:
        return PREFIX + question
    return question

def is_carry(a, b):
    """True if the units digits add up to 10 or more."""
    return (a % 10) + (b % 10) >= 10

EXCLUDED = {(31, 45), (17, 29), (52, 86), (63, 78)}

def all_pairs():
    """Every pair (a, b) from 0 to 99, without the prefix examples and their swaps (9,992 pairs)."""
    pairs = []
    for a in range(100):
        for b in range(100):
            if (a,b) in EXCLUDED or (b, a) in EXCLUDED:
                continue
            pairs.append((a, b))
    return pairs

def sample_pairs(n, seed=0):
    """n random pairs, half with a carry and half without, in random order."""
    rng = random.Random(seed)
    if n % 2 != 0:
       raise ValueError(f"n must be even, got {n}")
    carry = [(a,b) for a,b in all_pairs() if is_carry(a,b)]
    no_carry = [(a,b) for a,b in all_pairs() if not is_carry(a,b)]
    chosen = rng.sample(carry, n//2) + rng.sample(no_carry, n//2)
    rng.shuffle(chosen)
    return chosen
