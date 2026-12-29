"""Subtraction prompts: a - b with a >= b, so every answer is a number from 0 to 99 (one token)."""
import random

PREFIX = (
    "calc: 76-45=31\n"
    "calc: 46-29=17\n"
    "calc: 86-52=34\n"
    "calc: 61-38=23\n"
)
EXCLUDED = {(76, 45), (46, 29), (86, 52), (61, 38)}
A_POS, B_POS, EQ = 40, 42, 43          # as in addition (checked in notebook 20)


def make_prompt(a, b, few_shot=True):
    """The prompt for a - b, with the four-example prefix or without it."""
    question = f"calc: {a}-{b}="
    return PREFIX + question if few_shot else question


def answer(a, b):
    """The correct answer."""
    return a - b


def is_borrow(a, b):
    """The units of a are smaller than the units of b, so the tens lose 1."""
    return a % 10 < b % 10


def all_pairs():
    """Every pair with a >= b from 0 to 99, without the prefix examples (5,046 pairs)."""
    return [(a, b) for a in range(100) for b in range(a + 1) if (a, b) not in EXCLUDED]


def sample_pairs(n, seed=0):
    """n pairs, half with a borrow and half without."""
    if n % 2:
        raise ValueError(f"n must be even, got {n}")
    rng = random.Random(seed)
    pairs = all_pairs()
    borrow = [p for p in pairs if is_borrow(*p)]
    no_borrow = [p for p in pairs if not is_borrow(*p)]
    chosen = rng.sample(borrow, n // 2) + rng.sample(no_borrow, n // 2)
    rng.shuffle(chosen)
    return chosen
