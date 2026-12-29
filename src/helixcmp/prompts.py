"""max(a, b) prompts: the comparison task. The answer is a number token, like the sum."""
import random

EXAMPLES = [(31, 45), (78, 29), (52, 58), (64, 64)]
PREFIX = "".join(f"calc: max({a},{b})={max(a, b)}\n" for a, b in EXAMPLES)
EXCLUDED = set(EXAMPLES)


def make_prompt(a, b, few_shot=True):
    """The prompt for max(a, b), with the four-example prefix or without it."""
    question = f"calc: max({a},{b})="
    return PREFIX + question if few_shot else question


def answer(a, b):
    """The correct answer."""
    return max(a, b)


def all_pairs():
    """Every pair from 0 to 99, without the prefix examples (9,996 pairs)."""
    return [(a, b) for a in range(100) for b in range(100) if (a, b) not in EXCLUDED]


def sample_pairs(n, seed=0):
    """n random pairs, half with a > b and half with a < b. Pairs with a = b are left out."""
    if n % 2:
        raise ValueError(f"n must be even, got {n}")
    rng = random.Random(seed)
    pairs = all_pairs()
    a_big = [p for p in pairs if p[0] > p[1]]
    b_big = [p for p in pairs if p[0] < p[1]]
    chosen = rng.sample(a_big, n // 2) + rng.sample(b_big, n // 2)
    rng.shuffle(chosen)
    return chosen
