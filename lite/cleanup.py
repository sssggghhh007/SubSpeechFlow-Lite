"""Offline final pass over visible text only; no imports from the evaluator."""
from . import adjacent, ambient, brief, family


def refine(rows, lang):
    if not rows:
        return []
    # Recover split captions before measuring the speed of surviving cues.
    stable = family.refine(rows, lang)
    joined = adjacent.refine(stable, lang)
    cleaned = ambient.refine(joined, lang)
    return brief.refine(cleaned, lang) or rows
