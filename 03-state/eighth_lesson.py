from fractions import Fraction
from itertools import combinations_with_replacement


def response(history, multiplicities):
    diagonal = [Fraction(2)] + [Fraction(1)] * len(multiplicities)
    diagonal[-1] += history
    for i, count in enumerate(multiplicities):
        diagonal[i] += count
        diagonal[i + 1] += count
    for i in reversed(range(len(multiplicities))):
        diagonal[i] -= multiplicities[i] ** 2 / diagonal[i+1]
    return 1 / diagonal[0]


def check():
    if not __debug__:
        raise RuntimeError("Run without -O")
    from struct import pack
    assert len({pack(">e", 1 / (j + 2)) for j in range(64)}) == 64
    examined = 0
    for length in range(8):
        for choices in combinations_with_replacement(range(8), length):
            counts = [choices.count(i) for i in range(8)]
            assert response(0, counts) == response(63, counts)
            examined += 1
    assert examined == 6435
    print(examined, "multisets through seven lessons, endpoints agree")
    for chain in ([1]*8, [1]):
        answers = [response(j, chain) for j in range(64)]
        assert all(x > y for x, y in zip(answers, answers[1:]))
        print(len(chain), "edges, distinct scalar answers", len(set(answers)),
              "endpoints", answers[0], answers[-1])


if __name__ == "__main__":
    check()
