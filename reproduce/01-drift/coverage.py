from ast import literal_eval
from fractions import Fraction
from itertools import permutations, product
from pathlib import Path

if not __debug__:
    raise RuntimeError("Run without -O")

source = Path(__file__).parent / "certificate/SpinProofs/RawWeightsData.lean"
data = source.read_text().split("def rawStepTable :", 1)[1].split(":=", 1)[1]
table = literal_eval(data.split("\n\n", 1)[0].strip().replace("![", "["))
states, alphabet = range(24), range(3)
edges = set(product(states, alphabet))
assert len(table) == 24 and all(len(row) == 3 for row in table)
assert all(sorted(col) == list(states) for col in zip(*table))


def periodic_edges(start, period):
    visited = set()
    for word in product(alphabet, repeat=period):
        state, pos = start, 0
        reached = set()
        while (state, pos) not in reached:
            reached.add((state, pos))
            symbol = word[pos]
            visited.add((state, symbol))
            state, pos = table[state][symbol], (pos + 1) % period
    return visited


def circuit(start):
    unused = [list(reversed(alphabet)) for _ in states]
    trail, reverse = [(start, None)], []
    while trail:
        state = trail[-1][0]
        if unused[state]:
            symbol = unused[state].pop()
            trail.append((table[state][symbol], symbol))
        else:
            _, symbol = trail.pop()
            if symbol is not None:
                reverse.append(symbol)
    return reverse[::-1]


def trace(start, word, transitions):
    state = start
    for symbol in word:
        yield state, symbol
        state = transitions[state][symbol]
    assert state == start


for start in states:
    word = circuit(start)
    path = list(trace(start, word, table))
    assert len(path) == 72 and set(path) == edges
    cumulative = set()
    counts = []
    for period in range(1, 5):
        cumulative.update(periodic_edges(start, period))
        counts.append(len(cumulative))
    if start == 0:
        expected = counts
        print("Start 0 circuit:", "".join(map(str, word)))
        print("Cumulative coverage by maximum period:", counts)
    assert counts == expected

word = circuit(0)
constant = periodic_edges(0, 1)
targets = [table[s][a] for s, a in trace(0, word, table)]


def destinations(start, instructions):
    ends = []
    for assignment in permutations(alphabet):
        current = start
        for symbol in instructions:
            current = table[current][assignment[symbol]]
        ends.append(current)
    return ends


changed = [sum(table[s][a] != table[s][p[a]] for s, a in edges)
           for p in permutations(alphabet)]
assert sorted(changed) == [0,48,48,48,72,72]
for initial in states:
    assert all(len(set(destinations(initial, [a]))) == 3 for a in alphabet)
    assert len(set(destinations(initial, [0,1]))) == 6
assert destinations(0, [0]) == [23,23,20,20,22,22]
ends = destinations(0, [0,1])
assert ends == [16,6,11,14,5,18]
print("Endpoints for 01 in lexicographic instruction order:", ends)
assert destinations(0, word) == [0,13,3,15,15,13]

faults, missed = 0, 0
for state, symbol in sorted(edges):
    for alternative in states:
        if alternative == table[state][symbol]:
            continue
        changed = [row.copy() for row in table]
        changed[state][symbol] = alternative
        current = 0
        for a, truth in zip(word, targets):
            current = changed[current][a]
            if current != truth:
                break
        else:
            raise AssertionError((state, symbol, alternative))
        faults += 1
        missed += (state, symbol) not in constant
assert expected == [9, 32, 63, 72]
assert faults == 72 * 23 and missed == 1449
print("Single-entry changes detected by the circuit:", faults)
print("Single-entry changes missed by constant words:", missed)


def avoiding_count(omitted, length):
    counts = [1] + [0] * 23
    for _ in range(length):
        following = [0] * 24
        for state, symbol in edges:
            if (state, symbol) != omitted:
                following[table[state][symbol]] += counts[state]
        counts = following
    return sum(counts)


def mean_coverage(length):
    return len(edges) - Fraction(sum(avoiding_count(edge, length) for edge in edges),
                                 3**length)


assert mean_coverage(1) == 1
assert mean_coverage(2) == 2
mean = mean_coverage(72)
assert round(1000 * mean) == 45459
print("Expected distinct edges, 72 uniform independent moves:", float(mean))


def discrepancies(machine):
    state = 0
    steps = set()
    for j, (a, correct) in enumerate(zip(word, targets), 1):
        state = machine[state][a]
        if state != correct:
            steps.add(j)
    return steps


checks = {1,4,7,10,14,18,21,25,28,30,33,34,37,39,44,49,52,55,57,60,63,65,69,72}
for exchange in (False, True):
    cases = {}
    for i, a in sorted(edges):
        for j in states:
            if j == i or (exchange and j < i):
                continue
            changed = [row.copy() for row in table]
            changed[i][a] = table[j][a]
            if exchange:
                changed[j][a] = table[i][a]
            cases[i,a,j] = discrepancies(changed)
    assert len(cases) == (828 if exchange else 1656)
    assert all(steps & checks for steps in cases.values())
    assert sum(72 not in steps for steps in cases.values()) == 459
    # A packing of disjoint nonempty discrepancy sets certifies optimality.
    # No assumption of interval structure or greedy optimality is needed.
    used = set()
    witness = []
    for key in sorted(cases, key=lambda k: (max(cases[k]), len(cases[k]), k)):
        if used.isdisjoint(cases[key]):
            used.update(cases[key])
            witness.append(key)
    assert len(witness) == len(checks) == 24
    print("Exchange" if exchange else "Redirect", len(cases), "faults, 459 endpoint misses")
    print("Disjoint witnesses (source, symbol, other source):", witness)
    print("First witness discrepancy positions:", sorted(cases[witness[0]]))
