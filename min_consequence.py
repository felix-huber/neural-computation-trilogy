"""Small CPU experiments for The Science of Consequence. Python 3.9+."""
import argparse
from fractions import Fraction as Q
from itertools import product
from random import Random
from time import perf_counter


def require(condition, message):
    if not condition:
        raise AssertionError(message)


def edit(stack, action):
    if action == "save" and len(stack) < 3:
        return stack + stack[-1:]
    if action == "undo" and len(stack) > 1:
        return stack[:-1]
    if action == "release" and len(stack) > 1:
        return stack[:-2] + stack[-1:]
    return stack


def explicit(steps):
    result = [0] * 9
    for path in product(range(4), repeat=len(steps)):
        stack, mass = (3,), 1
        for op, (weights, scale, bias) in zip(path, steps):
            mass *= weights[op]
            stack = edit(stack, ("hold", "save", "undo", "release")[op])
            stack = stack[:-1] + (scale * stack[-1] + bias,)
        depth = len(stack) - 1
        result[depth] += mass
        for i, value in enumerate(stack):
            result[(3, 4, 6)[depth] + i] += mass * value
    return tuple(result)


def scan_step(state, weights, scale=1, bias=0):
    d0, d1, d2, live0, top, live1, outer, inner, live2 = state
    hold, save, undo, release = weights
    pop = undo + release
    full = hold + save
    a = (hold + pop)*d0 + pop*d1
    b = save*d0 + hold*d1 + pop*d2
    c = save*d1 + full*d2
    u = (hold + pop)*live0 + undo*top + release*live1
    v = save*live0 + hold*live1 + undo*inner + release*live2
    w = save*live1 + full*live2
    return (a, b, c, scale*u + a*bias,
            save*live0 + hold*top + pop*outer, scale*v + b*bias,
            save*top + full*outer, save*live1 + full*inner, scale*w + c*bias)


def memory():
    twins = [(17, 21), (19, 21)]
    flat = [s[-1:] for s in twins]
    require(flat[0] == flat[1], "the live answers must match")
    answers = [edit(s, "undo")[-1] for s in twins]
    require(answers == [17, 19] and edit(flat[0], "undo") == edit(flat[1], "undo"),
            "one flat state cannot answer both rollbacks")
    print("1  Forgetting too much    same 21 today, rollback needs 17 or 19")

    rng = Random(27)
    state, steps = (1, 0, 0, 3, 0, 0, 0, 0, 0), []
    for _ in range(7):
        weights = [rng.randrange(1, 8) for _ in range(4)]
        step = (tuple(Q(w, sum(weights)) for w in weights), rng.choice([-1, 1, 2]), rng.randrange(-8, 9))
        steps.append(step)
        state = scan_step(state, *step)
        require(sum(state[:3]) == 1, "lost probability")
    require(state == explicit(steps), "scan differs from explicit paths")
    print(f"2  Exact scan             4^{len(steps)} = {4**len(steps):,} paths agree in all nine coordinates")

    def reuse(p):
        start = (0, 0, 1, 0, 0, 0, 7, 4, 2)
        freed = scan_step(start, (1-p, 0, 0, p))
        written = scan_step(freed, (0, 1, 0, 0), 0, 5)
        first = scan_step(written, (0, 0, 1, 0))
        second = scan_step(first, (0, 0, 1, 0))
        return tuple(s[3]+s[5]+s[8] for s in (written, first, second))

    for i in range(17):
        p = Q(i, 16)
        require(reuse(p) == (5, 2 + (1-p)*(4-2), 7), "wrong retired contribution")
    print("3  Retaining too much     release:", reuse(1), "  hold:", reuse(0))


def lesson(state, x, y):
    p, w = state
    p = p / (1 + p*x*x)
    return p, w + p*x*(y - x*w)


def three_machines():
    def probe(saved, silent_steps):
        register = edit((saved,), "save")[:-1] + (2,)
        learner = (Q(1), Q(0))
        for _ in range(silent_steps):
            learner = lesson(learner, 1, 0)
        return register[-1], learner[1], edit(register, "undo")[-1], lesson(learner, 1, 1)[1]

    a, b, c = probe(7, 0), probe(4, 0), probe(7, 7)
    require(a[:2] == b[:2] == c[:2] == (2, 0), "unequal present reads")
    require((a[2], b[2], c[2]) == (7, 4, 7), "wrong register restored")
    require((a[3], b[3], c[3]) == (Q(1,2), Q(1,2), Q(1,9)), "wrong gain")
    print("Three states             now     after rollback     after one lesson")
    for name, row in zip("ABC", (a,b,c)):
        print(f"  {name}                       {row[0]}            {row[2]}                  {row[3]}")


def learning():
    original = (Q(1), Q(0))
    branch = original
    for _ in range(7):
        branch = lesson(branch, 1, 0)
    partial = (branch[0], original[1])
    require(branch == (Q(1, 8), 0) and partial[1] == original[1], "detour was visible")
    clean = lesson(original, 1, 1)
    dirty = lesson(partial, 1, 1)
    require((clean[1], dirty[1]) == (Q(1, 2), Q(1, 9)), "silent lesson missed")
    print(f"4  Silent lesson          next weight: full {clean[1]}, weights alone {dirty[1]}")

    def fit(data, start=(1, 0, 1, 0, 0)):
        a, b, c, d, e = start
        for x, y, target in data:
            a, b, c = a+x*x, b+x*y, c+y*y
            d, e = d+x*target, e+y*target
        return a, b, c, d, e

    def solve(state):
        a, b, c, d, e = state
        return Q(c*d-b*e, a*c-b*b), Q(a*e-b*d, a*c-b*b)

    base = fit([(1, 1, 3)])
    # Proposition 4. Use the first fit to construct one lesson per desired readout.
    other = fit([(1, -1, 0)], base)
    require(solve(base) == solve(other), "current predictions differ")
    separated = False
    for u,v in ((0,0), (1,0), (0,1)):
        a,b,c,d,e = base
        x,y = a*u+b*v-d, b*u+c*v-e
        probe = [(x,y,1+x*u+y*v)]
        require(solve(fit(probe, base)) == (u,v), "wrong readout")
        separated |= solve(fit(probe, other)) != (u,v)
    require(separated, "one-lesson probes missed distinct precision states")
    left, right = [(1, 2, 5), (3, 1, 4)], [(2, -1, 1), (1, 3, 7)]
    a, b = fit(left, base), fit(right, base)
    merged = tuple(x+y-z for x,y,z in zip(a,b,base))
    pooled = fit(left+right, base)
    double = tuple(x+y for x,y in zip(a,b))
    require(merged == pooled and solve(double) != solve(pooled), "ancestor counted twice")
    saved = merged
    merged = fit([(2, 1, -40)], merged)
    require(solve(merged) != solve(pooled), "branch did nothing")
    merged = saved
    fresh = [(2, 3, 8)]
    restored, direct = fit(fresh, merged), fit(fresh, pooled)
    require(restored == direct, "future learning changed")
    drift = max(abs(x-y) for x,y in zip(solve(restored), solve(direct)))
    print(f"5  Three-way ridge merge  matches pooled fit; rollback + next lesson drift {float(drift):.6f}")


def draw(p, rng, n):
    samples = rng.choices(range(len(p)), weights=p, k=n)
    return tuple(samples.count(i)/n for i in range(len(p)))


def score(p, target):
    return 1 - sum((x-y)**2 for x,y in zip(p, target))/2


POLICIES = ("Always accept", "Validation", "Population oracle", "Validation + support")


def generations(rounds=100, trials=64):
    truth = (1/8,)*8
    start = (9/16,) + (1/16,)*7
    rows = [[[0., 0] for _ in POLICIES] for _ in range(rounds+1)]
    preserved_gains = kept = setbacks = 0
    accepted = harmed = losses = gains = collapsed = 0
    for seed in range(trials):
        validation = draw(truth, Random(seed+1000), 128)
        for i, policy in enumerate(POLICIES):
            rng, p = Random(seed), start
            target = truth if i == 2 else validation
            for t, row in enumerate(rows):
                if t:
                    q = draw(p, rng, 32)
                    require(all(x or not y for x,y in zip(p,q)), "lost outcome returned")
                    lost = q.count(0) > p.count(0)
                    better = score(q, target) > score(p, target)
                    if i == 0 or (better and (i != 3 or not lost)):
                        delta = score(q, truth) - score(p, truth)
                        if i == 1:
                            accepted += 1
                            harmed += delta < 0
                            losses += lost
                            gains += lost and delta > 0
                        if i == 3:
                            kept += 1
                            setbacks += delta < 0
                        p = q
                row[i][0] += score(p, truth)/trials
                row[i][1] += 0 in p
            if i == 0:
                collapsed += max(p) == 1
            if i == 3:
                preserved_gains += score(p, truth) > score(start, truth)
                require(min(p) > 0, "support lost")
    print("6  Recursive sampling     final mean     runs losing outcomes")
    for policy, (v,n) in zip(POLICIES, rows[-1]):
        print(f"   {policy:22} {v:.4f}             {n}/{trials}")
    print(f"   Always accept: {collapsed} runs ended at a single outcome.")
    print(f"   Validation: {accepted} updates, {harmed} score decreases, {losses} support losses, {gains} with score gains.")
    print(f"   Validation + support: {preserved_gains}/{trials} finished above the initial score. {setbacks}/{kept} accepted updates lowered it.")
    if (rounds, trials) == (100, 64):
        require((kept, setbacks) == (562, 70), "unexpected support-preserving update counts")
        require((collapsed, accepted, harmed, losses, gains, preserved_gains) ==
                (61,576,85,103,92,64), "unexpected paired update counts")
        require([(round(v,4),n) for v,n in rows[-1]] ==
                [(.5716,64),(.9742,58),(.9783,59),(.9914,0)], "unexpected terminal scores")
    return rows, trials


def chart(rows, trials):
    yield '<svg xmlns="http://www.w3.org/2000/svg" width="960" height="482" viewBox="0 0 960 482">'
    yield '<rect width="960" height="482" fill="white"/><g font-family="Helvetica, sans-serif" fill="#183348" font-size="19">'
    yield '<text x="5" y="28" font-size="25" font-weight="bold">A rising score can conceal the permanent loss of outcomes</text>'
    yield f'<text x="5" y="57">Eight outcomes  /  32 draws per generation  /  {trials} paired runs</text>'
    yield '<text x="5" y="102" font-weight="bold">Acceptance rule</text>'
    labels = ("Always accept", "Validation gain", "Population gain", "Validation gain")
    for panel, title in enumerate(("Mean population score", "Runs losing an outcome")):
        x = 209 + 376*panel
        yield f'<text x="{x}" y="102" font-weight="bold">{title}</text>'
        yield f'<text x="{x}" y="125" font-size="17">{"0.5 to 1.0" if not panel else f"0 to {trials} runs"}</text>'
        for i, name in enumerate(labels):
            bottom = 203 + i*76
            if not panel:
                yield f'<text x="5" y="{bottom-21}">{name}</text>'
                if i == 3:
                    yield f'<text x="5" y="{bottom+1}" fill="#006964" font-weight="bold">+ retain support</text>'
            yield f'<path d="M{x} {bottom-59}h244 M{x} {bottom}h244" stroke="#bccbcf"/>'
            values = [r[i][1]/trials if panel else 2*r[i][0]-1 for r in rows]
            points = " ".join(f"{x+244*t/(len(rows)-1):.1f},{bottom-59*v:.2f}" for t,v in enumerate(values))
            color = "#006964" if i == 3 else ("#A2391E" if panel else "#183348")
            end = f"{rows[-1][i][1]}/{trials}" if panel else f"{rows[-1][i][0]:.4f}"
            yield f'<polyline points="{points}" fill="none" stroke="{color}" stroke-width="3.5"/>'
            yield f'<circle cx="{x+244}" cy="{bottom-59*values[-1]}" r="5" fill="{color}"/>'
            yield f'<text x="{x+259}" y="{bottom-21}" fill="{color}" font-size="22" font-weight="bold">{end}</text>'
        for offset, label in ((0,"0"), (122,"Generation"), (244,str(len(rows)-1))):
            yield f'<text x="{x+offset}" y="464" text-anchor="middle" font-size="18">{label}</text>'
    yield '</g></svg>'


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--svg", help="save a new chart at this path")
    args = cli.parse_args()
    start = perf_counter()
    three_machines()
    memory()
    learning()
    results = generations()
    if args.svg:
        with open(args.svg, "x", encoding="utf-8") as file:
            print(*chart(*results), sep="\n", file=file)
    print(f"CPU demo complete in {perf_counter()-start:.3f} s")
