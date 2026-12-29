from collections import Counter
from itertools import permutations, product
from math import factorial, prod

if not __debug__:
    raise RuntimeError("Run without -O")


def logical(store, frame):
    output = [None] * len(store)
    for name, value in zip(frame, store):
        output[name] = value
    return tuple(output)


def count_images(store):
    return factorial(len(store)) // prod(factorial(n) for n in Counter(store).values())


def restore(store, saved, live):
    return tuple(store[saved.index(name)] for name in live)


def check(size, alphabet):
    frames = list(permutations(range(size)))
    total = wrong = 0
    for store in product(alphabet, repeat=size):
        images = {logical(store, p) for p in frames}
        assert len(images) == count_images(store)
        for saved, live in product(frames, repeat=2):
            expected = logical(store, saved)
            transported = restore(store, saved, live)
            assert logical(transported, live) == expected
            naive = logical(store, live)
            different = [name for name in range(size) if naive[name] != expected[name]]
            assert bool(different) == any(store[i] != store[saved.index(live[i])]
                                          for i in range(size))
            total += 1
            wrong += bool(different)
    print(size, "names,", len(alphabet), "values:", total, "cases,", wrong,
          "incorrect with unadjusted payloads,", 0, "incorrect after transport")
    return total, wrong


assert logical(("red", "blue"), (0, 1)) == ("red", "blue")
assert logical(("red", "blue"), (1, 0)) == ("blue", "red")
assert restore(("red", "blue"), (0, 1), (1, 0)) == ("blue", "red")
assert count_images((0, 0, 1, 1)) == 6
assert count_images((0, 1, 2, 3)) == 24
assert count_images((0, 0, 0, 0)) == 1
total, wrong = check(4, range(2))
assert total == 9216 and wrong == 6336


def permission_test():
    colors = (0,0,1,1)
    writable = (False,True,False,True)
    frames = list(permutations(range(4)))
    records = tuple(zip(colors,writable))
    assert count_images(records) == 24
    matched = distinguishable = 0
    for saved, live in product(frames,repeat=2):
        restored = restore(records,saved,live)
        assert logical(restored,live) == logical(records,saved)
        if logical(colors,saved) != logical(colors,live):
            continue
        matched += 1
        def flip(frame, name):
            cell = frame.index(name)
            return colors[cell] ^ writable[cell]
        distinguishable += any(flip(saved,k) != flip(live,k) for k in range(4))
    assert (matched,distinguishable) == (96,72)
    print("Identical reads:",matched,"ordered frame pairs, differing permitted writes:",distinguishable)


permission_test()


def observe(frames, commands):
    live, *saved = frames
    for cmd in commands:
        top = saved.pop(0)
        if cmd == "R":
            live = top
    return live


def signatures(frames, depth):
    return tuple(observe(frames, seq) for k in range(depth+1)
                 for seq in product("LR", repeat=k))


# The two physical snapshots are fixed, but their saved frames vary independently.
store = (0, 0, 1, 1)
images = sorted({logical(store, p) for p in permutations(range(4))})
assert len(images) == 6
histories = [(store, top, bottom) for top, bottom in product(images, repeat=2)]
counts = [len({signatures(h, k) for h in histories}) for k in range(3)]
assert counts == [1, 6, 36]
assert len({(observe(h,"R"),observe(h,"LR")) for h in histories}) == 36
for h in histories:
    assert [observe(h, s) for s in ("LL","RL","LR","RR")] == [h[0],h[1],h[2],h[2]]
assert sum(signatures(h, 1) == signatures(g, 1) for i,h in enumerate(histories)
           for g in histories[:i]) == 90
print("Distinct read signatures at horizons 0, 1, 2:", counts)
print("Of 630 pairs, 90 first separate on the second pop.")
