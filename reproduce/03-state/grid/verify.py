import itertools
import random
from unittest.mock import patch

assert __debug__
import exp23_shared_unknowns_nvme as discovery
import exp_consequence_spike_graph as graph


def identification():
    world = discovery.make_hidden_2factor_world()
    anchor = discovery.run_active_anchor_discovery_2factor
    trials = [anchor(world, s) for s in range(8002, 8022)]
    assert sum(t["exact_all_80_recovered"] for t in trials) == 14
    assert trials[0]["total_queries"] == 30289 and trials[0]["exact_all_80_recovered"]
    axes = trials[0]["axes"]
    lib = discovery.make_random_library_2factor(48, 32, random.Random(9205))
    ask = discovery.query_2factor_opaque

    def corrupt_second_call():
        calls = itertools.count(1)

        def read(*args, **kwargs):
            return ask(*args, **kwargs) ^ int(next(calls) == 2)

        return patch.object(discovery, "query_2factor_opaque", read)

    for fault in [False, True]:
        with corrupt_second_call() if fault else patch.object(discovery, "query_2factor_opaque", ask):
            bits, grid, _ = discovery.extract_discovered_160bit_state(world, lib, axes)
        values = [b + 2*c for b, c in zip(bits[::2], bits[1::2])]
        errors = [sum(discovery.eval_pair_gf4(values[i], values[j+48], k) != ask(world, lib, r, k)
                      for (i, j), r in grid.items()) for k in (0, 1)]
        assert errors == [0, 1536 * int(fault)]
        with corrupt_second_call() if fault else patch.object(discovery, "query_2factor_opaque", ask):
            audit = discovery.verify_q168_fault_tolerant_hamming(world, axes, num_libraries=1)
        assert audit["total_trials"] == 169
        assert audit["misidentifications"] == audit["reconstructed_table_mismatches"] == 0
        print("flipped second reply", fault, "audit errors 0/169, table errors before/after", errors)


def repair_shift_with_known_table_and_axes():
    replies = set(range(4))

    def edited(u, v):
        return discovery.eval_pair_gf4(u, v, 1)

    n = 0
    for u, v in itertools.product(replies, repeat=2):
        decoder = {edited(u ^ c, v ^ c): c for c in replies}
        assert len(decoder) == 4
        for c in replies:
            y = edited(u ^ c, v ^ c)
            for received in itertools.product(replies, repeat=3):
                if received.count(y) < 2:
                    continue
                first, second, third = received
                winner = first if first == second else third
                assert decoder[winner] == c
                n += 1
    assert n == 640
    print("anchor triples corrected", n)


def revision():
    work = graph.build_workload(seed=88130)
    deps = graph.build_dependency_index(work)
    stream = graph.build_event_stream(work, seed=88130)
    ref = graph.run_arm0_naive(work, stream)
    truth = ref["history"]
    changes = sum(a != b for before, after in zip([ref["init_out"]] + truth, truth)
                  for a, b in zip(before, after))
    assert changes == 1429
    for run, errors in [(graph.run_arm2_present_output_merge, 8185),
                        (graph.run_arm4_triple_compound, 0)]:
        result = run(work, stream, deps)
        audit = graph.evaluate_against_truth(result, truth, stream, work["silent_pairs"])
        assert audit["total_route_evals"] == 76800 and audit["total_mismatches"] == errors
        targeted = 0
        for t, event in enumerate(stream):
            if event["is_silent_lesson_edit"]:
                pair = work["silent_pairs"][event["silent_id"]]
                targeted += any(result["history"][t][pair[k]] != truth[t][pair[k]]
                                for k in ("route_a", "route_b"))
        assert targeted == (10 if errors else 0)
        if not errors:
            assert result["stream_operators_woken"] == 1446
        print(run.__name__, "errors", errors, "target pairs missed", targeted,
              "route updates", result["stream_operators_woken"], "actual changes", changes)


if __name__ == "__main__":
    identification()
    repair_shift_with_known_table_and_axes()
    revision()
