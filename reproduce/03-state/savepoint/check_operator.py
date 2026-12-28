"""Test the archived erasure operator on constructed tensors without invoking a language model."""

import torch
from scripts import eval_memory_regime_4interventions as evaluator

assert __debug__
harness = evaluator._load_main_harness()
assert harness.size_preset("125m") == (768, 12, 12, 128, 64)
for shape in [(2, 3, 4, 5), (2, 3, 4, 5, 6)]:
    ram = {
        k: torch.full(shape, float(i + 1))
        for i, k in enumerate(("M0_c", "M1_s0", "M1_c", "M2_s1", "M2_s0", "M2_c"))
    }
    for k in ["d0", "d1", "d2"]:
        ram[k] = torch.tensor([float(k == "d1"), float(k == "d2")])
    for key in ["V", "S0_V", "S1_V"]:
        ram[key] = torch.zeros(2, 4, ram["M0_c"].numel() // 8)
    evaluator._hash_kolmo_recompute_views_inplace(ram)
    old = {k: v.clone() for k, v in ram.items()}
    for key in ["S0_V", "S1_V"]:
        assert old[key].count_nonzero() == old[key].numel()
    state = {"ram": ram}
    apply = evaluator.apply_ram_intervention_inplace
    assert apply(state, "normal") == 0
    assert all(torch.equal(ram[k], v) for k, v in old.items())
    assert apply(state, "corrupt_saved_frames_only") == 3
    for k in ("M1_s0", "M2_s1", "M2_s0", "S0_V", "S1_V"):
        assert ram[k].count_nonzero() == 0
    for k in ("M0_c", "M1_c", "M2_c", "d0", "d1", "d2", "V"):
        assert torch.equal(ram[k], old[k])
print(
    "Constructed tensors: saved planes cleared, live values and depths preserved. No inference."
)
