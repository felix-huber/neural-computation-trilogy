"""Compare authority-window arguments in llg_b revision f7d0872 on fresh CPU weights."""
from pathlib import Path
import json
import torch
from scripts.run_stateformer_125m_6arm_h100 import HashSavepointRAMLayer


def build(settings):
    torch.manual_seed(101)
    return HashSavepointRAMLayer(
        d=768, vocab_size=50257, dm=64, d_key=32, n_buckets=64,
        write_lags=(1, 2), hash_tied_tx=True, hash_local_wg=True,
        hash_shared_tx_payload=True, stack_free_heads=1, hash_residual_tx=True,
        hash_matrix_delta=True, hash_ctx_sp=settings["ram_hash_ctx_sp"],
        hash_auth_win=settings["ram_hash_auth_win"],
        hash_auth_maxpool=settings["ram_hash_auth_maxpool"],
    ).eval()


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Run without -O")
    torch.set_num_threads(1)
    data = Path(__file__).parent / "evidence" / "trained-scale.json"
    settings = json.loads(data.read_text())["window_settings"]
    a, b = [build(settings[k]) for k in ("training", "intervention")]
    assert a.hash_auth_win == b.hash_auth_win == 1
    assert a.hash_auth_maxpool and b.hash_auth_maxpool
    assert a.state_dict().keys() == b.state_dict().keys()
    assert all(torch.equal(v, b.state_dict()[k]) for k, v in a.state_dict().items())
    with torch.no_grad():
        x = torch.randn(2, 32, 768)
        tokens = torch.randint(0, 50257, (2, 32))
        for n in (1, 32):
            h = x[:, :n].contiguous()
            left, right = [m(h, h, tok_ids=tokens[:, :n], trace=True) for m in (a, b)]
            assert torch.equal(left[0], right[0])
            assert left[1].keys() == right[1].keys()
            keys = [k for k, v in left[1].items() if isinstance(v, torch.Tensor)]
            assert len(keys) == 19
            assert all(torch.equal(left[1][k], right[1][k]) for k in keys)
            print(n, "tokens, identical output and", len(keys), "state tensors")

