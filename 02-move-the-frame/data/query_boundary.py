import io
import json
import sys
import tarfile
from pathlib import Path

import torch

source = Path(sys.argv[1]).resolve()
sys.path.insert(0, str(source))
import run_branching_copy_marathon as test

r = test.r2
cpu = torch.device("cpu")
torch.set_num_threads(1)
torch.set_grad_enabled(False)
suite = test.build_branching_copy_suite(20269001)
with tarfile.open(sys.argv[2]) as archive:
    for seed in (17, 29, 43):
        name = f"ckpts_r2v3/spin_deltaswap_answer_only_s{seed}.pt"
        data = archive.extractfile(name).read()
        ck = torch.load(io.BytesIO(data), map_location=cpu, weights_only=True)
        assert ck["seed"] == seed and ck["variant"] == "spin_deltaswap"
        model = r.ControlledOrthonormalLM(ck["variant"]).eval()
        model.load_state_dict(ck["state_dict"])
        counts = {n: [0, 0, 0] for n in (0, 1, 2, 6, "other", "noop")}
        for pairs in suite.values():
            for pair in pairs:
                for arm in ("pa", "pb"):
                    p = pair[arm]
                    body = p["body_toks"]
                    names = p["all_vars"]
                    target, = [v for v in names if body[-6:] == r.encode_stmt_tokens("SET", v, p["env"][v])]
                    query = r.encode_query_tokens(target)
                    other = r.encode_query_tokens(p["live_vars"][0])
                    noop = r.encode_stmt_tokens("NOP", target, None)
                    ids = torch.tensor([[r.TOK2ID[a], r.TOK2ID[b]] for a, b in names])
                    keys = r.kron_pair_vecs(ids, model.bank_left, model.bank_right)[:, 1]
                    gold = torch.tensor([r.val_to_idx(p["env"][v]) for v in names])
                    for n, result in counts.items():
                        suffix = other if n == "other" else noop if n == "noop" else query[:n]
                        state = test.run_stream_final_state(model, body + suffix, cpu)
                        pred = (keys @ state @ model.val_codebook.T).argmax(-1)
                        _, logits = test.query_var_from_state(model, state, body[-32:], target, cpu)
                        result[0] += 1
                        result[1] += int(logits.argmax() == gold[names.index(target)])
                        result[2] += int(torch.equal(pred, gold))
        assert all(row[0] == 96 for row in counts.values())
        print(json.dumps({"seed": seed, "query_tokens_processed": counts}), flush=True)
