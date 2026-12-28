from pathlib import Path
import ast
import re
import numpy as np
import torch

text = Path("SpinProofs/RawWeightsData.lean").read_text(encoding="utf-8")
scale = int(re.search(r"def rawScale : ℕ := (\d+)", text)[1])
assert scale == 65536

def array(name):
    value = text.split("def " + name + " :", 1)[1].split(":=", 1)[1].split("\n\n", 1)[0]
    return np.array(ast.literal_eval(value.strip().replace("![", "[")), dtype=np.int64)

with torch.serialization.safe_globals([np._core.multiarray._reconstruct, np.ndarray, np.dtype,
                                       np.dtypes.Int64DType, np.dtypes.Int32DType]):
    raw = torch.load("weights.pt", map_location="cpu", weights_only=True)
state = raw["state_dict"]
mapping = dict(init_raw="rawInitQ", gen_ql_raw="rawQLQ", gen_qr_raw="rawQRQ", gen_sign_logit="rawSignLogitQ")
assert set(state) == set(mapping)
np.testing.assert_array_equal(raw["step_table"], array("rawStepTable"))
def check(weights):
    n = 0
    for name, export in mapping.items():
        w = weights[name].detach().double().numpy()
        q = array(export)
        assert w.shape == q.shape and np.all(np.isfinite(w))
        error = np.max(np.abs(w * scale - q))
        if error > 0.5:
            raise ValueError(f"{name} outside the box")
        n += w.size
    assert n == 984
    return n

if not __debug__:
    raise RuntimeError("Run without -O")
print("parameters inside box", check(state), "transitions", array("rawStepTable").size)
for name in state:
    altered = {**state, name: state[name].clone() + 2 / scale}
    try:
        check(altered)
    except ValueError:
        print("rejected shifted tensor", name)
    else:
        raise AssertionError(name)
