from __future__ import annotations

import argparse
import hashlib
import json
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent

EXPECTED_RECEIPT_SHA256: dict[str, str] = {
    "receipts/final_int4_223b_binary_cert.json": "e66fbb517028ee574fa93333a1a12d21a1ee64bdfa28535f987b407d25c4fd47",
    "receipts/paper2_a13_unprotected_birth_age_and_a18_chains.json": "0d56e4744b6b01658fa69a5bba1ddb6922fdf527fdd4994c14455b0868d4aec3",
    "receipts/paper2_a18_closing_edge_and_a13_id_namespace.json": "71d12645a7887f9f358a9ea4873182c9f5de6564e63c12f954f5c62b165ce6d7",
    "receipts/paper2_capacity_and_online_memory.json": "66c7dcc6d36092a8c3f9a14b8a9416331fdb1653aa3a93e1a912bc5689984643",
    "receipts/paper2_scopes_alias_randomized_and_traces.json": "6ca7693ae758cd88eb2f1a11a6a05405bd37e7fef5547971a9a8531554bcfc0b",
    "receipts/paper2_sibling_call_twins_and_depth_bound.json": "f14999ef2558fdf6fd785b68797d30135d9ec87390cfe4a119fb5f553b26acbe",
    "receipts/paper2_unified_4096_1m_hidden_intervention.json": "71523dc71821ae29a6a4eea5a4f57d9c84b4a211c4d63ecfaeba383dcb277a8e",
}

STANDARD_AXIOMS: frozenset[str] = frozenset({"propext", "Classical.choice", "Quot.sound"})

LEAN_SPECS: tuple[tuple[str, int, int, str, str], ...] = (
    (
        "lean/EditMonoid.lean",
        32,
        11,
        "exec_monoid ops s = exec_array ops s",
        "exec_monoid ops s = s",
    ),
    (
        "lean/Paper2CapacityAndOnlineCert.lean",
        89,
        14,
        "clampGate scale d = 15 * scale",
        "clampGate scale d = 0",
    ),
    (
        "lean/int4_223b_binary_cert.lean",
        16,
        8,
        "binary_223b_layout_and_scales_valid :",
        "binary_223b_layout_and_scales_valid : False ∧",
    ),
)

AUTHORED_TEXT_FILES: tuple[str, ...] = (
    "README.md",
    "metadata.txt",
    "reproduce.sh",
    "replay_core_tables.py",
    "verify_paper2.py",
    "source/move-the-frame.tex",
    "lean/EditMonoid.lean",
    "lean/Paper2CapacityAndOnlineCert.lean",
    "lean/int4_223b_binary_cert.lean",
)

FORBIDDEN_TOKENS: tuple[str, ...] = (
    "nob" + "el",
    "stadium_" + "smasher",
    "/" + "Users/",
    "/" + "Volumes/",
    "world-" + "first",
    "Attention-" + "level",
    "132-" + "step",
    "0.9" + "88",
)


def _sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _find_lean() -> str:
    found = shutil.which("lean")
    if found is not None:
        return found
    elan = Path.home() / ".elan" / "bin" / "lean"
    if elan.is_file():
        return str(elan)
    raise FileNotFoundError("lean binary not found on PATH or ~/.elan/bin/lean")


def _load_receipt(rel_path: str) -> dict[str, Any]:
    fp = ROOT / rel_path
    assert fp.is_file(), f"Missing receipt: {rel_path}"
    actual = _sha256_file(fp)
    expected = EXPECTED_RECEIPT_SHA256[rel_path]
    assert actual == expected, f"SHA-256 mismatch for {rel_path}: {actual} != {expected}"
    return json.loads(fp.read_text(encoding="utf-8"))


def _verify_hygiene_and_latex() -> dict[str, int]:
    for rel in AUTHORED_TEXT_FILES:
        fp = ROOT / rel
        assert fp.is_file(), f"Missing authored file: {rel}"
        raw = fp.read_text(encoding="utf-8")
        low = raw.lower()
        for tok in FORBIDDEN_TOKENS:
            assert tok.lower() not in low, f"Forbidden token {tok!r} in {rel}"

    tex = (ROOT / "source/move-the-frame.tex").read_text(encoding="utf-8")
    assert "Felix Huber" in tex
    # Check the reported results in the current edition, including the two-frame test.
    assert "Gaussian, all final values & 500 & 54/500 & 500/500" in tex
    assert "In-place restoration fails in 6,336 cases" in tex
    assert "Of 630 pairs" in tex and r"6\binom{6}{2}=90" in tex
    assert "Cutoff & Seed 17 & Seed 29 & Seed 43" in tex
    assert "Final newline &96/96&0/96&0/96" in tex
    assert "Three-token no-op comment &96/96&0/96&96/96" in tex
    assert "Qwen" not in tex and "Gemma" not in tex

    bib_keys = set(re.findall(r"\\bibitem\{([^}]+)\}", tex))
    cites: list[str] = []
    for grp in re.findall(r"\\cite[a-z]*\{([^}]+)\}", tex):
        cites.extend(k.strip() for k in grp.split(",") if k.strip())
    assert not (set(cites) - bib_keys), f"Missing citations: {sorted(set(cites) - bib_keys)}"

    labels = set(re.findall(r"\\label\{([^}]+)\}", tex))
    refs = re.findall(r"\\ref\{([^}]+)\}", tex)
    assert not (set(refs) - labels), f"Missing refs: {sorted(set(refs) - labels)}"

    stack: list[str] = []
    for m in re.finditer(r"\\(begin|end)\{([^}]+)\}", tex):
        kind, env = m.group(1), m.group(2)
        if kind == "begin":
            stack.append(env)
        else:
            assert stack and stack[-1] == env, f"Unbalanced env {env} vs {stack}"
            stack.pop()
    assert not stack, f"Unclosed envs: {stack}"

    depth = 0
    i = 0
    while i < len(tex):
        ch = tex[i]
        if ch == "\\" and i + 1 < len(tex):
            i += 2
            continue
        if ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            assert depth >= 0, f"Negative brace depth at {i}"
        i += 1
    assert depth == 0, f"Unbalanced braces: {depth}"
    return {
        "n_authored_checked": len(AUTHORED_TEXT_FILES),
        "n_bibitems": len(bib_keys),
        "n_labels": len(labels),
        "n_refs": len(refs),
    }


def _verify_lean_files(*, run_planted_faults: bool = True) -> dict[str, int]:
    lean_bin = _find_lean()
    total_theorems = 0
    total_axiom_certs = 0
    faults_rejected = 0

    for rel, exp_thms, exp_certs, fault_target, fault_repl in LEAN_SPECS:
        fp = ROOT / rel
        assert fp.is_file(), f"Missing Lean file: {rel}"
        src = fp.read_text(encoding="utf-8")
        assert "sorry" not in src and "native_decide" not in src and "import Mathlib" not in src
        n_thms = sum(1 for ln in src.splitlines() if ln.startswith("theorem "))
        n_ax = sum(1 for ln in src.splitlines() if ln.startswith("#print axioms "))
        assert n_thms == exp_thms, f"{rel}: expected {exp_thms} theorems, got {n_thms}"
        assert n_ax == exp_certs, f"{rel}: expected {exp_certs} #print axioms, got {n_ax}"

        res = subprocess.run([lean_bin, str(fp)], capture_output=True, text=True, check=False)
        assert res.returncode == 0, f"Lean failed on {rel}:\n{res.stdout}\n{res.stderr}"
        combined = res.stdout + "\n" + res.stderr
        assert "warning:" not in combined.lower(), f"Lean warnings in {rel}:\n{combined}"
        assert "sorryAx" not in combined and "Lean.ofReduceBool" not in combined

        ax_matches = list(
            re.finditer(
                r"'([^']+)' (does not depend on any axioms|depends on axioms: \[([^\]]*)\])",
                res.stdout,
                flags=re.MULTILINE,
            )
        )
        assert len(ax_matches) == exp_certs, f"{rel}: parsed {len(ax_matches)} axiom blocks != {exp_certs}"
        for m in ax_matches:
            if m.group(3) is not None:
                axioms = {a.strip() for a in m.group(3).split(",") if a.strip()}
                assert axioms <= STANDARD_AXIOMS, f"Non-standard axioms in {rel} ({m.group(1)}): {axioms}"

        total_theorems += n_thms
        total_axiom_certs += n_ax

        if run_planted_faults:
            assert fault_target in src, f"Planted fault target missing in {rel}"
            mutated = src.replace(fault_target, fault_repl, 1)
            with tempfile.TemporaryDirectory() as td:
                bad_fp = Path(td) / fp.name
                bad_fp.write_text(mutated, encoding="utf-8")
                bad_res = subprocess.run([lean_bin, str(bad_fp)], capture_output=True, text=True, check=False)
            assert bad_res.returncode != 0, f"Planted fault unexpectedly compiled in {rel}"
            faults_rejected += 1

    return {
        "lean_files": len(LEAN_SPECS),
        "lean_theorems_total": total_theorems,
        "lean_axiom_certs_total": total_axiom_certs,
        "lean_planted_faults_rejected": faults_rejected,
    }


def _verify_receipts(*, plant_fault: bool = False) -> dict[str, Any]:
    cap = _load_receipt("receipts/paper2_capacity_and_online_memory.json")
    a13 = _load_receipt("receipts/paper2_a13_unprotected_birth_age_and_a18_chains.json")
    a18c = _load_receipt("receipts/paper2_a18_closing_edge_and_a13_id_namespace.json")
    sc = _load_receipt("receipts/paper2_scopes_alias_randomized_and_traces.json")
    sib = _load_receipt("receipts/paper2_sibling_call_twins_and_depth_bound.json")
    uni = _load_receipt("receipts/paper2_unified_4096_1m_hidden_intervention.json")
    int4 = _load_receipt("receipts/final_int4_223b_binary_cert.json")

    if plant_fault:
        uni["per_seed"]["s17"]["all_registers_exact_twinA"] = "4095/4096"

    assert cap["part_a_zero_retraining_codebook_scaling"]["N2048_L4096"]["astra_2block_signed"]["repaired_exact_count"] == "12/12"
    assert cap["part_a_zero_retraining_codebook_scaling"]["N4096_L8192"]["astra_2block_signed"]["repaired_exact_count"] == "6/6"
    assert float(cap["part_b_online_bounded_memory"]["codebook_capacity_log2"]) == 115.0

    for s in ("s17", "s29", "s43"):
        d_uni = uni["per_seed"][s]
        assert d_uni["n_live_simultaneous"] == 4096 and d_uni["identical_suffix_length"] == 1000000
        assert d_uni["all_registers_exact_twinA"] == "4096/4096"
        assert d_uni["all_registers_exact_twinB"] == "4096/4096"

        for pw in ("p_write_0.0005", "p_write_0.005", "p_write_0.02"):
            d_a13 = a13["a13_unprotected_birth_tagged_1m_age_strata"][s][pw]
            assert d_a13["overall_exact_value_and_birth"] == "4096/4096"
            assert d_a13["total_fractional_gates"] == 0

        d_cl = a18c["a18_closing_edge_redirect_twins"][s]
        assert d_cl["n_pairs"] == 24 and d_cl["paired_exact_corrected_acc"] == 1.0
        assert d_cl["closing_edge_blind_paired_acc"] == 0.0

        d_id = a18c["a13_disjoint_id_namespace_equal_payload_interior_swap_and_a20_timing"][s]
        assert d_id["all_reads_exact_id_and_payload_twinA"] == "4096/4096"
        assert d_id["all_reads_exact_id_and_payload_twinB"] == "4096/4096"
        assert float(d_id["a20_alternating_pregenerated_timing_incl_queries"]["neural_over_indexed_time_ratio"]) > 190.0

        d_sc = sc["randomized_identical_opcode_paired_scopes_alias"][s]
        assert d_sc["n_pairs"] == 12 and d_sc["paired_identical_opcode_acc"] == 1.0
        for ctrl_val in d_sc["executed_oracles_paired"].values():
            assert ctrl_val == 0.0

    assert sib["cpython_verified_programs"] == 144 and sib["cpython_mismatches"] == 0
    assert sib["per_seed"]["s43"]["raw_nop_controls"]["d_scope"] == 1.0
    assert sib["per_seed"]["s43"]["raw_nop_scope_corruption_probe"]["raw_with_inner_nop"]["exact"] is False
    assert sib["per_seed"]["s43"]["raw_nop_scope_corruption_probe"]["corrected_skip_nop"]["exact"] is True

    s_i4 = int4["summary"]
    assert s_i4["binary_exact_bytes"] == 223 and s_i4["n_seeds_verified"] == 5 and s_i4["long_stream_len"] == 1000000
    assert s_i4["zero_float_in_c_runtime"] is True and s_i4["zero_sorry"] is True and s_i4["zero_native_decide"] is True

    return {"receipts_verified": len(EXPECTED_RECEIPT_SHA256)}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--test-planted-fault", action="store_true")
    ap.add_argument("--skip-lean", action="store_true")
    args = ap.parse_args()
    try:
        hyg = _verify_hygiene_and_latex()
        rec = _verify_receipts(plant_fault=args.test_planted_fault)
        lean_out = (
            {"lean_files": 0, "lean_theorems_total": 0, "lean_axiom_certs_total": 0, "lean_planted_faults_rejected": 0}
            if args.skip_lean
            else _verify_lean_files(run_planted_faults=True)
        )
    except AssertionError as exc:
        print(f"PAPER2_VERIFY_FAILED: {exc}", file=sys.stderr)
        sys.exit(1)
    print(
        f"PAPER2_VERIFY_ALL_OK receipts={rec['receipts_verified']}/7 "
        f"lean_files={lean_out['lean_files']}/3 lean_thms={lean_out['lean_theorems_total']} "
        f"lean_certs={lean_out['lean_axiom_certs_total']} "
        f"lean_faults_rej={lean_out['lean_planted_faults_rejected']}/3 "
        f"authored_hygiene={hyg['n_authored_checked']}/{hyg['n_authored_checked']}"
    )


if __name__ == "__main__":
    main()
