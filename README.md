# The Science of Consequence

*Three papers on reliable neural computation* · Felix Huber · 29 December 2026

[![Paper I DOI](https://img.shields.io/badge/Paper_I_DOI-10.5281%2Fzenodo.25746882-006964)](https://doi.org/10.5281/zenodo.25746882)
[![Paper II DOI](https://img.shields.io/badge/Paper_II_DOI-10.5281%2Fzenodo.25746961-006964)](https://doi.org/10.5281/zenodo.25746961)
[![Paper III DOI](https://img.shields.io/badge/Paper_III_DOI-10.5281%2Fzenodo.25758119-006964)](https://doi.org/10.5281/zenodo.25758119)

> The past is everything that happened. State is everything that can still make a difference.

| Read | Subtitle | Pages | Zenodo DOI (Concept DOI) | Verification (MIT) |
|---|---|---:|---|---|
| [Prologue](00-prologue.pdf) | Continuation equivalence across all three papers | 1 | — | [prologue.tex](prologue.tex) |
| [I · What Random Tests Miss](01-what-random-tests-miss.pdf) | Worst-Case Drift, Reversals and Certification in Recurrent Group Tracking | 16 | [10.5281/zenodo.25746882](https://doi.org/10.5281/zenodo.25746882) ([25746881](https://doi.org/10.5281/zenodo.25746881)) | [01-drift/](01-drift/README.md) · `coverage.py` · `certificate/` |
| [II · Move the Frame](02-move-the-frame.pdf) | Householder Reflection Limits, Savepoint Transport and Exact Revision State | 15 | [10.5281/zenodo.25746961](https://doi.org/10.5281/zenodo.25746961) ([25746960](https://doi.org/10.5281/zenodo.25746960)) | [02-frame/](02-frame/README.md) · `verify_paper2.py` · `lean/` |
| [III · Keep the State](03-keep-the-state.pdf) | What Must Survive Rollback, Machine Unlearning and Stateful Revision | 12 | [10.5281/zenodo.25758119](https://doi.org/10.5281/zenodo.25758119) ([25746983](https://doi.org/10.5281/zenodo.25746983)) | [03-state/](03-state/README.md) · `savepoint_replay.py` · `verify.py` |
| [Combined Volume](the-science-of-consequence.pdf) | Complete 44-page book with cross-linked bookmarks | 44 | — | [collect.py](collect.py) |

## Verify Without a GPU (3-Seed Real GPT-2 BPE Checkpoints Included)

Paper III ships **three independent 3.6M-parameter real GPT-2 BPE checkpoints** (`03-state/weights/swa_savepoint_gpt2_tiny_s{101,202,303}_q8.pt`, `3.91 MiB` each, `50,257`-token vocabulary + WikiText-103 prose) and a zero-download CPU verifier (`torch` + stdlib only):

```bash
python3 -B 03-state/savepoint_replay.py --all-seeds --assert-pass
```

Across all 3 seeds (`48/48` paired counterfactual histories, zero teacher forcing, `w=16`, evaluated at both `flen=32` and post-freeze `flen=64`), `normal` and `normal_chunked` (matched 16-token chunking, `max_diff <= 3.24e-5`) both pass **48/48**, zeroing saved frames drops rollback to **0/48** while keeping live/live-after-release/overwrite at **48/48**, permuting or clearing planes drops rollback and complete accuracy to **0/48**, donor saved-frame transplant (`swap_S0_only`) steers rollback to the donor **48/48** while keeping live-after-release on the host **48/48**, the two-level nested `release -> rollback` continuation (including direct inner rollback and a 24-token post-release filler `> w=16`) passes **48/48** with all three release gates active (`rel_ready = True`, `max p_rel ∈ [0.937, 1.000]`), and WikiText-103 prose triggers **0/6,144** stack operations (`prose_hold_min = 1.0`, `99.56–100.0%` transactional write skip).

## Full Offline Verification

All remaining proofs, enumerations, and statistical checks run offline from the repository root with Python 3.11+ (no network or training required):

```bash
(cd 01-drift && shasum -a 256 -c SHA256SUMS && python3 -B coverage.py)
(cd 02-frame && shasum -a 256 -c SHA256SUMS && python3 -B verify_paper2.py --skip-lean)
(cd 03-state && shasum -a 256 -c SHA256SUMS && python3 -B verify.py)
python3 -B min_consequence.py
```

*(Omit `--skip-lean` in `02-frame` when Lean 4 is installed locally.)*

## Highlights & Drop-In Diagnostics

- **Paper I (Detection):** Among 42 development and 17 transfer recurrent group-tracking networks (`DeltaProduct`, `PaTH`, `Spin`, `Householder`), post-training drift correction raised median random-input horizon ratio to `2.42` while leaving earliest constant-repeat ratio at `1.00`; `12/33` development and `6/14` transfer random gains failed earlier on repeats. Includes Lean-certified per-step nearest-center projection on `S_4` (seed 233) and the **Three-Check Post-Edit RNN Audit**.
- **Paper II (Invariance):** Proves the single-reflection ceiling ($N \le d+1$) and introduces the **Disjoint-Swap Reflection Stress Test** (`0/4` across tested $m \in \{2, 16, 128, 1{,}024, 8{,}192\}$ vs. `4/4` endpoint routing; `500/500` vs. `54/500` on Gaussian keys), savepoint frame transport (`6,336/9,216` fail in-place vs. `0/9,216` with transport), and exact point-revision state complexity (`(q-1)k \log_2 n` bits; `573` bits for 4 edits on $2^{20}$ writes).
- **Paper III (Construction):** Formalizes continuation equivalence across online-learning rollback (**Silent Lesson**: 64 present-identical ridge learners produce 64 distinct binary16 answers after one lesson; `0/256` weights-only vs. `241/256` & `244/256` with inverse precision), horizon-$h$ optimal policies (exact two-step regret `3/16 → 1/8 → 0` + 3-XOR non-Helly counterexample), sealed SCONE Tangrams ($N=640$: `70.63%` reversible ledger vs. `60.63%` no-ledger `E−`, $p=6.15\times 10^{-11}$, and `66.72%` last-op + latest-deletion `D`, $p=0.00223$; `-13.91 pp` / `-48.63 pp` under binding rotation), **shipped 3-seed real GPT-2 BPE 6-arm + nested `release -> rollback` CPU replay (`48/48`)** + 18M autonomous control (`48/48`), consequence-gated GPU memoization (`20.27×` CUDA-Graph), and fused Triton `Spin(4)` scans.

## Citation

Use GitHub's **Cite this repository** button ([CITATION.cff](CITATION.cff)) or copy the BibTeX entries below. Concept DOIs (`25746881`, `25746960`, `25746983`) always resolve to the latest version of each paper.

<details>
<summary>BibTeX (Papers I–III)</summary>

```bibtex
@misc{huber2026drift,
  author       = {Huber, Felix},
  title        = {What Random Tests Miss: Worst-Case Drift, Reversals and Certification in Recurrent Group Tracking},
  year         = {2026},
  publisher    = {Zenodo},
  doi          = {10.5281/zenodo.25746882},
  url          = {https://doi.org/10.5281/zenodo.25746882}
}

@misc{huber2026frame,
  author       = {Huber, Felix},
  title        = {Move the Frame: Householder Reflection Limits, Savepoint Transport and Exact Revision State},
  year         = {2026},
  publisher    = {Zenodo},
  doi          = {10.5281/zenodo.25746961},
  url          = {https://doi.org/10.5281/zenodo.25746961}
}

@misc{huber2026state,
  author       = {Huber, Felix},
  title        = {Keep the State: What Must Survive Rollback, Machine Unlearning and Stateful Revision},
  year         = {2026},
  publisher    = {Zenodo},
  version      = {1.2.1},
  doi          = {10.5281/zenodo.25758119},
  url          = {https://doi.org/10.5281/zenodo.25758119}
}
```

</details>

## Licensing

- **Manuscripts, PDFs, figures, prose, documentation, and original trained weights:** [MIT + No Capture License 1.1](LICENSE) (`LicenseRef-MITNC-1.1`).
- **Original verification, diagnostic, and reproduction scripts and Lean proofs:** standard [MIT License](LICENSE-CODE) (`SPDX-License-Identifier: MIT`), so any academic or industry group can run and adopt the diagnostic tests without friction.
- Third-party libraries, datasets, and upstream weights remain under their respective upstream licenses.
