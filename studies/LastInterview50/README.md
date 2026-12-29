# The Last Interview

[Four-page research note](LastInterview.pdf) · [Decision and design recorded before running the models](DESIGN.md) · [Clean replay](replay.log) · [Measured totals](audit.log)

**Takeaway for the trilogy.** Test whether the dependencies in rejected answers can teach a reusable part of the task. Recover the dictionary, test its meaning against a trusted implementation and pay separately for the questions that determine how writes compose. This is a private research prototype, not a production implementation.

## Run without the original model

You need Python 3, successor.py and one record. From this directory run

    printf '%s\n' 2223421b2f2b2549462449462a4948494749 | python3 -I -S -B successor.py records/1.bin

The first key goes from 3 to 8 to 7, remains 7 on inner release and returns to 3 on outer rollback. The other six keys stay fixed. Each read emits seven digits. The executable accepts valid, balanced, space-free hexadecimal traces, one per line. Bytes 0–69 decimal are opaque writes. Bytes 70, 71, 72 and 73 decimal begin, abort, release and read. An unset key reads 10. Only the provided well-formed trace grammar was tested. No integrity protection, authorization enforcement or durable user state is embedded. The tiny record contains a program for future inputs. The interpreter, live values and transaction stack are separate.

## Reproduce the full CPU runs

The archive contains the 50 fixed-depth weights used here and the original net.py from Final100. No training, network service, phone or GPU is necessary. For the recorded Mac Studio environment with dependencies cached, run

    OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 nice -n 15 uv run --offline --no-project --python 3.14 --with torch==2.16.0 --with numpy==2.5.5 --with scipy==1.18.1 python -B replay.py

Alternatively use a local Python with those libraries and run python3 -B replay.py. The replay uses scratch directories and compares the deterministic values and record bytes, excluding times. The recorded command used the same cached package versions without explicit version pins. Numeric results may depend on the CPU implementation. Use only trusted research archives.

* interview.py runs 50 original frozen checkpoints. One experiment is one model, with shared treatments. The opaque mapping differs per model. The same models occur in multiple comparisons. Repartitioned questions provide independent membership patterns, while duplicate packets repeat identical evidence. The 18 structured batches assume someone can supply legal groups.
* compile.py checks the dictionary, challenges all pairwise swaps, asks a synthetic trusted reference about its write rules and packs the result. The oracle checks complete packets using the true dictionary. It rejects duplicate actual keys. A Boolean accept or reject suffices for this audit. Its internal time is simulated local work. No cost for acquiring a trusted implementation is implied. The paired panel uses the original last-write law. The records additionally carry the answers to the separate five-query mixed-law task.
* blind.py passes only lists of seven opaque edit symbols and seven predicted digits to extract.py in a new interpreter. It checks the recovered records for the first 256 partial release replies, both unfiltered and after removing successful rows. This latter test was added after the main run. The reference filters errors, so the unfiltered control matters. Neither method needs the second half for fitting.
* verify.py and isolate.py start a fresh process per record for execution. The only working files are the record, interpreter and test driver. Process isolation tests data dependence, not adversarial security. The 512 pairs use the decoded table and a supplied last-write rule. Nested programs use the record's seven learned rule IDs. Outside a transaction writes replace values. Within a transaction repeated writes combine by the per-key law. Inner release merges into the parent. Outer release replaces touched globals only. Independent replay discards aborted sublists and reduces the remaining write sequences in order.
* audit.py computes the best alternative assignment two ways. It also checks all 16,384 policies on the actual five questions. The stability bound in audit.json is conservative. If a token occurs at most m times per packet and the best assignment has gap g, changing k reply digits cannot change the optimum when 2mk < g. This holds for a fixed choice of rows. Relabeling which rows enter a failed-only panel can invalidate the bound.
* [Raw interviews](raw/) · [Records](records/) · [Audit](audit.json) · [Installation](compilation.json) · [Isolated execution](isolated.json).

The primary causal comparison is recovering all 70 correspondences with varied versus repeated packets. The handwritten dictionary with known meanings remains a strong, slightly faster executor. The follow-up question is whether a learner can discover the latent primitive vocabulary in a task without supplied token boundaries, named output positions or a known bijection. Retire this method where the ordinary API already supplies the mapping, or refuse to install a candidate that fails the independent audit.
