# What does a machine owe its future?

Read [LastWrite.pdf](LastWrite.pdf) for the theorem, derivation and data. Private research prototype, separate from the three manuscripts. Nothing to install for the symbolic example beyond Python 3.10+.

## Try changing a million-write history

In the extracted directory run

    python3 -B query.py
    python3 -B query.py 1048575=69
    python3 -B query.py 0=drop 12345=27 1048574=68 1048575=drop

Only query.py, codec.py and million.bin are necessary. The 72-byte file alone carries the history-dependent state. The public parameters are 1,048,576 positions, seven keys, ten digits and a budget of four point edits. An event is ten times the zero-based key plus the digit. Each request is relative to the original. Output order is key zero through six. None denotes unset. The file assumes valid data and the stated public parameters. No accumulated edits or arbitrary rewind on that file.

## Reproduce

    python3 -Bu reproduce.py --symbolic
    python3 -Bu reproduce.py

The second command also runs the prior trained-checkpoint panel. Reference environment was arm64 Mac Studio CPU with Python 3.14.6, torch 2.16.0 and numpy 2.5.5 for that panel. Tectonic can rebuild the PDF from LastWrite.tex. The symbolic checks use only the standard library. The isolated query runs before copying over even the generator. Each regenerated result is compared to the included receipt.

- codec.py constructs, ranks, decodes and edits the sufficient record for positive point budgets. The working tables use more memory than the final file. This is a fixed-width result with shared parameters, unrelated to runtime, absolute program length or peak RAM.
- verify.py checks both directions of the equivalence on small universes against direct chronological replay. It checks every rank block's endpoints at several larger sizes. Its large example uses one frequent key and six sparse keys, with targeted edits exposing predecessors. Only the small instances exhaust histories and requests.
- rewind.py counts observable prefix paths and reconstructs every event on small instances by intervention. Its first version mistakenly permitted a no-op on an empty map. The one-key exhaustive check rejected this. The corrected recurrence starts after one compulsory write.
- bridge.py compares current-value queries with the original D arm on the same histories as Forget20/clock_test.py. The inputs explicitly supply addresses and digits. D checkpoints, train.py, weights.py and clock.json come from Forget20. No new fits or held-out claim. The first attempt to read one slot failed because the model selects its top two. The canonical probe presents the same event twice. Its learned truth table is unnecessary to the exact result. The host already knows the surviving binding.
- counts.json, rewind.json and bridge.json hold the numerical results. The study distinguishes reconstructing the required map from reproducing a neural model's logits, plasticity or internal state. None of the latter follows from this compact code.

The four-byte encoder is online, with batched working storage for the experiment. The point-edit encoder keeps bounded per-key lists before ranking. Neither the ordinal rank nor the replay proof needs to identify which keys a future user will ask about. All proofs in this note are on paper with executable checks. No external priority claim.
