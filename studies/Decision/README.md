# Answering, revising and restoring a decision

[Paper I, p. 17](../../01-drift/what-random-tests-miss.pdf#page=1) · [Paper II, p. 15](../../02-frame/move-the-frame.pdf#page=10) · [Paper III, p. 70](../../03-state/keep-the-state.pdf#page=1)

Run these commands from this directory. The first three require only Python 3. The last two also require Swift on macOS. None load a language model.

```sh
python3 -B worlds.py
python3 -B six.py
python3 -B check.py
python3 -B reload.py
python3 -B restart.py
```

* `worlds.py` enumerates six binary outing constraints. The winner partitions have 4, 28, 57 and 64 classes through zero, one, two and three toggles. A separate host calculation compares commit, rejection, rollback and selective reversal across 589,824 continuations. The program supplies the authorization bit.
* `six.py` verifies the six fixed readings from `search.py` with rational arithmetic and explicit E4M3 rounding. Among 2,016 learner pairs, 82 differ in five positions and 1,934 in six. Deleting any one of these readings loses the distance-five guarantee. This does not establish a lower bound for all possible reading designs. The earlier E15 study uses different probes.
* `check.py` recalculates selected entries from the [18 Unlock-15 receipts and three V8 records](../Unlock15/), device summaries and the reused 5,000-question panel. It compares both E10 arms under the same ring treatment. The stored E5 probe results only bound access with the fitted readout.
* `reload.py` exercises the older Swift representation with and without the missing flags and evaluator. It checks all 384 directed one-bit edits. The 18 wrong winners after restoring flags alone are all uncertified.
* `restart.py` builds the later Swift snapshot implementation, writes 64 files, then runs a separate reader process. Only the files and shared procedure pass to the reader. A Python scorer checks flags, winners and all scores for every initial world and toggle mask. This tests 4,096 pairs, one edit order per mask. The source of the archived phone test is included for comparison. The [eviction experiment](Eviction28.zip) is a separate study of supplied slot representations.

## What the phone receipt measures

The iPhone 15 Pro test reloaded one 1,316-byte snapshot inside the test process and explicitly supplied the flags in its full-panel comparison. The separate fault test supplied small margins at both corrupted positions. It reports 293/300 recoveries with no wrong accepts on the two checked queries. The remaining seven cases count against coverage.

Running `python3 -B device.py /path/to/result.xcresult` with the local iOS verification kit and Xcode checked one passing test, zero failed tests and zero runtime warnings. The local result digest was `01040b6ef28e600a32c362d331379f548193f7500853956dc9c49ad39088ee42`. The app wrote a separate JSON file. Zero exported attachments matched it byte for byte. The Xcode bundle is external to this edition. A full offline phone relaunch after a 32K conversation remains untested.

## Panel audit

With the original Gemma tokenizer and MMLU-Pro test stream available locally, run

```sh
uv run --with tokenizers==0.23.3 --with pyarrow python panel.py tokenizer.json mmlu-pro-test.arrow
```

Seed 42 selects 5,000 distinct questions across categories. For 3 through 10 options the counts are 11, 310, 25, 41, 76, 150, 330 and 4,057. Uniform guessing averages 11.30%. At 420 tokens, 445 inputs exceeded the cap and 42 reached it before the choices. Eight exceeded 1,024. The rerouting experiment changed multiple settings on this same panel. Its 2,365 margin checks guarantee winner stability under the defined mixture only. The saved summaries cannot reconstruct per-question accuracy transitions.
