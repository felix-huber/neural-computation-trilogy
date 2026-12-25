import Mathlib.GroupTheory.Perm.Fin
import Mathlib.Data.Fintype.BigOperators
import Mathlib.Tactic
import SpinProofs.Certification
import SpinProofs.CheckpointSeed61Data
import SpinProofs.CheckpointSeed17Data

namespace SpinProofs

/-!
# Round 6 (Idea 4) — Kernel-Checked All-Length Certification of Real Trained Checkpoints

Bridges the formal library to **real trained neural network weights** from the repair panel.

1. **Seed 61** (`multiseed_head_repair_s4_24_seed61.pt`, SHA-256
   `cd6f7f49f66ea9f019eb4afd24ba261a999de9edccffc2b714a3b362ea6d1a90`, 2-token compiled decoder
   margin `3.031497`): Lean's kernel computes all `576 × 24 × 64 = 884,736` exact shifted-dyadic
   dot products directly from the exported `24 × 64` linear decoder weights (`head.head.weight`,
   `head.head.bias`) and `576 × 64` post-`out_norm` features, proves the exact real-arithmetic
   dyadic interval margin `> 3.03` on all 576 states, verifies `h_init` and `h_hom` on `S₄`,
   and invokes `all_start_finite_certification` to prove **all-word, all-start exactness for
   every finite word of every length** (`seed61_compiled_all_word_exact`).

2. **Seed 17** (`multiseed_head_repair_s4_24_seed17.pt`, SHA-256
   `462299c811a69ee5dd3b08037292e640eddfaed3684c2f57ac7385daa80db03e`, 2-token compiled decoder
   margin `0.189466`): stresses the exact dyadic interval bounds, proving real-arithmetic margin
   `> 0.188` across all 576 states and **all-word, all-start exactness**
   (`seed17_compiled_all_word_exact`).

3. **Planted-fault checkpoints (constructively refuted by the kernel)**:
   - `seed61_planted_transition_fault_rejected`: corrupting a single entry of `jointTrans` makes
     the homomorphism hypothesis `h_init ∧ h_hom` provably FALSE (`¬ ∃ π, ...`).
   - `seed61_planted_decoder_fault_rejected`: corrupting a single decoder bias entry makes the
     real-arithmetic argmax hypothesis provably FALSE (`¬ ∀ st, IsUniqueArgmax ...`).

**Honest scope note:** The kernel checks the compiled 24-state machine, its `S₄` homomorphism,
and the exact real-arithmetic linear decoder (`head.head`) on the 576 exported post-`out_norm`
hidden states (within the exact `2⁻¹⁷` rounding box of the float32 checkpoint). What remains
outside Lean's kernel is the read-only Python export script (`scripts/export_checkpoint_dyadic.py`)
and the empirical full-forward-pass evaluation where non-repaired heads and MLP layers stay live.
-/

section S4GroupIndexing

/-- Lexicographic table of all 24 permutations of `Fin 4`, matching
    `itertools.permutations(range(4))` in `llg_b/src/gblock/data/group_crystal.py`. -/
def s4Vec (i : Fin 24) : Fin 4 → Fin 4 :=
  match i.val with
  | 0  => ![0, 1, 2, 3]
  | 1  => ![0, 1, 3, 2]
  | 2  => ![0, 2, 1, 3]
  | 3  => ![0, 2, 3, 1]
  | 4  => ![0, 3, 1, 2]
  | 5  => ![0, 3, 2, 1]
  | 6  => ![1, 0, 2, 3]
  | 7  => ![1, 0, 3, 2]
  | 8  => ![1, 2, 0, 3]
  | 9  => ![1, 2, 3, 0]
  | 10 => ![1, 3, 0, 2]
  | 11 => ![1, 3, 2, 0]
  | 12 => ![2, 0, 1, 3]
  | 13 => ![2, 0, 3, 1]
  | 14 => ![2, 1, 0, 3]
  | 15 => ![2, 1, 3, 0]
  | 16 => ![2, 3, 0, 1]
  | 17 => ![2, 3, 1, 0]
  | 18 => ![3, 0, 1, 2]
  | 19 => ![3, 0, 2, 1]
  | 20 => ![3, 1, 0, 2]
  | 21 => ![3, 1, 2, 0]
  | 22 => ![3, 2, 0, 1]
  | _  => ![3, 2, 1, 0]

def s4InvVec (i : Fin 24) (y : Fin 4) : Fin 4 :=
  ((List.finRange 4).find? (fun x => decide (s4Vec i x = y))).getD 0

lemma s4Vec_left_inv (i : Fin 24) (x : Fin 4) : s4InvVec i (s4Vec i x) = x := by
  fin_cases i <;> fin_cases x <;> decide

lemma s4Vec_right_inv (i : Fin 24) (y : Fin 4) : s4Vec i (s4InvVec i y) = y := by
  fin_cases i <;> fin_cases y <;> decide

def s4ToPerm (i : Fin 24) : Equiv.Perm (Fin 4) where
  toFun := s4Vec i
  invFun := s4InvVec i
  left_inv := s4Vec_left_inv i
  right_inv := s4Vec_right_inv i

def permToS4 (p : Equiv.Perm (Fin 4)) : Fin 24 :=
  ((List.finRange 24).find? (fun i =>
    decide (s4Vec i 0 = p 0 ∧ s4Vec i 1 = p 1 ∧ s4Vec i 2 = p 2 ∧ s4Vec i 3 = p 3))).getD 0

lemma permToS4_s4ToPerm (i : Fin 24) : permToS4 (s4ToPerm i) = i := by
  fin_cases i <;> decide

lemma s4ToPerm_permToS4 (p : Equiv.Perm (Fin 4)) : s4ToPerm (permToS4 p) = p := by
  revert p; decide

/-- Exact equivalence `Fin 24 ≃ Equiv.Perm (Fin 4)` matching `s4_24`'s permutation indexing. -/
def s4Equiv : Fin 24 ≃ Equiv.Perm (Fin 4) where
  toFun := s4ToPerm
  invFun := permToS4
  left_inv := permToS4_s4ToPerm
  right_inv := s4ToPerm_permToS4

/-- The two `S₄` generators used in `s4_24`: `gen 0 = (0 1)` (index 6), `gen 1 = (0 1 2 3)` (index 9). -/
def s4Gen (a : Fin 2) : Equiv.Perm (Fin 4) :=
  match a.val with
  | 0 => s4Equiv ⟨6, by decide⟩
  | _ => s4Equiv ⟨9, by decide⟩

/-- Index-level `S₄` multiplication table matching `Equiv.Perm (Fin 4)` multiplication. -/
def s4MulIdx (a b : Fin 24) : Fin 24 :=
  s4Equiv.symm (s4Equiv a * s4Equiv b)

lemma s4Equiv_zero : s4Equiv ⟨0, by decide⟩ = 1 := by decide

lemma s4Equiv_s4MulIdx (a b : Fin 24) :
    s4Equiv (s4MulIdx a b) = s4Equiv a * s4Equiv b :=
  s4Equiv.apply_symm_apply _

end S4GroupIndexing

section DyadicLinearDecoderSoundness

def dyadicScale : ℕ := 65536
def wOffset : ℕ := 32768
def bOffset : ℕ := 32768
def hOffset : ℕ := 327680

/-- Tail-recursive pure-`Nat` dot product accumulator (GMP-accelerated in Lean's kernel). -/
def dotNatAcc : ℕ → List ℕ → List ℕ → ℕ
  | acc, a :: as, b :: bs => dotNatAcc (acc + a * b) as bs
  | acc, _, _ => acc

/-- Tail-recursive pure-`Nat` list sum accumulator. -/
def sumNatAcc : ℕ → List ℕ → ℕ
  | acc, a :: as => sumNatAcc (acc + a) as
  | acc, [] => acc

/-- Tail-recursive pure-`Nat` shifted L1 norm `∑ |a - off|`. -/
def l1NatAcc (off : ℕ) : ℕ → List ℕ → ℕ
  | acc, a :: as => l1NatAcc off (acc + (if off ≤ a then a - off else off - a)) as
  | acc, [] => acc

/-- Real-valued linear decoder `D (s0, tid) g = b_c + ∑_{k=0}^{63} W_{c,k} · h(s0, tid)_k`,
    where `c = s4Equiv.symm g`. -/
noncomputable def realLinearDecoder
    (W : Fin 24 → Fin 64 → ℝ) (b : Fin 24 → ℝ) (h : Fin 24 → Fin 24 → Fin 64 → ℝ)
    (st : Fin 24 × Fin 24) (g : Equiv.Perm (Fin 4)) : ℝ :=
  let c := s4Equiv.symm g
  b c + ∑ k : Fin 64, W c k * h st.1 st.2 k

/-- Exact dyadic rounding-box predicate: real tensor entries `(W, b, h)` lie within `1 / (2 S)`
    (`2⁻¹⁷`) of the exported `2⁻¹⁶` dyadic tables `(wRows, bShift, hRows)`. -/
def InDyadicBox
    (wRows : Fin 24 → List ℕ) (bShift : Fin 24 → ℕ) (hRows : Fin 24 → Fin 24 → List ℕ)
    (W : Fin 24 → Fin 64 → ℝ) (b : Fin 24 → ℝ) (h : Fin 24 → Fin 24 → Fin 64 → ℝ) : Prop :=
  (∀ c : Fin 24, ∀ k : Fin 64,
    |W c k - (((wRows c).getD k.val 0 : ℝ) - (wOffset : ℝ)) / (dyadicScale : ℝ)| ≤
      1 / (2 * (dyadicScale : ℝ))) ∧
  (∀ c : Fin 24,
    |b c - ((bShift c : ℝ) - (bOffset : ℝ)) / (dyadicScale : ℝ)| ≤
      1 / (2 * (dyadicScale : ℝ))) ∧
  (∀ s0 tid : Fin 24, ∀ k : Fin 64,
    |h s0 tid k - (((hRows s0 tid).getD k.val 0 : ℝ) - (hOffset : ℝ)) / (dyadicScale : ℝ)| ≤
      1 / (2 * (dyadicScale : ℝ)))

/-- **Non-vacuity of `InDyadicBox`**: the exact dyadic center decoded from `(wRows, bShift, hRows)`
    satisfies `InDyadicBox wRows bShift hRows` (with error `0 ≤ 1 / (2 S)` on every entry). -/
theorem dyadicCenter_inDyadicBox
    (wRows : Fin 24 → List ℕ) (bShift : Fin 24 → ℕ) (hRows : Fin 24 → Fin 24 → List ℕ) :
    InDyadicBox wRows bShift hRows
      (fun c k => (((wRows c).getD k.val 0 : ℝ) - (wOffset : ℝ)) / (dyadicScale : ℝ))
      (fun c => ((bShift c : ℝ) - (bOffset : ℝ)) / (dyadicScale : ℝ))
      (fun s0 tid k => (((hRows s0 tid).getD k.val 0 : ℝ) - (hOffset : ℝ)) / (dyadicScale : ℝ)) := by
  refine ⟨fun _ _ => by simp, fun _ => by simp, fun _ _ _ => by simp⟩

private lemma dotNatAcc_eq_sum :
    ∀ (n acc : ℕ) (u v : List ℕ), u.length = n → v.length = n →
      (dotNatAcc acc u v : ℝ) =
        (acc : ℝ) + ∑ k : Fin n, ((u.getD k.val 0 : ℕ) : ℝ) * ((v.getD k.val 0 : ℕ) : ℝ)
  | 0, acc, [], [], _, _ => by simp [dotNatAcc]
  | n + 1, acc, a :: us, b :: vs, hu, hv => by
    simp only [List.length_cons, Nat.succ.injEq] at hu hv
    rw [dotNatAcc, dotNatAcc_eq_sum n (acc + a * b) us vs hu hv, Fin.sum_univ_succ]
    simp only [Nat.cast_add, Nat.cast_mul, Fin.val_zero, Fin.val_succ, List.getD_cons_zero,
      List.getD_cons_succ]
    ring

private lemma sumNatAcc_eq_sum :
    ∀ (n acc : ℕ) (u : List ℕ), u.length = n →
      (sumNatAcc acc u : ℝ) = (acc : ℝ) + ∑ k : Fin n, ((u.getD k.val 0 : ℕ) : ℝ)
  | 0, acc, [], _ => by simp [sumNatAcc]
  | n + 1, acc, a :: us, hu => by
    simp only [List.length_cons, Nat.succ.injEq] at hu
    rw [sumNatAcc, sumNatAcc_eq_sum n (acc + a) us hu, Fin.sum_univ_succ]
    simp only [Nat.cast_add, Fin.val_zero, Fin.val_succ, List.getD_cons_zero, List.getD_cons_succ]
    ring

private lemma nat_abs_sub_cast (off a : ℕ) :
    ((if off ≤ a then a - off else off - a : ℕ) : ℝ) = |(a : ℝ) - (off : ℝ)| := by
  by_cases h : off ≤ a
  · simp only [h, ↓reduceIte, Nat.cast_sub h]
    rw [abs_of_nonneg]
    have h' : (off : ℝ) ≤ (a : ℝ) := by exact_mod_cast h
    linarith
  · simp only [h, ↓reduceIte]
    have hlt : a ≤ off := by omega
    rw [Nat.cast_sub hlt, abs_of_neg]
    · ring
    · have h' : (a : ℝ) < (off : ℝ) := by exact_mod_cast (Nat.lt_of_not_ge h)
      linarith

private lemma l1NatAcc_eq_sum :
    ∀ (off n acc : ℕ) (u : List ℕ), u.length = n →
      (l1NatAcc off acc u : ℝ) =
        (acc : ℝ) + ∑ k : Fin n, |((u.getD k.val 0 : ℕ) : ℝ) - (off : ℝ)|
  | _, 0, acc, [], _ => by simp [l1NatAcc]
  | off, n + 1, acc, a :: us, hu => by
    simp only [List.length_cons, Nat.succ.injEq] at hu
    rw [l1NatAcc, l1NatAcc_eq_sum off n _ us hu, Fin.sum_univ_succ]
    simp only [Nat.cast_add, nat_abs_sub_cast, Fin.val_zero, Fin.val_succ,
      List.getD_cons_zero, List.getD_cons_succ]
    ring

/-- Single-class exact real-arithmetic error bound for a dyadic linear logit. -/
private lemma dyadic_logit_error_le
    (wVec hVec : List ℕ) (bS : ℕ)
    (hwLen : wVec.length = 64) (hhLen : hVec.length = 64)
    (W h : Fin 64 → ℝ) (b : ℝ)
    (hW : ∀ k : Fin 64,
      |W k - (((wVec.getD k.val 0 : ℕ) : ℝ) - (wOffset : ℝ)) / (dyadicScale : ℝ)| ≤
        1 / (2 * (dyadicScale : ℝ)))
    (hb : |b - ((bS : ℝ) - (bOffset : ℝ)) / (dyadicScale : ℝ)| ≤ 1 / (2 * (dyadicScale : ℝ)))
    (hH : ∀ k : Fin 64,
      |h k - (((hVec.getD k.val 0 : ℕ) : ℝ) - (hOffset : ℝ)) / (dyadicScale : ℝ)| ≤
        1 / (2 * (dyadicScale : ℝ))) :
    let S : ℝ := (dyadicScale : ℝ)
    let wq : Fin 64 → ℝ := fun k => ((wVec.getD k.val 0 : ℕ) : ℝ) - (wOffset : ℝ)
    let hq : Fin 64 → ℝ := fun k => ((hVec.getD k.val 0 : ℕ) : ℝ) - (hOffset : ℝ)
    let bq : ℝ := (bS : ℝ) - (bOffset : ℝ)
    |(b + ∑ k : Fin 64, W k * h k) - (bq * S + ∑ k : Fin 64, wq k * hq k) / S ^ 2| ≤
      (S + (l1NatAcc wOffset 0 wVec : ℝ) + (l1NatAcc hOffset 0 hVec : ℝ) + 32) / (2 * S ^ 2) := by
  intro S wq hq bq
  have hS : (0 : ℝ) < S := by unfold S dyadicScale; norm_num
  have hterm : ∀ k : Fin 64,
      |W k * h k - wq k * hq k / S ^ 2| ≤ (|wq k| + |hq k| + 1 / 2) / (2 * S ^ 2) := by
    intro k
    set dw := W k - wq k / S
    set dh := h k - hq k / S
    have hdecomp : W k * h k - wq k * hq k / S ^ 2 =
        (wq k / S) * dh + dw * (hq k / S) + dw * dh := by
      unfold dw dh
      field_simp [hS.ne']
      ring
    rw [hdecomp]
    have h1 : |(wq k / S) * dh| ≤ |wq k| / (2 * S ^ 2) := by
      rw [abs_mul, abs_div, abs_of_pos hS]
      have hmul := mul_le_mul_of_nonneg_left (hH k) (div_nonneg (abs_nonneg (wq k)) hS.le)
      calc |wq k| / S * |dh| ≤ |wq k| / S * (1 / (2 * S)) := hmul
        _ = |wq k| / (2 * S ^ 2) := by field_simp [hS.ne']
    have h2 : |dw * (hq k / S)| ≤ |hq k| / (2 * S ^ 2) := by
      rw [abs_mul, abs_div, abs_of_pos hS]
      have hmul := mul_le_mul_of_nonneg_right (hW k) (div_nonneg (abs_nonneg (hq k)) hS.le)
      calc |dw| * (|hq k| / S) ≤ 1 / (2 * S) * (|hq k| / S) := hmul
        _ = |hq k| / (2 * S ^ 2) := by field_simp [hS.ne']
    have h3 : |dw * dh| ≤ (1 / 2 : ℝ) / (2 * S ^ 2) := by
      rw [abs_mul]
      have hmul := mul_le_mul (hW k) (hH k) (abs_nonneg dh) (by positivity)
      calc |dw| * |dh| ≤ 1 / (2 * S) * (1 / (2 * S)) := hmul
        _ = (1 / 2 : ℝ) / (2 * S ^ 2) := by field_simp [hS.ne']
    have htri : |(wq k / S) * dh + dw * (hq k / S) + dw * dh| ≤
        |(wq k / S) * dh| + |dw * (hq k / S)| + |dw * dh| := by
      calc |(wq k / S) * dh + dw * (hq k / S) + dw * dh|
          ≤ |(wq k / S) * dh + dw * (hq k / S)| + |dw * dh| := abs_add_le _ _
        _ ≤ |(wq k / S) * dh| + |dw * (hq k / S)| + |dw * dh| := by linarith [abs_add_le ((wq k / S) * dh) (dw * (hq k / S))]
    calc |(wq k / S) * dh + dw * (hq k / S) + dw * dh|
        ≤ |wq k| / (2 * S ^ 2) + |hq k| / (2 * S ^ 2) + (1 / 2 : ℝ) / (2 * S ^ 2) := by linarith
      _ = (|wq k| + |hq k| + 1 / 2) / (2 * S ^ 2) := by ring
  have hsum_err :
      |(∑ k : Fin 64, W k * h k) - (∑ k : Fin 64, wq k * hq k) / S ^ 2| ≤
        ((∑ k : Fin 64, |wq k|) + (∑ k : Fin 64, |hq k|) + 32) / (2 * S ^ 2) := by
    have hrewrite : (∑ k : Fin 64, W k * h k) - (∑ k : Fin 64, wq k * hq k) / S ^ 2 =
        ∑ k : Fin 64, (W k * h k - wq k * hq k / S ^ 2) := by
      rw [Finset.sum_div, ← Finset.sum_sub_distrib]
    rw [hrewrite]
    calc |∑ k : Fin 64, (W k * h k - wq k * hq k / S ^ 2)|
        ≤ ∑ k : Fin 64, |W k * h k - wq k * hq k / S ^ 2| := Finset.abs_sum_le_sum_abs _ _
      _ ≤ ∑ k : Fin 64, (|wq k| + |hq k| + 1 / 2) / (2 * S ^ 2) :=
          Finset.sum_le_sum fun k _ => hterm k
      _ = ((∑ k : Fin 64, |wq k|) + (∑ k : Fin 64, |hq k|) + 32) / (2 * S ^ 2) := by
          rw [← Finset.sum_div, Finset.sum_add_distrib, Finset.sum_add_distrib,
              Finset.sum_const, Finset.card_univ, Fintype.card_fin]
          norm_num
  have hsplit : (b + ∑ k : Fin 64, W k * h k) - (bq * S + ∑ k : Fin 64, wq k * hq k) / S ^ 2 =
      (b - bq / S) + ((∑ k : Fin 64, W k * h k) - (∑ k : Fin 64, wq k * hq k) / S ^ 2) := by
    field_simp [hS.ne']
    ring
  have hb' : |b - bq / S| ≤ S / (2 * S ^ 2) := by
    calc |b - bq / S| ≤ 1 / (2 * S) := hb
      _ = S / (2 * S ^ 2) := by field_simp [hS.ne']
  have hl1w : (l1NatAcc wOffset 0 wVec : ℝ) = ∑ k : Fin 64, |wq k| := by
    simpa [wq] using l1NatAcc_eq_sum wOffset 64 0 wVec hwLen
  have hl1h : (l1NatAcc hOffset 0 hVec : ℝ) = ∑ k : Fin 64, |hq k| := by
    simpa [hq] using l1NatAcc_eq_sum hOffset 64 0 hVec hhLen
  rw [hsplit, hl1w, hl1h]
  calc |(b - bq / S) + ((∑ k : Fin 64, W k * h k) - (∑ k : Fin 64, wq k * hq k) / S ^ 2)|
      ≤ |b - bq / S| + |(∑ k : Fin 64, W k * h k) - (∑ k : Fin 64, wq k * hq k) / S ^ 2| :=
        abs_add_le _ _
    _ ≤ S / (2 * S ^ 2) + ((∑ k : Fin 64, |wq k|) + (∑ k : Fin 64, |hq k|) + 32) / (2 * S ^ 2) :=
        add_le_add hb' hsum_err
    _ = (S + (∑ k : Fin 64, |wq k|) + (∑ k : Fin 64, |hq k|) + 32) / (2 * S ^ 2) := by ring

/-- Pure-`Nat` single-rival comparison checking exact real-arithmetic separation `> marginScaled / (2 S²)`. -/
def checkRivalNat (wRows : Fin 24 → List ℕ) (bShift wSums wL1s : Fin 24 → ℕ)
    (hVec : List ℕ) (hL1 : ℕ) (t c : Fin 24) (dotT marginScaled : ℕ) : Bool :=
  if c = t then true
  else
    let dotC := dotNatAcc 0 (wRows c) hVec
    let lhs := 2 * (bShift t * dyadicScale + dotT + hOffset * wSums c)
    let rhs := 2 * (bShift c * dyadicScale + dotC + hOffset * wSums t) +
               (2 * dyadicScale + wL1s t + wL1s c + 2 * hL1 + 64) + marginScaled
    Nat.blt rhs lhs

/-- Pure-`Nat` single-state checker across all 24 classes. -/
def checkStateNat (wRows : Fin 24 → List ℕ) (bShift wSums wL1s : Fin 24 → ℕ)
    (hVec : List ℕ) (t : Fin 24) (marginScaled : ℕ) : Bool :=
  let dotT := dotNatAcc 0 (wRows t) hVec
  let hL1 := l1NatAcc hOffset 0 hVec
  (List.finRange 24).all (fun c =>
    checkRivalNat wRows bShift wSums wL1s hVec hL1 t c dotT marginScaled)

/-- **Exact Real-Arithmetic Soundness of the Pure-`Nat` Kernel Checker**:
    If `checkRivalNat ... t c ... = true` for `c ≠ t`, then for ANY real weights `(W, b, h)`
    within the `2⁻¹⁷` dyadic rounding box of `(wRows, bShift, hVec)`, the real linear logit
    difference strictly exceeds `marginScaled / (2 * 65536²)`:
      `(marginScaled : ℝ) / (2 * 65536²) < (b t + ∑ k, W t k * h k) - (b c + ∑ k, W c k * h k)`. -/
theorem dyadic_rival_margin_sound
    (wRows : Fin 24 → List ℕ) (bShift wSums wL1s : Fin 24 → ℕ) (hVec : List ℕ)
    (hwLen : ∀ c : Fin 24, (wRows c).length = 64) (hhLen : hVec.length = 64)
    (hwSums : ∀ c : Fin 24, wSums c = sumNatAcc 0 (wRows c))
    (hwL1s : ∀ c : Fin 24, wL1s c = l1NatAcc wOffset 0 (wRows c))
    (W : Fin 24 → Fin 64 → ℝ) (b : Fin 24 → ℝ) (h : Fin 64 → ℝ)
    (hW : ∀ c : Fin 24, ∀ k : Fin 64,
      |W c k - (((wRows c).getD k.val 0 : ℕ) : ℝ) / (dyadicScale : ℝ) + (wOffset : ℝ) / (dyadicScale : ℝ)| ≤
        1 / (2 * (dyadicScale : ℝ)))
    (hb : ∀ c : Fin 24,
      |b c - ((bShift c : ℝ) - (bOffset : ℝ)) / (dyadicScale : ℝ)| ≤ 1 / (2 * (dyadicScale : ℝ)))
    (hH : ∀ k : Fin 64,
      |h k - (((hVec.getD k.val 0 : ℕ) : ℝ) - (hOffset : ℝ)) / (dyadicScale : ℝ)| ≤
        1 / (2 * (dyadicScale : ℝ)))
    (t c : Fin 24) (hct : c ≠ t) (marginScaled : ℕ)
    (hchk : checkRivalNat wRows bShift wSums wL1s hVec (l1NatAcc hOffset 0 hVec)
              t c (dotNatAcc 0 (wRows t) hVec) marginScaled = true) :
    (marginScaled : ℝ) / (2 * (dyadicScale : ℝ) ^ 2) <
      (b t + ∑ k : Fin 64, W t k * h k) - (b c + ∑ k : Fin 64, W c k * h k) := by
  have hW' : ∀ cls : Fin 24, ∀ k : Fin 64,
      |W cls k - ((((wRows cls).getD k.val 0 : ℕ) : ℝ) - (wOffset : ℝ)) / (dyadicScale : ℝ)| ≤
        1 / (2 * (dyadicScale : ℝ)) := by
    intro cls k
    have := hW cls k
    convert this using 2
    ring
  have herrT := dyadic_logit_error_le (wRows t) hVec (bShift t) (hwLen t) hhLen
    (W t) h (b t) (hW' t) (hb t) hH
  have herrC := dyadic_logit_error_le (wRows c) hVec (bShift c) (hwLen c) hhLen
    (W c) h (b c) (hW' c) (hb c) hH
  unfold checkRivalNat at hchk
  split_ifs at hchk with heq
  · exact absurd heq hct
  simp only [Nat.blt_eq] at hchk
  have hchkR :
      (2 * ((bShift c : ℝ) * (dyadicScale : ℝ) + (dotNatAcc 0 (wRows c) hVec : ℝ) +
            (hOffset : ℝ) * (wSums t : ℝ)) +
       (2 * (dyadicScale : ℝ) + (wL1s t : ℝ) + (wL1s c : ℝ) +
        2 * (l1NatAcc hOffset 0 hVec : ℝ) + 64) + (marginScaled : ℝ)) <
      2 * ((bShift t : ℝ) * (dyadicScale : ℝ) + (dotNatAcc 0 (wRows t) hVec : ℝ) +
           (hOffset : ℝ) * (wSums c : ℝ)) := by
    exact_mod_cast hchk
  rw [hwSums t, hwSums c, hwL1s t, hwL1s c] at hchkR
  have hdotT : (dotNatAcc 0 (wRows t) hVec : ℝ) =
      ∑ k : Fin 64, ((wRows t).getD k.val 0 : ℝ) * (hVec.getD k.val 0 : ℝ) := by
    simpa using dotNatAcc_eq_sum 64 0 (wRows t) hVec (hwLen t) hhLen
  have hdotC : (dotNatAcc 0 (wRows c) hVec : ℝ) =
      ∑ k : Fin 64, ((wRows c).getD k.val 0 : ℝ) * (hVec.getD k.val 0 : ℝ) := by
    simpa using dotNatAcc_eq_sum 64 0 (wRows c) hVec (hwLen c) hhLen
  have hsumT : (sumNatAcc 0 (wRows t) : ℝ) = ∑ k : Fin 64, ((wRows t).getD k.val 0 : ℝ) := by
    simpa using sumNatAcc_eq_sum 64 0 (wRows t) (hwLen t)
  have hsumC : (sumNatAcc 0 (wRows c) : ℝ) = ∑ k : Fin 64, ((wRows c).getD k.val 0 : ℝ) := by
    simpa using sumNatAcc_eq_sum 64 0 (wRows c) (hwLen c)
  -- Exact algebraic cancellation of `bOffset`, `wOffset * ∑ v_k`, and `64 * wOffset * hOffset`:
  have hqdiff :
      (((bShift t : ℝ) - (bOffset : ℝ)) * (dyadicScale : ℝ) +
        ∑ k : Fin 64, (((wRows t).getD k.val 0 : ℝ) - (wOffset : ℝ)) *
                      ((hVec.getD k.val 0 : ℝ) - (hOffset : ℝ))) -
      (((bShift c : ℝ) - (bOffset : ℝ)) * (dyadicScale : ℝ) +
        ∑ k : Fin 64, (((wRows c).getD k.val 0 : ℝ) - (wOffset : ℝ)) *
                      ((hVec.getD k.val 0 : ℝ) - (hOffset : ℝ))) =
      ((bShift t : ℝ) * (dyadicScale : ℝ) + (dotNatAcc 0 (wRows t) hVec : ℝ) +
        (hOffset : ℝ) * (sumNatAcc 0 (wRows c) : ℝ)) -
      ((bShift c : ℝ) * (dyadicScale : ℝ) + (dotNatAcc 0 (wRows c) hVec : ℝ) +
        (hOffset : ℝ) * (sumNatAcc 0 (wRows t) : ℝ)) := by
    rw [hdotT, hdotC, hsumT, hsumC]
    have hsub_sum :
        (∑ k : Fin 64, (((wRows t).getD k.val 0 : ℝ) - (wOffset : ℝ)) *
                       ((hVec.getD k.val 0 : ℝ) - (hOffset : ℝ))) -
        (∑ k : Fin 64, (((wRows c).getD k.val 0 : ℝ) - (wOffset : ℝ)) *
                       ((hVec.getD k.val 0 : ℝ) - (hOffset : ℝ))) =
        (∑ k : Fin 64, ((wRows t).getD k.val 0 : ℝ) * (hVec.getD k.val 0 : ℝ)) -
        (∑ k : Fin 64, ((wRows c).getD k.val 0 : ℝ) * (hVec.getD k.val 0 : ℝ)) +
        (hOffset : ℝ) * (∑ k : Fin 64, ((wRows c).getD k.val 0 : ℝ)) -
        (hOffset : ℝ) * (∑ k : Fin 64, ((wRows t).getD k.val 0 : ℝ)) := by
      rw [← Finset.sum_sub_distrib, Finset.mul_sum, Finset.mul_sum,
          ← Finset.sum_sub_distrib, ← Finset.sum_add_distrib, ← Finset.sum_sub_distrib]
      apply Finset.sum_congr rfl
      intro k _
      ring
    linarith
  have hSpos : (0 : ℝ) < 2 * (dyadicScale : ℝ) ^ 2 := by unfold dyadicScale; norm_num
  have hdiv :
      ((2 * (dyadicScale : ℝ) + (l1NatAcc wOffset 0 (wRows t) : ℝ) +
        (l1NatAcc wOffset 0 (wRows c) : ℝ) + 2 * (l1NatAcc hOffset 0 hVec : ℝ) + 64) +
        (marginScaled : ℝ)) / (2 * (dyadicScale : ℝ) ^ 2) <
      ((((bShift t : ℝ) - (bOffset : ℝ)) * (dyadicScale : ℝ) +
        ∑ k : Fin 64, (((wRows t).getD k.val 0 : ℝ) - (wOffset : ℝ)) *
                      ((hVec.getD k.val 0 : ℝ) - (hOffset : ℝ))) -
       (((bShift c : ℝ) - (bOffset : ℝ)) * (dyadicScale : ℝ) +
        ∑ k : Fin 64, (((wRows c).getD k.val 0 : ℝ) - (wOffset : ℝ)) *
                      ((hVec.getD k.val 0 : ℝ) - (hOffset : ℝ)))) / (dyadicScale : ℝ) ^ 2 := by
    rw [hqdiff, div_lt_div_iff₀ hSpos (by unfold dyadicScale; norm_num : (0 : ℝ) < (dyadicScale : ℝ) ^ 2)]
    have hS2 : (0 : ℝ) < (dyadicScale : ℝ) ^ 2 := by unfold dyadicScale; norm_num
    nlinarith
  have h1 := (abs_le.mp herrT).1
  have h2 := (abs_le.mp herrC).2
  have hsplit_rhs :
      (((bShift t : ℝ) - (bOffset : ℝ)) * (dyadicScale : ℝ) +
        ∑ k : Fin 64, (((wRows t).getD k.val 0 : ℝ) - (wOffset : ℝ)) *
                      ((hVec.getD k.val 0 : ℝ) - (hOffset : ℝ))) / (dyadicScale : ℝ) ^ 2 -
      (((bShift c : ℝ) - (bOffset : ℝ)) * (dyadicScale : ℝ) +
        ∑ k : Fin 64, (((wRows c).getD k.val 0 : ℝ) - (wOffset : ℝ)) *
                      ((hVec.getD k.val 0 : ℝ) - (hOffset : ℝ))) / (dyadicScale : ℝ) ^ 2 =
      ((((bShift t : ℝ) - (bOffset : ℝ)) * (dyadicScale : ℝ) +
        ∑ k : Fin 64, (((wRows t).getD k.val 0 : ℝ) - (wOffset : ℝ)) *
                      ((hVec.getD k.val 0 : ℝ) - (hOffset : ℝ))) -
       (((bShift c : ℝ) - (bOffset : ℝ)) * (dyadicScale : ℝ) +
        ∑ k : Fin 64, (((wRows c).getD k.val 0 : ℝ) - (wOffset : ℝ)) *
                      ((hVec.getD k.val 0 : ℝ) - (hOffset : ℝ)))) / (dyadicScale : ℝ) ^ 2 := by
    ring
  have hsplit_err :
      ((2 * (dyadicScale : ℝ) + (l1NatAcc wOffset 0 (wRows t) : ℝ) +
        (l1NatAcc wOffset 0 (wRows c) : ℝ) + 2 * (l1NatAcc hOffset 0 hVec : ℝ) + 64) +
        (marginScaled : ℝ)) / (2 * (dyadicScale : ℝ) ^ 2) =
      ((dyadicScale : ℝ) + (l1NatAcc wOffset 0 (wRows t) : ℝ) +
        (l1NatAcc hOffset 0 hVec : ℝ) + 32) / (2 * (dyadicScale : ℝ) ^ 2) +
      ((dyadicScale : ℝ) + (l1NatAcc wOffset 0 (wRows c) : ℝ) +
        (l1NatAcc hOffset 0 hVec : ℝ) + 32) / (2 * (dyadicScale : ℝ) ^ 2) +
      (marginScaled : ℝ) / (2 * (dyadicScale : ℝ) ^ 2) := by
    ring
  linarith

/-- Full-state soundness: `checkStateNat = true` implies strict real-arithmetic margin
    `> marginScaled / (2 * 65536²)` and `IsUniqueArgmax` at state `(s0, tid)`. -/
theorem dyadic_state_margin_sound
    (wRows : Fin 24 → List ℕ) (bShift wSums wL1s : Fin 24 → ℕ)
    (hRows : Fin 24 → Fin 24 → List ℕ)
    (hwLen : ∀ c : Fin 24, (wRows c).length = 64)
    (hhLen : ∀ s0 tid : Fin 24, (hRows s0 tid).length = 64)
    (hwSums : ∀ c : Fin 24, wSums c = sumNatAcc 0 (wRows c))
    (hwL1s : ∀ c : Fin 24, wL1s c = l1NatAcc wOffset 0 (wRows c))
    (W : Fin 24 → Fin 64 → ℝ) (b : Fin 24 → ℝ) (h : Fin 24 → Fin 24 → Fin 64 → ℝ)
    (hbox : InDyadicBox wRows bShift hRows W b h)
    (s0 tid t : Fin 24) (marginScaled : ℕ)
    (hchk : checkStateNat wRows bShift wSums wL1s (hRows s0 tid) t marginScaled = true) :
    ∀ g' : Equiv.Perm (Fin 4), g' ≠ s4Equiv t →
      (marginScaled : ℝ) / (2 * (dyadicScale : ℝ) ^ 2) <
        realLinearDecoder W b h (s0, tid) (s4Equiv t) -
        realLinearDecoder W b h (s0, tid) g' := by
  intro g' hne
  let c : Fin 24 := s4Equiv.symm g'
  have hct : c ≠ t := by
    intro hce
    apply hne
    have := congrArg s4Equiv hce
    simpa [c] using this
  have hmem : c ∈ List.finRange 24 := List.mem_finRange c
  have hrival : checkRivalNat wRows bShift wSums wL1s (hRows s0 tid)
      (l1NatAcc hOffset 0 (hRows s0 tid)) t c (dotNatAcc 0 (wRows t) (hRows s0 tid)) marginScaled = true :=
    (List.all_eq_true.mp hchk) c hmem
  have hW' : ∀ cls : Fin 24, ∀ k : Fin 64,
      |W cls k - (((wRows cls).getD k.val 0 : ℕ) : ℝ) / (dyadicScale : ℝ) +
        (wOffset : ℝ) / (dyadicScale : ℝ)| ≤ 1 / (2 * (dyadicScale : ℝ)) := by
    intro cls k
    have := hbox.1 cls k
    convert this using 2
    ring
  have hres := dyadic_rival_margin_sound wRows bShift wSums wL1s (hRows s0 tid)
    hwLen (hhLen s0 tid) hwSums hwL1s W b (h s0 tid) hW' hbox.2.1 (hbox.2.2 s0 tid)
    t c hct marginScaled hrival
  simpa [realLinearDecoder, c] using hres

end DyadicLinearDecoderSoundness

section Seed61Certification

/-!
### Real Trained Checkpoint 1: Seed 61 (`multiseed_head_repair_s4_24_seed61.pt`)
- Source SHA-256: `cd6f7f49f66ea9f019eb4afd24ba261a999de9edccffc2b714a3b362ea6d1a90`
- Empirical 2-token compiled decoder margin: `3.031497`
- Kernel-verified real-arithmetic margin: `> 303 / 100 = 3.03` across all 576 states!
-/

def seed61MarginScaled : ℕ := 26027501814  -- > 3.03 * 2 * 65536^2 = 26027501813.76

def seed61WSumsTbl : Fin 24 → ℕ :=
  ![sumNatAcc 0 Seed61.wRow0, sumNatAcc 0 Seed61.wRow1, sumNatAcc 0 Seed61.wRow2,
    sumNatAcc 0 Seed61.wRow3, sumNatAcc 0 Seed61.wRow4, sumNatAcc 0 Seed61.wRow5,
    sumNatAcc 0 Seed61.wRow6, sumNatAcc 0 Seed61.wRow7, sumNatAcc 0 Seed61.wRow8,
    sumNatAcc 0 Seed61.wRow9, sumNatAcc 0 Seed61.wRow10, sumNatAcc 0 Seed61.wRow11,
    sumNatAcc 0 Seed61.wRow12, sumNatAcc 0 Seed61.wRow13, sumNatAcc 0 Seed61.wRow14,
    sumNatAcc 0 Seed61.wRow15, sumNatAcc 0 Seed61.wRow16, sumNatAcc 0 Seed61.wRow17,
    sumNatAcc 0 Seed61.wRow18, sumNatAcc 0 Seed61.wRow19, sumNatAcc 0 Seed61.wRow20,
    sumNatAcc 0 Seed61.wRow21, sumNatAcc 0 Seed61.wRow22, sumNatAcc 0 Seed61.wRow23]

def seed61WL1sTbl : Fin 24 → ℕ :=
  ![l1NatAcc wOffset 0 Seed61.wRow0, l1NatAcc wOffset 0 Seed61.wRow1,
    l1NatAcc wOffset 0 Seed61.wRow2, l1NatAcc wOffset 0 Seed61.wRow3,
    l1NatAcc wOffset 0 Seed61.wRow4, l1NatAcc wOffset 0 Seed61.wRow5,
    l1NatAcc wOffset 0 Seed61.wRow6, l1NatAcc wOffset 0 Seed61.wRow7,
    l1NatAcc wOffset 0 Seed61.wRow8, l1NatAcc wOffset 0 Seed61.wRow9,
    l1NatAcc wOffset 0 Seed61.wRow10, l1NatAcc wOffset 0 Seed61.wRow11,
    l1NatAcc wOffset 0 Seed61.wRow12, l1NatAcc wOffset 0 Seed61.wRow13,
    l1NatAcc wOffset 0 Seed61.wRow14, l1NatAcc wOffset 0 Seed61.wRow15,
    l1NatAcc wOffset 0 Seed61.wRow16, l1NatAcc wOffset 0 Seed61.wRow17,
    l1NatAcc wOffset 0 Seed61.wRow18, l1NatAcc wOffset 0 Seed61.wRow19,
    l1NatAcc wOffset 0 Seed61.wRow20, l1NatAcc wOffset 0 Seed61.wRow21,
    l1NatAcc wOffset 0 Seed61.wRow22, l1NatAcc wOffset 0 Seed61.wRow23]

def seed61T (a : Fin 2) (st : Fin 24 × Fin 24) : Fin 24 × Fin 24 :=
  (st.1, Seed61.jointTrans st.2 a)

def seed61Init (g : Equiv.Perm (Fin 4)) : Fin 24 × Fin 24 :=
  (s4Equiv.symm g, ⟨0, by decide⟩)

def seed61Pi (st : Fin 24 × Fin 24) : Equiv.Perm (Fin 4) :=
  s4Equiv (s4MulIdx (Seed61.gOrb st.2) st.1)

private lemma seed61_init_ok (g : Equiv.Perm (Fin 4)) :
    seed61Pi (seed61Init g) = g := by
  simp only [seed61Pi, seed61Init, s4Equiv_s4MulIdx]
  have h0 : Seed61.gOrb ⟨0, by decide⟩ = ⟨0, by decide⟩ := rfl
  rw [h0, s4Equiv_zero, one_mul, s4Equiv.apply_symm_apply]

private lemma seed61_orb_hom (a : Fin 2) (tid : Fin 24) :
    s4Equiv (Seed61.gOrb (Seed61.jointTrans tid a)) = s4Gen a * s4Equiv (Seed61.gOrb tid) := by
  fin_cases a <;> fin_cases tid <;> decide

private lemma seed61_hom_ok (a : Fin 2) (st : Fin 24 × Fin 24) :
    seed61Pi (seed61T a st) = s4Gen a * seed61Pi st := by
  simp only [seed61Pi, seed61T, s4Equiv_s4MulIdx, seed61_orb_hom, mul_assoc]

private lemma seed61_wLen (c : Fin 24) : (Seed61.wRows c).length = 64 := by
  fin_cases c <;> rfl

private lemma seed61_hLen (s0 tid : Fin 24) : (Seed61.hRows s0 tid).length = 64 := by
  fin_cases s0 <;> fin_cases tid <;> rfl

private lemma seed61_wSums_eq (c : Fin 24) :
    seed61WSumsTbl c = sumNatAcc 0 (Seed61.wRows c) := by
  fin_cases c <;> rfl

private lemma seed61_wL1s_eq (c : Fin 24) :
    seed61WL1sTbl c = l1NatAcc wOffset 0 (Seed61.wRows c) := by
  fin_cases c <;> rfl

private def seed61CheckRow (s0 : Fin 24) : Bool :=
  (List.finRange 24).all (fun tid =>
    checkStateNat Seed61.wRows Seed61.bShift seed61WSumsTbl seed61WL1sTbl
      (Seed61.hRows s0 tid) (s4MulIdx (Seed61.gOrb tid) s0) seed61MarginScaled)

private lemma seed61_row0  : seed61CheckRow ⟨0, by decide⟩ = true := rfl
private lemma seed61_row1  : seed61CheckRow ⟨1, by decide⟩ = true := rfl
private lemma seed61_row2  : seed61CheckRow ⟨2, by decide⟩ = true := rfl
private lemma seed61_row3  : seed61CheckRow ⟨3, by decide⟩ = true := rfl
private lemma seed61_row4  : seed61CheckRow ⟨4, by decide⟩ = true := rfl
private lemma seed61_row5  : seed61CheckRow ⟨5, by decide⟩ = true := rfl
private lemma seed61_row6  : seed61CheckRow ⟨6, by decide⟩ = true := rfl
private lemma seed61_row7  : seed61CheckRow ⟨7, by decide⟩ = true := rfl
private lemma seed61_row8  : seed61CheckRow ⟨8, by decide⟩ = true := rfl
private lemma seed61_row9  : seed61CheckRow ⟨9, by decide⟩ = true := rfl
private lemma seed61_row10 : seed61CheckRow ⟨10, by decide⟩ = true := rfl
private lemma seed61_row11 : seed61CheckRow ⟨11, by decide⟩ = true := rfl
private lemma seed61_row12 : seed61CheckRow ⟨12, by decide⟩ = true := rfl
private lemma seed61_row13 : seed61CheckRow ⟨13, by decide⟩ = true := rfl
private lemma seed61_row14 : seed61CheckRow ⟨14, by decide⟩ = true := rfl
private lemma seed61_row15 : seed61CheckRow ⟨15, by decide⟩ = true := rfl
private lemma seed61_row16 : seed61CheckRow ⟨16, by decide⟩ = true := rfl
private lemma seed61_row17 : seed61CheckRow ⟨17, by decide⟩ = true := rfl
private lemma seed61_row18 : seed61CheckRow ⟨18, by decide⟩ = true := rfl
private lemma seed61_row19 : seed61CheckRow ⟨19, by decide⟩ = true := rfl
private lemma seed61_row20 : seed61CheckRow ⟨20, by decide⟩ = true := rfl
private lemma seed61_row21 : seed61CheckRow ⟨21, by decide⟩ = true := rfl
private lemma seed61_row22 : seed61CheckRow ⟨22, by decide⟩ = true := rfl
private lemma seed61_row23 : seed61CheckRow ⟨23, by decide⟩ = true := rfl

private lemma seed61_all_rows_ok (s0 : Fin 24) : seed61CheckRow s0 = true := by
  fin_cases s0
  · exact seed61_row0
  · exact seed61_row1
  · exact seed61_row2
  · exact seed61_row3
  · exact seed61_row4
  · exact seed61_row5
  · exact seed61_row6
  · exact seed61_row7
  · exact seed61_row8
  · exact seed61_row9
  · exact seed61_row10
  · exact seed61_row11
  · exact seed61_row12
  · exact seed61_row13
  · exact seed61_row14
  · exact seed61_row15
  · exact seed61_row16
  · exact seed61_row17
  · exact seed61_row18
  · exact seed61_row19
  · exact seed61_row20
  · exact seed61_row21
  · exact seed61_row22
  · exact seed61_row23

/-- **Idea 4 Main Theorem 1 — Seed 61 Real-Checkpoint Kernel-Verified All-Length Exactness**:
    For ANY real weights `(W, b, h)` inside the exact `2⁻¹⁷` dyadic rounding box of trained
    checkpoint `multiseed_head_repair_s4_24_seed61.pt` (SHA-256 `cd6f7f49...`, in particular its
    exact IEEE-754 float32 weights and 2-token compiled post-`out_norm` features):
    1. Every single one of the `576` compiled states `(s0, tid)` has real-arithmetic decoder
       margin strictly exceeding `3.03` (`303 / 100`) on `seed61Pi (s0, tid)` over all 23 rivals.
    2. By `all_start_finite_certification`, for **EVERY finite word `w : List (Fin 2)` of EVERY
       length** and **EVERY starting group element `g : Equiv.Perm (Fin 4)`**, running Seed 61's
       compiled machine and evaluating its real trained linear decoder produces `evalWord s4Gen w g`
       as the **strict unique argmax**. -/
theorem seed61_compiled_all_word_exact
    (W : Fin 24 → Fin 64 → ℝ) (b : Fin 24 → ℝ) (h : Fin 24 → Fin 24 → Fin 64 → ℝ)
    (hbox : InDyadicBox Seed61.wRows Seed61.bShift Seed61.hRows W b h) :
    (∀ st : Fin 24 × Fin 24, ∀ g' : Equiv.Perm (Fin 4), g' ≠ seed61Pi st →
      (303 / 100 : ℝ) <
        realLinearDecoder W b h st (seed61Pi st) - realLinearDecoder W b h st g') ∧
    (∀ (w : List (Fin 2)) (g : Equiv.Perm (Fin 4)),
      IsUniqueArgmax (realLinearDecoder W b h) (runFSM seed61T w (seed61Init g))
        (evalWord s4Gen w g)) := by
  have hmargin : ∀ st : Fin 24 × Fin 24, ∀ g' : Equiv.Perm (Fin 4), g' ≠ seed61Pi st →
      (303 / 100 : ℝ) <
        realLinearDecoder W b h st (seed61Pi st) - realLinearDecoder W b h st g' := by
    rintro ⟨s0, tid⟩ g' hne
    have hst : checkStateNat Seed61.wRows Seed61.bShift seed61WSumsTbl seed61WL1sTbl
        (Seed61.hRows s0 tid) (s4MulIdx (Seed61.gOrb tid) s0) seed61MarginScaled = true :=
      (List.all_eq_true.mp (seed61_all_rows_ok s0)) tid (List.mem_finRange tid)
    have hlt := dyadic_state_margin_sound Seed61.wRows Seed61.bShift seed61WSumsTbl seed61WL1sTbl
      Seed61.hRows seed61_wLen seed61_hLen seed61_wSums_eq seed61_wL1s_eq W b h hbox
      s0 tid (s4MulIdx (Seed61.gOrb tid) s0) seed61MarginScaled hst g' hne
    have hnum : (303 / 100 : ℝ) ≤ (seed61MarginScaled : ℝ) / (2 * (dyadicScale : ℝ) ^ 2) := by
      unfold seed61MarginScaled dyadicScale
      norm_num
    exact lt_of_le_of_lt hnum hlt
  have hdec : ∀ st : Fin 24 × Fin 24, IsUniqueArgmax (realLinearDecoder W b h) st (seed61Pi st) := by
    intro st g' hne
    have hm := hmargin st g' hne
    linarith
  exact ⟨hmargin, all_start_finite_certification s4Gen seed61T seed61Init seed61Pi
    (realLinearDecoder W b h) seed61_init_ok seed61_hom_ok hdec⟩

end Seed61Certification

section Seed17Certification

/-!
### Real Trained Checkpoint 2: Seed 17 (`multiseed_head_repair_s4_24_seed17.pt`)
- Source SHA-256: `462299c811a69ee5dd3b08037292e640eddfaed3684c2f57ac7385daa80db03e`
- Empirical 2-token compiled decoder margin: `0.189466` (stresses dyadic interval bounds!)
- Kernel-verified real-arithmetic margin: `> 188 / 1000 = 0.188` across all 576 states!
-/

def seed17MarginScaled : ℕ := 1614907704  -- > 0.188 * 2 * 65536^2 = 1614907703.296

def seed17WSumsTbl : Fin 24 → ℕ :=
  ![sumNatAcc 0 Seed17.wRow0, sumNatAcc 0 Seed17.wRow1, sumNatAcc 0 Seed17.wRow2,
    sumNatAcc 0 Seed17.wRow3, sumNatAcc 0 Seed17.wRow4, sumNatAcc 0 Seed17.wRow5,
    sumNatAcc 0 Seed17.wRow6, sumNatAcc 0 Seed17.wRow7, sumNatAcc 0 Seed17.wRow8,
    sumNatAcc 0 Seed17.wRow9, sumNatAcc 0 Seed17.wRow10, sumNatAcc 0 Seed17.wRow11,
    sumNatAcc 0 Seed17.wRow12, sumNatAcc 0 Seed17.wRow13, sumNatAcc 0 Seed17.wRow14,
    sumNatAcc 0 Seed17.wRow15, sumNatAcc 0 Seed17.wRow16, sumNatAcc 0 Seed17.wRow17,
    sumNatAcc 0 Seed17.wRow18, sumNatAcc 0 Seed17.wRow19, sumNatAcc 0 Seed17.wRow20,
    sumNatAcc 0 Seed17.wRow21, sumNatAcc 0 Seed17.wRow22, sumNatAcc 0 Seed17.wRow23]

def seed17WL1sTbl : Fin 24 → ℕ :=
  ![l1NatAcc wOffset 0 Seed17.wRow0, l1NatAcc wOffset 0 Seed17.wRow1,
    l1NatAcc wOffset 0 Seed17.wRow2, l1NatAcc wOffset 0 Seed17.wRow3,
    l1NatAcc wOffset 0 Seed17.wRow4, l1NatAcc wOffset 0 Seed17.wRow5,
    l1NatAcc wOffset 0 Seed17.wRow6, l1NatAcc wOffset 0 Seed17.wRow7,
    l1NatAcc wOffset 0 Seed17.wRow8, l1NatAcc wOffset 0 Seed17.wRow9,
    l1NatAcc wOffset 0 Seed17.wRow10, l1NatAcc wOffset 0 Seed17.wRow11,
    l1NatAcc wOffset 0 Seed17.wRow12, l1NatAcc wOffset 0 Seed17.wRow13,
    l1NatAcc wOffset 0 Seed17.wRow14, l1NatAcc wOffset 0 Seed17.wRow15,
    l1NatAcc wOffset 0 Seed17.wRow16, l1NatAcc wOffset 0 Seed17.wRow17,
    l1NatAcc wOffset 0 Seed17.wRow18, l1NatAcc wOffset 0 Seed17.wRow19,
    l1NatAcc wOffset 0 Seed17.wRow20, l1NatAcc wOffset 0 Seed17.wRow21,
    l1NatAcc wOffset 0 Seed17.wRow22, l1NatAcc wOffset 0 Seed17.wRow23]

def seed17T (a : Fin 2) (st : Fin 24 × Fin 24) : Fin 24 × Fin 24 :=
  (st.1, Seed17.jointTrans st.2 a)

def seed17Init (g : Equiv.Perm (Fin 4)) : Fin 24 × Fin 24 :=
  (s4Equiv.symm g, ⟨0, by decide⟩)

def seed17Pi (st : Fin 24 × Fin 24) : Equiv.Perm (Fin 4) :=
  s4Equiv (s4MulIdx (Seed17.gOrb st.2) st.1)

private lemma seed17_init_ok (g : Equiv.Perm (Fin 4)) :
    seed17Pi (seed17Init g) = g := by
  simp only [seed17Pi, seed17Init, s4Equiv_s4MulIdx]
  have h0 : Seed17.gOrb ⟨0, by decide⟩ = ⟨0, by decide⟩ := rfl
  rw [h0, s4Equiv_zero, one_mul, s4Equiv.apply_symm_apply]

private lemma seed17_orb_hom (a : Fin 2) (tid : Fin 24) :
    s4Equiv (Seed17.gOrb (Seed17.jointTrans tid a)) = s4Gen a * s4Equiv (Seed17.gOrb tid) := by
  fin_cases a <;> fin_cases tid <;> decide

private lemma seed17_hom_ok (a : Fin 2) (st : Fin 24 × Fin 24) :
    seed17Pi (seed17T a st) = s4Gen a * seed17Pi st := by
  simp only [seed17Pi, seed17T, s4Equiv_s4MulIdx, seed17_orb_hom, mul_assoc]

private lemma seed17_wLen (c : Fin 24) : (Seed17.wRows c).length = 64 := by
  fin_cases c <;> rfl

private lemma seed17_hLen (s0 tid : Fin 24) : (Seed17.hRows s0 tid).length = 64 := by
  fin_cases s0 <;> fin_cases tid <;> rfl

private lemma seed17_wSums_eq (c : Fin 24) :
    seed17WSumsTbl c = sumNatAcc 0 (Seed17.wRows c) := by
  fin_cases c <;> rfl

private lemma seed17_wL1s_eq (c : Fin 24) :
    seed17WL1sTbl c = l1NatAcc wOffset 0 (Seed17.wRows c) := by
  fin_cases c <;> rfl

private def seed17CheckRow (s0 : Fin 24) : Bool :=
  (List.finRange 24).all (fun tid =>
    checkStateNat Seed17.wRows Seed17.bShift seed17WSumsTbl seed17WL1sTbl
      (Seed17.hRows s0 tid) (s4MulIdx (Seed17.gOrb tid) s0) seed17MarginScaled)

private lemma seed17_row0  : seed17CheckRow ⟨0, by decide⟩ = true := rfl
private lemma seed17_row1  : seed17CheckRow ⟨1, by decide⟩ = true := rfl
private lemma seed17_row2  : seed17CheckRow ⟨2, by decide⟩ = true := rfl
private lemma seed17_row3  : seed17CheckRow ⟨3, by decide⟩ = true := rfl
private lemma seed17_row4  : seed17CheckRow ⟨4, by decide⟩ = true := rfl
private lemma seed17_row5  : seed17CheckRow ⟨5, by decide⟩ = true := rfl
private lemma seed17_row6  : seed17CheckRow ⟨6, by decide⟩ = true := rfl
private lemma seed17_row7  : seed17CheckRow ⟨7, by decide⟩ = true := rfl
private lemma seed17_row8  : seed17CheckRow ⟨8, by decide⟩ = true := rfl
private lemma seed17_row9  : seed17CheckRow ⟨9, by decide⟩ = true := rfl
private lemma seed17_row10 : seed17CheckRow ⟨10, by decide⟩ = true := rfl
private lemma seed17_row11 : seed17CheckRow ⟨11, by decide⟩ = true := rfl
private lemma seed17_row12 : seed17CheckRow ⟨12, by decide⟩ = true := rfl
private lemma seed17_row13 : seed17CheckRow ⟨13, by decide⟩ = true := rfl
private lemma seed17_row14 : seed17CheckRow ⟨14, by decide⟩ = true := rfl
private lemma seed17_row15 : seed17CheckRow ⟨15, by decide⟩ = true := rfl
private lemma seed17_row16 : seed17CheckRow ⟨16, by decide⟩ = true := rfl
private lemma seed17_row17 : seed17CheckRow ⟨17, by decide⟩ = true := rfl
private lemma seed17_row18 : seed17CheckRow ⟨18, by decide⟩ = true := rfl
private lemma seed17_row19 : seed17CheckRow ⟨19, by decide⟩ = true := rfl
private lemma seed17_row20 : seed17CheckRow ⟨20, by decide⟩ = true := rfl
private lemma seed17_row21 : seed17CheckRow ⟨21, by decide⟩ = true := rfl
private lemma seed17_row22 : seed17CheckRow ⟨22, by decide⟩ = true := rfl
private lemma seed17_row23 : seed17CheckRow ⟨23, by decide⟩ = true := rfl

private lemma seed17_all_rows_ok (s0 : Fin 24) : seed17CheckRow s0 = true := by
  fin_cases s0
  · exact seed17_row0
  · exact seed17_row1
  · exact seed17_row2
  · exact seed17_row3
  · exact seed17_row4
  · exact seed17_row5
  · exact seed17_row6
  · exact seed17_row7
  · exact seed17_row8
  · exact seed17_row9
  · exact seed17_row10
  · exact seed17_row11
  · exact seed17_row12
  · exact seed17_row13
  · exact seed17_row14
  · exact seed17_row15
  · exact seed17_row16
  · exact seed17_row17
  · exact seed17_row18
  · exact seed17_row19
  · exact seed17_row20
  · exact seed17_row21
  · exact seed17_row22
  · exact seed17_row23

/-- **Idea 4 Main Theorem 2 — Seed 17 Real-Checkpoint Kernel-Verified All-Length Exactness**:
    Stresses the exact dyadic interval bounds on Seed 17 (`multiseed_head_repair_s4_24_seed17.pt`,
    SHA-256 `462299c8...`, empirical 2-token compiled margin `0.189466`):
    1. Every single one of the `576` compiled states `(s0, tid)` has kernel-verified real-arithmetic
       decoder margin strictly exceeding `0.188` (`188 / 1000`) on `seed17Pi (s0, tid)`.
    2. By `all_start_finite_certification`, for **EVERY finite word `w : List (Fin 2)` of EVERY
       length** and **EVERY starting group element `g : Equiv.Perm (Fin 4)`**, Seed 17's compiled
       machine with its real trained linear decoder produces `evalWord s4Gen w g` as the
       **strict unique argmax**. -/
theorem seed17_compiled_all_word_exact
    (W : Fin 24 → Fin 64 → ℝ) (b : Fin 24 → ℝ) (h : Fin 24 → Fin 24 → Fin 64 → ℝ)
    (hbox : InDyadicBox Seed17.wRows Seed17.bShift Seed17.hRows W b h) :
    (∀ st : Fin 24 × Fin 24, ∀ g' : Equiv.Perm (Fin 4), g' ≠ seed17Pi st →
      (188 / 1000 : ℝ) <
        realLinearDecoder W b h st (seed17Pi st) - realLinearDecoder W b h st g') ∧
    (∀ (w : List (Fin 2)) (g : Equiv.Perm (Fin 4)),
      IsUniqueArgmax (realLinearDecoder W b h) (runFSM seed17T w (seed17Init g))
        (evalWord s4Gen w g)) := by
  have hmargin : ∀ st : Fin 24 × Fin 24, ∀ g' : Equiv.Perm (Fin 4), g' ≠ seed17Pi st →
      (188 / 1000 : ℝ) <
        realLinearDecoder W b h st (seed17Pi st) - realLinearDecoder W b h st g' := by
    rintro ⟨s0, tid⟩ g' hne
    have hst : checkStateNat Seed17.wRows Seed17.bShift seed17WSumsTbl seed17WL1sTbl
        (Seed17.hRows s0 tid) (s4MulIdx (Seed17.gOrb tid) s0) seed17MarginScaled = true :=
      (List.all_eq_true.mp (seed17_all_rows_ok s0)) tid (List.mem_finRange tid)
    have hlt := dyadic_state_margin_sound Seed17.wRows Seed17.bShift seed17WSumsTbl seed17WL1sTbl
      Seed17.hRows seed17_wLen seed17_hLen seed17_wSums_eq seed17_wL1s_eq W b h hbox
      s0 tid (s4MulIdx (Seed17.gOrb tid) s0) seed17MarginScaled hst g' hne
    have hnum : (188 / 1000 : ℝ) ≤ (seed17MarginScaled : ℝ) / (2 * (dyadicScale : ℝ) ^ 2) := by
      unfold seed17MarginScaled dyadicScale
      norm_num
    exact lt_of_le_of_lt hnum hlt
  have hdec : ∀ st : Fin 24 × Fin 24, IsUniqueArgmax (realLinearDecoder W b h) st (seed17Pi st) := by
    intro st g' hne
    have hm := hmargin st g' hne
    linarith
  exact ⟨hmargin, all_start_finite_certification s4Gen seed17T seed17Init seed17Pi
    (realLinearDecoder W b h) seed17_init_ok seed17_hom_ok hdec⟩

end Seed17Certification

section PlantedFaultRejections

/-!
### Idea 4 Planted-Fault Rejections (Constructively Refuted by Lean's Kernel)

Demonstrates that the kernel certification is non-vacuous by injecting two planted faults into
Seed 61 (matching `poison_mode = "transition"` and `"decoder"` in
`run_multiseed_internal_head_repair.py`) and proving the **negation** of the certification
hypotheses inside Lean's kernel.
-/

/-- Planted transition fault: corrupt `jointTrans 0 0` to `(jointTrans 0 0 + 1) mod 24`. -/
def seed61FaultTrans (tid : Fin 24) (a : Fin 2) : Fin 24 :=
  if tid = ⟨0, by decide⟩ ∧ a = ⟨0, by decide⟩ then
    ⟨((Seed61.jointTrans ⟨0, by decide⟩ ⟨0, by decide⟩).val + 1) % 24, Nat.mod_lt _ (by decide)⟩
  else
    Seed61.jointTrans tid a

def seed61FaultT (a : Fin 2) (st : Fin 24 × Fin 24) : Fin 24 × Fin 24 :=
  (st.1, seed61FaultTrans st.2 a)

/-- **Planted Transition Fault Constructively Rejected by Kernel**:
    With `seed61FaultT` (single corrupted transition at `tid = 0, a = 0`), NO state map
    `π : Fin 24 × Fin 24 → Equiv.Perm (Fin 4)` can satisfy the `all_start_finite_certification`
    hypotheses `h_init` and `h_hom`!
    Proof: from `seed61Init 1 = (0, 0)`, the corrupted `a = 0` transition lands on `(0, 2)`,
    colliding with the uncorrupted `a = 1` transition (`seed61FaultT 0 (seed61Init 1) =
    seed61FaultT 1 (seed61Init 1)`). By `h_hom` and `h_init`, this forces `s4Gen 0 = s4Gen 1`,
    contradicting `s4Gen 0 ≠ s4Gen 1`. -/
theorem seed61_planted_transition_fault_rejected :
    ¬ ∃ π : Fin 24 × Fin 24 → Equiv.Perm (Fin 4),
      (∀ g : Equiv.Perm (Fin 4), π (seed61Init g) = g) ∧
      (∀ (a : Fin 2) (st : Fin 24 × Fin 24), π (seed61FaultT a st) = s4Gen a * π st) := by
  rintro ⟨π, h_init, h_hom⟩
  -- `seed61FaultTrans 0 0 = 2`, and `Seed61.jointTrans 0 1 = 2` (generator 1 from state 0 also lands on 2)!
  -- Check directly: `seed61FaultT 0 (0, 0) = seed61FaultT 1 (0, 0)`!
  have hcollide : seed61FaultT ⟨0, by decide⟩ (seed61Init 1) =
                  seed61FaultT ⟨1, by decide⟩ (seed61Init 1) := by decide
  have h1 := h_hom ⟨0, by decide⟩ (seed61Init 1)
  have h2 := h_hom ⟨1, by decide⟩ (seed61Init 1)
  rw [hcollide, h_init 1, mul_one] at h1
  rw [h_init 1, mul_one] at h2
  have hgen_eq : s4Gen ⟨0, by decide⟩ = s4Gen ⟨1, by decide⟩ := h1.symm.trans h2
  have hgen_ne : s4Gen ⟨0, by decide⟩ ≠ s4Gen ⟨1, by decide⟩ := by decide
  exact hgen_ne hgen_eq

/-- Planted decoder fault: shift Seed 61's bias on class `1` upward by `+20.0` (`+20 * 65536`),
    leaving all `24 × 64` weights `W`, all 23 other biases, and all 576 hidden states untouched. -/
def seed61FaultBShift (c : Fin 24) : ℕ :=
  if c = ⟨1, by decide⟩ then Seed61.bShift c + 20 * dyadicScale else Seed61.bShift c

private lemma seed61_fault_rival_beats_target :
    checkRivalNat Seed61.wRows seed61FaultBShift seed61WSumsTbl seed61WL1sTbl
      (Seed61.hRows ⟨0, by decide⟩ ⟨0, by decide⟩)
      (l1NatAcc hOffset 0 (Seed61.hRows ⟨0, by decide⟩ ⟨0, by decide⟩))
      ⟨1, by decide⟩ ⟨0, by decide⟩
      (dotNatAcc 0 (Seed61.wRows ⟨1, by decide⟩) (Seed61.hRows ⟨0, by decide⟩ ⟨0, by decide⟩)) 0 = true :=
  rfl

/-- **Planted Decoder Fault Constructively Rejected by Kernel**:
    For ANY real weights `(W, b_fault, h)` within the exact `2⁻¹⁷` dyadic rounding box of Seed 61
    with a single bias corruption on class `1` (`+20.0`), the real-arithmetic decoder strictly
    prefers rival class `1` over true target class `0` at state `(0, 0)`. Consequently, the
    decoder hypothesis `∀ st, IsUniqueArgmax (realLinearDecoder W b_fault h) st (seed61Pi st)`
    of `all_start_finite_certification` is **PROVABLY FALSE** inside Lean's kernel. -/
theorem seed61_planted_decoder_fault_rejected
    (W : Fin 24 → Fin 64 → ℝ) (b_fault : Fin 24 → ℝ) (h : Fin 24 → Fin 24 → Fin 64 → ℝ)
    (hbox : InDyadicBox Seed61.wRows seed61FaultBShift Seed61.hRows W b_fault h) :
    ¬ ∀ st : Fin 24 × Fin 24,
        IsUniqueArgmax (realLinearDecoder W b_fault h) st (seed61Pi st) := by
  intro hall
  have h00 := hall (⟨0, by decide⟩, ⟨0, by decide⟩) (s4Equiv ⟨1, by decide⟩) (by decide)
  have hW' : ∀ cls : Fin 24, ∀ k : Fin 64,
      |W cls k - (((Seed61.wRows cls).getD k.val 0 : ℕ) : ℝ) / (dyadicScale : ℝ) +
        (wOffset : ℝ) / (dyadicScale : ℝ)| ≤ 1 / (2 * (dyadicScale : ℝ)) := by
    intro cls k
    have := hbox.1 cls k
    convert this using 2
    ring
  have hrev := dyadic_rival_margin_sound Seed61.wRows seed61FaultBShift seed61WSumsTbl seed61WL1sTbl
    (Seed61.hRows ⟨0, by decide⟩ ⟨0, by decide⟩) seed61_wLen (seed61_hLen ⟨0, by decide⟩ ⟨0, by decide⟩)
    seed61_wSums_eq seed61_wL1s_eq W b_fault (h ⟨0, by decide⟩ ⟨0, by decide⟩)
    hW' hbox.2.1 (hbox.2.2 ⟨0, by decide⟩ ⟨0, by decide⟩)
    ⟨1, by decide⟩ ⟨0, by decide⟩ (by decide) 0 seed61_fault_rival_beats_target
  have hpi00 : seed61Pi (⟨0, by decide⟩, ⟨0, by decide⟩) = s4Equiv ⟨0, by decide⟩ := by decide
  rw [hpi00] at h00
  simp only [realLinearDecoder, Equiv.symm_apply_apply] at h00
  simp only [Nat.cast_zero, zero_div] at hrev
  linarith

end PlantedFaultRejections

end SpinProofs
