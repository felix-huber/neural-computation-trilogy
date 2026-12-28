import Mathlib.Analysis.InnerProductSpace.PiL2
import Mathlib.GroupTheory.Perm.Fin
import Mathlib.Data.Fintype.BigOperators
import Mathlib.Tactic
import SpinProofs.Certification
import SpinProofs.CheckpointCert
import SpinProofs.RawWeightsData

namespace SpinProofs
namespace RawWeightsR11

open SpinProofs

abbrev State32 := EuclideanSpace ℝ (Fin 8 × Fin 4)

def toState32 (u : Fin 8 → Fin 4 → ℝ) : State32 :=
  WithLp.toLp 2 (fun p : Fin 8 × Fin 4 => u p.1 p.2)

def normSq4 (v : Fin 4 → ℝ) : ℝ :=
  v 0 ^ 2 + v 1 ^ 2 + v 2 ^ 2 + v 3 ^ 2

noncomputable def norm4 (v : Fin 4 → ℝ) : ℝ :=
  Real.sqrt (normSq4 v)

noncomputable def normalize4 (v : Fin 4 → ℝ) : Fin 4 → ℝ :=
  fun k => v k / norm4 v

def qmul4 (p q : Fin 4 → ℝ) : Fin 4 → ℝ :=
  ![p 0 * q 0 - p 1 * q 1 - p 2 * q 2 - p 3 * q 3,
    p 0 * q 1 + p 1 * q 0 + p 2 * q 3 - p 3 * q 2,
    p 0 * q 2 - p 1 * q 3 + p 2 * q 0 + p 3 * q 1,
    p 0 * q 3 + p 1 * q 2 - p 2 * q 1 + p 3 * q 0]

def qconj4 (q : Fin 4 → ℝ) : Fin 4 → ℝ :=
  ![q 0, -q 1, -q 2, -q 3]

def refl3 (s : ℝ) (u : Fin 4 → ℝ) : Fin 4 → ℝ :=
  ![u 0, u 1, u 2, s * u 3]

noncomputable def hardSign (z : ℝ) : ℝ :=
  if 0 ≤ z then 1 else -1

noncomputable def pin4BlockStep
    (qlRaw qrRaw : Fin 4 → ℝ) (signLogit : ℝ) (u : Fin 4 → ℝ) : Fin 4 → ℝ :=
  qmul4 (qmul4 (normalize4 qlRaw) (refl3 (hardSign signLogit) u)) (qconj4 (normalize4 qrRaw))

noncomputable def initState32 (initRaw : Fin 24 → Fin 8 → Fin 4 → ℝ) (s : Fin 24) : State32 :=
  toState32 (fun b => normalize4 (initRaw s b))

noncomputable def pin4FullStep
    (qlRaw qrRaw : Fin 3 → Fin 8 → Fin 4 → ℝ) (signLogit : Fin 3 → Fin 8 → ℝ)
    (a : Fin 3) (u : State32) : State32 :=
  toState32 (fun b => pin4BlockStep (qlRaw a b) (qrRaw a b) (signLogit a b) (fun k => u (b, k)))

def rawGen (a : Fin 3) : Equiv.Perm (Fin 4) := s4Equiv (rawGenIdx a)

def rawStep (a : Fin 3) (s : Fin 24) : Fin 24 := rawStepTable s a

def rawInit (g : Equiv.Perm (Fin 4)) : Fin 24 := rawPhiInv (s4Equiv.symm g)

def rawPi (s : Fin 24) : Equiv.Perm (Fin 4) := s4Equiv (rawPhi s)

noncomputable def rawLinearDecode
    (W : Fin 24 → Fin 8 → Fin 4 → ℝ) (bias : Fin 24 → ℝ)
    (u : State32) (g : Equiv.Perm (Fin 4)) : ℝ :=
  let c := rawPhiInv (s4Equiv.symm g)
  bias c + ∑ b : Fin 8, ∑ k : Fin 4, u (b, k) * W c b k

noncomputable def rawTiedDecode
    (initRaw : Fin 24 → Fin 8 → Fin 4 → ℝ)
    (u : State32) (g : Equiv.Perm (Fin 4)) : ℝ :=
  rawLinearDecode (fun c b => normalize4 (initRaw c b)) (fun _ => 0) u g

def InRawS233Box
    (initRaw : Fin 24 → Fin 8 → Fin 4 → ℝ)
    (qlRaw qrRaw : Fin 3 → Fin 8 → Fin 4 → ℝ)
    (signLogit : Fin 3 → Fin 8 → ℝ) : Prop :=
  (∀ s b k, |initRaw s b k - (rawInitQ s b k : ℝ) / (rawScale : ℝ)| ≤ 1 / (2 * (rawScale : ℝ))) ∧
  (∀ a b k, |qlRaw a b k - (rawQLQ a b k : ℝ) / (rawScale : ℝ)| ≤ 1 / (2 * (rawScale : ℝ))) ∧
  (∀ a b k, |qrRaw a b k - (rawQRQ a b k : ℝ) / (rawScale : ℝ)| ≤ 1 / (2 * (rawScale : ℝ))) ∧
  (∀ a b, |signLogit a b - (rawSignLogitQ a b : ℝ) / (rawScale : ℝ)| ≤ 1 / (2 * (rawScale : ℝ)))

theorem rawS233_stepTable_iso_S4 :
    (∀ s : Fin 24, rawPhiInv (rawPhi s) = s) ∧
    (∀ x : Fin 24, rawPhi (rawPhiInv x) = x) ∧
    (∀ s : Fin 24, ∀ a : Fin 3,
      s4Equiv (rawPhi (rawStepTable s a)) = rawGen a * s4Equiv (rawPhi s)) := by
  refine ⟨by decide +kernel, by decide +kernel, ?_⟩
  intro s a
  have h : rawPhi (rawStepTable s a) = s4Equiv.symm (rawGen a * s4Equiv (rawPhi s)) := by
    revert s a
    decide +kernel
  rw [h, Equiv.apply_symm_apply]

theorem rawS233_dyadicCenter_inBox :
    InRawS233Box
      (fun s b k => (rawInitQ s b k : ℝ) / (rawScale : ℝ))
      (fun a b k => (rawQLQ a b k : ℝ) / (rawScale : ℝ))
      (fun a b k => (rawQRQ a b k : ℝ) / (rawScale : ℝ))
      (fun a b => (rawSignLogitQ a b : ℝ) / (rawScale : ℝ)) ∧
    (Finset.univ.filter (fun p : Fin 3 × Fin 8 => rawSignLogitQ p.1 p.2 < 0)).card = 14 := by
  refine ⟨⟨fun _ _ _ => by simp, fun _ _ _ => by simp,
    fun _ _ _ => by simp, fun _ _ => by simp⟩, by decide +kernel⟩

section IntegerKernelWitnesses

private def normSq4Z (v : Fin 4 → ℤ) : ℤ :=
  v 0 * v 0 + v 1 * v 1 + v 2 * v 2 + v 3 * v 3

private def unit4Z (v : Fin 4 → ℤ) (m : ℤ) (k : Fin 4) : ℤ :=
  Int.ediv (v k * (rawScale : ℤ)) m

private def qmul4Z (p q : Fin 4 → ℤ) : Fin 4 → ℤ :=
  ![Int.ediv (p 0 * q 0 - p 1 * q 1 - p 2 * q 2 - p 3 * q 3) (rawScale : ℤ),
    Int.ediv (p 0 * q 1 + p 1 * q 0 + p 2 * q 3 - p 3 * q 2) (rawScale : ℤ),
    Int.ediv (p 0 * q 2 - p 1 * q 3 + p 2 * q 0 + p 3 * q 1) (rawScale : ℤ),
    Int.ediv (p 0 * q 3 + p 1 * q 2 - p 2 * q 1 + p 3 * q 0) (rawScale : ℤ)]

private def qconj4Z (q : Fin 4 → ℤ) : Fin 4 → ℤ :=
  ![q 0, -q 1, -q 2, -q 3]

private def refl3Z (sg : ℤ) (u : Fin 4 → ℤ) : Fin 4 → ℤ :=
  ![u 0, u 1, u 2, sg * u 3]

private def signZ (z : ℤ) : ℤ :=
  if 0 ≤ z then 1 else -1

private def pin4BlockStepZ
    (qlQ qrQ : Fin 4 → ℤ) (ml mr sgQ : ℤ) (uQ : Fin 4 → ℤ) (mu : ℤ) : Fin 4 → ℤ :=
  qmul4Z (qmul4Z (unit4Z qlQ ml) (refl3Z (signZ sgQ) (unit4Z uQ mu))) (qconj4Z (unit4Z qrQ mr))

private def initUnitZ (s : Fin 24) (b : Fin 8) : Fin 4 → ℤ :=
  unit4Z (rawInitQ s b) (rawInitNormQ s b)

private def distSq32Z (s₁ s₂ : Fin 24) : ℤ :=
  ∑ b : Fin 8, ∑ k : Fin 4, (initUnitZ s₁ b k - initUnitZ s₂ b k) ^ 2

private def rawLogitZ (s c : Fin 24) : ℤ :=
  ∑ b : Fin 8, ∑ k : Fin 4, initUnitZ s b k * initUnitZ c b k

private lemma rawInitNormQ_valid :
    ∀ s : Fin 24, ∀ b : Fin 8,
      50000 ≤ rawInitNormQ s b ∧
      rawInitNormQ s b * rawInitNormQ s b ≤ normSq4Z (rawInitQ s b) ∧
      normSq4Z (rawInitQ s b) < (rawInitNormQ s b + 1) * (rawInitNormQ s b + 1) := by
  decide +kernel

private lemma rawQLNormQ_valid :
    ∀ a : Fin 3, ∀ b : Fin 8,
      50000 ≤ rawQLNormQ a b ∧
      rawQLNormQ a b * rawQLNormQ a b ≤ normSq4Z (rawQLQ a b) ∧
      normSq4Z (rawQLQ a b) < (rawQLNormQ a b + 1) * (rawQLNormQ a b + 1) := by
  decide +kernel

private lemma rawQRNormQ_valid :
    ∀ a : Fin 3, ∀ b : Fin 8,
      50000 ≤ rawQRNormQ a b ∧
      rawQRNormQ a b * rawQRNormQ a b ≤ normSq4Z (rawQRQ a b) ∧
      normSq4Z (rawQRQ a b) < (rawQRNormQ a b + 1) * (rawQRNormQ a b + 1) := by
  decide +kernel

private lemma rawSignLogitQ_abs_ge :
    ∀ a : Fin 3, ∀ b : Fin 8, 1 ≤ |rawSignLogitQ a b| := by
  decide +kernel

private lemma rawStep_coord_err_le :
    ∀ s : Fin 24, ∀ a : Fin 3, ∀ b : Fin 8, ∀ k : Fin 4,
      |pin4BlockStepZ (rawQLQ a b) (rawQRQ a b) (rawQLNormQ a b) (rawQRNormQ a b)
          (rawSignLogitQ a b) (rawInitQ s b) (rawInitNormQ s b) k -
        initUnitZ (rawStepTable s a) b k| ≤ 55 := by
  decide +kernel

private lemma rawDistSq32Z_sep :
    ∀ s₁ : Fin 24, ∀ s₂ : Fin 24, s₁ ≠ s₂ →
      1315 * (rawScale : ℤ) ^ 2 ≤ 100 * distSq32Z s₁ s₂ := by
  decide +kernel

private lemma rawDistSq32Z_pair_10_17 :
    100 * distSq32Z 10 17 ≤ 1318 * (rawScale : ℤ) ^ 2 := by
  decide +kernel

private lemma rawLogitZ_margins :
    ∀ s : Fin 24, ∀ c : Fin 24, c ≠ s →
      655 * (rawScale : ℤ) ^ 2 <
        100 * (rawLogitZ s s - rawLogitZ s c - 960 * (rawScale : ℤ)) := by
  decide +kernel

end IntegerKernelWitnesses

section RealArithmeticSoundness

private lemma dist_state32_sq (u v : Fin 8 → Fin 4 → ℝ) :
    dist (toState32 u) (toState32 v) ^ 2 =
      ∑ b : Fin 8, ∑ k : Fin 4, (u b k - v b k) ^ 2 := by
  rw [EuclideanSpace.dist_eq]
  have hnn : 0 ≤ ∑ p : Fin 8 × Fin 4, dist (toState32 u p) (toState32 v p) ^ 2 :=
    Finset.sum_nonneg (fun _ _ => sq_nonneg _)
  rw [Real.sq_sqrt hnn, Fintype.sum_prod_type]
  refine Finset.sum_congr rfl (fun b _ => Finset.sum_congr rfl (fun k _ => ?_))
  simp [toState32, Real.dist_eq]

private lemma normSq4_nonneg (v : Fin 4 → ℝ) : 0 ≤ normSq4 v := by
  unfold normSq4
  positivity

private lemma norm4_sub_abs_le (x y : Fin 4 → ℝ) :
    |norm4 x - norm4 y| ≤ norm4 (fun k => x k - y k) := by
  have hcs : (x 0 * y 0 + x 1 * y 1 + x 2 * y 2 + x 3 * y 3) ^ 2 ≤ normSq4 x * normSq4 y := by
    unfold normSq4
    nlinarith [sq_nonneg (x 0 * y 1 - x 1 * y 0), sq_nonneg (x 0 * y 2 - x 2 * y 0),
      sq_nonneg (x 0 * y 3 - x 3 * y 0), sq_nonneg (x 1 * y 2 - x 2 * y 1),
      sq_nonneg (x 1 * y 3 - x 3 * y 1), sq_nonneg (x 2 * y 3 - x 3 * y 2)]
  have hnx : 0 ≤ norm4 x := Real.sqrt_nonneg _
  have hny : 0 ≤ norm4 y := Real.sqrt_nonneg _
  have hsq_xy : (norm4 x * norm4 y) ^ 2 = normSq4 x * normSq4 y := by
    rw [mul_pow, norm4, norm4, Real.sq_sqrt (normSq4_nonneg x), Real.sq_sqrt (normSq4_nonneg y)]
  have hdot : x 0 * y 0 + x 1 * y 1 + x 2 * y 2 + x 3 * y 3 ≤ norm4 x * norm4 y := by
    nlinarith [sq_nonneg (norm4 x * norm4 y - (x 0 * y 0 + x 1 * y 1 + x 2 * y 2 + x 3 * y 3)),
      mul_nonneg hnx hny]
  have hsq : (norm4 x - norm4 y) ^ 2 ≤ normSq4 (fun k => x k - y k) := by
    have h1 : norm4 x ^ 2 = normSq4 x := Real.sq_sqrt (normSq4_nonneg x)
    have h2 : norm4 y ^ 2 = normSq4 y := Real.sq_sqrt (normSq4_nonneg y)
    unfold normSq4 at h1 h2 ⊢
    nlinarith
  rw [← Real.sqrt_sq_eq_abs]
  exact Real.sqrt_le_sqrt hsq

private lemma unit4Z_abs_le (rQ : Fin 4 → ℤ) (m : ℤ)
    (hm_pos : 0 < m)
    (hm_hi : normSq4Z rQ < (m + 1) * (m + 1)) (k : Fin 4) :
    |unit4Z rQ m k| ≤ (rawScale : ℤ) := by
  have hk_sq : rQ k * rQ k ≤ normSq4Z rQ := by
    unfold normSq4Z
    fin_cases k
    · change rQ 0 * rQ 0 ≤ _; nlinarith [sq_nonneg (rQ 1), sq_nonneg (rQ 2), sq_nonneg (rQ 3)]
    · change rQ 1 * rQ 1 ≤ _; nlinarith [sq_nonneg (rQ 0), sq_nonneg (rQ 2), sq_nonneg (rQ 3)]
    · change rQ 2 * rQ 2 ≤ _; nlinarith [sq_nonneg (rQ 0), sq_nonneg (rQ 1), sq_nonneg (rQ 3)]
    · change rQ 3 * rQ 3 ≤ _; nlinarith [sq_nonneg (rQ 0), sq_nonneg (rQ 1), sq_nonneg (rQ 2)]
  have hk_lt : rQ k * rQ k < (m + 1) * (m + 1) := lt_of_le_of_lt hk_sq hm_hi
  have hk_abs : |rQ k| ≤ m := by
    have h1 : -(m + 1) < rQ k ∧ rQ k < m + 1 := by
      constructor <;> nlinarith
    rw [abs_le]
    omega
  have hS_pos : (0 : ℤ) < (rawScale : ℤ) := by unfold rawScale; decide
  have hmul_lo : (-(rawScale : ℤ)) * m ≤ rQ k * (rawScale : ℤ) := by
    have := (abs_le.mp hk_abs).1
    nlinarith
  have hmul_hi : rQ k * (rawScale : ℤ) < ((rawScale : ℤ) + 1) * m := by
    have := (abs_le.mp hk_abs).2
    nlinarith
  have hlo : -(rawScale : ℤ) ≤ unit4Z rQ m k := by
    unfold unit4Z
    exact (Int.le_ediv_iff_mul_le hm_pos).mpr hmul_lo
  have hhi : unit4Z rQ m k ≤ (rawScale : ℤ) := by
    unfold unit4Z
    have hlt : Int.ediv (rQ k * (rawScale : ℤ)) m < (rawScale : ℤ) + 1 :=
      (Int.ediv_lt_iff_lt_mul hm_pos).mpr hmul_hi
    omega
  exact abs_le.mpr ⟨hlo, hhi⟩

private lemma normalize4_box_err (r : Fin 4 → ℝ) (rQ : Fin 4 → ℤ) (m : ℤ)
    (hm50 : 50000 ≤ m)
    (hm_lo : m * m ≤ normSq4Z rQ)
    (hm_hi : normSq4Z rQ < (m + 1) * (m + 1))
    (hr : ∀ k, |r k - (rQ k : ℝ) / (rawScale : ℝ)| ≤ 1 / (2 * (rawScale : ℝ))) :
    ((3 / 4 : ℝ) ≤ norm4 r) ∧
    (∀ k, |unit4Z rQ m k| ≤ (rawScale : ℤ)) ∧
    (∀ k, |normalize4 r k - (unit4Z rQ m k : ℝ) / (rawScale : ℝ)| ≤ 5 / (rawScale : ℝ)) := by
  let S : ℝ := (rawScale : ℝ)
  have hS : (0 : ℝ) < S := by unfold S rawScale; norm_num
  have hS_val : S = 65536 := by unfold S rawScale; norm_num
  have hm_pos : (0 : ℤ) < m := by omega
  have hm_r : (50000 : ℝ) ≤ (m : ℝ) := by exact_mod_cast hm50
  let r0 : Fin 4 → ℝ := fun k => (rQ k : ℝ) / S
  have hnsq0 : normSq4 r0 = (normSq4Z rQ : ℝ) / S ^ 2 := by
    unfold normSq4 normSq4Z r0
    push_cast
    ring
  have hn0_lo : (m : ℝ) / S ≤ norm4 r0 := by
    have h1 : ((m : ℝ) / S) ^ 2 ≤ normSq4 r0 := by
      rw [hnsq0, div_pow]
      apply div_le_div_of_nonneg_right _ (sq_nonneg S)
      have : (m : ℝ) * (m : ℝ) ≤ (normSq4Z rQ : ℝ) := by exact_mod_cast hm_lo
      nlinarith
    have h2 : 0 ≤ (m : ℝ) / S := by positivity
    rw [← Real.sqrt_sq h2]
    exact Real.sqrt_le_sqrt h1
  have hn0_hi : norm4 r0 ≤ ((m : ℝ) + 1) / S := by
    have h1 : normSq4 r0 ≤ (((m : ℝ) + 1) / S) ^ 2 := by
      rw [hnsq0, div_pow]
      apply div_le_div_of_nonneg_right _ (sq_nonneg S)
      have : (normSq4Z rQ : ℝ) < ((m : ℝ) + 1) * ((m : ℝ) + 1) := by exact_mod_cast hm_hi
      nlinarith
    have h2 : 0 ≤ ((m : ℝ) + 1) / S := by positivity
    rw [← Real.sqrt_sq h2]
    exact Real.sqrt_le_sqrt h1
  have hdiff_norm : norm4 (fun k => r k - r0 k) ≤ 1 / S := by
    have hsq : normSq4 (fun k => r k - r0 k) ≤ (1 / S) ^ 2 := by
      have hk : ∀ k : Fin 4, (r k - r0 k) ^ 2 ≤ (1 / (2 * S)) ^ 2 := by
        intro k
        have h : |r k - r0 k| ≤ 1 / (2 * S) := hr k
        have h0 : 0 ≤ 1 / (2 * S) := by positivity
        nlinarith [sq_abs (r k - r0 k), abs_nonneg (r k - r0 k)]
      unfold normSq4
      dsimp only
      have h0 := hk 0; have h1 := hk 1; have h2 := hk 2; have h3 := hk 3
      have hfour : 4 * (1 / (2 * S)) ^ 2 = (1 / S) ^ 2 := by ring
      linarith
    have h2 : 0 ≤ 1 / S := by positivity
    rw [← Real.sqrt_sq h2]
    exact Real.sqrt_le_sqrt hsq
  have hn_diff : |norm4 r - norm4 r0| ≤ 1 / S :=
    le_trans (norm4_sub_abs_le r r0) hdiff_norm
  have hn0_m : |norm4 r0 - (m : ℝ) / S| ≤ 1 / S := by
    rw [abs_le]
    constructor
    · have : (0 : ℝ) ≤ 1 / S := by positivity
      linarith
    · have : ((m : ℝ) + 1) / S - (m : ℝ) / S = 1 / S := by ring
      linarith
  have hn_m : |norm4 r - (m : ℝ) / S| ≤ 2 / S := by
    calc |norm4 r - (m : ℝ) / S|
        = |(norm4 r - norm4 r0) + (norm4 r0 - (m : ℝ) / S)| := by ring_nf
      _ ≤ |norm4 r - norm4 r0| + |norm4 r0 - (m : ℝ) / S| := abs_add_le _ _
      _ ≤ 1 / S + 1 / S := add_le_add hn_diff hn0_m
      _ = 2 / S := by ring
  have hnr_ge : (3 / 4 : ℝ) ≤ norm4 r := by
    have h1 := (abs_le.mp hn_m).1
    rw [hS_val] at h1
    linarith
  have hnr_pos : (0 : ℝ) < norm4 r := by linarith
  have hu_bound : ∀ k, |unit4Z rQ m k| ≤ (rawScale : ℤ) :=
    unit4Z_abs_le rQ m hm_pos hm_hi
  refine ⟨hnr_ge, hu_bound, ?_⟩
  intro k
  let u0 : ℝ := (unit4Z rQ m k : ℝ) / S
  have hu0_abs : |u0| ≤ 1 := by
    unfold u0
    rw [abs_div, abs_of_pos hS, div_le_one hS]
    have hz : |(unit4Z rQ m k : ℝ)| ≤ ((rawScale : ℤ) : ℝ) := by exact_mod_cast hu_bound k
    simpa [S] using hz
  have hediv : rQ k * (rawScale : ℤ) = m * unit4Z rQ m k + Int.emod (rQ k * (rawScale : ℤ)) m := by
    unfold unit4Z
    exact (Int.mul_ediv_add_emod _ _).symm
  have hediv_r : (rQ k : ℝ) * S = (m : ℝ) * (unit4Z rQ m k : ℝ) + (Int.emod (rQ k * (rawScale : ℤ)) m : ℝ) := by
    have hcast : ((rQ k * (rawScale : ℤ) : ℤ) : ℝ) =
        ((m * unit4Z rQ m k + Int.emod (rQ k * (rawScale : ℤ)) m : ℤ) : ℝ) := by
      exact_mod_cast hediv
    push_cast at hcast
    simpa [S] using hcast
  have hrem_nn : (0 : ℝ) ≤ (Int.emod (rQ k * (rawScale : ℤ)) m : ℝ) := by
    exact_mod_cast Int.emod_nonneg (rQ k * (rawScale : ℤ)) (ne_of_gt hm_pos)
  have hrem_lt : (Int.emod (rQ k * (rawScale : ℤ)) m : ℝ) < (m : ℝ) := by
    exact_mod_cast Int.emod_lt_of_pos (rQ k * (rawScale : ℤ)) hm_pos
  have hmid : |r0 k - ((m : ℝ) / S) * u0| ≤ (m : ℝ) / S ^ 2 := by
    have hrew : r0 k - ((m : ℝ) / S) * u0 = (Int.emod (rQ k * (rawScale : ℤ)) m : ℝ) / S ^ 2 := by
      unfold r0 u0
      field_simp [hS.ne']
      linarith [hediv_r]
    rw [hrew, abs_of_nonneg (div_nonneg hrem_nn (sq_nonneg S))]
    exact div_le_div_of_nonneg_right (le_of_lt hrem_lt) (sq_nonneg S)
  have hterm3 : |((m : ℝ) / S - norm4 r) * u0| ≤ 2 / S := by
    rw [abs_mul, abs_sub_comm]
    calc |norm4 r - (m : ℝ) / S| * |u0| ≤ (2 / S) * 1 :=
          mul_le_mul hn_m hu0_abs (abs_nonneg _) (by positivity)
      _ = 2 / S := mul_one _
  have hnum : |r k - norm4 r * u0| ≤ 5 / (2 * S) + (m : ℝ) / S ^ 2 := by
    have hsplit : r k - norm4 r * u0 =
        (r k - r0 k) + (r0 k - ((m : ℝ) / S) * u0) + ((m : ℝ) / S - norm4 r) * u0 := by ring
    rw [hsplit]
    calc |(r k - r0 k) + (r0 k - ((m : ℝ) / S) * u0) + ((m : ℝ) / S - norm4 r) * u0|
        ≤ |(r k - r0 k) + (r0 k - ((m : ℝ) / S) * u0)| + |((m : ℝ) / S - norm4 r) * u0| :=
          abs_add_le _ _
      _ ≤ |r k - r0 k| + |r0 k - ((m : ℝ) / S) * u0| + |((m : ℝ) / S - norm4 r) * u0| := by
          linarith [abs_add_le (r k - r0 k) (r0 k - ((m : ℝ) / S) * u0)]
      _ ≤ 1 / (2 * S) + (m : ℝ) / S ^ 2 + 2 / S := by linarith [hr k, hmid, hterm3]
      _ = 5 / (2 * S) + (m : ℝ) / S ^ 2 := by ring
  have hm_le_nr : (m : ℝ) / S ≤ norm4 r + 2 / S := by
    have := (abs_le.mp hn_m).1
    linarith
  have hm_div : (m : ℝ) / S ^ 2 ≤ norm4 r / S + 2 / S ^ 2 := by
    have : (m : ℝ) / S ^ 2 = ((m : ℝ) / S) / S := by ring
    rw [this]
    have := div_le_div_of_nonneg_right hm_le_nr (le_of_lt hS)
    linarith [add_div (norm4 r) (2 / S) S, show (2 / S) / S = 2 / S ^ 2 by ring]
  have hscale_bound : 5 / (2 * S) + (m : ℝ) / S ^ 2 ≤ (5 / S) * norm4 r := by
    have haux : 5 / (2 * S) + 2 / S ^ 2 ≤ (4 / S) * norm4 r := by
      rw [hS_val]
      linarith
    linarith [show norm4 r / S + (4 / S) * norm4 r = (5 / S) * norm4 r by ring]
  have hrew_div : normalize4 r k - u0 = (r k - norm4 r * u0) / norm4 r := by
    unfold normalize4
    field_simp [hnr_pos.ne']
  rw [hrew_div, abs_div, abs_of_pos hnr_pos, div_le_iff₀ hnr_pos]
  exact le_trans hnum hscale_bound

private lemma hardSign_box_eq (z : ℝ) (zQ : ℤ)
    (habs : 1 ≤ |zQ|)
    (hz : |z - (zQ : ℝ) / (rawScale : ℝ)| ≤ 1 / (2 * (rawScale : ℝ))) :
    hardSign z = (signZ zQ : ℝ) := by
  let S : ℝ := (rawScale : ℝ)
  have hS : (0 : ℝ) < S := by unfold S rawScale; norm_num
  have h1 := (abs_le.mp hz).1
  have h2 := (abs_le.mp hz).2
  have habs_cases : zQ ≤ -1 ∨ 1 ≤ zQ := by
    rcases abs_cases zQ with ⟨h, _⟩ | ⟨h, _⟩ <;> omega
  unfold hardSign signZ
  by_cases hpos : 0 ≤ zQ
  · have hzQ_ge : (1 : ℝ) ≤ (zQ : ℝ) := by
      have : (1 : ℤ) ≤ zQ := by omega
      exact_mod_cast this
    have hz_ge : 0 ≤ z := by
      have : (1 : ℝ) / S ≤ (zQ : ℝ) / S := div_le_div_of_nonneg_right hzQ_ge (le_of_lt hS)
      have : (0 : ℝ) < 1 / (2 * S) := by positivity
      linarith [show (1 : ℝ) / S = 2 * (1 / (2 * S)) by ring]
    simp [hpos, hz_ge]
  · have hzQ_le : (zQ : ℝ) ≤ -1 := by
      have : zQ ≤ -1 := by omega
      exact_mod_cast this
    have hz_lt : z < 0 := by
      have : (zQ : ℝ) / S ≤ (-1 : ℝ) / S := div_le_div_of_nonneg_right hzQ_le (le_of_lt hS)
      have : (0 : ℝ) < 1 / (2 * S) := by positivity
      linarith [show (-1 : ℝ) / S = -2 * (1 / (2 * S)) by ring]
    simp [hpos, not_le.mpr hz_lt]

private lemma prod_box_err_gen {a a₀ b b₀ M epsA epsB : ℝ}
    (hM : 0 ≤ M) (heA : 0 ≤ epsA) (_heB : 0 ≤ epsB)
    (ha0 : |a₀| ≤ M) (hb0 : |b₀| ≤ 1)
    (ha : |a - a₀| ≤ epsA) (hb : |b - b₀| ≤ epsB) :
    |a * b - a₀ * b₀| ≤ epsA + M * epsB + epsA * epsB := by
  have hrew : a * b - a₀ * b₀ = (a - a₀) * b₀ + a₀ * (b - b₀) + (a - a₀) * (b - b₀) := by ring
  rw [hrew]
  have h1 : |(a - a₀) * b₀| ≤ epsA := by
    rw [abs_mul]
    calc |a - a₀| * |b₀| ≤ epsA * 1 := mul_le_mul ha hb0 (abs_nonneg _) heA
      _ = epsA := mul_one _
  have h2 : |a₀ * (b - b₀)| ≤ M * epsB := by
    rw [abs_mul]
    exact mul_le_mul ha0 hb (abs_nonneg _) hM
  have h3 : |(a - a₀) * (b - b₀)| ≤ epsA * epsB := by
    rw [abs_mul]
    exact mul_le_mul ha hb (abs_nonneg _) heA
  calc |(a - a₀) * b₀ + a₀ * (b - b₀) + (a - a₀) * (b - b₀)|
      ≤ |(a - a₀) * b₀ + a₀ * (b - b₀)| + |(a - a₀) * (b - b₀)| := abs_add_le _ _
    _ ≤ |(a - a₀) * b₀| + |a₀ * (b - b₀)| + |(a - a₀) * (b - b₀)| := by
        linarith [abs_add_le ((a - a₀) * b₀) (a₀ * (b - b₀))]
    _ ≤ epsA + M * epsB + epsA * epsB := by linarith

private lemma ediv_scale_err (n : ℤ) :
    |(n : ℝ) / (rawScale : ℝ) ^ 2 - (Int.ediv n (rawScale : ℤ) : ℝ) / (rawScale : ℝ)| ≤
      1 / (rawScale : ℝ) := by
  let S : ℝ := (rawScale : ℝ)
  have hS : (0 : ℝ) < S := by unfold S rawScale; norm_num
  have hSZ : (0 : ℤ) < (rawScale : ℤ) := by unfold rawScale; decide
  have hediv : n = (rawScale : ℤ) * Int.ediv n (rawScale : ℤ) + Int.emod n (rawScale : ℤ) :=
    (Int.mul_ediv_add_emod n (rawScale : ℤ)).symm
  have hediv_r : (n : ℝ) = S * (Int.ediv n (rawScale : ℤ) : ℝ) + (Int.emod n (rawScale : ℤ) : ℝ) := by
    have hcast : (n : ℝ) = (((rawScale : ℤ) * Int.ediv n (rawScale : ℤ) + Int.emod n (rawScale : ℤ) : ℤ) : ℝ) := by
      exact_mod_cast hediv
    push_cast at hcast
    simpa [S] using hcast
  have hrem_nn : (0 : ℝ) ≤ (Int.emod n (rawScale : ℤ) : ℝ) := by
    exact_mod_cast Int.emod_nonneg n (ne_of_gt hSZ)
  have hrem_lt : (Int.emod n (rawScale : ℤ) : ℝ) < S := by
    have hcast : (Int.emod n (rawScale : ℤ) : ℝ) < ((rawScale : ℤ) : ℝ) := by
      exact_mod_cast Int.emod_lt_of_pos n hSZ
    simpa [S] using hcast
  have hrew : (n : ℝ) / S ^ 2 - (Int.ediv n (rawScale : ℤ) : ℝ) / S =
      (Int.emod n (rawScale : ℤ) : ℝ) / S ^ 2 := by
    field_simp [hS.ne']
    linarith [hediv_r]
  rw [hrew, abs_of_nonneg (div_nonneg hrem_nn (sq_nonneg S))]
  calc (Int.emod n (rawScale : ℤ) : ℝ) / S ^ 2
      ≤ S / S ^ 2 := div_le_div_of_nonneg_right (le_of_lt hrem_lt) (sq_nonneg S)
    _ = 1 / S := by field_simp [hS.ne']

private lemma qmul4_box_err (p q : Fin 4 → ℝ) (pQ qQ : Fin 4 → ℤ) (M epsP epsQ : ℝ)
    (hM : 0 ≤ M) (heP : 0 ≤ epsP) (heQ : 0 ≤ epsQ)
    (hpQ : ∀ k, |(pQ k : ℝ) / (rawScale : ℝ)| ≤ M)
    (hqQ : ∀ k, |(qQ k : ℝ) / (rawScale : ℝ)| ≤ 1)
    (hp : ∀ k, |p k - (pQ k : ℝ) / (rawScale : ℝ)| ≤ epsP)
    (hq : ∀ k, |q k - (qQ k : ℝ) / (rawScale : ℝ)| ≤ epsQ)
    (k : Fin 4) :
    |qmul4 p q k - (qmul4Z pQ qQ k : ℝ) / (rawScale : ℝ)| ≤
      4 * (epsP + M * epsQ + epsP * epsQ) + 1 / (rawScale : ℝ) := by
  let S : ℝ := (rawScale : ℝ)
  have hS : (0 : ℝ) < S := by unfold S rawScale; norm_num
  have hterm : ∀ i j : Fin 4,
      |p i * q j - ((pQ i : ℝ) / S) * ((qQ j : ℝ) / S)| ≤ epsP + M * epsQ + epsP * epsQ :=
    fun i j => prod_box_err_gen hM heP heQ (hpQ i) (hqQ j) (hp i) (hq j)
  have hcomb : ∀ (t0 t1 t2 t3 s0 s1 s2 s3 : ℝ) (n : ℤ) (B : ℝ),
      |t0 - s0| ≤ B → |t1 - s1| ≤ B → |t2 - s2| ≤ B → |t3 - s3| ≤ B →
      (n : ℝ) / S ^ 2 = s0 + s1 + s2 + s3 →
      |(t0 + t1 + t2 + t3) - (Int.ediv n (rawScale : ℤ) : ℝ) / S| ≤ 4 * B + 1 / S := by
    intro t0 t1 t2 t3 s0 s1 s2 s3 n B h0 h1 h2 h3 hn
    have hsum : |(t0 + t1 + t2 + t3) - (n : ℝ) / S ^ 2| ≤ 4 * B := by
      rw [hn]
      have hrew : (t0 + t1 + t2 + t3) - (s0 + s1 + s2 + s3) =
          (t0 - s0) + (t1 - s1) + (t2 - s2) + (t3 - s3) := by ring
      rw [hrew]
      calc |(t0 - s0) + (t1 - s1) + (t2 - s2) + (t3 - s3)|
          ≤ |(t0 - s0) + (t1 - s1) + (t2 - s2)| + |t3 - s3| := abs_add_le _ _
        _ ≤ |(t0 - s0) + (t1 - s1)| + |t2 - s2| + |t3 - s3| := by
            linarith [abs_add_le ((t0 - s0) + (t1 - s1)) (t2 - s2)]
        _ ≤ |t0 - s0| + |t1 - s1| + |t2 - s2| + |t3 - s3| := by
            linarith [abs_add_le (t0 - s0) (t1 - s1)]
        _ ≤ 4 * B := by linarith
    calc |(t0 + t1 + t2 + t3) - (Int.ediv n (rawScale : ℤ) : ℝ) / S|
        = |((t0 + t1 + t2 + t3) - (n : ℝ) / S ^ 2) +
            ((n : ℝ) / S ^ 2 - (Int.ediv n (rawScale : ℤ) : ℝ) / S)| := by ring_nf
      _ ≤ |(t0 + t1 + t2 + t3) - (n : ℝ) / S ^ 2| +
            |(n : ℝ) / S ^ 2 - (Int.ediv n (rawScale : ℤ) : ℝ) / S| := abs_add_le _ _
      _ ≤ 4 * B + 1 / S := add_le_add hsum (ediv_scale_err n)
  fin_cases k
  · simp only [qmul4, qmul4Z]
    have hrew : p 0 * q 0 - p 1 * q 1 - p 2 * q 2 - p 3 * q 3 =
        p 0 * q 0 + (-(p 1 * q 1)) + (-(p 2 * q 2)) + (-(p 3 * q 3)) := by ring
    rw [hrew]
    refine hcomb (p 0 * q 0) (-(p 1 * q 1)) (-(p 2 * q 2)) (-(p 3 * q 3))
      (((pQ 0 : ℝ) / S) * ((qQ 0 : ℝ) / S))
      (-(((pQ 1 : ℝ) / S) * ((qQ 1 : ℝ) / S)))
      (-(((pQ 2 : ℝ) / S) * ((qQ 2 : ℝ) / S)))
      (-(((pQ 3 : ℝ) / S) * ((qQ 3 : ℝ) / S)))
      (pQ 0 * qQ 0 - pQ 1 * qQ 1 - pQ 2 * qQ 2 - pQ 3 * qQ 3)
      (epsP + M * epsQ + epsP * epsQ) (hterm 0 0) ?_ ?_ ?_ ?_
    · rw [show -(p 1 * q 1) - (-(((pQ 1 : ℝ) / S) * ((qQ 1 : ℝ) / S))) =
          -(p 1 * q 1 - ((pQ 1 : ℝ) / S) * ((qQ 1 : ℝ) / S)) by ring, abs_neg]
      exact hterm 1 1
    · rw [show -(p 2 * q 2) - (-(((pQ 2 : ℝ) / S) * ((qQ 2 : ℝ) / S))) =
          -(p 2 * q 2 - ((pQ 2 : ℝ) / S) * ((qQ 2 : ℝ) / S)) by ring, abs_neg]
      exact hterm 2 2
    · rw [show -(p 3 * q 3) - (-(((pQ 3 : ℝ) / S) * ((qQ 3 : ℝ) / S))) =
          -(p 3 * q 3 - ((pQ 3 : ℝ) / S) * ((qQ 3 : ℝ) / S)) by ring, abs_neg]
      exact hterm 3 3
    · push_cast; field_simp [hS.ne']; ring
  · simp only [qmul4, qmul4Z]
    have hrew : p 0 * q 1 + p 1 * q 0 + p 2 * q 3 - p 3 * q 2 =
        p 0 * q 1 + p 1 * q 0 + p 2 * q 3 + (-(p 3 * q 2)) := by ring
    rw [hrew]
    refine hcomb (p 0 * q 1) (p 1 * q 0) (p 2 * q 3) (-(p 3 * q 2))
      (((pQ 0 : ℝ) / S) * ((qQ 1 : ℝ) / S))
      (((pQ 1 : ℝ) / S) * ((qQ 0 : ℝ) / S))
      (((pQ 2 : ℝ) / S) * ((qQ 3 : ℝ) / S))
      (-(((pQ 3 : ℝ) / S) * ((qQ 2 : ℝ) / S)))
      (pQ 0 * qQ 1 + pQ 1 * qQ 0 + pQ 2 * qQ 3 - pQ 3 * qQ 2)
      (epsP + M * epsQ + epsP * epsQ) (hterm 0 1) (hterm 1 0) (hterm 2 3) ?_ ?_
    · rw [show -(p 3 * q 2) - (-(((pQ 3 : ℝ) / S) * ((qQ 2 : ℝ) / S))) =
          -(p 3 * q 2 - ((pQ 3 : ℝ) / S) * ((qQ 2 : ℝ) / S)) by ring, abs_neg]
      exact hterm 3 2
    · push_cast; field_simp [hS.ne']; ring
  · simp only [qmul4, qmul4Z]
    have hrew : p 0 * q 2 - p 1 * q 3 + p 2 * q 0 + p 3 * q 1 =
        p 0 * q 2 + (-(p 1 * q 3)) + p 2 * q 0 + p 3 * q 1 := by ring
    rw [hrew]
    refine hcomb (p 0 * q 2) (-(p 1 * q 3)) (p 2 * q 0) (p 3 * q 1)
      (((pQ 0 : ℝ) / S) * ((qQ 2 : ℝ) / S))
      (-(((pQ 1 : ℝ) / S) * ((qQ 3 : ℝ) / S)))
      (((pQ 2 : ℝ) / S) * ((qQ 0 : ℝ) / S))
      (((pQ 3 : ℝ) / S) * ((qQ 1 : ℝ) / S))
      (pQ 0 * qQ 2 - pQ 1 * qQ 3 + pQ 2 * qQ 0 + pQ 3 * qQ 1)
      (epsP + M * epsQ + epsP * epsQ) (hterm 0 2) ?_ (hterm 2 0) (hterm 3 1) ?_
    · rw [show -(p 1 * q 3) - (-(((pQ 1 : ℝ) / S) * ((qQ 3 : ℝ) / S))) =
          -(p 1 * q 3 - ((pQ 1 : ℝ) / S) * ((qQ 3 : ℝ) / S)) by ring, abs_neg]
      exact hterm 1 3
    · push_cast; field_simp [hS.ne']; ring
  · simp only [qmul4, qmul4Z]
    have hrew : p 0 * q 3 + p 1 * q 2 - p 2 * q 1 + p 3 * q 0 =
        p 0 * q 3 + p 1 * q 2 + (-(p 2 * q 1)) + p 3 * q 0 := by ring
    rw [hrew]
    refine hcomb (p 0 * q 3) (p 1 * q 2) (-(p 2 * q 1)) (p 3 * q 0)
      (((pQ 0 : ℝ) / S) * ((qQ 3 : ℝ) / S))
      (((pQ 1 : ℝ) / S) * ((qQ 2 : ℝ) / S))
      (-(((pQ 2 : ℝ) / S) * ((qQ 1 : ℝ) / S)))
      (((pQ 3 : ℝ) / S) * ((qQ 0 : ℝ) / S))
      (pQ 0 * qQ 3 + pQ 1 * qQ 2 - pQ 2 * qQ 1 + pQ 3 * qQ 0)
      (epsP + M * epsQ + epsP * epsQ) (hterm 0 3) (hterm 1 2) ?_ (hterm 3 0) ?_
    · rw [show -(p 2 * q 1) - (-(((pQ 2 : ℝ) / S) * ((qQ 1 : ℝ) / S))) =
          -(p 2 * q 1 - ((pQ 2 : ℝ) / S) * ((qQ 1 : ℝ) / S)) by ring, abs_neg]
      exact hterm 2 1
    · push_cast; field_simp [hS.ne']; ring

private lemma qmul4Z_abs_le_four (pQ qQ : Fin 4 → ℤ)
    (hp : ∀ k, |pQ k| ≤ (rawScale : ℤ)) (hq : ∀ k, |qQ k| ≤ (rawScale : ℤ)) (k : Fin 4) :
    |(qmul4Z pQ qQ k : ℝ) / (rawScale : ℝ)| ≤ 4 := by
  let S : ℝ := (rawScale : ℝ)
  have hS : (0 : ℝ) < S := by unfold S rawScale; norm_num
  have hSZ : (0 : ℤ) < (rawScale : ℤ) := by unfold rawScale; decide
  have hpq : ∀ i j : Fin 4, |pQ i * qQ j| ≤ (rawScale : ℤ) * (rawScale : ℤ) := by
    intro i j
    rw [abs_mul]
    exact mul_le_mul (hp i) (hq j) (abs_nonneg _) (le_of_lt hSZ)
  have hed : ∀ n : ℤ, |n| ≤ 4 * (rawScale : ℤ) * (rawScale : ℤ) →
      |(Int.ediv n (rawScale : ℤ) : ℝ) / S| ≤ 4 := by
    intro n hn
    have hlo : (-4 * (rawScale : ℤ)) * (rawScale : ℤ) ≤ n := by
      have := (abs_le.mp hn).1
      linarith
    have hhi : n < (4 * (rawScale : ℤ) + 1) * (rawScale : ℤ) := by
      have := (abs_le.mp hn).2
      nlinarith
    have h1 : -4 * (rawScale : ℤ) ≤ Int.ediv n (rawScale : ℤ) :=
      (Int.le_ediv_iff_mul_le hSZ).mpr hlo
    have h2 : Int.ediv n (rawScale : ℤ) ≤ 4 * (rawScale : ℤ) := by
      have hlt : Int.ediv n (rawScale : ℤ) < 4 * (rawScale : ℤ) + 1 :=
        (Int.ediv_lt_iff_lt_mul hSZ).mpr hhi
      omega
    have habs : |Int.ediv n (rawScale : ℤ)| ≤ 4 * (rawScale : ℤ) := abs_le.mpr ⟨h1, h2⟩
    rw [abs_div, abs_of_pos hS, div_le_iff₀ hS]
    have : |(Int.ediv n (rawScale : ℤ) : ℝ)| ≤ 4 * ((rawScale : ℤ) : ℝ) := by exact_mod_cast habs
    simpa [S] using this
  have hsum4 : ∀ a b c d : ℤ,
      |a| ≤ (rawScale : ℤ) * (rawScale : ℤ) →
      |b| ≤ (rawScale : ℤ) * (rawScale : ℤ) →
      |c| ≤ (rawScale : ℤ) * (rawScale : ℤ) →
      |d| ≤ (rawScale : ℤ) * (rawScale : ℤ) →
      |a + b + c + d| ≤ 4 * (rawScale : ℤ) * (rawScale : ℤ) := by
    intro a b c d ha hb hc hd
    rw [abs_le] at ha hb hc hd ⊢
    constructor <;> linarith
  fin_cases k
  · simp only [qmul4Z]
    apply hed
    rw [show pQ 0 * qQ 0 - pQ 1 * qQ 1 - pQ 2 * qQ 2 - pQ 3 * qQ 3 =
        pQ 0 * qQ 0 + (-(pQ 1 * qQ 1)) + (-(pQ 2 * qQ 2)) + (-(pQ 3 * qQ 3)) by ring]
    exact hsum4 _ _ _ _ (hpq 0 0) (by rw [abs_neg]; exact hpq 1 1)
      (by rw [abs_neg]; exact hpq 2 2) (by rw [abs_neg]; exact hpq 3 3)
  · simp only [qmul4Z]
    apply hed
    rw [show pQ 0 * qQ 1 + pQ 1 * qQ 0 + pQ 2 * qQ 3 - pQ 3 * qQ 2 =
        pQ 0 * qQ 1 + pQ 1 * qQ 0 + pQ 2 * qQ 3 + (-(pQ 3 * qQ 2)) by ring]
    exact hsum4 _ _ _ _ (hpq 0 1) (hpq 1 0) (hpq 2 3) (by rw [abs_neg]; exact hpq 3 2)
  · simp only [qmul4Z]
    apply hed
    rw [show pQ 0 * qQ 2 - pQ 1 * qQ 3 + pQ 2 * qQ 0 + pQ 3 * qQ 1 =
        pQ 0 * qQ 2 + (-(pQ 1 * qQ 3)) + pQ 2 * qQ 0 + pQ 3 * qQ 1 by ring]
    exact hsum4 _ _ _ _ (hpq 0 2) (by rw [abs_neg]; exact hpq 1 3) (hpq 2 0) (hpq 3 1)
  · simp only [qmul4Z]
    apply hed
    rw [show pQ 0 * qQ 3 + pQ 1 * qQ 2 - pQ 2 * qQ 1 + pQ 3 * qQ 0 =
        pQ 0 * qQ 3 + pQ 1 * qQ 2 + (-(pQ 2 * qQ 1)) + pQ 3 * qQ 0 by ring]
    exact hsum4 _ _ _ _ (hpq 0 3) (hpq 1 2) (by rw [abs_neg]; exact hpq 2 1) (hpq 3 0)

private lemma pin4BlockStep_box_err
    (ql qr u : Fin 4 → ℝ) (sg : ℝ)
    (qlQ qrQ uQ : Fin 4 → ℤ) (ml mr mu sgQ : ℤ)
    (hml50 : 50000 ≤ ml) (hml_lo : ml * ml ≤ normSq4Z qlQ) (hml_hi : normSq4Z qlQ < (ml + 1) * (ml + 1))
    (hmr50 : 50000 ≤ mr) (hmr_lo : mr * mr ≤ normSq4Z qrQ) (hmr_hi : normSq4Z qrQ < (mr + 1) * (mr + 1))
    (hmu50 : 50000 ≤ mu) (hmu_lo : mu * mu ≤ normSq4Z uQ) (hmu_hi : normSq4Z uQ < (mu + 1) * (mu + 1))
    (hsg_abs : 1 ≤ |sgQ|)
    (hql : ∀ k, |ql k - (qlQ k : ℝ) / (rawScale : ℝ)| ≤ 1 / (2 * (rawScale : ℝ)))
    (hqr : ∀ k, |qr k - (qrQ k : ℝ) / (rawScale : ℝ)| ≤ 1 / (2 * (rawScale : ℝ)))
    (hu : ∀ k, |u k - (uQ k : ℝ) / (rawScale : ℝ)| ≤ 1 / (2 * (rawScale : ℝ)))
    (hsg : |sg - (sgQ : ℝ) / (rawScale : ℝ)| ≤ 1 / (2 * (rawScale : ℝ)))
    (k : Fin 4) :
    |pin4BlockStep ql qr sg (normalize4 u) k -
      (pin4BlockStepZ qlQ qrQ ml mr sgQ uQ mu k : ℝ) / (rawScale : ℝ)| ≤ 250 / (rawScale : ℝ) := by
  let S : ℝ := (rawScale : ℝ)
  have hS : (0 : ℝ) < S := by unfold S rawScale; norm_num
  have hS_val : S = 65536 := by unfold S rawScale; norm_num
  have ⟨_, hql_b, hql_e⟩ := normalize4_box_err ql qlQ ml hml50 hml_lo hml_hi hql
  have ⟨_, hqr_b, hqr_e⟩ := normalize4_box_err qr qrQ mr hmr50 hmr_lo hmr_hi hqr
  have ⟨_, hu_b, hu_e⟩ := normalize4_box_err u uQ mu hmu50 hmu_lo hmu_hi hu
  have hsg_eq : hardSign sg = (signZ sgQ : ℝ) := hardSign_box_eq sg sgQ hsg_abs hsg
  have hsg_pm : signZ sgQ = 1 ∨ signZ sgQ = -1 := by
    unfold signZ; split_ifs <;> simp
  have hu_refl_b : ∀ j, |refl3Z (signZ sgQ) (unit4Z uQ mu) j| ≤ (rawScale : ℤ) := by
    intro j
    fin_cases j
    · simpa [refl3Z] using hu_b 0
    · simpa [refl3Z] using hu_b 1
    · simpa [refl3Z] using hu_b 2
    · simp only [refl3Z]
      rcases hsg_pm with h | h <;> simp [h, hu_b 3]
  have hu_refl_e : ∀ j,
      |refl3 (hardSign sg) (normalize4 u) j -
        (refl3Z (signZ sgQ) (unit4Z uQ mu) j : ℝ) / S| ≤ 5 / S := by
    intro j
    rw [hsg_eq]
    fin_cases j
    · simpa [refl3, refl3Z] using hu_e 0
    · simpa [refl3, refl3Z] using hu_e 1
    · simpa [refl3, refl3Z] using hu_e 2
    · change |(signZ sgQ : ℝ) * normalize4 u 3 - ((signZ sgQ * unit4Z uQ mu 3 : ℤ) : ℝ) / S| ≤ 5 / S
      push_cast
      rw [show (signZ sgQ : ℝ) * normalize4 u 3 - (signZ sgQ : ℝ) * (unit4Z uQ mu 3 : ℝ) / S =
          (signZ sgQ : ℝ) * (normalize4 u 3 - (unit4Z uQ mu 3 : ℝ) / S) by ring, abs_mul]
      rcases hsg_pm with h | h <;> simp [h] <;> exact hu_e 3
  have hql_r : ∀ j, |(unit4Z qlQ ml j : ℝ) / S| ≤ 1 := by
    intro j
    rw [abs_div, abs_of_pos hS, div_le_one hS]
    have : |(unit4Z qlQ ml j : ℝ)| ≤ ((rawScale : ℤ) : ℝ) := by exact_mod_cast hql_b j
    simpa [S] using this
  have hu_refl_r : ∀ j, |(refl3Z (signZ sgQ) (unit4Z uQ mu) j : ℝ) / S| ≤ 1 := by
    intro j
    rw [abs_div, abs_of_pos hS, div_le_one hS]
    have : |(refl3Z (signZ sgQ) (unit4Z uQ mu) j : ℝ)| ≤ ((rawScale : ℤ) : ℝ) := by
      exact_mod_cast hu_refl_b j
    simpa [S] using this
  have hp_e : ∀ j,
      |qmul4 (normalize4 ql) (refl3 (hardSign sg) (normalize4 u)) j -
        (qmul4Z (unit4Z qlQ ml) (refl3Z (signZ sgQ) (unit4Z uQ mu)) j : ℝ) / S| ≤ 42 / S := by
    intro j
    have h1 := qmul4_box_err (normalize4 ql) (refl3 (hardSign sg) (normalize4 u))
      (unit4Z qlQ ml) (refl3Z (signZ sgQ) (unit4Z uQ mu)) 1 (5 / S) (5 / S)
      zero_le_one (by positivity) (by positivity) hql_r hu_refl_r hql_e hu_refl_e j
    have h2 : 4 * (5 / S + 1 * (5 / S) + 5 / S * (5 / S)) + 1 / S ≤ 42 / S := by
      rw [hS_val]; norm_num
    exact le_trans h1 h2
  have hp_b : ∀ j,
      |(qmul4Z (unit4Z qlQ ml) (refl3Z (signZ sgQ) (unit4Z uQ mu)) j : ℝ) / S| ≤ 4 :=
    qmul4Z_abs_le_four (unit4Z qlQ ml) (refl3Z (signZ sgQ) (unit4Z uQ mu)) hql_b hu_refl_b
  have hqr_conj_r : ∀ j, |(qconj4Z (unit4Z qrQ mr) j : ℝ) / S| ≤ 1 := by
    intro j
    have hb : |qconj4Z (unit4Z qrQ mr) j| ≤ (rawScale : ℤ) := by
      fin_cases j <;> simp [qconj4Z, hqr_b]
    rw [abs_div, abs_of_pos hS, div_le_one hS]
    have : |(qconj4Z (unit4Z qrQ mr) j : ℝ)| ≤ ((rawScale : ℤ) : ℝ) := by exact_mod_cast hb
    simpa [S] using this
  have hqr_conj_e : ∀ j,
      |qconj4 (normalize4 qr) j - (qconj4Z (unit4Z qrQ mr) j : ℝ) / S| ≤ 5 / S := by
    intro j
    fin_cases j
    · simpa [qconj4, qconj4Z] using hqr_e 0
    · change |-normalize4 qr 1 - ((-unit4Z qrQ mr 1 : ℤ) : ℝ) / S| ≤ 5 / S
      push_cast
      rw [show -normalize4 qr 1 - -(unit4Z qrQ mr 1 : ℝ) / S =
          -(normalize4 qr 1 - (unit4Z qrQ mr 1 : ℝ) / S) by ring, abs_neg]
      exact hqr_e 1
    · change |-normalize4 qr 2 - ((-unit4Z qrQ mr 2 : ℤ) : ℝ) / S| ≤ 5 / S
      push_cast
      rw [show -normalize4 qr 2 - -(unit4Z qrQ mr 2 : ℝ) / S =
          -(normalize4 qr 2 - (unit4Z qrQ mr 2 : ℝ) / S) by ring, abs_neg]
      exact hqr_e 2
    · change |-normalize4 qr 3 - ((-unit4Z qrQ mr 3 : ℤ) : ℝ) / S| ≤ 5 / S
      push_cast
      rw [show -normalize4 qr 3 - -(unit4Z qrQ mr 3 : ℝ) / S =
          -(normalize4 qr 3 - (unit4Z qrQ mr 3 : ℝ) / S) by ring, abs_neg]
      exact hqr_e 3
  have hy := qmul4_box_err
    (qmul4 (normalize4 ql) (refl3 (hardSign sg) (normalize4 u))) (qconj4 (normalize4 qr))
    (qmul4Z (unit4Z qlQ ml) (refl3Z (signZ sgQ) (unit4Z uQ mu))) (qconj4Z (unit4Z qrQ mr))
    4 (42 / S) (5 / S) (by norm_num) (by positivity) (by positivity)
    hp_b hqr_conj_r hp_e hqr_conj_e k
  have h250 : 4 * (42 / S + 4 * (5 / S) + 42 / S * (5 / S)) + 1 / S ≤ 250 / S := by
    rw [hS_val]; norm_num
  exact le_trans hy h250

private lemma dist32_sq_box_err
    (initRaw : Fin 24 → Fin 8 → Fin 4 → ℝ)
    (hInit : ∀ s b k, |initRaw s b k - (rawInitQ s b k : ℝ) / (rawScale : ℝ)| ≤ 1 / (2 * (rawScale : ℝ)))
    (s₁ s₂ : Fin 24) :
    |dist (initState32 initRaw s₁) (initState32 initRaw s₂) ^ 2 -
      (distSq32Z s₁ s₂ : ℝ) / (rawScale : ℝ) ^ 2| ≤ 1312 / (rawScale : ℝ) := by
  let S : ℝ := (rawScale : ℝ)
  have hS : (0 : ℝ) < S := by unfold S rawScale; norm_num
  have hS_val : S = 65536 := by unfold S rawScale; norm_num
  rw [initState32, initState32, dist_state32_sq]
  have hq : (distSq32Z s₁ s₂ : ℝ) / S ^ 2 =
      ∑ b : Fin 8, ∑ k : Fin 4,
        ((initUnitZ s₁ b k : ℝ) / S - (initUnitZ s₂ b k : ℝ) / S) ^ 2 := by
    unfold distSq32Z
    push_cast
    rw [Finset.sum_div]
    refine Finset.sum_congr rfl (fun b _ => ?_)
    rw [Finset.sum_div]
    refine Finset.sum_congr rfl (fun k _ => ?_)
    field_simp [hS.ne']
  rw [hq, ← Finset.sum_sub_distrib]
  have hterm : ∀ b : Fin 8, ∀ k : Fin 4,
      |(normalize4 (initRaw s₁ b) k - normalize4 (initRaw s₂ b) k) ^ 2 -
        ((initUnitZ s₁ b k : ℝ) / S - (initUnitZ s₂ b k : ℝ) / S) ^ 2| ≤ 41 / S := by
    intro b k
    have hv1 := rawInitNormQ_valid s₁ b
    have hv2 := rawInitNormQ_valid s₂ b
    have ⟨_, hb1, he1⟩ := normalize4_box_err (initRaw s₁ b) (rawInitQ s₁ b) (rawInitNormQ s₁ b)
      hv1.1 hv1.2.1 hv1.2.2 (hInit s₁ b)
    have ⟨_, hb2, he2⟩ := normalize4_box_err (initRaw s₂ b) (rawInitQ s₂ b) (rawInitNormQ s₂ b)
      hv2.1 hv2.2.1 hv2.2.2 (hInit s₂ b)
    have hZ1 : |(initUnitZ s₁ b k : ℝ) / S| ≤ 1 := by
      rw [abs_div, abs_of_pos hS, div_le_one hS]
      have : |(initUnitZ s₁ b k : ℝ)| ≤ ((rawScale : ℤ) : ℝ) := by exact_mod_cast hb1 k
      simpa [S] using this
    have hZ2 : |(initUnitZ s₂ b k : ℝ) / S| ≤ 1 := by
      rw [abs_div, abs_of_pos hS, div_le_one hS]
      have : |(initUnitZ s₂ b k : ℝ)| ≤ ((rawScale : ℤ) : ℝ) := by exact_mod_cast hb2 k
      simpa [S] using this
    let d := normalize4 (initRaw s₁ b) k - normalize4 (initRaw s₂ b) k
    let d0 := (initUnitZ s₁ b k : ℝ) / S - (initUnitZ s₂ b k : ℝ) / S
    have hdiff : |d - d0| ≤ 10 / S := by
      have hrew : d - d0 =
          (normalize4 (initRaw s₁ b) k - (initUnitZ s₁ b k : ℝ) / S) -
          (normalize4 (initRaw s₂ b) k - (initUnitZ s₂ b k : ℝ) / S) := by
        unfold d d0; ring
      rw [hrew]
      calc |(normalize4 (initRaw s₁ b) k - (initUnitZ s₁ b k : ℝ) / S) -
              (normalize4 (initRaw s₂ b) k - (initUnitZ s₂ b k : ℝ) / S)|
          ≤ |normalize4 (initRaw s₁ b) k - (initUnitZ s₁ b k : ℝ) / S| +
              |normalize4 (initRaw s₂ b) k - (initUnitZ s₂ b k : ℝ) / S| := abs_sub _ _
        _ ≤ 5 / S + 5 / S := add_le_add (he1 k) (he2 k)
        _ = 10 / S := by ring
    have hd0 : |d0| ≤ 2 := by
      calc |d0| ≤ |(initUnitZ s₁ b k : ℝ) / S| + |(initUnitZ s₂ b k : ℝ) / S| := abs_sub _ _
        _ ≤ 1 + 1 := add_le_add hZ1 hZ2
        _ = 2 := by norm_num
    have hsum_abs : |d + d0| ≤ 4 + 10 / S := by
      have htwo : |(2 : ℝ)| = 2 := by norm_num
      calc |d + d0| = |(d - d0) + 2 * d0| := by ring_nf
        _ ≤ |d - d0| + |2 * d0| := abs_add_le _ _
        _ = |d - d0| + 2 * |d0| := by rw [abs_mul (2 : ℝ) d0, htwo]
        _ ≤ 10 / S + 2 * 2 := by linarith
        _ = 4 + 10 / S := by ring
    have hfac : d ^ 2 - d0 ^ 2 = (d - d0) * (d + d0) := by ring
    change |d ^ 2 - d0 ^ 2| ≤ 41 / S
    rw [hfac, abs_mul]
    calc |d - d0| * |d + d0| ≤ (10 / S) * (4 + 10 / S) :=
          mul_le_mul hdiff hsum_abs (abs_nonneg _) (by positivity)
      _ ≤ 41 / S := by rw [hS_val]; norm_num
  calc |∑ b : Fin 8, (∑ k : Fin 4, (normalize4 (initRaw s₁ b) k - normalize4 (initRaw s₂ b) k) ^ 2 -
          ∑ k : Fin 4, ((initUnitZ s₁ b k : ℝ) / S - (initUnitZ s₂ b k : ℝ) / S) ^ 2)|
      ≤ ∑ b : Fin 8, |∑ k : Fin 4, (normalize4 (initRaw s₁ b) k - normalize4 (initRaw s₂ b) k) ^ 2 -
          ∑ k : Fin 4, ((initUnitZ s₁ b k : ℝ) / S - (initUnitZ s₂ b k : ℝ) / S) ^ 2| :=
        Finset.abs_sum_le_sum_abs _ _
    _ ≤ ∑ _b : Fin 8, (4 * (41 / S)) := by
        refine Finset.sum_le_sum (fun b _ => ?_)
        rw [← Finset.sum_sub_distrib]
        calc |∑ k : Fin 4, ((normalize4 (initRaw s₁ b) k - normalize4 (initRaw s₂ b) k) ^ 2 -
                ((initUnitZ s₁ b k : ℝ) / S - (initUnitZ s₂ b k : ℝ) / S) ^ 2)|
            ≤ ∑ k : Fin 4, |(normalize4 (initRaw s₁ b) k - normalize4 (initRaw s₂ b) k) ^ 2 -
                ((initUnitZ s₁ b k : ℝ) / S - (initUnitZ s₂ b k : ℝ) / S) ^ 2| :=
              Finset.abs_sum_le_sum_abs _ _
          _ ≤ ∑ _k : Fin 4, (41 / S) := Finset.sum_le_sum (fun k _ => hterm b k)
          _ = 4 * (41 / S) := by simp
    _ = 1312 / S := by simp; ring

theorem rawS233_voronoi_snapping_exact
    (initRaw : Fin 24 → Fin 8 → Fin 4 → ℝ)
    (qlRaw qrRaw : Fin 3 → Fin 8 → Fin 4 → ℝ)
    (signLogit : Fin 3 → Fin 8 → ℝ)
    (hbox : InRawS233Box initRaw qlRaw qrRaw signLogit) :
    (∀ s b, (3 / 4 : ℝ) ≤ norm4 (initRaw s b)) ∧
    (∀ a b, (3 / 4 : ℝ) ≤ norm4 (qlRaw a b) ∧ (3 / 4 : ℝ) ≤ norm4 (qrRaw a b)) ∧
    (∀ s₁ s₂ : Fin 24, s₁ ≠ s₂ →
      (36 / 10 : ℝ) ≤ dist (initState32 initRaw s₁) (initState32 initRaw s₂)) ∧
    (∀ s : Fin 24, ∀ a : Fin 3,
      dist (pin4FullStep qlRaw qrRaw signLogit a (initState32 initRaw s))
        (initState32 initRaw (rawStepTable s a)) < (1 / 20 : ℝ)) ∧
    (∀ s : Fin 24, ∀ a : Fin 3, ∀ s' : Fin 24, s' ≠ rawStepTable s a →
      dist (pin4FullStep qlRaw qrRaw signLogit a (initState32 initRaw s))
        (initState32 initRaw (rawStepTable s a)) <
      dist (pin4FullStep qlRaw qrRaw signLogit a (initState32 initRaw s))
        (initState32 initRaw s')) := by
  let S : ℝ := (rawScale : ℝ)
  have hS : (0 : ℝ) < S := by unfold S rawScale; norm_num
  have hS_val : S = 65536 := by unfold S rawScale; norm_num
  have hnorm_init : ∀ s b, (3 / 4 : ℝ) ≤ norm4 (initRaw s b) := fun s b =>
    (normalize4_box_err (initRaw s b) (rawInitQ s b) (rawInitNormQ s b)
      (rawInitNormQ_valid s b).1 (rawInitNormQ_valid s b).2.1 (rawInitNormQ_valid s b).2.2
      (hbox.1 s b)).1
  have hnorm_gen : ∀ a b, (3 / 4 : ℝ) ≤ norm4 (qlRaw a b) ∧ (3 / 4 : ℝ) ≤ norm4 (qrRaw a b) := by
    intro a b
    exact ⟨(normalize4_box_err (qlRaw a b) (rawQLQ a b) (rawQLNormQ a b)
        (rawQLNormQ_valid a b).1 (rawQLNormQ_valid a b).2.1 (rawQLNormQ_valid a b).2.2
        (hbox.2.1 a b)).1,
      (normalize4_box_err (qrRaw a b) (rawQRQ a b) (rawQRNormQ a b)
        (rawQRNormQ_valid a b).1 (rawQRNormQ_valid a b).2.1 (rawQRNormQ_valid a b).2.2
        (hbox.2.2.1 a b)).1⟩
  have hsep : ∀ s₁ s₂ : Fin 24, s₁ ≠ s₂ →
      (36 / 10 : ℝ) ≤ dist (initState32 initRaw s₁) (initState32 initRaw s₂) := by
    intro s₁ s₂ hne
    have herr := dist32_sq_box_err initRaw hbox.1 s₁ s₂
    have hlo := (abs_le.mp herr).1
    have hint : (1315 : ℝ) * S ^ 2 ≤ 100 * (distSq32Z s₁ s₂ : ℝ) := by
      have hcast : ((1315 * (rawScale : ℤ) ^ 2 : ℤ) : ℝ) ≤ ((100 * distSq32Z s₁ s₂ : ℤ) : ℝ) := by
        exact_mod_cast rawDistSq32Z_sep s₁ s₂ hne
      push_cast at hcast
      simpa [S] using hcast
    have hdiv : (1315 / 100 : ℝ) ≤ (distSq32Z s₁ s₂ : ℝ) / S ^ 2 := by
      rw [div_le_div_iff₀ (by norm_num) (sq_pos_of_pos hS)]
      linarith
    have hsq : (36 / 10 : ℝ) ^ 2 ≤ dist (initState32 initRaw s₁) (initState32 initRaw s₂) ^ 2 := by
      have h1312 : (1312 : ℝ) / S ≤ 3 / 100 := by rw [hS_val]; norm_num
      nlinarith
    nlinarith [dist_nonneg (x := initState32 initRaw s₁) (y := initState32 initRaw s₂)]
  have hstep : ∀ s : Fin 24, ∀ a : Fin 3,
      dist (pin4FullStep qlRaw qrRaw signLogit a (initState32 initRaw s))
        (initState32 initRaw (rawStepTable s a)) < (1 / 20 : ℝ) := by
    intro s a
    have hsq_lt : dist (pin4FullStep qlRaw qrRaw signLogit a (initState32 initRaw s))
        (initState32 initRaw (rawStepTable s a)) ^ 2 < (1 / 20 : ℝ) ^ 2 := by
      unfold pin4FullStep initState32
      rw [dist_state32_sq]
      have hcoord : ∀ b : Fin 8, ∀ k : Fin 4,
          (pin4BlockStep (qlRaw a b) (qrRaw a b) (signLogit a b)
              (fun j => toState32 (fun b' => normalize4 (initRaw s b')) (b, j)) k -
            normalize4 (initRaw (rawStepTable s a) b) k) ^ 2 ≤ (310 / S) ^ 2 := by
        intro b k
        have heq_in : (fun j => toState32 (fun b' => normalize4 (initRaw s b')) (b, j)) =
            normalize4 (initRaw s b) := rfl
        rw [heq_in]
        have hstep_e := pin4BlockStep_box_err (qlRaw a b) (qrRaw a b) (initRaw s b) (signLogit a b)
          (rawQLQ a b) (rawQRQ a b) (rawInitQ s b) (rawQLNormQ a b) (rawQRNormQ a b)
          (rawInitNormQ s b) (rawSignLogitQ a b)
          (rawQLNormQ_valid a b).1 (rawQLNormQ_valid a b).2.1 (rawQLNormQ_valid a b).2.2
          (rawQRNormQ_valid a b).1 (rawQRNormQ_valid a b).2.1 (rawQRNormQ_valid a b).2.2
          (rawInitNormQ_valid s b).1 (rawInitNormQ_valid s b).2.1 (rawInitNormQ_valid s b).2.2
          (rawSignLogitQ_abs_ge a b) (hbox.2.1 a b) (hbox.2.2.1 a b) (hbox.1 s b) (hbox.2.2.2 a b) k
        have hns_e := (normalize4_box_err (initRaw (rawStepTable s a) b)
          (rawInitQ (rawStepTable s a) b) (rawInitNormQ (rawStepTable s a) b)
          (rawInitNormQ_valid (rawStepTable s a) b).1
          (rawInitNormQ_valid (rawStepTable s a) b).2.1
          (rawInitNormQ_valid (rawStepTable s a) b).2.2
          (hbox.1 (rawStepTable s a) b)).2.2 k
        have hz_diff :
            |(pin4BlockStepZ (rawQLQ a b) (rawQRQ a b) (rawQLNormQ a b) (rawQRNormQ a b)
                (rawSignLogitQ a b) (rawInitQ s b) (rawInitNormQ s b) k : ℝ) / S -
              (initUnitZ (rawStepTable s a) b k : ℝ) / S| ≤ 55 / S := by
          rw [← sub_div, abs_div, abs_of_pos hS]
          apply div_le_div_of_nonneg_right _ (le_of_lt hS)
          exact_mod_cast rawStep_coord_err_le s a b k
        have habs : |pin4BlockStep (qlRaw a b) (qrRaw a b) (signLogit a b) (normalize4 (initRaw s b)) k -
            normalize4 (initRaw (rawStepTable s a) b) k| ≤ 310 / S := by
          let y := pin4BlockStep (qlRaw a b) (qrRaw a b) (signLogit a b) (normalize4 (initRaw s b)) k
          let y0 := (pin4BlockStepZ (rawQLQ a b) (rawQRQ a b) (rawQLNormQ a b) (rawQRNormQ a b)
            (rawSignLogitQ a b) (rawInitQ s b) (rawInitNormQ s b) k : ℝ) / S
          let c := normalize4 (initRaw (rawStepTable s a) b) k
          let c0 := (initUnitZ (rawStepTable s a) b k : ℝ) / S
          have hstep_e' : |y - y0| ≤ 250 / S := hstep_e
          have hns_e' : |c - c0| ≤ 5 / S := hns_e
          have hrew : y - c = (y - y0) + (y0 - c0) + (c0 - c) := by ring
          change |y - c| ≤ 310 / S
          rw [hrew]
          calc |(y - y0) + (y0 - c0) + (c0 - c)|
              ≤ |(y - y0) + (y0 - c0)| + |c0 - c| := abs_add_le _ _
            _ ≤ |y - y0| + |y0 - c0| + |c - c0| := by
                rw [abs_sub_comm c0 c]; linarith [abs_add_le (y - y0) (y0 - c0)]
            _ ≤ 250 / S + 55 / S + 5 / S := by linarith
            _ = 310 / S := by ring
        nlinarith [sq_abs (pin4BlockStep (qlRaw a b) (qrRaw a b) (signLogit a b)
            (normalize4 (initRaw s b)) k - normalize4 (initRaw (rawStepTable s a) b) k),
          abs_nonneg (pin4BlockStep (qlRaw a b) (qrRaw a b) (signLogit a b)
            (normalize4 (initRaw s b)) k - normalize4 (initRaw (rawStepTable s a) b) k),
          show (0 : ℝ) ≤ 310 / S by positivity]
      calc ∑ b : Fin 8, ∑ k : Fin 4,
            (pin4BlockStep (qlRaw a b) (qrRaw a b) (signLogit a b)
                (fun j => toState32 (fun b' => normalize4 (initRaw s b')) (b, j)) k -
              normalize4 (initRaw (rawStepTable s a) b) k) ^ 2
          ≤ ∑ _b : Fin 8, ∑ _k : Fin 4, (310 / S) ^ 2 :=
            Finset.sum_le_sum (fun b _ => Finset.sum_le_sum (fun k _ => hcoord b k))
        _ = 32 * (310 / S) ^ 2 := by simp; ring
        _ < (1 / 20 : ℝ) ^ 2 := by rw [hS_val]; norm_num
    nlinarith [dist_nonneg (x := pin4FullStep qlRaw qrRaw signLogit a (initState32 initRaw s))
      (y := initState32 initRaw (rawStepTable s a))]
  have huniq : ∀ s : Fin 24, ∀ a : Fin 3, ∀ s' : Fin 24, s' ≠ rawStepTable s a →
      dist (pin4FullStep qlRaw qrRaw signLogit a (initState32 initRaw s))
        (initState32 initRaw (rawStepTable s a)) <
      dist (pin4FullStep qlRaw qrRaw signLogit a (initState32 initRaw s))
        (initState32 initRaw s') := by
    intro s a
    refine voronoi_snapping_unique (initState32 initRaw) (36 / 10 : ℝ)
      (pin4FullStep qlRaw qrRaw signLogit a (initState32 initRaw s)) (rawStepTable s a) hsep ?_
    have := hstep s a
    linarith
  exact ⟨hnorm_init, hnorm_gen, hsep, hstep, huniq⟩

private lemma rawTiedDecode_box_err
    (initRaw : Fin 24 → Fin 8 → Fin 4 → ℝ)
    (hInit : ∀ s b k, |initRaw s b k - (rawInitQ s b k : ℝ) / (rawScale : ℝ)| ≤ 1 / (2 * (rawScale : ℝ)))
    (s c : Fin 24) :
    |(∑ b : Fin 8, ∑ k : Fin 4,
        normalize4 (initRaw s b) k * normalize4 (initRaw c b) k) -
      (rawLogitZ s c : ℝ) / (rawScale : ℝ) ^ 2| ≤ 480 / (rawScale : ℝ) := by
  let S : ℝ := (rawScale : ℝ)
  have hS : (0 : ℝ) < S := by unfold S rawScale; norm_num
  have hS_val : S = 65536 := by unfold S rawScale; norm_num
  have hq : (rawLogitZ s c : ℝ) / S ^ 2 =
      ∑ b : Fin 8, ∑ k : Fin 4, ((initUnitZ s b k : ℝ) / S) * ((initUnitZ c b k : ℝ) / S) := by
    unfold rawLogitZ
    push_cast
    rw [Finset.sum_div]
    refine Finset.sum_congr rfl (fun b _ => ?_)
    rw [Finset.sum_div]
    refine Finset.sum_congr rfl (fun k _ => ?_)
    ring
  rw [hq, ← Finset.sum_sub_distrib]
  have hterm : ∀ b : Fin 8, ∀ k : Fin 4,
      |normalize4 (initRaw s b) k * normalize4 (initRaw c b) k -
        ((initUnitZ s b k : ℝ) / S) * ((initUnitZ c b k : ℝ) / S)| ≤ 15 / S := by
    intro b k
    have hvs := rawInitNormQ_valid s b
    have hvc := rawInitNormQ_valid c b
    have ⟨_, hbs, hes⟩ := normalize4_box_err (initRaw s b) (rawInitQ s b) (rawInitNormQ s b)
      hvs.1 hvs.2.1 hvs.2.2 (hInit s b)
    have ⟨_, hbc, hec⟩ := normalize4_box_err (initRaw c b) (rawInitQ c b) (rawInitNormQ c b)
      hvc.1 hvc.2.1 hvc.2.2 (hInit c b)
    have hZs : |(initUnitZ s b k : ℝ) / S| ≤ 1 := by
      rw [abs_div, abs_of_pos hS, div_le_one hS]
      have : |(initUnitZ s b k : ℝ)| ≤ ((rawScale : ℤ) : ℝ) := by exact_mod_cast hbs k
      simpa [S] using this
    have hZc : |(initUnitZ c b k : ℝ) / S| ≤ 1 := by
      rw [abs_div, abs_of_pos hS, div_le_one hS]
      have : |(initUnitZ c b k : ℝ)| ≤ ((rawScale : ℤ) : ℝ) := by exact_mod_cast hbc k
      simpa [S] using this
    have hp := prod_box_err_gen zero_le_one (by positivity) (by positivity) hZs hZc (hes k) (hec k)
    have h15 : 5 / S + 1 * (5 / S) + 5 / S * (5 / S) ≤ 15 / S := by rw [hS_val]; norm_num
    exact le_trans hp h15
  calc |∑ b : Fin 8, (∑ k : Fin 4, normalize4 (initRaw s b) k * normalize4 (initRaw c b) k -
          ∑ k : Fin 4, ((initUnitZ s b k : ℝ) / S) * ((initUnitZ c b k : ℝ) / S))|
      ≤ ∑ b : Fin 8, |∑ k : Fin 4, normalize4 (initRaw s b) k * normalize4 (initRaw c b) k -
          ∑ k : Fin 4, ((initUnitZ s b k : ℝ) / S) * ((initUnitZ c b k : ℝ) / S)| :=
        Finset.abs_sum_le_sum_abs _ _
    _ ≤ ∑ _b : Fin 8, (4 * (15 / S)) := by
        refine Finset.sum_le_sum (fun b _ => ?_)
        rw [← Finset.sum_sub_distrib]
        calc |∑ k : Fin 4, (normalize4 (initRaw s b) k * normalize4 (initRaw c b) k -
                ((initUnitZ s b k : ℝ) / S) * ((initUnitZ c b k : ℝ) / S))|
            ≤ ∑ k : Fin 4, |normalize4 (initRaw s b) k * normalize4 (initRaw c b) k -
                ((initUnitZ s b k : ℝ) / S) * ((initUnitZ c b k : ℝ) / S)| :=
              Finset.abs_sum_le_sum_abs _ _
          _ ≤ ∑ _k : Fin 4, (15 / S) := Finset.sum_le_sum (fun k _ => hterm b k)
          _ = 4 * (15 / S) := by simp
    _ = 480 / S := by simp; ring

theorem rawS233_decoder_margin_exact
    (initRaw : Fin 24 → Fin 8 → Fin 4 → ℝ)
    (qlRaw qrRaw : Fin 3 → Fin 8 → Fin 4 → ℝ)
    (signLogit : Fin 3 → Fin 8 → ℝ)
    (hbox : InRawS233Box initRaw qlRaw qrRaw signLogit) :
    ∀ s : Fin 24, ∀ g' : Equiv.Perm (Fin 4), g' ≠ rawPi s →
      (655 / 100 : ℝ) <
        rawTiedDecode initRaw (initState32 initRaw s) (rawPi s) -
        rawTiedDecode initRaw (initState32 initRaw s) g' := by
  intro s g' hne
  let c := rawPhiInv (s4Equiv.symm g')
  have hcne : c ≠ s := by
    intro heq
    apply hne
    have hphi := rawS233_stepTable_iso_S4.2.1 (s4Equiv.symm g')
    have h1 : s4Equiv.symm g' = rawPhi s := by rw [← hphi, ← heq]
    unfold rawPi
    rw [← h1, Equiv.apply_symm_apply]
  have he1 := rawTiedDecode_box_err initRaw hbox.1 s s
  have he2 := rawTiedDecode_box_err initRaw hbox.1 s c
  have h1 := (abs_le.mp he1).1
  have h2 := (abs_le.mp he2).2
  let S : ℝ := (rawScale : ℝ)
  have hS : (0 : ℝ) < S := by unfold S rawScale; norm_num
  have hS2 : (0 : ℝ) < S ^ 2 := sq_pos_of_pos hS
  have hint : (655 : ℝ) * S ^ 2 < 100 * ((rawLogitZ s s : ℝ) - (rawLogitZ s c : ℝ) - 960 * S) := by
    have hcast : ((655 * (rawScale : ℤ) ^ 2 : ℤ) : ℝ) <
        ((100 * (rawLogitZ s s - rawLogitZ s c - 960 * (rawScale : ℤ)) : ℤ) : ℝ) := by
      exact_mod_cast rawLogitZ_margins s c hcne
    push_cast at hcast
    simpa [S] using hcast
  have hdiv : (655 / 100 : ℝ) <
      ((rawLogitZ s s : ℝ) - (rawLogitZ s c : ℝ)) / S ^ 2 - 960 / S := by
    rw [lt_sub_iff_add_lt, lt_div_iff₀ hS2]
    have hmul : 960 / S * S ^ 2 = 960 * S := by field_simp [hS.ne']
    nlinarith [hmul]
  have hpi : rawPhiInv (s4Equiv.symm (rawPi s)) = s := by
    unfold rawPi
    rw [Equiv.symm_apply_apply]
    exact rawS233_stepTable_iso_S4.1 s
  have hsub : ((rawLogitZ s s : ℝ) - (rawLogitZ s c : ℝ)) / S ^ 2 =
      (rawLogitZ s s : ℝ) / S ^ 2 - (rawLogitZ s c : ℝ) / S ^ 2 := sub_div _ _ _
  have h960 : (480 : ℝ) / S + 480 / S = 960 / S := by ring
  simp only [rawTiedDecode, rawLinearDecode, initState32, toState32, hpi, zero_add]
  change (655 / 100 : ℝ) <
    (∑ b : Fin 8, ∑ k : Fin 4, normalize4 (initRaw s b) k * normalize4 (initRaw s b) k) -
    (∑ b : Fin 8, ∑ k : Fin 4, normalize4 (initRaw s b) k * normalize4 (initRaw c b) k)
  linarith

private lemma rawS233_init_ok : ∀ g : Equiv.Perm (Fin 4), rawPi (rawInit g) = g := by
  intro g
  unfold rawPi rawInit
  rw [rawS233_stepTable_iso_S4.2.1 (s4Equiv.symm g), Equiv.apply_symm_apply]

private lemma rawS233_hom_ok :
    ∀ a : Fin 3, ∀ s : Fin 24, rawPi (rawStep a s) = rawGen a * rawPi s := by
  intro a s
  exact rawS233_stepTable_iso_S4.2.2 s a

theorem rawS233_end_to_end_all_word_exact
    (initRaw : Fin 24 → Fin 8 → Fin 4 → ℝ)
    (qlRaw qrRaw : Fin 3 → Fin 8 → Fin 4 → ℝ)
    (signLogit : Fin 3 → Fin 8 → ℝ)
    (hbox : InRawS233Box initRaw qlRaw qrRaw signLogit) :
    (∀ s : Fin 24, ∀ a : Fin 3, ∀ s' : Fin 24, s' ≠ rawStep a s →
      dist (pin4FullStep qlRaw qrRaw signLogit a (initState32 initRaw s))
        (initState32 initRaw (rawStep a s)) <
      dist (pin4FullStep qlRaw qrRaw signLogit a (initState32 initRaw s))
        (initState32 initRaw s')) ∧
    (∀ s : Fin 24, ∀ g' : Equiv.Perm (Fin 4), g' ≠ rawPi s →
      (655 / 100 : ℝ) <
        rawTiedDecode initRaw (initState32 initRaw s) (rawPi s) -
        rawTiedDecode initRaw (initState32 initRaw s) g') ∧
    (∀ (w : List (Fin 3)) (g : Equiv.Perm (Fin 4)),
      IsUniqueArgmax (fun s => rawTiedDecode initRaw (initState32 initRaw s))
        (runFSM rawStep w (rawInit g)) (evalWord rawGen w g)) := by
  have hsnap := (rawS233_voronoi_snapping_exact initRaw qlRaw qrRaw signLogit hbox).2.2.2.2
  have hmarg := rawS233_decoder_margin_exact initRaw qlRaw qrRaw signLogit hbox
  refine ⟨hsnap, hmarg, ?_⟩
  exact all_start_finite_certification rawGen rawStep rawInit rawPi
    (fun s => rawTiedDecode initRaw (initState32 initRaw s))
    rawS233_init_ok rawS233_hom_ok
    (fun s g' hne => by have := hmarg s g' hne; linarith)

end RealArithmeticSoundness

section PlantedRawWeightFaultRefutations

def rawQLFaultQ (a : Fin 3) (b : Fin 8) (k : Fin 4) : ℤ :=
  if a = 2 ∧ b = 1 ∧ k = 2 then rawQLQ 2 1 2 - 20 * (rawScale : ℤ) else rawQLQ a b k

private def rawQLFaultNorm21 : ℤ := 1216355

private lemma rawQLFaultNorm21_valid :
    50000 ≤ rawQLFaultNorm21 ∧
    rawQLFaultNorm21 * rawQLFaultNorm21 ≤ normSq4Z (rawQLFaultQ 2 1) ∧
    normSq4Z (rawQLFaultQ 2 1) < (rawQLFaultNorm21 + 1) * (rawQLFaultNorm21 + 1) := by
  decide +kernel

private def faultBlock1DiffSqZ : ℤ :=
  ∑ k : Fin 4,
    (pin4BlockStepZ (rawQLFaultQ 2 1) (rawQRQ 2 1) rawQLFaultNorm21 (rawQRNormQ 2 1)
        (rawSignLogitQ 2 1) (rawInitQ 13 1) (rawInitNormQ 13 1) k -
      initUnitZ (rawStepTable 13 2) 1 k) ^ 2

private lemma faultBlock1DiffSqZ_ge :
    383 * (rawScale : ℤ) ^ 2 ≤ 100 * faultBlock1DiffSqZ := by
  decide +kernel

private lemma faultBlock1DiffCoord_le :
    ∀ k : Fin 4,
      |pin4BlockStepZ (rawQLFaultQ 2 1) (rawQRQ 2 1) rawQLFaultNorm21 (rawQRNormQ 2 1)
          (rawSignLogitQ 2 1) (rawInitQ 13 1) (rawInitNormQ 13 1) k -
        initUnitZ (rawStepTable 13 2) 1 k| ≤ 5 * (rawScale : ℤ) := by
  decide +kernel

theorem rawS233_planted_quaternion_fault_rejected
    (initRaw : Fin 24 → Fin 8 → Fin 4 → ℝ)
    (qlRaw qrRaw : Fin 3 → Fin 8 → Fin 4 → ℝ)
    (signLogit : Fin 3 → Fin 8 → ℝ)
    (hInit : ∀ s b k, |initRaw s b k - (rawInitQ s b k : ℝ) / (rawScale : ℝ)| ≤ 1 / (2 * (rawScale : ℝ)))
    (hQL : ∀ a b k, |qlRaw a b k - (rawQLFaultQ a b k : ℝ) / (rawScale : ℝ)| ≤ 1 / (2 * (rawScale : ℝ)))
    (hQR : ∀ a b k, |qrRaw a b k - (rawQRQ a b k : ℝ) / (rawScale : ℝ)| ≤ 1 / (2 * (rawScale : ℝ)))
    (hSg : ∀ a b, |signLogit a b - (rawSignLogitQ a b : ℝ) / (rawScale : ℝ)| ≤ 1 / (2 * (rawScale : ℝ))) :
    ¬ ∃ d_min : ℝ,
        (∀ s₁ s₂ : Fin 24, s₁ ≠ s₂ →
          d_min ≤ dist (initState32 initRaw s₁) (initState32 initRaw s₂)) ∧
        (∀ s : Fin 24, ∀ a : Fin 3,
          dist (pin4FullStep qlRaw qrRaw signLogit a (initState32 initRaw s))
            (initState32 initRaw (rawStepTable s a)) < d_min / 2) := by
  rintro ⟨d_min, hsep, heta⟩
  let S : ℝ := (rawScale : ℝ)
  have hS : (0 : ℝ) < S := by unfold S rawScale; norm_num
  have hS_val : S = 65536 := by unfold S rawScale; norm_num
  have hd_pair : d_min < (364 / 100 : ℝ) := by
    have hle := hsep 10 17 (by decide)
    have herr := dist32_sq_box_err initRaw hInit 10 17
    have hhi := (abs_le.mp herr).2
    have hint : 100 * (distSq32Z 10 17 : ℝ) ≤ 1318 * S ^ 2 := by
      have hcast : ((100 * distSq32Z 10 17 : ℤ) : ℝ) ≤ ((1318 * (rawScale : ℤ) ^ 2 : ℤ) : ℝ) := by
        exact_mod_cast rawDistSq32Z_pair_10_17
      push_cast at hcast
      simpa [S] using hcast
    have hdiv : (distSq32Z 10 17 : ℝ) / S ^ 2 ≤ 1318 / 100 := by
      rw [div_le_div_iff₀ (sq_pos_of_pos hS) (by norm_num)]
      linarith
    have h1312 : (1312 : ℝ) / S ≤ 3 / 100 := by rw [hS_val]; norm_num
    have hsq_lt : dist (initState32 initRaw 10) (initState32 initRaw 17) ^ 2 < (364 / 100 : ℝ) ^ 2 := by
      nlinarith
    have hlt : dist (initState32 initRaw 10) (initState32 initRaw 17) < 364 / 100 := by
      nlinarith [dist_nonneg (x := initState32 initRaw 10) (y := initState32 initRaw 17)]
    linarith
  have hstep_lt : dist (pin4FullStep qlRaw qrRaw signLogit 2 (initState32 initRaw 13))
      (initState32 initRaw (rawStepTable 13 2)) < (182 / 100 : ℝ) := by
    have := heta 13 2
    linarith
  have hstep_ge : (19 / 10 : ℝ) ≤
      dist (pin4FullStep qlRaw qrRaw signLogit 2 (initState32 initRaw 13))
        (initState32 initRaw (rawStepTable 13 2)) := by
    have hsq_ge : (19 / 10 : ℝ) ^ 2 ≤
        dist (pin4FullStep qlRaw qrRaw signLogit 2 (initState32 initRaw 13))
          (initState32 initRaw (rawStepTable 13 2)) ^ 2 := by
      unfold pin4FullStep initState32
      rw [dist_state32_sq]
      have hsingle :
          ∑ k : Fin 4,
            (pin4BlockStep (qlRaw 2 1) (qrRaw 2 1) (signLogit 2 1) (normalize4 (initRaw 13 1)) k -
              normalize4 (initRaw (rawStepTable 13 2) 1) k) ^ 2 ≤
          ∑ b : Fin 8, ∑ k : Fin 4,
            (pin4BlockStep (qlRaw 2 b) (qrRaw 2 b) (signLogit 2 b)
                (fun j => toState32 (fun b' => normalize4 (initRaw 13 b')) (b, j)) k -
              normalize4 (initRaw (rawStepTable 13 2) b) k) ^ 2 := by
        exact Finset.single_le_sum (f := fun b : Fin 8 =>
          ∑ k : Fin 4,
            (pin4BlockStep (qlRaw 2 b) (qrRaw 2 b) (signLogit 2 b)
                (fun j => toState32 (fun b' => normalize4 (initRaw 13 b')) (b, j)) k -
              normalize4 (initRaw (rawStepTable 13 2) b) k) ^ 2)
          (fun b _ => Finset.sum_nonneg (fun _ _ => sq_nonneg _)) (Finset.mem_univ (1 : Fin 8))
      have hblk_err : ∀ k : Fin 4,
          ((pin4BlockStepZ (rawQLFaultQ 2 1) (rawQRQ 2 1) rawQLFaultNorm21 (rawQRNormQ 2 1)
              (rawSignLogitQ 2 1) (rawInitQ 13 1) (rawInitNormQ 13 1) k : ℝ) / S -
            (initUnitZ (rawStepTable 13 2) 1 k : ℝ) / S) ^ 2 -
          (pin4BlockStep (qlRaw 2 1) (qrRaw 2 1) (signLogit 2 1) (normalize4 (initRaw 13 1)) k -
            normalize4 (initRaw (rawStepTable 13 2) 1) k) ^ 2 ≤ 3000 / S := by
        intro k
        have hy_e := pin4BlockStep_box_err (qlRaw 2 1) (qrRaw 2 1) (initRaw 13 1) (signLogit 2 1)
          (rawQLFaultQ 2 1) (rawQRQ 2 1) (rawInitQ 13 1) rawQLFaultNorm21 (rawQRNormQ 2 1)
          (rawInitNormQ 13 1) (rawSignLogitQ 2 1)
          rawQLFaultNorm21_valid.1 rawQLFaultNorm21_valid.2.1 rawQLFaultNorm21_valid.2.2
          (rawQRNormQ_valid 2 1).1 (rawQRNormQ_valid 2 1).2.1 (rawQRNormQ_valid 2 1).2.2
          (rawInitNormQ_valid 13 1).1 (rawInitNormQ_valid 13 1).2.1 (rawInitNormQ_valid 13 1).2.2
          (rawSignLogitQ_abs_ge 2 1) (hQL 2 1) (hQR 2 1) (hInit 13 1) (hSg 2 1) k
        have hc_e := (normalize4_box_err (initRaw (rawStepTable 13 2) 1)
          (rawInitQ (rawStepTable 13 2) 1) (rawInitNormQ (rawStepTable 13 2) 1)
          (rawInitNormQ_valid (rawStepTable 13 2) 1).1
          (rawInitNormQ_valid (rawStepTable 13 2) 1).2.1
          (rawInitNormQ_valid (rawStepTable 13 2) 1).2.2
          (hInit (rawStepTable 13 2) 1)).2.2 k
        let d := pin4BlockStep (qlRaw 2 1) (qrRaw 2 1) (signLogit 2 1) (normalize4 (initRaw 13 1)) k -
          normalize4 (initRaw (rawStepTable 13 2) 1) k
        let d0 := (pin4BlockStepZ (rawQLFaultQ 2 1) (rawQRQ 2 1) rawQLFaultNorm21 (rawQRNormQ 2 1)
          (rawSignLogitQ 2 1) (rawInitQ 13 1) (rawInitNormQ 13 1) k : ℝ) / S -
          (initUnitZ (rawStepTable 13 2) 1 k : ℝ) / S
        have hdd0 : |d - d0| ≤ 255 / S := by
          have hrew : d - d0 =
              (pin4BlockStep (qlRaw 2 1) (qrRaw 2 1) (signLogit 2 1) (normalize4 (initRaw 13 1)) k -
                (pin4BlockStepZ (rawQLFaultQ 2 1) (rawQRQ 2 1) rawQLFaultNorm21 (rawQRNormQ 2 1)
                  (rawSignLogitQ 2 1) (rawInitQ 13 1) (rawInitNormQ 13 1) k : ℝ) / S) -
              (normalize4 (initRaw (rawStepTable 13 2) 1) k -
                (initUnitZ (rawStepTable 13 2) 1 k : ℝ) / S) := by
            unfold d d0; ring
          rw [hrew]
          calc |(pin4BlockStep (qlRaw 2 1) (qrRaw 2 1) (signLogit 2 1) (normalize4 (initRaw 13 1)) k -
                  (pin4BlockStepZ (rawQLFaultQ 2 1) (rawQRQ 2 1) rawQLFaultNorm21 (rawQRNormQ 2 1)
                    (rawSignLogitQ 2 1) (rawInitQ 13 1) (rawInitNormQ 13 1) k : ℝ) / S) -
                (normalize4 (initRaw (rawStepTable 13 2) 1) k -
                  (initUnitZ (rawStepTable 13 2) 1 k : ℝ) / S)|
              ≤ |pin4BlockStep (qlRaw 2 1) (qrRaw 2 1) (signLogit 2 1) (normalize4 (initRaw 13 1)) k -
                  (pin4BlockStepZ (rawQLFaultQ 2 1) (rawQRQ 2 1) rawQLFaultNorm21 (rawQRNormQ 2 1)
                    (rawSignLogitQ 2 1) (rawInitQ 13 1) (rawInitNormQ 13 1) k : ℝ) / S| +
                |normalize4 (initRaw (rawStepTable 13 2) 1) k -
                  (initUnitZ (rawStepTable 13 2) 1 k : ℝ) / S| := abs_sub _ _
            _ ≤ 250 / S + 5 / S := add_le_add hy_e hc_e
            _ = 255 / S := by ring
        have hd0_le : |d0| ≤ 5 := by
          unfold d0
          rw [← sub_div, abs_div, abs_of_pos hS, div_le_iff₀ hS]
          have : |(pin4BlockStepZ (rawQLFaultQ 2 1) (rawQRQ 2 1) rawQLFaultNorm21 (rawQRNormQ 2 1)
              (rawSignLogitQ 2 1) (rawInitQ 13 1) (rawInitNormQ 13 1) k : ℝ) -
            (initUnitZ (rawStepTable 13 2) 1 k : ℝ)| ≤ 5 * ((rawScale : ℤ) : ℝ) := by
            exact_mod_cast faultBlock1DiffCoord_le k
          simpa [S] using this
        have hsum_abs : |d0 + d| ≤ 10 + 255 / S := by
          calc |d0 + d| = |2 * d0 + (d - d0)| := by ring_nf
            _ ≤ |2 * d0| + |d - d0| := abs_add_le _ _
            _ = 2 * |d0| + |d - d0| := by rw [abs_mul (2 : ℝ) d0, abs_of_pos two_pos]
            _ ≤ 2 * 5 + 255 / S := by linarith
            _ = 10 + 255 / S := by ring
        change d0 ^ 2 - d ^ 2 ≤ 3000 / S
        have hle : d0 ^ 2 - d ^ 2 ≤ |d0 ^ 2 - d ^ 2| := le_abs_self _
        have hfac : |d0 ^ 2 - d ^ 2| = |d - d0| * |d0 + d| := by
          rw [show d0 ^ 2 - d ^ 2 = -(d - d0) * (d0 + d) by ring, abs_mul, abs_neg]
        calc d0 ^ 2 - d ^ 2 ≤ |d - d0| * |d0 + d| := by rw [← hfac]; exact hle
          _ ≤ (255 / S) * (10 + 255 / S) := mul_le_mul hdd0 hsum_abs (abs_nonneg _) (by positivity)
          _ ≤ 3000 / S := by rw [hS_val]; norm_num
      have hq_blk : (faultBlock1DiffSqZ : ℝ) / S ^ 2 =
          ∑ k : Fin 4,
            ((pin4BlockStepZ (rawQLFaultQ 2 1) (rawQRQ 2 1) rawQLFaultNorm21 (rawQRNormQ 2 1)
                (rawSignLogitQ 2 1) (rawInitQ 13 1) (rawInitNormQ 13 1) k : ℝ) / S -
              (initUnitZ (rawStepTable 13 2) 1 k : ℝ) / S) ^ 2 := by
        unfold faultBlock1DiffSqZ
        push_cast
        rw [Finset.sum_div]
        refine Finset.sum_congr rfl (fun k _ => ?_)
        field_simp [hS.ne']
      have hsum_blk : (faultBlock1DiffSqZ : ℝ) / S ^ 2 -
          ∑ k : Fin 4,
            (pin4BlockStep (qlRaw 2 1) (qrRaw 2 1) (signLogit 2 1) (normalize4 (initRaw 13 1)) k -
              normalize4 (initRaw (rawStepTable 13 2) 1) k) ^ 2 ≤ 12000 / S := by
        rw [hq_blk, ← Finset.sum_sub_distrib]
        calc ∑ k : Fin 4,
              (((pin4BlockStepZ (rawQLFaultQ 2 1) (rawQRQ 2 1) rawQLFaultNorm21 (rawQRNormQ 2 1)
                  (rawSignLogitQ 2 1) (rawInitQ 13 1) (rawInitNormQ 13 1) k : ℝ) / S -
                (initUnitZ (rawStepTable 13 2) 1 k : ℝ) / S) ^ 2 -
               (pin4BlockStep (qlRaw 2 1) (qrRaw 2 1) (signLogit 2 1) (normalize4 (initRaw 13 1)) k -
                normalize4 (initRaw (rawStepTable 13 2) 1) k) ^ 2)
            ≤ ∑ _k : Fin 4, (3000 / S) := Finset.sum_le_sum (fun k _ => hblk_err k)
          _ = 12000 / S := by simp; ring
      have hint : (383 : ℝ) * S ^ 2 ≤ 100 * (faultBlock1DiffSqZ : ℝ) := by
        have hcast : ((383 * (rawScale : ℤ) ^ 2 : ℤ) : ℝ) ≤ ((100 * faultBlock1DiffSqZ : ℤ) : ℝ) := by
          exact_mod_cast faultBlock1DiffSqZ_ge
        push_cast at hcast
        simpa [S] using hcast
      have hdiv : (383 / 100 : ℝ) ≤ (faultBlock1DiffSqZ : ℝ) / S ^ 2 := by
        rw [div_le_div_iff₀ (by norm_num) (sq_pos_of_pos hS)]
        linarith
      have h12000 : (12000 : ℝ) / S ≤ 20 / 100 := by rw [hS_val]; norm_num
      nlinarith
    nlinarith [dist_nonneg (x := pin4FullStep qlRaw qrRaw signLogit 2 (initState32 initRaw 13))
      (y := initState32 initRaw (rawStepTable 13 2))]
  linarith

noncomputable def rawDecoderWeightFault
    (initRaw : Fin 24 → Fin 8 → Fin 4 → ℝ) (c : Fin 24) (b : Fin 8) (k : Fin 4) : ℝ :=
  if c = 1 ∧ b = 2 ∧ k = 0 then normalize4 (initRaw 1 2) 0 - 14 else normalize4 (initRaw c b) k

private lemma rawFaultDecoder_int_neg :
    rawLogitZ 0 0 - rawLogitZ 0 1 + 14 * (rawScale : ℤ) * initUnitZ 0 2 0 +
      1100 * (rawScale : ℤ) < 0 := by
  decide +kernel

theorem rawS233_planted_decoder_fault_rejected
    (initRaw : Fin 24 → Fin 8 → Fin 4 → ℝ)
    (qlRaw qrRaw : Fin 3 → Fin 8 → Fin 4 → ℝ)
    (signLogit : Fin 3 → Fin 8 → ℝ)
    (hbox : InRawS233Box initRaw qlRaw qrRaw signLogit) :
    ¬ ∀ s : Fin 24,
        IsUniqueArgmax
          (fun s' => rawLinearDecode (rawDecoderWeightFault initRaw) (fun _ => 0)
            (initState32 initRaw s')) s (rawPi s) := by
  intro hall
  have hlt := hall 0 (rawPi 1) (by decide)
  let S : ℝ := (rawScale : ℝ)
  have hS : (0 : ℝ) < S := by unfold S rawScale; norm_num
  have hS2 : (0 : ℝ) < S ^ 2 := sq_pos_of_pos hS
  have he0 := rawTiedDecode_box_err initRaw hbox.1 0 0
  have he1 := rawTiedDecode_box_err initRaw hbox.1 0 1
  have h0_hi := (abs_le.mp he0).2
  have h1_lo := (abs_le.mp he1).1
  have hv02 := rawInitNormQ_valid 0 2
  have hu02_e := (normalize4_box_err (initRaw 0 2) (rawInitQ 0 2) (rawInitNormQ 0 2)
    hv02.1 hv02.2.1 hv02.2.2 (hbox.1 0 2)).2.2 0
  have hu02_hi := (abs_le.mp hu02_e).2
  have hpi0 : rawPhiInv (s4Equiv.symm (rawPi 0)) = 0 := by
    unfold rawPi; rw [Equiv.symm_apply_apply]; exact rawS233_stepTable_iso_S4.1 0
  have hpi1 : rawPhiInv (s4Equiv.symm (rawPi 1)) = 1 := by
    unfold rawPi; rw [Equiv.symm_apply_apply]; exact rawS233_stepTable_iso_S4.1 1
  have hdec0 :
      rawLinearDecode (rawDecoderWeightFault initRaw) (fun _ => 0) (initState32 initRaw 0) (rawPi 0) =
      ∑ b : Fin 8, ∑ k : Fin 4, normalize4 (initRaw 0 b) k * normalize4 (initRaw 0 b) k := by
    simp only [rawLinearDecode, hpi0, zero_add, initState32, toState32]
    refine Finset.sum_congr rfl (fun b _ => Finset.sum_congr rfl (fun k _ => ?_))
    simp [rawDecoderWeightFault]
  have hdec1 :
      rawLinearDecode (rawDecoderWeightFault initRaw) (fun _ => 0) (initState32 initRaw 0) (rawPi 1) =
      (∑ b : Fin 8, ∑ k : Fin 4, normalize4 (initRaw 0 b) k * normalize4 (initRaw 1 b) k) -
        14 * normalize4 (initRaw 0 2) 0 := by
    simp only [rawLinearDecode, hpi1, zero_add, initState32, toState32]
    have hdiff :
        (∑ b : Fin 8, ∑ k : Fin 4,
            normalize4 (initRaw 0 b) k * rawDecoderWeightFault initRaw 1 b k) -
        (∑ b : Fin 8, ∑ k : Fin 4,
            normalize4 (initRaw 0 b) k * normalize4 (initRaw 1 b) k) =
        -14 * normalize4 (initRaw 0 2) 0 := by
      rw [← Finset.sum_sub_distrib]
      rw [Finset.sum_eq_single (2 : Fin 8)]
      · rw [← Finset.sum_sub_distrib]
        rw [Finset.sum_eq_single (0 : Fin 4)]
        · simp [rawDecoderWeightFault]; ring
        · intro k _ hk; simp [rawDecoderWeightFault, hk]
        · intro h; exact absurd (Finset.mem_univ _) h
      · intro b _ hb
        rw [← Finset.sum_sub_distrib]
        refine Finset.sum_eq_zero (fun k _ => ?_)
        simp [rawDecoderWeightFault, hb]
      · intro h; exact absurd (Finset.mem_univ _) h
    linarith
  dsimp only at hlt
  rw [hdec0, hdec1] at hlt
  have hint : (rawLogitZ 0 0 : ℝ) - (rawLogitZ 0 1 : ℝ) +
      14 * S * (initUnitZ 0 2 0 : ℝ) + 1100 * S < 0 := by
    have hcast : ((rawLogitZ 0 0 - rawLogitZ 0 1 +
        14 * (rawScale : ℤ) * initUnitZ 0 2 0 + 1100 * (rawScale : ℤ) : ℤ) : ℝ) < 0 := by
      exact_mod_cast rawFaultDecoder_int_neg
    push_cast at hcast
    simpa [S] using hcast
  have hdiv : ((rawLogitZ 0 0 : ℝ) - (rawLogitZ 0 1 : ℝ)) / S ^ 2 +
      14 * ((initUnitZ 0 2 0 : ℝ) / S) + 1100 / S < 0 := by
    have hrew : ((rawLogitZ 0 0 : ℝ) - (rawLogitZ 0 1 : ℝ)) / S ^ 2 +
        14 * ((initUnitZ 0 2 0 : ℝ) / S) + 1100 / S =
        ((rawLogitZ 0 0 : ℝ) - (rawLogitZ 0 1 : ℝ) +
          14 * S * (initUnitZ 0 2 0 : ℝ) + 1100 * S) / S ^ 2 := by
      field_simp [hS.ne']
    rw [hrew]
    exact div_neg_of_neg_of_pos hint hS2
  have hsub : ((rawLogitZ 0 0 : ℝ) - (rawLogitZ 0 1 : ℝ)) / S ^ 2 =
      (rawLogitZ 0 0 : ℝ) / S ^ 2 - (rawLogitZ 0 1 : ℝ) / S ^ 2 := sub_div _ _ _
  have h1100 : (480 : ℝ) / S + 480 / S + 14 * (5 / S) ≤ 1100 / S := by
    have : (0 : ℝ) < S := hS
    nlinarith [div_nonneg (show (0 : ℝ) ≤ 70 by norm_num) (le_of_lt hS),
      show (480 : ℝ) / S + 480 / S + 14 * (5 / S) + 70 / S = 1100 / S by ring]
  have h0_hi' :
      (∑ b : Fin 8, ∑ k : Fin 4, normalize4 (initRaw 0 b) k * normalize4 (initRaw 0 b) k) -
        (rawLogitZ 0 0 : ℝ) / S ^ 2 ≤ 480 / S := h0_hi
  have h1_lo' :
      -(480 / S) ≤
        (∑ b : Fin 8, ∑ k : Fin 4, normalize4 (initRaw 0 b) k * normalize4 (initRaw 1 b) k) -
          (rawLogitZ 0 1 : ℝ) / S ^ 2 := h1_lo
  have hu02_hi' : normalize4 (initRaw 0 2) 0 - (initUnitZ 0 2 0 : ℝ) / S ≤ 5 / S := hu02_hi
  linarith

end PlantedRawWeightFaultRefutations

end RawWeightsR11
end SpinProofs
