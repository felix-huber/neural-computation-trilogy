import Mathlib.Analysis.SpecialFunctions.Log.Basic
import Mathlib.Data.Matrix.Basic
import Mathlib.Data.Fintype.Pi
import Mathlib.Data.Fintype.Card
import Mathlib.Algebra.BigOperators.Fin
import Mathlib.Algebra.Module.LinearMap.Basic
import Mathlib.GroupTheory.GroupAction.Basic
import Mathlib.Tactic

namespace Consequence

section PartI

variable {α Y S : Type*}

def ConsequenceEquiv (F : List α → Y) (h₁ h₂ : List α) : Prop :=
  ∀ c : List α, F (h₁ ++ c) = F (h₂ ++ c)

def consequenceSetoid (F : List α → Y) : Setoid (List α) where
  r := ConsequenceEquiv F
  iseqv :=
    { refl := fun _ _ => rfl
      symm := fun h c => (h c).symm
      trans := fun h₁₂ h₂₃ c => (h₁₂ c).trans (h₂₃ c) }

abbrev ConsequenceQuot (F : List α → Y) : Type _ :=
  Quotient (consequenceSetoid F)

def consequenceProj (F : List α → Y) : List α → ConsequenceQuot F :=
  Quotient.mk (consequenceSetoid F)

def consequenceReadout (F : List α → Y) : ConsequenceQuot F → Y :=
  Quotient.lift F (fun h₁ h₂ h => by simpa using h [])

theorem consequenceReadout_proj (F : List α → Y) (h : List α) :
    consequenceReadout F (consequenceProj F h) = F h :=
  rfl

def SeparatesDistinctFutures (F : List α → Y) (Φ : List α → S) : Prop :=
  ∀ h₁ h₂ : List α, Φ h₁ = Φ h₂ → ConsequenceEquiv F h₁ h₂

def IdentifiesEquivalentHistories (F : List α → Y) (Φ : List α → S) : Prop :=
  ∀ h₁ h₂ : List α, ConsequenceEquiv F h₁ h₂ → Φ h₁ = Φ h₂

theorem consequenceProj_exact (F : List α → Y) :
    SeparatesDistinctFutures F (consequenceProj F) ∧ IdentifiesEquivalentHistories F (consequenceProj F) :=
  ⟨fun _ _ h => Quotient.exact h, fun _ _ h => Quotient.sound h⟩

theorem consequence_quotient_iff (F : List α → Y) (Φ : List α → S) :
    (SeparatesDistinctFutures F Φ ∧ IdentifiesEquivalentHistories F Φ) ↔
      ∀ h₁ h₂ : List α, Φ h₁ = Φ h₂ ↔ ConsequenceEquiv F h₁ h₂ := by
  constructor
  · rintro ⟨h1, h2⟩ h₁ h₂
    exact ⟨h1 h₁ h₂, h2 h₁ h₂⟩
  · intro h
    exact ⟨fun h₁ h₂ => (h h₁ h₂).mp, fun h₁ h₂ => (h h₁ h₂).mpr⟩

theorem factors_through_quotient (F : List α → Y) (Φ : List α → S) (h2 : IdentifiesEquivalentHistories F Φ) :
    ∃! ψ : ConsequenceQuot F → S, ∀ h : List α, ψ (consequenceProj F h) = Φ h := by
  refine ⟨Quotient.lift Φ (fun h₁ h₂ heq => h2 h₁ h₂ heq), fun _ => rfl, ?_⟩
  intro ψ hψ
  funext q
  induction q using Quotient.ind with
  | _ h => exact hψ h

theorem injective_quotient_factor (F : List α → Y) (Φ : List α → S)
    (h1 : SeparatesDistinctFutures F Φ) (h2 : IdentifiesEquivalentHistories F Φ) :
    ∃ ψ : ConsequenceQuot F → S,
      Function.Injective ψ ∧ ∀ h : List α, ψ (consequenceProj F h) = Φ h := by
  refine ⟨Quotient.lift Φ (fun h₁ h₂ heq => h2 h₁ h₂ heq), ?_, fun _ => rfl⟩
  intro q₁ q₂ hq
  induction q₁ using Quotient.ind with
  | _ h₁ =>
    induction q₂ using Quotient.ind with
    | _ h₂ =>
      exact Quotient.sound (h1 h₁ h₂ hq)

theorem distinguishing_suffix (F : List α → Y) (Φ : List α → S)
    (h₁ h₂ : List α) (hAlias : Φ h₁ = Φ h₂) (hNeq : ¬ ConsequenceEquiv F h₁ h₂)
    (D : S → List α → Y) :
    ∃ c : List α, D (Φ h₁) c ≠ F (h₁ ++ c) ∨ D (Φ h₂) c ≠ F (h₂ ++ c) := by
  unfold ConsequenceEquiv at hNeq
  push Not at hNeq
  rcases hNeq with ⟨c, hc⟩
  refine ⟨c, ?_⟩
  by_contra hAll
  push Not at hAll
  rcases hAll with ⟨hD1, hD2⟩
  rw [hAlias] at hD1
  exact hc (hD1.symm.trans hD2)

theorem continuation_characterization (F : List α → Y) (Φ : List α → S) :
    ((SeparatesDistinctFutures F Φ ∧ IdentifiesEquivalentHistories F Φ) ↔
      ∀ h₁ h₂ : List α, Φ h₁ = Φ h₂ ↔ ConsequenceEquiv F h₁ h₂) ∧
    (∀ h₁ h₂ : List α, Φ h₁ = Φ h₂ → ¬ ConsequenceEquiv F h₁ h₂ →
      ∀ D : S → List α → Y,
        ∃ c : List α, D (Φ h₁) c ≠ F (h₁ ++ c) ∨ D (Φ h₂) c ≠ F (h₂ ++ c)) :=
  ⟨consequence_quotient_iff F Φ,
   fun h₁ h₂ hAlias hNeq D => distinguishing_suffix F Φ h₁ h₂ hAlias hNeq D⟩

end PartI

section PartII

variable {G α Y : Type*} [Group G] [MulAction G α] [MulAction G Y]

def actList (g : G) (h : List α) : List α :=
  h.map (fun a => g • a)

theorem actList_append (g : G) (h₁ h₂ : List α) :
    actList g (h₁ ++ h₂) = actList g h₁ ++ actList g h₂ :=
  List.map_append

theorem actList_one (h : List α) : actList (1 : G) h = h := by
  simp [actList]

theorem actList_mul (g₁ g₂ : G) (h : List α) :
    actList (g₁ * g₂) h = actList g₁ (actList g₂ h) := by
  simp [actList, List.map_map, Function.comp_def, mul_smul]

def IsEquivariant (G : Type*) [Group G] [MulAction G α] [MulAction G Y]
    (F : List α → Y) : Prop :=
  ∀ (g : G) (h : List α), F (actList g h) = g • F h

theorem consequenceEquiv_actList {F : List α → Y} (hEq : IsEquivariant G F)
    (g : G) {h₁ h₂ : List α} (h : ConsequenceEquiv F h₁ h₂) :
    ConsequenceEquiv F (actList g h₁) (actList g h₂) := by
  intro c
  have hc : actList g (actList g⁻¹ c) = c := by
    rw [← actList_mul, mul_inv_cancel, actList_one]
  calc
    F (actList g h₁ ++ c)
        = F (actList g h₁ ++ actList g (actList g⁻¹ c)) := by rw [hc]
    _ = F (actList g (h₁ ++ actList g⁻¹ c)) := by rw [actList_append]
    _ = g • F (h₁ ++ actList g⁻¹ c) := hEq g _
    _ = g • F (h₂ ++ actList g⁻¹ c) := by rw [h (actList g⁻¹ c)]
    _ = F (actList g (h₂ ++ actList g⁻¹ c)) := (hEq g _).symm
    _ = F (actList g h₂ ++ actList g (actList g⁻¹ c)) := by rw [actList_append]
    _ = F (actList g h₂ ++ c) := by rw [hc]

def frameTransport {F : List α → Y} (hEq : IsEquivariant G F) (g : G) :
    ConsequenceQuot F → ConsequenceQuot F :=
  Quotient.map' (actList g) (fun _ _ h => consequenceEquiv_actList hEq g h)

theorem frameTransport_proj {F : List α → Y} (hEq : IsEquivariant G F)
    (g : G) (h : List α) :
    frameTransport hEq g (consequenceProj F h) = consequenceProj F (actList g h) :=
  rfl

theorem frameTransport_one {F : List α → Y} (hEq : IsEquivariant G F)
    (q : ConsequenceQuot F) :
    frameTransport hEq 1 q = q := by
  induction q using Quotient.ind with
  | _ h =>
    change consequenceProj F (actList 1 h) = consequenceProj F h
    rw [actList_one]

theorem frameTransport_mul {F : List α → Y} (hEq : IsEquivariant G F)
    (g₁ g₂ : G) (q : ConsequenceQuot F) :
    frameTransport hEq (g₁ * g₂) q = frameTransport hEq g₁ (frameTransport hEq g₂ q) := by
  induction q using Quotient.ind with
  | _ h =>
    change consequenceProj F (actList (g₁ * g₂) h) =
      consequenceProj F (actList g₁ (actList g₂ h))
    rw [actList_mul]

theorem frameTransport_inv {F : List α → Y} (hEq : IsEquivariant G F)
    (g : G) (q : ConsequenceQuot F) :
    frameTransport hEq g⁻¹ (frameTransport hEq g q) = q := by
  rw [← frameTransport_mul, inv_mul_cancel, frameTransport_one]

theorem frameTransport_readout {F : List α → Y} (hEq : IsEquivariant G F)
    (g : G) (q : ConsequenceQuot F) :
    consequenceReadout F (frameTransport hEq g q) = g • consequenceReadout F q := by
  induction q using Quotient.ind with
  | _ h =>
    change F (actList g h) = g • F h
    exact hEq g h

theorem equivariant_frame_transport {F : List α → Y} (hEq : IsEquivariant G F) :
    (∀ (g : G) (h : List α),
      frameTransport hEq g (consequenceProj F h) = consequenceProj F (actList g h)) ∧
    (∀ q : ConsequenceQuot F, frameTransport hEq 1 q = q) ∧
    (∀ (g₁ g₂ : G) (q : ConsequenceQuot F),
      frameTransport hEq (g₁ * g₂) q = frameTransport hEq g₁ (frameTransport hEq g₂ q)) ∧
    (∀ (g : G) (q : ConsequenceQuot F),
      frameTransport hEq g⁻¹ (frameTransport hEq g q) = q) ∧
    (∀ (g : G) (q : ConsequenceQuot F),
      consequenceReadout F (frameTransport hEq g q) = g • consequenceReadout F q) :=
  ⟨frameTransport_proj hEq, frameTransport_one hEq, frameTransport_mul hEq,
   frameTransport_inv hEq, frameTransport_readout hEq⟩

end PartII

section KolmogorovCore

inductive Op4
  | hold
  | push
  | rollback
  | release
  deriving DecidableEq

def op4EquivFin4 : Op4 ≃ Fin 4 where
  toFun
    | .hold => 0
    | .push => 1
    | .rollback => 2
    | .release => 3
  invFun
    | ⟨0, _⟩ => .hold
    | ⟨1, _⟩ => .push
    | ⟨2, _⟩ => .rollback
    | ⟨3, _⟩ => .release
  left_inv := by rintro (_ | _ | _ | _) <;> rfl
  right_inv := by intro x; fin_cases x <;> rfl

instance : Fintype Op4 := Fintype.ofEquiv (Fin 4) op4EquivFin4.symm

theorem card_op4 : Fintype.card Op4 = 4 := by
  simpa using Fintype.card_congr op4EquivFin4

theorem card_op4_paths (T : ℕ) : Fintype.card (Fin T → Op4) = 4 ^ T := by
  simp [card_op4]

theorem sum_op4 {N : Type*} [AddCommMonoid N] (f : Op4 → N) :
    (∑ op : Op4, f op) = f .hold + f .push + f .rollback + f .release := by
  rw [← Equiv.sum_comp op4EquivFin4.symm]
  simp [Fin.sum_univ_four, op4EquivFin4, add_assoc]

inductive StackState (M : Type*)
  | d0 (c : M)
  | d1 (s0 c : M)
  | d2 (s1 s0 c : M)

def StackState.live {M : Type*} : StackState M → M
  | .d0 c => c
  | .d1 _ c => c
  | .d2 _ _ c => c

def stepOp {M : Type*} : Op4 → StackState M → StackState M
  | .hold, s => s
  | .push, .d0 c => .d1 c c
  | .push, .d1 s0 c => .d2 s0 c c
  | .push, .d2 s1 s0 c => .d2 s1 s0 c
  | .rollback, .d0 c => .d0 c
  | .rollback, .d1 s0 _ => .d0 s0
  | .rollback, .d2 s1 s0 _ => .d1 s1 s0
  | .release, .d0 c => .d0 c
  | .release, .d1 _ c => .d0 c
  | .release, .d2 s1 _ c => .d1 s1 c

def stepWrite {R M : Type*} [CommRing R] [AddCommGroup M] [Module R M]
    (L : M →ₗ[R] M) (b : M) : StackState M → StackState M
  | .d0 c => .d0 (L c + b)
  | .d1 s0 c => .d1 s0 (L c + b)
  | .d2 s1 s0 c => .d2 s1 s0 (L c + b)

@[ext]
structure KolmoState (R M : Type*) where
  d0 : R
  d1 : R
  d2 : R
  m0c : M
  m1s0 : M
  m1c : M
  m2s1 : M
  m2s0 : M
  m2c : M

def KolmoState.readout {R M : Type*} [Add M] (K : KolmoState R M) : M :=
  K.m0c + K.m1c + K.m2c

def KolmoState.totalMass {R M : Type*} [Add R] (K : KolmoState R M) : R :=
  K.d0 + K.d1 + K.d2

instance {R M : Type*} [Zero R] [Zero M] : Zero (KolmoState R M) where
  zero := ⟨0, 0, 0, 0, 0, 0, 0, 0, 0⟩

instance {R M : Type*} [Add R] [Add M] : Add (KolmoState R M) where
  add A B :=
    ⟨A.d0 + B.d0, A.d1 + B.d1, A.d2 + B.d2,
     A.m0c + B.m0c, A.m1s0 + B.m1s0, A.m1c + B.m1c,
     A.m2s1 + B.m2s1, A.m2s0 + B.m2s0, A.m2c + B.m2c⟩

@[simp] theorem KolmoState.zero_d0 {R M : Type*} [Zero R] [Zero M] : (0 : KolmoState R M).d0 = 0 := rfl
@[simp] theorem KolmoState.zero_d1 {R M : Type*} [Zero R] [Zero M] : (0 : KolmoState R M).d1 = 0 := rfl
@[simp] theorem KolmoState.zero_d2 {R M : Type*} [Zero R] [Zero M] : (0 : KolmoState R M).d2 = 0 := rfl
@[simp] theorem KolmoState.zero_m0c {R M : Type*} [Zero R] [Zero M] : (0 : KolmoState R M).m0c = 0 := rfl
@[simp] theorem KolmoState.zero_m1s0 {R M : Type*} [Zero R] [Zero M] : (0 : KolmoState R M).m1s0 = 0 := rfl
@[simp] theorem KolmoState.zero_m1c {R M : Type*} [Zero R] [Zero M] : (0 : KolmoState R M).m1c = 0 := rfl
@[simp] theorem KolmoState.zero_m2s1 {R M : Type*} [Zero R] [Zero M] : (0 : KolmoState R M).m2s1 = 0 := rfl
@[simp] theorem KolmoState.zero_m2s0 {R M : Type*} [Zero R] [Zero M] : (0 : KolmoState R M).m2s0 = 0 := rfl
@[simp] theorem KolmoState.zero_m2c {R M : Type*} [Zero R] [Zero M] : (0 : KolmoState R M).m2c = 0 := rfl

@[simp] theorem KolmoState.add_d0 {R M : Type*} [Add R] [Add M] (A B : KolmoState R M) : (A + B).d0 = A.d0 + B.d0 := rfl
@[simp] theorem KolmoState.add_d1 {R M : Type*} [Add R] [Add M] (A B : KolmoState R M) : (A + B).d1 = A.d1 + B.d1 := rfl
@[simp] theorem KolmoState.add_d2 {R M : Type*} [Add R] [Add M] (A B : KolmoState R M) : (A + B).d2 = A.d2 + B.d2 := rfl
@[simp] theorem KolmoState.add_m0c {R M : Type*} [Add R] [Add M] (A B : KolmoState R M) : (A + B).m0c = A.m0c + B.m0c := rfl
@[simp] theorem KolmoState.add_m1s0 {R M : Type*} [Add R] [Add M] (A B : KolmoState R M) : (A + B).m1s0 = A.m1s0 + B.m1s0 := rfl
@[simp] theorem KolmoState.add_m1c {R M : Type*} [Add R] [Add M] (A B : KolmoState R M) : (A + B).m1c = A.m1c + B.m1c := rfl
@[simp] theorem KolmoState.add_m2s1 {R M : Type*} [Add R] [Add M] (A B : KolmoState R M) : (A + B).m2s1 = A.m2s1 + B.m2s1 := rfl
@[simp] theorem KolmoState.add_m2s0 {R M : Type*} [Add R] [Add M] (A B : KolmoState R M) : (A + B).m2s0 = A.m2s0 + B.m2s0 := rfl
@[simp] theorem KolmoState.add_m2c {R M : Type*} [Add R] [Add M] (A B : KolmoState R M) : (A + B).m2c = A.m2c + B.m2c := rfl

instance {R M : Type*} [AddCommMonoid R] [AddCommMonoid M] :
    AddCommMonoid (KolmoState R M) where
  add_assoc A B C := by ext <;> simp [add_assoc]
  zero_add A := by ext <;> simp
  add_zero A := by ext <;> simp
  add_comm A B := by ext <;> simp [add_comm]
  nsmul := nsmulRec

theorem KolmoState.readout_zero {R M : Type*} [AddCommMonoid R] [AddCommMonoid M] :
    (0 : KolmoState R M).readout = 0 := by
  change (0 : M) + 0 + 0 = 0
  simp

theorem KolmoState.readout_add {R M : Type*} [AddCommMonoid R] [AddCommMonoid M]
    (A B : KolmoState R M) :
    (A + B).readout = A.readout + B.readout := by
  change (A.m0c + B.m0c) + (A.m1c + B.m1c) + (A.m2c + B.m2c) =
    (A.m0c + A.m1c + A.m2c) + (B.m0c + B.m1c + B.m2c)
  abel

theorem KolmoState.readout_sum {ι R M : Type*} [AddCommMonoid R] [AddCommMonoid M]
    (s : Finset ι) (f : ι → KolmoState R M) :
    (∑ i ∈ s, f i).readout = ∑ i ∈ s, (f i).readout := by
  classical
  induction s using Finset.induction with
  | empty => simp [KolmoState.readout_zero]
  | @insert a s ha ih =>
    rw [Finset.sum_insert ha, Finset.sum_insert ha, KolmoState.readout_add, ih]

def StackState.toKolmo {R M : Type*} [CommRing R] [AddCommGroup M] [Module R M]
    (w : R) : StackState M → KolmoState R M
  | .d0 c => ⟨w, 0, 0, w • c, 0, 0, 0, 0, 0⟩
  | .d1 s0 c => ⟨0, w, 0, 0, w • s0, w • c, 0, 0, 0⟩
  | .d2 s1 s0 c => ⟨0, 0, w, 0, 0, 0, w • s1, w • s0, w • c⟩

theorem StackState.toKolmo_readout {R M : Type*} [CommRing R] [AddCommGroup M] [Module R M]
    (w : R) (s : StackState M) :
    (s.toKolmo w).readout = w • s.live := by
  cases s <;> simp [StackState.toKolmo, StackState.live, KolmoState.readout]

theorem StackState.toKolmo_totalMass {R M : Type*} [CommRing R] [AddCommGroup M] [Module R M]
    (w : R) (s : StackState M) :
    (s.toKolmo w).totalMass = w := by
  cases s <;> simp [StackState.toKolmo, KolmoState.totalMass]

def kolmoStepOp {R M : Type*} [CommRing R] [AddCommGroup M] [Module R M]
    (p : Op4 → R) (K : KolmoState R M) : KolmoState R M :=
  let ph := p .hold
  let pp := p .push
  let prb := p .rollback
  let prl := p .release
  let pop := prb + prl
  let stay0 := ph + pop
  let stay2 := ph + pp
  { d0 := stay0 * K.d0 + pop * K.d1
    d1 := pp * K.d0 + ph * K.d1 + pop * K.d2
    d2 := pp * K.d1 + stay2 * K.d2
    m0c := stay0 • K.m0c + prb • K.m1s0 + prl • K.m1c
    m1s0 := pp • K.m0c + ph • K.m1s0 + pop • K.m2s1
    m1c := pp • K.m0c + ph • K.m1c + prb • K.m2s0 + prl • K.m2c
    m2s1 := pp • K.m1s0 + stay2 • K.m2s1
    m2s0 := pp • K.m1c + stay2 • K.m2s0
    m2c := pp • K.m1c + stay2 • K.m2c }

def kolmoStepWrite {R M : Type*} [CommRing R] [AddCommGroup M] [Module R M]
    (L : M →ₗ[R] M) (b : M) (K : KolmoState R M) : KolmoState R M :=
  { d0 := K.d0
    d1 := K.d1
    d2 := K.d2
    m0c := L K.m0c + K.d0 • b
    m1s0 := K.m1s0
    m1c := L K.m1c + K.d1 • b
    m2s1 := K.m2s1
    m2s0 := K.m2s0
    m2c := L K.m2c + K.d2 • b }

theorem kolmoStepOp_zero {R M : Type*} [CommRing R] [AddCommGroup M] [Module R M]
    (p : Op4 → R) : kolmoStepOp p (0 : KolmoState R M) = 0 := by
  ext <;> change _ = 0 <;> simp [kolmoStepOp]

theorem kolmoStepOp_add {R M : Type*} [CommRing R] [AddCommGroup M] [Module R M]
    (p : Op4 → R) (A B : KolmoState R M) :
    kolmoStepOp p (A + B) = kolmoStepOp p A + kolmoStepOp p B := by
  ext
  · change _ = _ + _; dsimp [kolmoStepOp]; ring
  · change _ = _ + _; dsimp [kolmoStepOp]; ring
  · change _ = _ + _; dsimp [kolmoStepOp]; ring
  · change _ = _ + _; dsimp [kolmoStepOp]; simp only [smul_add]; abel
  · change _ = _ + _; dsimp [kolmoStepOp]; simp only [smul_add]; abel
  · change _ = _ + _; dsimp [kolmoStepOp]; simp only [smul_add]; abel
  · change _ = _ + _; dsimp [kolmoStepOp]; simp only [smul_add]; abel
  · change _ = _ + _; dsimp [kolmoStepOp]; simp only [smul_add]; abel
  · change _ = _ + _; dsimp [kolmoStepOp]; simp only [smul_add]; abel

theorem kolmoStepOp_sum {ι R M : Type*} [CommRing R] [AddCommGroup M] [Module R M]
    (p : Op4 → R) (s : Finset ι) (f : ι → KolmoState R M) :
    kolmoStepOp p (∑ i ∈ s, f i) = ∑ i ∈ s, kolmoStepOp p (f i) := by
  classical
  induction s using Finset.induction with
  | empty => simp [kolmoStepOp_zero]
  | @insert a s ha ih =>
    rw [Finset.sum_insert ha, Finset.sum_insert ha, kolmoStepOp_add, ih]

theorem kolmoStepWrite_zero {R M : Type*} [CommRing R] [AddCommGroup M] [Module R M]
    (L : M →ₗ[R] M) (b : M) : kolmoStepWrite L b (0 : KolmoState R M) = 0 := by
  ext <;> change _ = 0 <;> simp [kolmoStepWrite]

theorem kolmoStepWrite_add {R M : Type*} [CommRing R] [AddCommGroup M] [Module R M]
    (L : M →ₗ[R] M) (b : M) (A B : KolmoState R M) :
    kolmoStepWrite L b (A + B) = kolmoStepWrite L b A + kolmoStepWrite L b B := by
  ext
  · rfl
  · rfl
  · rfl
  · change L (A.m0c + B.m0c) + (A.d0 + B.d0) • b =
      (L A.m0c + A.d0 • b) + (L B.m0c + B.d0 • b)
    rw [map_add, add_smul]; abel
  · rfl
  · change L (A.m1c + B.m1c) + (A.d1 + B.d1) • b =
      (L A.m1c + A.d1 • b) + (L B.m1c + B.d1 • b)
    rw [map_add, add_smul]; abel
  · rfl
  · rfl
  · change L (A.m2c + B.m2c) + (A.d2 + B.d2) • b =
      (L A.m2c + A.d2 • b) + (L B.m2c + B.d2 • b)
    rw [map_add, add_smul]; abel

theorem kolmoStepWrite_sum {ι R M : Type*} [CommRing R] [AddCommGroup M] [Module R M]
    (L : M →ₗ[R] M) (b : M) (s : Finset ι) (f : ι → KolmoState R M) :
    kolmoStepWrite L b (∑ i ∈ s, f i) = ∑ i ∈ s, kolmoStepWrite L b (f i) := by
  classical
  induction s using Finset.induction with
  | empty => simp [kolmoStepWrite_zero]
  | @insert a s ha ih =>
    rw [Finset.sum_insert ha, Finset.sum_insert ha, kolmoStepWrite_add, ih]

theorem stepOp_toKolmo_sum {R M : Type*} [CommRing R] [AddCommGroup M] [Module R M]
    (p : Op4 → R) (w : R) (s : StackState M) :
    (∑ op : Op4, (stepOp op s).toKolmo (w * p op)) = kolmoStepOp p (s.toKolmo w) := by
  rw [sum_op4]
  cases s <;> ext
  all_goals simp [stepOp, StackState.toKolmo, kolmoStepOp, smul_smul]
  all_goals first | module | ring

theorem stepWrite_toKolmo {R M : Type*} [CommRing R] [AddCommGroup M] [Module R M]
    (L : M →ₗ[R] M) (b : M) (w : R) (s : StackState M) :
    (stepWrite L b s).toKolmo w = kolmoStepWrite L b (s.toKolmo w) := by
  cases s <;> ext <;>
    simp [stepWrite, StackState.toKolmo, kolmoStepWrite, map_smul, smul_add]

theorem kolmoStepOp_totalMass {R M : Type*} [CommRing R] [AddCommGroup M] [Module R M]
    (p : Op4 → R) (K : KolmoState R M) :
    (kolmoStepOp p K).totalMass =
      (p .hold + p .push + p .rollback + p .release) * K.totalMass := by
  dsimp [kolmoStepOp, KolmoState.totalMass]
  ring

theorem kolmoStepWrite_totalMass {R M : Type*} [CommRing R] [AddCommGroup M] [Module R M]
    (L : M →ₗ[R] M) (b : M) (K : KolmoState R M) :
    (kolmoStepWrite L b K).totalMass = K.totalMass :=
  rfl

end KolmogorovCore

section PartIII

def softReleaseWeights {R : Type*} [CommRing R] (p : R) : Op4 → R
  | .hold => 1 - p
  | .push => 0
  | .rollback => 0
  | .release => p

def purePushWeights {R : Type*} [CommRing R] : Op4 → R
  | .hold => 0
  | .push => 1
  | .rollback => 0
  | .release => 0

def pureRollbackWeights {R : Type*} [CommRing R] : Op4 → R
  | .hold => 0
  | .push => 0
  | .rollback => 1
  | .release => 0

def slotReuseTrace {R : Type*} [CommRing R]
    (p vOuter vRetired vLive vNew : R) : KolmoState R R :=
  let s0 : KolmoState R R := (StackState.d2 vOuter vRetired vLive).toKolmo 1
  let s1 := kolmoStepOp (softReleaseWeights p) s0
  let s2 := kolmoStepOp purePushWeights s1
  let s3 := kolmoStepWrite (0 : R →ₗ[R] R) vNew s2
  kolmoStepOp pureRollbackWeights s3

theorem partial_release_residual {R : Type*} [CommRing R] [IsDomain R]
    (p vOuter vRetired vLive vNew : R) :
    let afterInnerRB := slotReuseTrace p vOuter vRetired vLive vNew
    let afterOuterRB := kolmoStepOp pureRollbackWeights afterInnerRB
    afterInnerRB.readout = p * vLive + (1 - p) * vRetired ∧
    afterInnerRB.readout - vLive = (1 - p) * (vRetired - vLive) ∧
    (vRetired ≠ vLive → (afterInnerRB.readout = vLive ↔ p = 1)) ∧
    afterOuterRB.readout = vOuter := by
  have hRead :
      (slotReuseTrace p vOuter vRetired vLive vNew).readout =
        p * vLive + (1 - p) * vRetired := by
    simp [slotReuseTrace, StackState.toKolmo, kolmoStepOp, kolmoStepWrite,
      softReleaseWeights, purePushWeights, pureRollbackWeights, KolmoState.readout]
  have hDiff :
      (slotReuseTrace p vOuter vRetired vLive vNew).readout - vLive =
        (1 - p) * (vRetired - vLive) := by
    rw [hRead]
    ring
  have hOuter :
      (kolmoStepOp pureRollbackWeights (slotReuseTrace p vOuter vRetired vLive vNew)).readout =
        vOuter := by
    simp [slotReuseTrace, StackState.toKolmo, kolmoStepOp, kolmoStepWrite,
      softReleaseWeights, purePushWeights, pureRollbackWeights, KolmoState.readout]
    ring
  refine ⟨hRead, hDiff, ?_, hOuter⟩
  intro hNe
  constructor
  · intro hEq
    have hMul : (1 - p) * (vRetired - vLive) = 0 := by
      rw [← hDiff, hEq, sub_self]
    have hSubNe : vRetired - vLive ≠ 0 := sub_ne_zero.mpr hNe
    have h1p : 1 - p = 0 := (mul_eq_zero.mp hMul).resolve_right hSubNe
    exact (sub_eq_zero.mp h1p).symm
  · intro hp
    rw [hRead, hp]
    ring

def rlsStep (state : ℚ × ℚ) (obs : ℚ × ℚ) : ℚ × ℚ :=
  let P := state.1
  let w := state.2
  let x := obs.1
  let y := obs.2
  let P' := P / (1 + P * x ^ 2)
  (P', w + P' * x * (y - x * w))

def rlsRun (init : ℚ × ℚ) : List (ℚ × ℚ) → ℚ × ℚ
  | [] => init
  | obs :: rest => rlsRun (rlsStep init obs) rest

theorem rlsRun_replicate_zero (n : ℕ) :
    rlsRun (1, 0) (List.replicate n (1, 0)) = (1 / ((n : ℚ) + 1), 0) := by
  have hGen :
      ∀ (m : ℕ) (k : ℕ),
        rlsRun (1 / ((k : ℚ) + 1), 0) (List.replicate m (1, 0)) =
          (1 / (((k + m : ℕ) : ℚ) + 1), 0) := by
    intro m
    induction m with
    | zero =>
      intro k
      simp [rlsRun]
    | succ m ih =>
      intro k
      simp only [List.replicate_succ, rlsRun]
      have hStep :
          rlsStep (1 / ((k : ℚ) + 1), 0) (1, 0) = (1 / (((k + 1 : ℕ) : ℚ) + 1), 0) := by
        have hk1 : (k : ℚ) + 1 ≠ 0 := by positivity
        have hk2 : (k : ℚ) + 1 + 1 ≠ 0 := by positivity
        ext <;> dsimp [rlsStep]
        · push_cast
          field_simp [hk1, hk2]
        · ring
      rw [hStep, ih (k + 1)]
      have hNat : k + 1 + m = k + (m + 1) := by rw [Nat.add_assoc, Nat.add_comm 1 m]
      rw [hNat]
  simpa using hGen n 0

theorem rls_weight_only_rollback_changes_next_update :
    let init : ℚ × ℚ := (1, 0)
    let afterAbandoned := rlsRun init (List.replicate 7 (1, 0))
    let weightOnlyRollback : ℚ × ℚ := (afterAbandoned.1, init.2)
    let fullRollback : ℚ × ℚ := init
    let wWeightOnly := (rlsStep weightOnlyRollback (1, 1)).2
    let wFull := (rlsStep fullRollback (1, 1)).2
    afterAbandoned = (1 / 8, 0) ∧
    wWeightOnly = 1 / 9 ∧
    wFull = 1 / 2 ∧
    wWeightOnly ≠ wFull := by
  have h7 : rlsRun (1, 0) (List.replicate 7 (1, 0)) = (1 / 8, 0) := by
    rw [rlsRun_replicate_zero 7]
    norm_num
  refine ⟨h7, ?_, ?_, ?_⟩
  · dsimp only
    rw [h7]
    norm_num [rlsStep]
  · norm_num [rlsStep]
  · dsimp only
    rw [h7]
    norm_num [rlsStep]

end PartIII

section PartIV

variable {R M : Type*} [CommRing R] [AddCommGroup M] [Module R M]

def finSnocEquiv (T : ℕ) (β : Type*) : ((Fin T → β) × β) ≃ (Fin (T + 1) → β) where
  toFun x := Fin.snoc (α := fun _ => β) x.1 x.2
  invFun f := (Fin.init f, f (Fin.last T))
  left_inv x := by
    rcases x with ⟨p, a⟩
    exact Prod.ext (Fin.init_snoc (α := fun _ => β) a p) (Fin.snoc_last (α := fun _ => β) a p)
  right_inv f := Fin.snoc_init_self (α := fun _ => β) f

def runDiscrete :
    ∀ {T : ℕ}, (Fin T → (M →ₗ[R] M)) → (Fin T → M) →
      StackState M → (Fin T → Op4) → StackState M
  | 0, _, _, s, _ => s
  | T + 1, L, b, s, path =>
      let s' := runDiscrete (Fin.init L) (Fin.init b) s (Fin.init path)
      stepWrite (L (Fin.last T)) (b (Fin.last T)) (stepOp (path (Fin.last T)) s')

def runKolmo :
    ∀ {T : ℕ}, (Fin T → Op4 → R) → (Fin T → (M →ₗ[R] M)) → (Fin T → M) →
      KolmoState R M → KolmoState R M
  | 0, _, _, _, K => K
  | T + 1, p, L, b, K =>
      let K' := runKolmo (Fin.init p) (Fin.init L) (Fin.init b) K
      kolmoStepWrite (L (Fin.last T)) (b (Fin.last T)) (kolmoStepOp (p (Fin.last T)) K')

theorem runKolmo_eq_sum_toKolmo :
    ∀ (T : ℕ) (p : Fin T → Op4 → R) (L : Fin T → (M →ₗ[R] M)) (b : Fin T → M)
      (s₀ : StackState M),
      (∑ path : Fin T → Op4,
        (runDiscrete L b s₀ path).toKolmo (∏ t : Fin T, p t (path t))) =
      runKolmo p L b (s₀.toKolmo 1)
  | 0, p, L, b, s₀ => by
      simp [runDiscrete, runKolmo]
  | T + 1, p, L, b, s₀ => by
      have ih := runKolmo_eq_sum_toKolmo T (Fin.init p) (Fin.init L) (Fin.init b) s₀
      calc
        (∑ path : Fin (T + 1) → Op4,
            (runDiscrete L b s₀ path).toKolmo (∏ t : Fin (T + 1), p t (path t)))
            = ∑ x : (Fin T → Op4) × Op4,
                (runDiscrete L b s₀ (Fin.snoc (α := fun _ => Op4) x.1 x.2)).toKolmo
                  (∏ t : Fin (T + 1), p t (Fin.snoc (α := fun _ => Op4) x.1 x.2 t)) := by
                rw [← Equiv.sum_comp (finSnocEquiv T Op4)]
                rfl
        _ = ∑ pref : Fin T → Op4, ∑ op : Op4,
              (stepWrite (L (Fin.last T)) (b (Fin.last T))
                (stepOp op (runDiscrete (Fin.init L) (Fin.init b) s₀ pref))).toKolmo
                  ((∏ t : Fin T, Fin.init p t (pref t)) * p (Fin.last T) op) := by
              rw [Fintype.sum_prod_type]
              refine Finset.sum_congr rfl fun pref _ => Finset.sum_congr rfl fun op _ => ?_
              simp only [runDiscrete, Fin.init_snoc, Fin.snoc_last, Fin.prod_univ_castSucc,
                Fin.snoc_castSucc, Fin.init]
        _ = ∑ pref : Fin T → Op4, ∑ op : Op4,
              kolmoStepWrite (L (Fin.last T)) (b (Fin.last T))
                ((stepOp op (runDiscrete (Fin.init L) (Fin.init b) s₀ pref)).toKolmo
                  ((∏ t : Fin T, Fin.init p t (pref t)) * p (Fin.last T) op)) := by
              refine Finset.sum_congr rfl fun pref _ => Finset.sum_congr rfl fun op _ => ?_
              exact stepWrite_toKolmo _ _ _ _
        _ = kolmoStepWrite (L (Fin.last T)) (b (Fin.last T))
              (∑ pref : Fin T → Op4, ∑ op : Op4,
                (stepOp op (runDiscrete (Fin.init L) (Fin.init b) s₀ pref)).toKolmo
                  ((∏ t : Fin T, Fin.init p t (pref t)) * p (Fin.last T) op)) := by
              rw [kolmoStepWrite_sum]
              refine Finset.sum_congr rfl fun pref _ => ?_
              rw [kolmoStepWrite_sum]
        _ = kolmoStepWrite (L (Fin.last T)) (b (Fin.last T))
              (∑ pref : Fin T → Op4,
                kolmoStepOp (p (Fin.last T))
                  ((runDiscrete (Fin.init L) (Fin.init b) s₀ pref).toKolmo
                    (∏ t : Fin T, Fin.init p t (pref t)))) := by
              congr 1
              refine Finset.sum_congr rfl fun pref _ => ?_
              exact stepOp_toKolmo_sum (p (Fin.last T)) _ _
        _ = kolmoStepWrite (L (Fin.last T)) (b (Fin.last T))
              (kolmoStepOp (p (Fin.last T))
                (∑ pref : Fin T → Op4,
                  (runDiscrete (Fin.init L) (Fin.init b) s₀ pref).toKolmo
                    (∏ t : Fin T, Fin.init p t (pref t)))) := by
              rw [kolmoStepOp_sum]
        _ = runKolmo p L b (s₀.toKolmo 1) := by
              rw [ih]
              rfl

theorem runKolmo_totalMass_eq_one :
    ∀ (T : ℕ) (p : Fin T → Op4 → R) (L : Fin T → (M →ₗ[R] M)) (b : Fin T → M)
      (s₀ : StackState M),
      (∀ t : Fin T, p t .hold + p t .push + p t .rollback + p t .release = 1) →
      (runKolmo p L b (s₀.toKolmo 1)).totalMass = 1
  | 0, _, _, _, s₀, _ => by
      simpa [runKolmo] using s₀.toKolmo_totalMass (R := R) 1
  | T + 1, p, L, b, s₀, hNorm => by
      have ih :=
        runKolmo_totalMass_eq_one T (Fin.init p) (Fin.init L) (Fin.init b) s₀
          (fun t => hNorm (Fin.castSucc t))
      dsimp only [runKolmo]
      rw [kolmoStepWrite_totalMass, kolmoStepOp_totalMass, ih, hNorm (Fin.last T), mul_one]

theorem exact_weighted_path_scan
    (T : ℕ) (p : Fin T → Op4 → R) (L : Fin T → (M →ₗ[R] M)) (b : Fin T → M)
    (s₀ : StackState M) :
    Fintype.card (Fin T → Op4) = 4 ^ T ∧
    (∑ path : Fin T → Op4,
      (∏ t : Fin T, p t (path t)) • (runDiscrete L b s₀ path).live) =
      (runKolmo p L b (s₀.toKolmo 1)).readout ∧
    ((∀ t : Fin T, p t .hold + p t .push + p t .rollback + p t .release = 1) →
      (runKolmo p L b (s₀.toKolmo 1)).totalMass = 1) := by
  refine ⟨card_op4_paths T, ?_, runKolmo_totalMass_eq_one T p L b s₀⟩
  have hFull := congrArg KolmoState.readout (runKolmo_eq_sum_toKolmo T p L b s₀)
  rw [KolmoState.readout_sum] at hFull
  simpa [StackState.toKolmo_readout] using hFull

def deltaHashLin {dt dm : ℕ} (β : R) (k : Fin dt → R) :
    Matrix (Fin dt) (Fin dm) R →ₗ[R] Matrix (Fin dt) (Fin dm) R where
  toFun A := A - β • Matrix.of (fun i j => k i * ∑ r : Fin dt, k r * A r j)
  map_add' A B := by
    ext i j
    simp only [Matrix.sub_apply, Matrix.add_apply, Matrix.smul_apply, Matrix.of_apply,
      smul_eq_mul, mul_add, Finset.sum_add_distrib]
    ring
  map_smul' c A := by
    ext i j
    simp only [Matrix.sub_apply, Matrix.smul_apply, Matrix.of_apply,
      RingHom.id_apply, smul_eq_mul]
    have hsum : (∑ r : Fin dt, k r * (c * A r j)) = c * ∑ r : Fin dt, k r * A r j := by
      rw [Finset.mul_sum]
      refine Finset.sum_congr rfl fun r _ => ?_
      ring
    rw [hsum]
    ring

def deltaHashBias {dt dm : ℕ} (β : R) (k : Fin dt → R) (v : Fin dm → R) :
    Matrix (Fin dt) (Fin dm) R :=
  β • Matrix.of (fun i j => k i * v j)

theorem deltaHash_matches_triton_formula {dt dm : ℕ}
    (β : R) (k : Fin dt → R) (v : Fin dm → R) (d : R) (A : Matrix (Fin dt) (Fin dm) R)
    (i : Fin dt) (j : Fin dm) :
    (deltaHashLin β k A + d • deltaHashBias β k v) i j =
      A i j + β * k i * (d * v j - ∑ r : Fin dt, k r * A r j) := by
  simp only [deltaHashLin, deltaHashBias, LinearMap.coe_mk, AddHom.coe_mk,
    Matrix.add_apply, Matrix.sub_apply, Matrix.smul_apply, Matrix.of_apply, smul_eq_mul]
  ring

end PartIV

end Consequence

#print axioms Consequence.consequence_quotient_iff
#print axioms Consequence.distinguishing_suffix
#print axioms Consequence.continuation_characterization
#print axioms Consequence.equivariant_frame_transport
#print axioms Consequence.partial_release_residual
#print axioms Consequence.rls_weight_only_rollback_changes_next_update
#print axioms Consequence.exact_weighted_path_scan
#print axioms Consequence.deltaHash_matches_triton_formula

namespace Consequence

section Ridge

variable {K V : Type*} [Field K] [AddCommGroup V] [Module K V]
variable (pairing : V → (V →ₗ[K] K)) (prior : (V →ₗ[K] V) × V)

def ridgeStats (h : List (V × K)) : (V →ₗ[K] V) × V :=
  prior + (h.map fun z => ((pairing z.1).smulRight z.1, z.2 • z.1)).sum

theorem ridge_merge (base left right : List (V × K)) :
    ridgeStats pairing prior (base ++ left) + ridgeStats pairing prior (base ++ right) -
      ridgeStats pairing prior base = ridgeStats pairing prior (base ++ left ++ right) := by
  simp only [ridgeStats, List.map_append, List.sum_append]
  abel

variable (read : List (V × K) → V)
variable (solves : ∀ h w, read h = w ↔
  (ridgeStats pairing prior h).1 w = (ridgeStats pairing prior h).2)

include solves

theorem ridge_lesson_iff (h : List (V × K)) (w x : V) :
    read (h ++ [(x, pairing x w + 1)]) = w ↔
      (ridgeStats pairing prior h).1 w - (ridgeStats pairing prior h).2 = x := by
  rw [solves]
  have add : ridgeStats pairing prior (h ++ [(x, pairing x w + 1)]) =
      ridgeStats pairing prior h + ((pairing x).smulRight x, (pairing x w + 1) • x) := by
    simp [ridgeStats, add_assoc]
  rw [add]
  simp only [Prod.fst_add, Prod.snd_add, LinearMap.add_apply, LinearMap.smulRight_apply,
    add_smul, one_smul]
  rw [sub_eq_iff_eq_add]
  have rearrange (a b : V) : a + (b + x) = (x + a) + b := by abel
  rw [rearrange, add_left_inj]

theorem ridge_one_lesson (h g : List (V × K))
    (same : ∀ z, read (h ++ [z]) = read (g ++ [z])) :
    ridgeStats pairing prior h = ridgeStats pairing prior g := by
  have residual (w : V) : (ridgeStats pairing prior h).1 w - (ridgeStats pairing prior h).2 =
      (ridgeStats pairing prior g).1 w - (ridgeStats pairing prior g).2 := by
    let x := (ridgeStats pairing prior h).1 w - (ridgeStats pairing prior h).2
    have e := (ridge_lesson_iff pairing prior read solves h w x).mpr rfl
    rw [same] at e
    exact ((ridge_lesson_iff pairing prior read solves g w x).mp e).symm
  have b : (ridgeStats pairing prior h).2 = (ridgeStats pairing prior g).2 := by
    simpa using residual 0
  refine Prod.ext ?_ b
  apply LinearMap.ext
  intro w
  have e := residual w
  rw [b] at e
  exact sub_left_inj.mp e

theorem ridge_consequence_iff (h g : List (V × K)) :
    ConsequenceEquiv read h g ↔ ridgeStats pairing prior h = ridgeStats pairing prior g := by
  constructor
  · intro eq
    exact ridge_one_lesson pairing prior read solves h g (fun z => eq [z])
  · intro eq c
    have app : ridgeStats pairing prior (h ++ c) = ridgeStats pairing prior (g ++ c) := by
      simp only [ridgeStats, List.map_append, List.sum_append, ← add_assoc] at eq ⊢
      rw [eq]
    rw [solves, app]
    exact (solves _ _).mp rfl

end Ridge
end Consequence

#print axioms Consequence.ridge_merge
#print axioms Consequence.ridge_lesson_iff
#print axioms Consequence.ridge_one_lesson
#print axioms Consequence.ridge_consequence_iff

namespace Consequence

section Realizations

variable {S X Y A C O : Type*}

def FutureEq (Obs : S → C → O) (s t : S) : Prop :=
  ∀ c, Obs s c = Obs t c

def Realizes (Obs : S → C → O) (E : S → X) (D : X → S)
    (K : A → X → X) (T : A → S → S) : Prop :=
  ∀ a s, FutureEq Obs (D (K a (E s))) (T a s)

theorem interchangeable {Obs : S → C → O} {T : A → S → S}
    {E : S → X} {D : X → S} {K : A → X → X}
    {E' : S → Y} {D' : Y → S} {K' : A → Y → Y}
    (h : Realizes Obs E D K T) (h' : Realizes Obs E' D' K' T) (a : A) (s : S) :
    FutureEq Obs (D (K a (E s))) (D' (K' a (E' s))) :=
  fun c => (h a s c).trans (h' a s c).symm

theorem simulate_continuations {Obs : S → C → O} {D : X → S}
    {K : A → X → X} {T : A → S → S}
    (step : ∀ a x s, FutureEq Obs (D x) s → FutureEq Obs (D (K a x)) (T a s))
    (as : List A) (x : X) (s : S) (init : FutureEq Obs (D x) s) :
    FutureEq Obs (D (as.foldl (fun y a => K a y) x)) (as.foldl (fun t a => T a t) s) := by
  induction as generalizing x s with
  | nil => exact init
  | cons a rest ih => exact ih _ _ (step a x s init)

end Realizations

section DeferredExecution

variable {R M : Type*} [CommRing R] [AddCommGroup M] [Module R M]

abbrev PlaneMap (R : Type*) := Matrix (Fin 6) (Fin 6) R

def planeTransition (p : Op4 → R) : PlaneMap R :=
  let h := p .hold
  let u := p .push
  let r := p .rollback
  let l := p .release
  ![![h + (r+l), l, 0, r, 0, 0],
    ![u, h, l, 0, r, 0],
    ![0, u, h+u, 0, 0, 0],
    ![u, 0, 0, h, 0, r+l],
    ![0, u, 0, 0, h+u, 0],
    ![0, 0, 0, u, 0, h+u]]

def mixPlanes (A : PlaneMap R) (x : Fin 6 → M) (i : Fin 6) : M :=
  ∑ j, A i j • x j

theorem mixPlanes_mul (A B : PlaneMap R) (x : Fin 6 → M) :
    mixPlanes (A * B) x = mixPlanes A (mixPlanes B x) := by
  funext i
  simp only [mixPlanes, Matrix.mul_apply, Finset.sum_smul, Finset.smul_sum, mul_smul]
  rw [Finset.sum_comm]

structure PendingBucket (R M : Type*) where
  mass : Fin 3 → R
  planes : Fin 6 → M
  pending : PlaneMap R

def storeBucket (s : KolmoState R M) : PendingBucket R M :=
  ⟨![s.d0, s.d1, s.d2], ![s.m0c, s.m1c, s.m2c, s.m1s0, s.m2s0, s.m2s1], 1⟩

def materialize (q : PendingBucket R M) : KolmoState R M :=
  let x := mixPlanes q.pending q.planes
  ⟨q.mass 0, q.mass 1, q.mass 2, x 0, x 3, x 1, x 5, x 4, x 2⟩

theorem materialize_store (s : KolmoState R M) : materialize (storeBucket s) = s := by
  have one (x : Fin 6 → M) : mixPlanes (1 : PlaneMap R) x = x := by
    funext i
    simp [mixPlanes, Matrix.one_apply, ite_smul]
  simp [materialize, storeBucket, one]

def deferOp (p : Op4 → R) (q : PendingBucket R M) : PendingBucket R M :=
  let h := p .hold
  let u := p .push
  let pop := p .rollback + p .release
  ⟨![(h+pop)*q.mass 0 + pop*q.mass 1,
      u*q.mass 0 + h*q.mass 1 + pop*q.mass 2,
      u*q.mass 1 + (h+u)*q.mass 2], q.planes, planeTransition p * q.pending⟩

theorem materialize_defer (p : Op4 → R) (q : PendingBucket R M) :
    materialize (deferOp p q) = kolmoStepOp p (materialize q) := by
  simp only [materialize, deferOp, mixPlanes_mul]
  generalize mixPlanes q.pending q.planes = x
  ext <;> simp [kolmoStepOp, mixPlanes, planeTransition, Fin.sum_univ_succ] <;> abel

theorem defer_interval (ps : List (Op4 → R)) (q : PendingBucket R M) :
    materialize (ps.foldl (fun z p => deferOp p z) q) =
      ps.foldl (fun z p => kolmoStepOp p z) (materialize q) := by
  induction ps generalizing q with
  | nil => rfl
  | cons p ps ih => simp only [List.foldl_cons, ih, materialize_defer]

def intervalMap (ps : List (Op4 → R)) : PlaneMap R :=
  ps.foldr (fun p B => B * planeTransition p) 1

theorem intervalMap_append (xs ys : List (Op4 → R)) :
    intervalMap (xs ++ ys) = intervalMap ys * intervalMap xs := by
  induction xs with
  | nil => simp [intervalMap]
  | cons p xs ih =>
    change intervalMap (xs ++ ys) * planeTransition p =
      intervalMap ys * (intervalMap xs * planeTransition p)
    rw [ih, mul_assoc]

omit [AddCommGroup M] [Module R M] in
theorem pending_interval (ps : List (Op4 → R)) (q : PendingBucket R M) :
    let t := ps.foldl (fun z p => deferOp p z) q
    t.planes = q.planes ∧ t.pending = intervalMap ps * q.pending := by
  induction ps generalizing q with
  | nil => simp [intervalMap]
  | cons p ps ih =>
    obtain ⟨hp, hm⟩ := ih (deferOp p q)
    refine ⟨hp, hm.trans ?_⟩
    exact (mul_assoc (intervalMap ps) (planeTransition p) q.pending).symm

def pendingRead (q : PendingBucket R M) : M :=
  ∑ j, (q.pending 0 j + q.pending 1 j + q.pending 2 j) • q.planes j

theorem pendingRead_eq (q : PendingBucket R M) :
    pendingRead q = (materialize q).readout := by
  simp [pendingRead, materialize, KolmoState.readout, mixPlanes, add_smul,
    Finset.sum_add_distrib]

abbrev BucketEvent (R M : Type*) [CommRing R] [AddCommGroup M] [Module R M] :=
  (Op4 → R) × Option ((M →ₗ[R] M) × M)

def eagerEvent (s : KolmoState R M) (e : BucketEvent R M) : KolmoState R M :=
  let t := kolmoStepOp e.1 s
  match e.2 with
  | none => t
  | some (L, b) => kolmoStepWrite L b t

def deferredEvent (q : PendingBucket R M) (e : BucketEvent R M) : PendingBucket R M :=
  let t := deferOp e.1 q
  match e.2 with
  | none => t
  | some (L, b) => storeBucket (kolmoStepWrite L b (materialize t))

theorem materialize_event (q : PendingBucket R M) (e : BucketEvent R M) :
    materialize (deferredEvent q e) = eagerEvent (materialize q) e := by
  rcases e with ⟨p, _ | ⟨L, b⟩⟩ <;>
    simp [deferredEvent, eagerEvent, materialize_store, materialize_defer]

theorem deferred_realizes {C O : Type*} (Obs : KolmoState R M → C → O) :
    Realizes Obs storeBucket materialize (fun e q => deferredEvent q e)
      (fun e s => eagerEvent s e) := by
  intro e s c
  rw [materialize_event, materialize_store]

def observeTrace {S E Y : Type*} (step : S → E → S) (obs : S → Y) :
    S → List E → List Y
  | s, [] => [obs s]
  | s, e :: es => obs s :: observeTrace step obs (step s e) es

theorem continuation_independence {Y : Type*} (obs : KolmoState R M → Y)
    (q : PendingBucket R M) (cs : List (BucketEvent R M)) :
    observeTrace deferredEvent (obs ∘ materialize) q cs =
      observeTrace eagerEvent obs (materialize q) cs := by
  induction cs generalizing q with
  | nil => rfl
  | cons e cs ih => simp only [observeTrace, Function.comp_apply, ih, materialize_event]

theorem deferred_read_trace (q : PendingBucket R M) (cs : List (BucketEvent R M)) :
    observeTrace deferredEvent pendingRead q cs =
      observeTrace eagerEvent KolmoState.readout (materialize q) cs := by
  have h : (pendingRead : PendingBucket R M → M) = KolmoState.readout ∘ materialize :=
    funext pendingRead_eq
  rw [h]
  exact continuation_independence _ _ _

def eventLinear (e : BucketEvent R M) : M →ₗ[R] M :=
  match e.2 with
  | none => LinearMap.id
  | some (L, _) => L

def eventBias (e : BucketEvent R M) : M :=
  match e.2 with
  | none => 0
  | some (_, b) => b

theorem materialize_as_scan_step (q : PendingBucket R M) (e : BucketEvent R M) :
    materialize (deferredEvent q e) =
      kolmoStepWrite (eventLinear e) (eventBias e) (kolmoStepOp e.1 (materialize q)) := by
  rw [materialize_event]
  rcases e with ⟨p, _ | ⟨L, b⟩⟩
  · simp [eagerEvent, eventLinear, eventBias, kolmoStepWrite]
  · rfl

def runDeferred : ∀ {T : ℕ}, (Fin T → BucketEvent R M) → PendingBucket R M → PendingBucket R M
  | 0, _, q => q
  | T + 1, e, q => deferredEvent (runDeferred (Fin.init e) q) (e (Fin.last T))

theorem deferred_eq_scan {T : ℕ} (e : Fin T → BucketEvent R M) (q : PendingBucket R M) :
    materialize (runDeferred e q) =
      runKolmo (fun i => (e i).1) (eventLinear ∘ e) (eventBias ∘ e) (materialize q) := by
  induction T with
  | zero => rfl
  | succ n ih =>
    rw [runDeferred, materialize_as_scan_step, ih, runKolmo]
    rfl

theorem deferred_weighted_paths {T : ℕ} (e : Fin T → BucketEvent R M) (s : StackState M) :
    pendingRead (runDeferred e (storeBucket (s.toKolmo 1))) =
      ∑ path : Fin T → Op4,
        (∏ t : Fin T, (e t).1 (path t)) •
          (runDiscrete (eventLinear ∘ e) (eventBias ∘ e) s path).live := by
  rw [pendingRead_eq, deferred_eq_scan, materialize_store,
    ← runKolmo_eq_sum_toKolmo, KolmoState.readout_sum]
  simp only [StackState.toKolmo_readout]

theorem full_push_preserves_both_saves (outer inner live : M) :
    let k := (StackState.d2 outer inner live).toKolmo (1 : R)
    let p := deferOp purePushWeights (storeBucket k)
    let a := deferOp pureRollbackWeights p
    let b := deferOp pureRollbackWeights a
    (materialize a).readout = inner ∧ (materialize b).readout = outer := by
  simp [materialize_defer, materialize_store, KolmoState.readout, StackState.toKolmo,
    kolmoStepOp, purePushWeights, pureRollbackWeights]

end DeferredExecution

end Consequence

#print axioms Consequence.interchangeable
#print axioms Consequence.simulate_continuations
#print axioms Consequence.mixPlanes_mul
#print axioms Consequence.materialize_store
#print axioms Consequence.materialize_defer
#print axioms Consequence.defer_interval
#print axioms Consequence.intervalMap_append
#print axioms Consequence.pending_interval
#print axioms Consequence.pendingRead_eq
#print axioms Consequence.materialize_event
#print axioms Consequence.deferred_realizes
#print axioms Consequence.continuation_independence
#print axioms Consequence.deferred_read_trace
#print axioms Consequence.materialize_as_scan_step
#print axioms Consequence.deferred_eq_scan
#print axioms Consequence.deferred_weighted_paths
#print axioms Consequence.full_push_preserves_both_saves

namespace Consequence

namespace MemoryValue

noncomputable section

variable {H M Y : Type*} [Fintype H] [Fintype M] [Fintype Y]

structure Law (X : Type*) [Fintype X] where
  prob : X → ℝ
  nonneg : ∀ x, 0 ≤ prob x
  total : ∑ x, prob x = 1

def Covers (p q : Law Y) : Prop := ∀ y, 0 < p.prob y → 0 < q.prob y

def loss (p q : Law Y) : ℝ := ∑ y, p.prob y * (-Real.log (q.prob y))

def entropy (p : Law Y) : ℝ := loss p p

def divergence (p q : Law Y) : ℝ :=
  ∑ y, p.prob y * (Real.log (p.prob y) - Real.log (q.prob y))

theorem loss_decomposition (p q : Law Y) :
    loss p q = entropy p + divergence p q := by
  unfold entropy loss divergence
  rw [← Finset.sum_add_distrib]
  exact Finset.sum_congr rfl fun _ _ => by ring

private theorem log_gap (p q : ℝ) (hp : 0 ≤ p) (hq : 0 ≤ q)
    (support : 0 < p → 0 < q) :
    0 ≤ p * (Real.log p - Real.log q) - (p - q) ∧
    (p * (Real.log p - Real.log q) - (p - q) = 0 ↔ p = q) := by
  rcases hp.eq_or_lt with h | h
  · subst p
    simp [hq, eq_comm]
  by_cases e : p = q
  · simp [e]
  have strict := Real.log_lt_sub_one_of_pos (div_pos (support h) h)
    (mt (div_eq_one_iff_eq h.ne').mp (Ne.symm e))
  rw [Real.log_div (support h).ne' h.ne'] at strict
  have b := mul_lt_mul_of_pos_left strict h
  rw [mul_sub p (q / p), mul_div_cancel₀ _ h.ne'] at b
  have pos : 0 < p * (Real.log p - Real.log q) - (p - q) := by linarith
  exact ⟨pos.le, iff_of_false pos.ne' e⟩

theorem gibbs {p q : Law Y} (h : Covers p q) :
    0 ≤ divergence p q ∧ (divergence p q = 0 ↔ ∀ y, p.prob y = q.prob y) := by
  let gap := fun y => p.prob y * (Real.log (p.prob y) - Real.log (q.prob y)) -
    (p.prob y - q.prob y)
  have hg (y : Y) := log_gap _ _ (p.nonneg y) (q.nonneg y) (h y)
  have hn : ∀ y ∈ Finset.univ, 0 ≤ gap y := fun y _ => (hg y).1
  have he : ∑ y, gap y = divergence p q := by
    unfold gap divergence
    rw [Finset.sum_sub_distrib, Finset.sum_sub_distrib, p.total, q.total, sub_self, sub_zero]
  rw [← he]
  exact ⟨Finset.sum_nonneg hn, (Finset.sum_eq_zero_iff_of_nonneg hn).trans
    ⟨fun z y => (hg y).2.mp (z y (Finset.mem_univ y)), fun z y _ => (hg y).2.mpr (z y)⟩⟩

def mixture (w : Law M) (p : M → Law Y) : Law Y where
  prob y := ∑ m, w.prob m * (p m).prob y
  nonneg y := Finset.sum_nonneg fun m _ => mul_nonneg (w.nonneg m) ((p m).nonneg y)
  total := by
    rw [Finset.sum_comm]
    simp_rw [← Finset.mul_sum, Law.total, mul_one]
    exact w.total

theorem mixture_covers (w : Law M) (p : M → Law Y) (m : M) (hm : 0 < w.prob m) :
    Covers (p m) (mixture w p) := by
  intro y hy
  exact lt_of_lt_of_le (mul_pos hm hy) (Finset.single_le_sum
    (f := fun i => w.prob i * (p i).prob y)
    (fun i _ => mul_nonneg (w.nonneg i) ((p i).nonneg y)) (Finset.mem_univ m))

theorem mixture_loss (w : Law M) (p : M → Law Y) (q : Law Y) :
    loss (mixture w p) q = ∑ m, w.prob m * loss (p m) q := by
  simp only [loss, mixture, Finset.sum_mul, Finset.mul_sum, mul_assoc]
  rw [Finset.sum_comm]

private theorem weighted (w : Law M) (f : M → ℝ)
    (hf : ∀ m, 0 < w.prob m → 0 ≤ f m) :
    0 ≤ ∑ m, w.prob m * f m ∧
    ((∑ m, w.prob m * f m) = 0 ↔ ∀ m, 0 < w.prob m → f m = 0) := by
  have hn : ∀ m ∈ Finset.univ, 0 ≤ w.prob m * f m := by
    intro m _
    rcases (w.nonneg m).eq_or_lt with e | e
    · rw [← e, zero_mul]
    exact mul_nonneg e.le (hf m e)
  refine ⟨Finset.sum_nonneg hn, (Finset.sum_eq_zero_iff_of_nonneg hn).trans ⟨?_,?_⟩⟩
  · exact fun z m hm => (mul_eq_zero.mp (z m (Finset.mem_univ m))).resolve_left hm.ne'
  · intro z m _
    rcases (w.nonneg m).eq_or_lt with e | e
    · rw [← e, zero_mul]
    rw [z m e, mul_zero]

variable (prior : Law H) (memory : H → Law M) (truth : H → M → Law Y)

def risk (q : H → M → Law Y) : ℝ :=
  ∑ h, prior.prob h * ∑ m, (memory h).prob m * loss (truth h m) (q h m)

def regret (q : H → M → Law Y) : ℝ :=
  ∑ h, prior.prob h * ∑ m, (memory h).prob m * divergence (truth h m) (q h m)

def valid (q : H → M → Law Y) : Prop :=
  ∀ h, 0 < prior.prob h → ∀ m, 0 < (memory h).prob m → Covers (truth h m) (q h m)

def withoutMemory (h : H) (_ : M) : Law Y := mixture (memory h) (truth h)

def information : ℝ := regret prior memory truth (withoutMemory memory truth)

def entropyGivenH : ℝ :=
  ∑ h, prior.prob h * entropy (mixture (memory h) (truth h))

def entropyGivenHM : ℝ :=
  ∑ h, prior.prob h * ∑ m, (memory h).prob m * entropy (truth h m)

theorem regret_characterization (q : H → M → Law Y) (hq : valid prior memory truth q) :
    0 ≤ regret prior memory truth q ∧
    (regret prior memory truth q = 0 ↔ ∀ h, 0 < prior.prob h →
      ∀ m, 0 < (memory h).prob m → ∀ y, (truth h m).prob y = (q h m).prob y) := by
  have inner (h : H) (hh : 0 < prior.prob h) :=
    weighted (memory h) (fun m => divergence (truth h m) (q h m))
      (fun m hm => (gibbs (hq h hh m hm)).1)
  have outer := weighted prior (fun h => ∑ m, (memory h).prob m * divergence (truth h m) (q h m))
    (fun h hh => (inner h hh).1)
  refine ⟨outer.1, outer.2.trans ⟨?_,?_⟩⟩
  · exact fun z h hh m hm => (gibbs (hq h hh m hm)).2.mp ((inner h hh).2.mp (z h hh) m hm)
  · exact fun z h hh => (inner h hh).2.mpr fun m hm =>
      (gibbs (hq h hh m hm)).2.mpr (z h hh m hm)

theorem risk_decomposition (q : H → M → Law Y) :
    risk prior memory truth q = entropyGivenHM prior memory truth + regret prior memory truth q := by
  unfold risk entropyGivenHM regret
  simp only [loss_decomposition, mul_add, Finset.sum_add_distrib]

theorem conditional_value_of_memory :
    entropyGivenH prior memory truth - entropyGivenHM prior memory truth =
      information prior memory truth ∧
    0 ≤ information prior memory truth ∧
    (information prior memory truth = 0 ↔ ∀ h, 0 < prior.prob h →
      ∀ m, 0 < (memory h).prob m → ∀ y,
      (truth h m).prob y = (mixture (memory h) (truth h)).prob y) := by
  have base : risk prior memory truth (withoutMemory memory truth) =
      entropyGivenH prior memory truth := by
    unfold entropyGivenH entropy risk withoutMemory
    simp_rw [mixture_loss]
  refine ⟨?_, regret_characterization prior memory truth (withoutMemory memory truth)
    (fun h _ m hm => mixture_covers _ _ m hm)⟩
  rw [← base, risk_decomposition, add_sub_cancel_left]
  rfl

theorem baseline_decomposition (q : H → Law Y) :
    risk prior memory truth (fun h _ => q h) = entropyGivenH prior memory truth +
      ∑ h, prior.prob h * divergence (mixture (memory h) (truth h)) (q h) := by
  unfold risk entropyGivenH
  rw [← Finset.sum_add_distrib]
  refine Finset.sum_congr rfl fun h _ => ?_
  rw [← mixture_loss, loss_decomposition, mul_add]

theorem optimal_log_loss (base : H → Law Y) (aug : H → M → Law Y)
    (hb : ∀ h, 0 < prior.prob h → Covers (mixture (memory h) (truth h)) (base h))
    (ha : valid prior memory truth aug) :
    risk prior memory truth (withoutMemory memory truth) ≤
      risk prior memory truth (fun h _ => base h) ∧
    risk prior memory truth truth ≤ risk prior memory truth aug ∧
    risk prior memory truth (withoutMemory memory truth) - risk prior memory truth truth =
      information prior memory truth := by
  have eb : risk prior memory truth (withoutMemory memory truth) =
      entropyGivenH prior memory truth := by
    unfold entropyGivenH entropy risk withoutMemory
    simp_rw [mixture_loss]
  have ea : risk prior memory truth truth = entropyGivenHM prior memory truth := rfl
  rw [eb, ea, baseline_decomposition, risk_decomposition prior memory truth aug]
  exact ⟨le_add_of_nonneg_right (weighted prior _ (fun h hh => (gibbs (hb h hh)).1)).1,
    le_add_of_nonneg_right (regret_characterization prior memory truth aug ha).1,
    (conditional_value_of_memory prior memory truth).1⟩

theorem realized_gain (base : H → Law Y) (aug : H → M → Law Y)
    (hb : ∀ h, 0 < prior.prob h → Covers (mixture (memory h) (truth h)) (base h))
    (ha : valid prior memory truth aug) :
    ∃ b a : ℝ, 0 ≤ b ∧ 0 ≤ a ∧
      b = (∑ h, prior.prob h * divergence (mixture (memory h) (truth h)) (base h)) ∧
      a = regret prior memory truth aug ∧
      risk prior memory truth (fun h _ => base h) - risk prior memory truth aug =
        information prior memory truth + b - a := by
  refine ⟨_, _, (weighted prior (fun h => divergence (mixture (memory h) (truth h)) (base h))
    (fun h hh => (gibbs (hb h hh)).1)).1,
    (regret_characterization prior memory truth aug ha).1, rfl, rfl, ?_⟩
  rw [baseline_decomposition, risk_decomposition,
    ← (conditional_value_of_memory prior memory truth).1]
  ring

theorem redundant_memory (f : H → M)
    (hf : ∀ h, 0 < prior.prob h → ∀ m, 0 < (memory h).prob m → m = f h) :
    information prior memory truth = 0 := by
  apply (conditional_value_of_memory prior memory truth).2.2.mpr
  intro h hh m hm y
  change _ = ∑ n, (memory h).prob n * (truth h n).prob y
  calc
    _ = (∑ n, (memory h).prob n) * (truth h m).prob y := by rw [Law.total, one_mul]
    _ = _ := by
      rw [Finset.sum_mul]
      refine Finset.sum_congr rfl fun n _ => ?_
      rcases ((memory h).nonneg n).eq_or_lt with hn | hn
      · rw [← hn, zero_mul, zero_mul]
      rw [(hf h hh n hn).trans (hf h hh m hm).symm]

theorem value_per_cost (cost : ℝ) (positive : 0 < cost) (rate : ℝ) :
    rate < information prior memory truth / cost ↔
      entropyGivenHM prior memory truth + rate * cost < entropyGivenH prior memory truth := by
  rw [lt_div_iff₀ positive, ← (conditional_value_of_memory prior memory truth).1]
  rw [lt_sub_iff_add_lt, add_comm]

theorem best_information_rate {I : Type*} [Fintype I] [Nonempty I]
    (w : I → H → Law M) (p : I → H → M → Law Y)
    (same : ∀ i j h, mixture (w i h) (p i h) = mixture (w j h) (p j h))
    (cost : I → ℝ) (positive : ∀ i, 0 < cost i) :
    ∃ i, (∀ j, information prior (w j) (p j) / cost j ≤
                   information prior (w i) (p i) / cost i) ∧
         (∀ j, entropyGivenH prior (w i) (p i) ≤
            entropyGivenHM prior (w j) (p j) +
              (information prior (w i) (p i) / cost i) * cost j) := by
  obtain ⟨i, _, hi⟩ := Finset.exists_max_image Finset.univ
    (fun j => information prior (w j) (p j) / cost j) Finset.univ_nonempty
  refine ⟨i, fun j => hi j (Finset.mem_univ j), fun j => ?_⟩
  have he : entropyGivenH prior (w i) (p i) = entropyGivenH prior (w j) (p j) :=
    Finset.sum_congr rfl fun h _ => by rw [same i j h]
  rw [he]
  exact le_of_not_gt fun bad => (not_lt_of_ge (hi j (Finset.mem_univ j)))
    ((value_per_cost prior (w j) (p j) (cost j) (positive j) _).mpr bad)

end

end MemoryValue

end Consequence

#print axioms Consequence.MemoryValue.loss_decomposition
#print axioms Consequence.MemoryValue.gibbs
#print axioms Consequence.MemoryValue.mixture_covers
#print axioms Consequence.MemoryValue.mixture_loss
#print axioms Consequence.MemoryValue.regret_characterization
#print axioms Consequence.MemoryValue.risk_decomposition
#print axioms Consequence.MemoryValue.conditional_value_of_memory
#print axioms Consequence.MemoryValue.baseline_decomposition
#print axioms Consequence.MemoryValue.optimal_log_loss
#print axioms Consequence.MemoryValue.realized_gain
#print axioms Consequence.MemoryValue.redundant_memory
#print axioms Consequence.MemoryValue.value_per_cost
#print axioms Consequence.MemoryValue.best_information_rate

namespace Consequence

section LearningAndEvidence

inductive LearningAction (α X Y : Type*)
  | query (q : X)
  | write (a : α)
  | savepoint
  | rollback
  | release
  | learn (x : X) (y : Y)

theorem learning_distinguishes_histories {α X Y Z : Type*}
    (F : List (LearningAction α X Y) → Z)
    (h₁ h₂ : List (LearningAction α X Y))
    (x : X) (y : Y) (q' : X)
    (hFuture : F (h₁ ++ [.learn x y, .query q']) ≠ F (h₂ ++ [.learn x y, .query q'])) :
    ¬ ConsequenceEquiv F h₁ h₂ := by
  intro hEq
  exact hFuture (hEq [.learn x y, .query q'])

theorem subsequent_learning_requires_distinct_states {α X Y Z S : Type*}
    (F : List (LearningAction α X Y) → Z)
    (Φ : List (LearningAction α X Y) → S)
    (h₁ h₂ : List (LearningAction α X Y))
    (x : X) (y : Y) (q' : X)
    (hImm : ∀ q : X, F (h₁ ++ [.query q]) = F (h₂ ++ [.query q]))
    (hFuture : F (h₁ ++ [.learn x y, .query q']) ≠ F (h₂ ++ [.learn x y, .query q'])) :
    (∀ q : X, F (h₁ ++ [.query q]) = F (h₂ ++ [.query q])) ∧
    ¬ ConsequenceEquiv F h₁ h₂ ∧
    (SeparatesDistinctFutures F Φ → Φ h₁ ≠ Φ h₂) ∧
    (Φ h₁ = Φ h₂ →
      ∀ D : S → List (LearningAction α X Y) → Z,
        ∃ c : List (LearningAction α X Y),
          D (Φ h₁) c ≠ F (h₁ ++ c) ∨ D (Φ h₂) c ≠ F (h₂ ++ c)) := by
  have hNeq : ¬ ConsequenceEquiv F h₁ h₂ :=
    learning_distinguishes_histories F h₁ h₂ x y q' hFuture
  refine ⟨hImm, hNeq, ?_, ?_⟩
  · intro hSeparates hAlias
    exact hNeq (hSeparates h₁ h₂ hAlias)
  · intro hAlias D
    exact (continuation_characterization F Φ).2 h₁ h₂ hAlias hNeq D

def rlsLearningStep (st : List (ℚ × ℚ) × (ℚ × ℚ) × ℚ) :
    LearningAction Unit ℚ ℚ → List (ℚ × ℚ) × (ℚ × ℚ) × ℚ
  | .query q => (st.1, st.2.1, st.2.1.2 * q)
  | .write _ => st
  | .savepoint => (st.2.1 :: st.1, st.2.1, st.2.2)
  | .rollback =>
      match st.1 with
      | [] => st
      | top :: rest => (rest, top, st.2.2)
  | .release =>
      match st.1 with
      | [] => st
      | _ :: rest => (rest, st.2.1, st.2.2)
  | .learn x y => (st.1, rlsStep st.2.1 (x, y), st.2.2)

def rlsLearningRun (st : List (ℚ × ℚ) × (ℚ × ℚ) × ℚ) :
    List (LearningAction Unit ℚ ℚ) → List (ℚ × ℚ) × (ℚ × ℚ) × ℚ
  | [] => st
  | a :: rest => rlsLearningRun (rlsLearningStep st a) rest

def rlsObservation (h : List (LearningAction Unit ℚ ℚ)) : ℚ :=
  (rlsLearningRun ([], (1, 0), 0) h).2.2

theorem rlsLearningRun_append (st : List (ℚ × ℚ) × (ℚ × ℚ) × ℚ)
    (h₁ h₂ : List (LearningAction Unit ℚ ℚ)) :
    rlsLearningRun st (h₁ ++ h₂) = rlsLearningRun (rlsLearningRun st h₁) h₂ := by
  induction h₁ generalizing st with
  | nil => rfl
  | cons a rest ih => exact ih (rlsLearningStep st a)

theorem rlsLearningRun_map_learn (stk : List (ℚ × ℚ)) (cur : ℚ × ℚ) (out : ℚ)
    (obs : List (ℚ × ℚ)) :
    rlsLearningRun (stk, cur, out) (obs.map (fun p => LearningAction.learn p.1 p.2)) =
      (stk, rlsRun cur obs, out) := by
  induction obs generalizing cur with
  | nil => rfl
  | cons p rest ih => exact ih (rlsStep cur p)

theorem rls_equal_predictions_distinct_updates :
    let hClean : List (LearningAction Unit ℚ ℚ) := []
    let hSilent : List (LearningAction Unit ℚ ℚ) := List.replicate 7 (.learn 1 0)
    (∀ q : ℚ, rlsObservation (hClean ++ [.query q]) = 0) ∧
    (∀ q : ℚ, rlsObservation (hSilent ++ [.query q]) = 0) ∧
    (∀ q : ℚ, rlsObservation (hClean ++ [.query q]) = rlsObservation (hSilent ++ [.query q])) ∧
    rlsObservation (hClean ++ [.learn 1 1, .query 1]) = 1 / 2 ∧
    rlsObservation (hSilent ++ [.learn 1 1, .query 1]) = 1 / 9 ∧
    ¬ ConsequenceEquiv rlsObservation hClean hSilent ∧
    (∀ {S : Type*} (Φ : List (LearningAction Unit ℚ ℚ) → S),
      (SeparatesDistinctFutures rlsObservation Φ → Φ hClean ≠ Φ hSilent) ∧
      (Φ hClean = Φ hSilent →
        ∀ D : S → List (LearningAction Unit ℚ ℚ) → ℚ,
          ∃ c : List (LearningAction Unit ℚ ℚ),
            D (Φ hClean) c ≠ rlsObservation (hClean ++ c) ∨
            D (Φ hSilent) c ≠ rlsObservation (hSilent ++ c))) := by
  have hMap :
      (List.replicate 7 ((1 : ℚ), (0 : ℚ))).map (fun p => LearningAction.learn (α := Unit) p.1 p.2) =
        List.replicate 7 (LearningAction.learn (α := Unit) 1 0) := by
    simp
  have hRun7 :
      rlsLearningRun ([], (1, 0), 0) (List.replicate 7 (.learn 1 0)) = ([], (1 / 8, 0), 0) := by
    rw [← hMap, rlsLearningRun_map_learn, rlsRun_replicate_zero 7]
    norm_num
  have hImmClean : ∀ q : ℚ, rlsObservation ([] ++ [.query q]) = 0 := by
    intro q
    simp [rlsObservation, rlsLearningRun, rlsLearningStep]
  have hImmSilent : ∀ q : ℚ, rlsObservation (List.replicate 7 (.learn 1 0) ++ [.query q]) = 0 := by
    intro q
    rw [rlsObservation, rlsLearningRun_append, hRun7]
    simp [rlsLearningRun, rlsLearningStep]
  have hImmEq :
      ∀ q : ℚ,
        rlsObservation ([] ++ [.query q]) =
          rlsObservation (List.replicate 7 (.learn 1 0) ++ [.query q]) := by
    intro q
    rw [hImmClean q, hImmSilent q]
  have hFutClean : rlsObservation ([] ++ [.learn 1 1, .query 1]) = 1 / 2 := by
    simp [rlsObservation, rlsLearningRun, rlsLearningStep, rlsStep]
    norm_num
  have hFutSilent :
      rlsObservation (List.replicate 7 (.learn 1 0) ++ [.learn 1 1, .query 1]) = 1 / 9 := by
    rw [rlsObservation, rlsLearningRun_append, hRun7]
    simp [rlsLearningRun, rlsLearningStep, rlsStep]
    norm_num
  have hFutNe :
      rlsObservation ([] ++ [.learn 1 1, .query 1]) ≠
        rlsObservation (List.replicate 7 (.learn 1 0) ++ [.learn 1 1, .query 1]) := by
    rw [hFutClean, hFutSilent]
    norm_num
  have hNeq : ¬ ConsequenceEquiv rlsObservation [] (List.replicate 7 (.learn 1 0)) :=
    learning_distinguishes_histories rlsObservation [] (List.replicate 7 (.learn 1 0)) 1 1 1 hFutNe
  refine ⟨hImmClean, hImmSilent, hImmEq, hFutClean, hFutSilent, hNeq, ?_⟩
  intro S Φ
  have hMain :=
    subsequent_learning_requires_distinct_states rlsObservation Φ [] (List.replicate 7 (.learn 1 0)) 1 1 1 hImmEq hFutNe
  exact ⟨hMain.2.2.1, hMain.2.2.2⟩

@[ext]
structure SufficientStatistics (M_lam M_b : Type*) [AddCommGroup M_lam] [AddCommGroup M_b] where
  lam : M_lam
  b : M_b

def addEvidence {M_lam M_b : Type*} [AddCommGroup M_lam] [AddCommGroup M_b]
    (s δ : SufficientStatistics M_lam M_b) : SufficientStatistics M_lam M_b :=
  ⟨s.lam + δ.lam, s.b + δ.b⟩

def removeEvidence {M_lam M_b : Type*} [AddCommGroup M_lam] [AddCommGroup M_b]
    (s δ : SufficientStatistics M_lam M_b) : SufficientStatistics M_lam M_b :=
  ⟨s.lam - δ.lam, s.b - δ.b⟩

def threeWayMerge {M_lam M_b : Type*} [AddCommGroup M_lam] [AddCommGroup M_b]
    (base branchA branchB : SufficientStatistics M_lam M_b) : SufficientStatistics M_lam M_b :=
  ⟨branchA.lam + branchB.lam - base.lam, branchA.b + branchB.b - base.b⟩

theorem rollback_evidence_exact {M_lam M_b : Type*} [AddCommGroup M_lam] [AddCommGroup M_b]
    (s δ : SufficientStatistics M_lam M_b) :
    removeEvidence (addEvidence s δ) δ = s := by
  ext <;> dsimp [addEvidence, removeEvidence] <;> abel

theorem threeWayMerge_eq_pooled {M_lam M_b : Type*} [AddCommGroup M_lam] [AddCommGroup M_b]
    (base δA δB : SufficientStatistics M_lam M_b) :
    let branchA := addEvidence base δA
    let branchB := addEvidence base δB
    threeWayMerge base branchA branchB = addEvidence (addEvidence base δA) δB ∧
    threeWayMerge base branchA branchB = addEvidence (addEvidence base δB) δA := by
  constructor <;> (ext <;> dsimp [addEvidence, threeWayMerge] <;> abel)

theorem remove_prior_evidence_preserves_later_updates {M_lam M_b : Type*} [AddCommGroup M_lam] [AddCommGroup M_b]
    (base δPrior δLater : SufficientStatistics M_lam M_b) :
    removeEvidence (addEvidence (addEvidence base δPrior) δLater) δPrior = addEvidence base δLater := by
  ext <;> dsimp [addEvidence, removeEvidence] <;> abel

theorem sufficient_statistics_merge_exact
    {M_lam M_b : Type*} [AddCommGroup M_lam] [AddCommGroup M_b]
    (base δA δB δPrior δLater : SufficientStatistics M_lam M_b) :
    removeEvidence (addEvidence base δA) δA = base ∧
    threeWayMerge base (addEvidence base δA) (addEvidence base δB) =
      addEvidence (addEvidence base δA) δB ∧
    threeWayMerge base (addEvidence base δA) (addEvidence base δB) =
      addEvidence (addEvidence base δB) δA ∧
    removeEvidence (addEvidence (addEvidence base δPrior) δLater) δPrior = addEvidence base δLater :=
  ⟨rollback_evidence_exact base δA,
   (threeWayMerge_eq_pooled base δA δB).1,
   (threeWayMerge_eq_pooled base δA δB).2,
   remove_prior_evidence_preserves_later_updates base δPrior δLater⟩

def priorSufficientStatistics {R : Type*} [CommRing R] (d k : ℕ) (reg : R) :
    SufficientStatistics (Matrix (Fin d) (Fin d) R) (Matrix (Fin d) (Fin k) R) :=
  ⟨reg • (1 : Matrix (Fin d) (Fin d) R), 0⟩

def batchEvidence {R : Type*} [CommRing R] {ι : Type*} [Fintype ι] {d k : ℕ}
    (Φ : Matrix ι (Fin d) R) (Y : Matrix ι (Fin k) R) :
    SufficientStatistics (Matrix (Fin d) (Fin d) R) (Matrix (Fin d) (Fin k) R) :=
  ⟨Φ.transpose * Φ, Φ.transpose * Y⟩

theorem batchEvidence_sum_rows {R : Type*} [CommRing R]
    {ι₁ ι₂ : Type*} [Fintype ι₁] [Fintype ι₂] {d k : ℕ}
    (Φ₁ : Matrix ι₁ (Fin d) R) (Y₁ : Matrix ι₁ (Fin k) R)
    (Φ₂ : Matrix ι₂ (Fin d) R) (Y₂ : Matrix ι₂ (Fin k) R) :
    batchEvidence (Matrix.of (Sum.elim Φ₁ Φ₂)) (Matrix.of (Sum.elim Y₁ Y₂)) =
      addEvidence (batchEvidence Φ₁ Y₁) (batchEvidence Φ₂ Y₂) := by
  ext i j
  · simp [batchEvidence, addEvidence, Matrix.mul_apply, Matrix.transpose_apply,
      Fintype.sum_sum_type]
    rfl
  · simp [batchEvidence, addEvidence, Matrix.mul_apply, Matrix.transpose_apply,
      Fintype.sum_sum_type]
    rfl

theorem matrix_precision_space_merge_exact {R : Type*} [CommRing R]
    {ι₀ ιA ιB ιS ιL3 : Type*}
    [Fintype ι₀] [Fintype ιA] [Fintype ιB] [Fintype ιS] [Fintype ιL3]
    {d k : ℕ} (reg : R)
    (Φ₀ : Matrix ι₀ (Fin d) R) (Y₀ : Matrix ι₀ (Fin k) R)
    (ΦA : Matrix ιA (Fin d) R) (YA : Matrix ιA (Fin k) R)
    (ΦB : Matrix ιB (Fin d) R) (YB : Matrix ιB (Fin k) R)
    (ΦS : Matrix ιS (Fin d) R) (YS : Matrix ιS (Fin k) R)
    (ΦL3 : Matrix ιL3 (Fin d) R) (YL3 : Matrix ιL3 (Fin k) R) :
    let base := addEvidence (priorSufficientStatistics d k reg) (batchEvidence Φ₀ Y₀)
    let δA := batchEvidence ΦA YA
    let δB := batchEvidence ΦB YB
    let δPrior := batchEvidence ΦS YS
    let δLater := batchEvidence ΦL3 YL3
    let pooledAB := batchEvidence (Matrix.of (Sum.elim ΦA ΦB)) (Matrix.of (Sum.elim YA YB))
    removeEvidence (addEvidence base δA) δA = base ∧
    threeWayMerge base (addEvidence base δA) (addEvidence base δB) =
      addEvidence base pooledAB ∧
    threeWayMerge base (addEvidence base δA) (addEvidence base δB) =
      addEvidence (addEvidence base δA) δB ∧
    threeWayMerge base (addEvidence base δA) (addEvidence base δB) =
      addEvidence (addEvidence base δB) δA ∧
    removeEvidence (addEvidence (addEvidence base δPrior) δLater) δPrior = addEvidence base δLater := by
  dsimp only
  have hAlg :=
    sufficient_statistics_merge_exact
      (addEvidence (priorSufficientStatistics d k reg) (batchEvidence Φ₀ Y₀))
      (batchEvidence ΦA YA) (batchEvidence ΦB YB)
      (batchEvidence ΦS YS) (batchEvidence ΦL3 YL3)
  refine ⟨hAlg.1, ?_, hAlg.2.1, hAlg.2.2.1, hAlg.2.2.2⟩
  rw [hAlg.2.1, batchEvidence_sum_rows]
  ext <;> dsimp [addEvidence] <;> abel

end LearningAndEvidence

end Consequence

#print axioms Consequence.learning_distinguishes_histories
#print axioms Consequence.subsequent_learning_requires_distinct_states
#print axioms Consequence.rlsLearningRun_append
#print axioms Consequence.rlsLearningRun_map_learn
#print axioms Consequence.rls_equal_predictions_distinct_updates
#print axioms Consequence.rollback_evidence_exact
#print axioms Consequence.threeWayMerge_eq_pooled
#print axioms Consequence.remove_prior_evidence_preserves_later_updates
#print axioms Consequence.sufficient_statistics_merge_exact
#print axioms Consequence.batchEvidence_sum_rows
#print axioms Consequence.matrix_precision_space_merge_exact
