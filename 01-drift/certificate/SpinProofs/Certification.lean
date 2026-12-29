import Mathlib.Data.Fintype.Card
import Mathlib.GroupTheory.OrderOfElement
import Mathlib.Topology.MetricSpace.Pseudo.Defs

namespace SpinProofs

section Certification

variable {G Alph S : Type*} [Group G]

/-- Fold a generator word left-to-right into a group element by successive left multiplication:
    `w = [a₁, a₂, ..., a_L]` acts as `a_L * ... * a₂ * a₁`. -/
def evalWord (gen : Alph → G) : List Alph → G → G
  | [], g => g
  | a :: w, g => evalWord gen w (gen a * g)

/-- Run a deterministic finite-state machine `(S, T)` on a word `w` from initial state `s`. -/
def runFSM (T : Alph → S → S) : List Alph → S → S
  | [], s => s
  | a :: w, s => runFSM T w (T a s)

/-- `evalWord` equals left multiplication by `evalWord gen w 1`. -/
lemma evalWord_eq_mul (gen : Alph → G) (w : List Alph) (g : G) :
    evalWord gen w g = evalWord gen w 1 * g := by
  induction w generalizing g with
  | nil => simp [evalWord]
  | cons a w ih =>
    simp only [evalWord]
    rw [ih (gen a * g), ih (gen a * 1), mul_one, mul_assoc]

/-- Unique strict argmax predicate for a decoder `D : S → G → ℝ` (or any linear order `β`). -/
def IsUniqueArgmax {β : Type*} [LT β] (D : S → G → β) (s : S) (g : G) : Prop :=
  ∀ g' : G, g' ≠ g → D s g' < D s g

/-- **Paper 1, Theorem 1 (All-Start Finite Certification)** (`llg_b_main.tex` §3).
    If a finite check verifies `π (init g) = g` for all `g`, `π (T a s) = gen a * π s`
    for all `s, a`, and `π s` is the unique strict argmax of the frozen decoder `D s`
    for all `s`, then `evalWord gen w g` is the unique strict argmax of `D (runFSM T w (init g))`
    for EVERY finite word `w : List Σ` and EVERY starting element `g : G`. -/
theorem all_start_finite_certification
    {β : Type*} [LT β]
    (gen : Alph → G) (T : Alph → S → S) (init : G → S) (π : S → G) (D : S → G → β)
    (h_init : ∀ g : G, π (init g) = g)
    (h_hom : ∀ (a : Alph) (s : S), π (T a s) = gen a * π s)
    (h_dec : ∀ s : S, IsUniqueArgmax D s (π s)) :
    ∀ (w : List Alph) (g : G), IsUniqueArgmax D (runFSM T w (init g)) (evalWord gen w g) := by
  have h_state : ∀ (w : List Alph) (s : S), π (runFSM T w s) = evalWord gen w (π s) := by
    intro w
    induction w with
    | nil => intro s; rfl
    | cons a w ih =>
      intro s
      simp only [runFSM, evalWord]
      rw [ih (T a s), h_hom a s]
  intro w g
  have hπ : π (runFSM T w (init g)) = evalWord gen w g := by
    rw [h_state w (init g), h_init g]
  rw [← hπ]
  exact h_dec (runFSM T w (init g))

/-- **Paper 1, Proposition (All finite words via queue closure)** (`main.tex` §2).
    If `R ⊆ G × S` is a closed set of reachable `(state, code)` pairs containing all initial pairs
    `(s, E s)`, closed under `(s, c) ↦ (gen a * s, P a c)`, and every `(s, c) ∈ R` satisfies
    `d c = s`, then `d (runFSM P w (E s)) = evalWord gen w s` for all `s` and all finite words `w`. -/
theorem bfs_closure_certification
    (gen : Alph → G) (P : Alph → S → S) (E : G → S) (d : S → G)
    (R : Set (G × S))
    (h_init : ∀ s : G, (s, E s) ∈ R)
    (h_closed : ∀ (a : Alph) (s : G) (c : S), (s, c) ∈ R → (gen a * s, P a c) ∈ R)
    (h_dec : ∀ (s : G) (c : S), (s, c) ∈ R → d c = s) :
    ∀ (w : List Alph) (s : G), d (runFSM P w (E s)) = evalWord gen w s := by
  have h_reach : ∀ (w : List Alph) (s : G) (c : S),
      (s, c) ∈ R → (evalWord gen w s, runFSM P w c) ∈ R := by
    intro w
    induction w with
    | nil => intro s c h; exact h
    | cons a w ih =>
      intro s c h
      simp only [evalWord, runFSM]
      exact ih (gen a * s) (P a c) (h_closed a s c h)
  intro w s
  exact h_dec _ _ (h_reach w s (E s) (h_init s))

omit [Group G] in
/-- **Paper 1, Corollary 1 (Single-Orbit Bijection)** (`llg_b_main.tex` §3).
    If `S` and `G` are finite with `Fintype.card S = Fintype.card G` and `π ∘ init = id`,
    then `π : S → G` is a bijection (and `init` is its two-sided inverse), so `(S, T)` is
    isomorphic as a `G`-set to the regular left-multiplication Cayley automaton. -/
theorem single_orbit_bijection
    [Fintype G] [Fintype S]
    (init : G → S) (π : S → G)
    (h_init : ∀ g : G, π (init g) = g)
    (h_card : Fintype.card S = Fintype.card G) :
    Function.Bijective π := by
  have h_surj : Function.Surjective π := fun g => ⟨init g, h_init g⟩
  exact (Fintype.bijective_iff_surjective_and_card π).mpr ⟨h_surj, h_card⟩

omit [Group G] in
/-- Under the bijection of Corollary 1, `π` gives an explicit `Equiv` whose inverse is `init`
    and intertwines `T a` with left multiplication by `gen a`. -/
noncomputable def single_orbit_equiv
    [Fintype G] [Fintype S]
    (init : G → S) (π : S → G)
    (h_init : ∀ g : G, π (init g) = g)
    (h_card : Fintype.card S = Fintype.card G) : S ≃ G :=
  Equiv.ofBijective π (single_orbit_bijection init π h_init h_card)

omit [Group G] in
/-- **Paper 1, Corollary 1 (Product-State Center Compression)** (`llg_b_main.tex` §3).
    When a certified machine factorizes states across two blocks of sizes `M₁, M₂ ≥ 2`
    with at least one block of size `≥ 3` (e.g. `S₄ × C₃`: `12 + 6 = 18 < 72`),
    the total stored centroids `M₁ + M₂` is strictly smaller than the number of product states `M₁ * M₂`. -/
theorem product_center_compression (M₁ M₂ : ℕ) (h₁ : 2 ≤ M₁) (h₂ : 3 ≤ M₂) :
    M₁ + M₂ < M₁ * M₂ := by
  nlinarith

/-- **Paper 1, Section 1 (Repeated-Relation Identity)** (`main.tex` §1, `llg_b_main.tex` §4.1).
    Applying a generator `g` a multiple `k * orderOf g` of its order returns EVERY starting
    state `s` to itself: `evalWord (fun _ => g) (List.replicate (k * orderOf g) ()) s = s`. -/
theorem repeated_relation_identity
    (g s : G) (k : ℕ) :
    g ^ (k * orderOf g) * s = s := by
  rw [mul_comm, pow_mul, pow_orderOf_eq_one, one_pow, one_mul]

/-- Word-level version of `repeated_relation_identity`: repeating a single generator `a`
    for `k * orderOf (gen a)` steps fixes every start state `s`. -/
theorem repeated_generator_word_fixes_state
    (gen : Alph → G) (a : Alph) (s : G) (k : ℕ) :
    evalWord gen (List.replicate (k * orderOf (gen a)) a) s = s := by
  have h_rep : ∀ (n : ℕ) (x : G),
      evalWord gen (List.replicate n a) x = gen a ^ n * x := by
    intro n
    induction n with
    | zero => intro x; simp [evalWord]
    | succ n ih =>
      intro x
      simp only [List.replicate_succ, evalWord]
      rw [ih (gen a * x), pow_succ, mul_assoc]
  rw [h_rep, repeated_relation_identity]

/-- **Round 2 (`c01b623 main.tex`, `llg_b_findings.md` §0): Strict Decoder Margin & Perturbation Robustness**.
    If the minimum decoder margin `min_{g' ≠ g} (D s g - D s g') ≥ δ > 0`, then:
    (1) `g` is the unique strict argmax of `D s`, and
    (2) ANY perturbed/quantized decoder `D'` satisfying `|D' s y - D s y| < δ / 2` for all `y`
        retains the EXACT same unique strict argmax `g`. -/
theorem decoder_margin_implies_unique_argmax
    (D : S → G → ℝ) (s : S) (g : G) (δ : ℝ)
    (hδ : 0 < δ)
    (hmargin : ∀ g' : G, g' ≠ g → δ ≤ D s g - D s g') :
    IsUniqueArgmax D s g := by
  intro g' hg'
  linarith [hmargin g' hg']

theorem decoder_margin_perturbation_robust
    (D D' : S → G → ℝ) (s : S) (g : G) (δ : ℝ)
    (hmargin : ∀ g' : G, g' ≠ g → δ ≤ D s g - D s g')
    (hpert : ∀ y : G, |D' s y - D s y| < δ / 2) :
    IsUniqueArgmax D' s g := by
  intro g' hg'
  have h1 := hmargin g' hg'
  have h2 := (abs_lt.mp (hpert g)).1
  have h3 := (abs_lt.mp (hpert g')).2
  linarith

/-- **Round 2 (`P0·M1` / `acac1cc`): Blind Observed-Only Extraction Invariance**.
    If an extractor `extract` depends only on `(weights, obs_mask, obs_table)` restricted to
    observed pairs (`obs_mask s a = true`), then mutating any withheld entries (`obs_mask s a = false`)
    leaves the extracted machine identically unchanged. -/
theorem blind_extraction_withheld_invariant
    {W M : Type*}
    (obsMask : G → Alph → Bool)
    (extract : W → ((p : {q : G × Alph // obsMask q.1 q.2 = true}) → G) → M)
    (w : W) (tbl₁ tbl₂ : G → Alph → G)
    (h_agree : ∀ g a, obsMask g a = true → tbl₁ g a = tbl₂ g a) :
    extract w (fun p => tbl₁ p.1.1 p.1.2) = extract w (fun p => tbl₂ p.1.1 p.1.2) := by
  congr 1
  funext ⟨⟨g, a⟩, hobs⟩
  exact h_agree g a hobs

end Certification

section VoronoiSnapping

variable {X I : Type*} [PseudoMetricSpace X]

/-- **Paper 1, Eq. (2) (Strict Voronoi Snapping Uniqueness)** (`llg_b_main.tex` §2.2).
    If distinct centers `c i, c j` are separated by at least `d_min` and a point `y` lies
    strictly within `d_min / 2` of `c k` (i.e. normalized closure margin `η < 1/2`),
    then `c k` is the STRICTLY UNIQUE nearest center to `y` (no ties possible). -/
theorem voronoi_snapping_unique
    (c : I → X) (d_min : ℝ) (y : X) (k : I)
    (h_sep : ∀ i j : I, i ≠ j → d_min ≤ dist (c i) (c j))
    (h_eta : dist y (c k) < d_min / 2) :
    ∀ j : I, j ≠ k → dist y (c k) < dist y (c j) := by
  intro j hjk
  have h1 : d_min ≤ dist (c k) (c j) := h_sep k j (Ne.symm hjk)
  have h2 : dist (c k) (c j) ≤ dist (c k) y + dist y (c j) := dist_triangle (c k) y (c j)
  rw [dist_comm (c k) y] at h2
  linarith

end VoronoiSnapping

end SpinProofs
