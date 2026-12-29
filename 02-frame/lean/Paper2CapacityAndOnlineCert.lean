namespace Paper2CapacityAndOnline

section ExactGate

def clampGate (scale d : Int) : Int :=
  max 0 (min (15 * scale) (100 * d - 55 * scale))

theorem clampGate_one {scale d : Int} (hS : 0 < scale) (hd : 70 * scale ≤ 100 * d) :
    clampGate scale d = 15 * scale := by
  unfold clampGate
  omega

theorem clampGate_zero {scale d : Int} (hS : 0 < scale) (hd : 100 * d ≤ 55 * scale) :
    clampGate scale d = 0 := by
  unfold clampGate
  omega

def clampedGateHit {K : Type} (scale : Int) (dot : K → K → Int) (x y : K) : Bool :=
  decide (clampGate scale (dot x y) = 15 * scale)

theorem separated_clampedGateHit {I K : Type} (scale : Int) (dot : K → K → Int) (k : I → K)
    (hS : 0 < scale)
    (hSame : ∀ i, 70 * scale ≤ 100 * dot (k i) (k i))
    (hOther : ∀ i j, i ≠ j → 100 * dot (k i) (k j) ≤ 55 * scale) :
    ∀ i j, clampedGateHit scale dot (k i) (k j) = true ↔ i = j := by
  intro i j
  unfold clampedGateHit
  rw [decide_eq_true_eq]
  constructor
  · intro h
    by_cases hij : i = j
    · exact hij
    · have hz := clampGate_zero hS (hOther i j hij)
      rw [hz] at h
      omega
  · intro hij
    subst hij
    exact clampGate_one hS (hSame i)

theorem separated_zero_fractional_support {I K : Type} (scale : Int) (dot : K → K → Int) (k : I → K)
    (hS : 0 < scale)
    (hSame : ∀ i, 70 * scale ≤ 100 * dot (k i) (k i))
    (hOther : ∀ i j, i ≠ j → 100 * dot (k i) (k j) ≤ 55 * scale) :
    ∀ i j, clampGate scale (dot (k i) (k j)) = 0 ∨ clampGate scale (dot (k i) (k j)) = 15 * scale := by
  intro i j
  by_cases hij : i = j
  · subst hij
    exact Or.inr (clampGate_one hS (hSame i))
  · exact Or.inl (clampGate_zero hS (hOther i j hij))

end ExactGate

section ListHelpers

theorem nodup_map_inj {α β : Type} {f : α → β} (hf : ∀ x y, f x = f y → x = y) :
    ∀ {xs : List α}, xs.Nodup → (xs.map f).Nodup
  | [], _ => List.Pairwise.nil
  | x :: xs, h => by
    simp only [List.nodup_cons] at h
    simp only [List.map_cons, List.nodup_cons]
    refine ⟨?_, nodup_map_inj hf h.2⟩
    intro hIn
    rw [List.mem_map] at hIn
    rcases hIn with ⟨y, hy, hEq⟩
    exact h.1 (hf y x hEq ▸ hy)

theorem nodup_length_le_of_subset {α : Type} [DecidableEq α] :
    ∀ {xs ys : List α}, xs.Nodup → (∀ x ∈ xs, x ∈ ys) → xs.length ≤ ys.length
  | [], _, _, _ => Nat.zero_le _
  | x :: xs, ys, hNodup, hSub => by
    simp only [List.nodup_cons] at hNodup
    have hxIn : x ∈ ys := hSub x (by simp)
    have hXsSub : ∀ y ∈ xs, y ∈ ys.erase x := by
      intro y hy
      have hyNe : y ≠ x := fun h => hNodup.1 (h ▸ hy)
      exact (List.mem_erase_of_ne hyNe).mpr (hSub y (by simp [hy]))
    have hRec := nodup_length_le_of_subset hNodup.2 hXsSub
    have hEraseLen : (ys.erase x).length + 1 = ys.length := by
      have h1 := List.length_erase_of_mem hxIn
      have hPos : 0 < ys.length := List.length_pos_of_mem hxIn
      omega
    simp only [List.length_cons]
    omega

theorem foldl_add_shift {α : Type} (f : α → Int) (xs : List α) (init : Int) :
    xs.foldl (fun acc x => acc + f x) init = init + xs.foldl (fun acc x => acc + f x) 0 := by
  induction xs generalizing init with
  | nil => simp
  | cons y ys ih =>
    simp only [List.foldl_cons, Int.zero_add]
    rw [ih (init + f y), ih (f y)]
    omega

end ListHelpers

section OnlineBoundedMemory

inductive Op (I V : Type) where
  | set (a : I) (v : V)
  | swap (a b : I)

def swapIdx {I : Type} [DecidableEq I] (a b i : I) : I :=
  if i = a then b else if i = b then a else i

theorem swapIdx_invol {I : Type} [DecidableEq I] (a b i : I) :
    swapIdx a b (swapIdx a b i) = i := by
  unfold swapIdx
  by_cases ha : i = a
  · subst ha
    by_cases hab : i = b
    · subst hab; simp
    · simp [Ne.symm hab]
  · by_cases hb : i = b
    · subst hb
      simp [ha]
    · simp [ha, hb]

theorem swapIdx_inj {I : Type} [DecidableEq I] (a b i j : I)
    (h : swapIdx a b i = swapIdx a b j) : i = j := by
  have h2 := congrArg (swapIdx a b) h
  rw [swapIdx_invol, swapIdx_invol] at h2
  exact h2

def specStep {I V : Type} [DecidableEq I] (env : I → V) : Op I V → I → V
  | .set a v => fun i => if i = a then v else env i
  | .swap a b => fun i => env (swapIdx a b i)

def route {K : Type} (hit : K → K → Bool) (x a b : K) : K :=
  if hit x a then b else if hit x b then a else x

theorem route_on_key {I K : Type} [DecidableEq I]
    (hit : K → K → Bool) (k : I → K)
    (hSep : ∀ i j, hit (k i) (k j) = true ↔ i = j)
    (a b i : I) :
    route hit (k i) (k a) (k b) = k (swapIdx a b i) := by
  unfold route swapIdx
  by_cases ha : i = a
  · subst ha
    have h1 : hit (k i) (k i) = true := (hSep i i).mpr rfl
    simp [h1]
  · have h1 : hit (k i) (k a) = false := by
      cases h : hit (k i) (k a)
      · rfl
      · exact absurd ((hSep i a).mp h) ha
    by_cases hb : i = b
    · subst hb
      have h2 : hit (k i) (k i) = true := (hSep i i).mpr rfl
      simp [h1, h2, ha]
    · have h2 : hit (k i) (k b) = false := by
        cases h : hit (k i) (k b)
        · rfl
        · exact absurd ((hSep i b).mp h) hb
      simp [h1, h2, ha, hb]

abbrev SlotTable (K V : Type) := List (K × V)

def onlineSet {K V : Type} (hit : K → K → Bool) (ka : K) (v : V) :
    SlotTable K V → SlotTable K V
  | [] => [(ka, v)]
  | (key, val) :: rest =>
      if hit key ka then (key, v) :: rest
      else (key, val) :: onlineSet hit ka v rest

def onlineSwap {K V : Type} (hit : K → K → Bool) (ka kb : K) (st : SlotTable K V) :
    SlotTable K V :=
  st.map (fun p => (route hit p.1 ka kb, p.2))

def onlineStep {I K V : Type} (hit : K → K → Bool) (k : I → K) (st : SlotTable K V) :
    Op I V → SlotTable K V
  | .set a v => onlineSet hit (k a) v st
  | .swap a b => onlineSwap hit (k a) (k b) st

def onlineQuery {K V : Type} (hit : K → K → Bool) (z : V) : SlotTable K V → K → V
  | [], _ => z
  | (key, val) :: rest, q => if hit key q then val else onlineQuery hit z rest q

theorem onlineSwap_length {K V : Type} (hit : K → K → Bool) (ka kb : K) (st : SlotTable K V) :
    (onlineSwap hit ka kb st).length = st.length := by
  simp [onlineSwap]

def ValidTable {I K V : Type} (k : I → K) (st : SlotTable K V) : Prop :=
  (∀ p ∈ st, ∃ i, p.1 = k i) ∧ (st.map Prod.fst).Nodup

theorem key_inj {I K : Type} (hit : K → K → Bool) (k : I → K)
    (hSep : ∀ i j, hit (k i) (k j) = true ↔ i = j)
    {i j : I} (h : k i = k j) : i = j := by
  have h1 : hit (k i) (k j) = true := by
    rw [h]
    exact (hSep j j).mpr rfl
  exact (hSep i j).mp h1

theorem onlineSet_keys_sub {K V : Type} (hit : K → K → Bool) (ka : K) (v : V)
    (st : SlotTable K V) :
    ∀ x ∈ (onlineSet hit ka v st).map Prod.fst, x = ka ∨ x ∈ st.map Prod.fst := by
  induction st with
  | nil =>
    intro x hx
    simp [onlineSet] at hx
    exact Or.inl hx
  | cons hd tl ih =>
    rcases hd with ⟨key, val⟩
    intro x hx
    unfold onlineSet at hx
    by_cases hh : hit key ka = true
    · simp only [hh, ↓reduceIte, List.map_cons, List.mem_cons] at hx
      rcases hx with rfl | hx2
      · exact Or.inr (by simp)
      · exact Or.inr (by simp [hx2])
    · have hf : hit key ka = false := Bool.eq_false_iff.mpr hh
      simp only [hf, Bool.false_eq_true, ↓reduceIte, List.map_cons, List.mem_cons] at hx
      rcases hx with rfl | hx2
      · exact Or.inr (by simp)
      · rcases ih x hx2 with hEq | hIn2
        · exact Or.inl hEq
        · exact Or.inr (by simp [hIn2])

theorem valid_onlineSet {I K V : Type} (hit : K → K → Bool) (k : I → K)
    (hSep : ∀ i j, hit (k i) (k j) = true ↔ i = j)
    (a : I) (v : V) (st : SlotTable K V) (hv : ValidTable k st) :
    ValidTable k (onlineSet hit (k a) v st) := by
  induction st with
  | nil =>
    refine ⟨?_, ?_⟩
    · intro p hp
      simp [onlineSet] at hp
      exact ⟨a, by rw [hp]⟩
    · simp [onlineSet]
  | cons hd tl ih =>
    rcases hd with ⟨key, val⟩
    rcases hv with ⟨hMem, hNodup⟩
    have hHead : ∃ i, key = k i := by
      rcases hMem (key, val) (by simp) with ⟨i, hi⟩
      exact ⟨i, hi⟩
    rcases hHead with ⟨i0, hi0⟩
    have hTlMem : ∀ p ∈ tl, ∃ i, p.1 = k i := fun p hp => hMem p (by simp [hp])
    simp only [List.map_cons, List.nodup_cons] at hNodup
    have hNotInTl : key ∉ tl.map Prod.fst := hNodup.1
    have hTlNodup : (tl.map Prod.fst).Nodup := hNodup.2
    unfold onlineSet
    by_cases hHit : hit key (k a) = true
    · simp only [hHit, ↓reduceIte]
      refine ⟨?_, ?_⟩
      · intro p hp
        simp only [List.mem_cons] at hp
        rcases hp with rfl | hp'
        · exact ⟨i0, hi0⟩
        · exact hTlMem p hp'
      · simp only [List.map_cons, List.nodup_cons]
        exact ⟨hNotInTl, hTlNodup⟩
    · have hFalse : hit key (k a) = false := Bool.eq_false_iff.mpr hHit
      simp only [hFalse, Bool.false_eq_true, ↓reduceIte]
      have hRec := ih ⟨hTlMem, hTlNodup⟩
      have hNe : key ≠ k a := by
        intro heq
        rw [heq] at hHit
        exact hHit ((hSep a a).mpr rfl)
      have hKeyNotInRec : key ∉ (onlineSet hit (k a) v tl).map Prod.fst := by
        intro hIn
        rcases onlineSet_keys_sub hit (k a) v tl key hIn with hEq | hInTl
        · exact hNe hEq
        · exact hNotInTl hInTl
      refine ⟨?_, ?_⟩
      · intro p hp
        simp only [List.mem_cons] at hp
        rcases hp with rfl | hp'
        · exact ⟨i0, hi0⟩
        · exact hRec.1 p hp'
      · simp only [List.map_cons, List.nodup_cons]
        exact ⟨hKeyNotInRec, hRec.2⟩

theorem valid_onlineSwap {I K V : Type} [DecidableEq I]
    (hit : K → K → Bool) (k : I → K)
    (hSep : ∀ i j, hit (k i) (k j) = true ↔ i = j)
    (a b : I) (st : SlotTable K V) (hv : ValidTable k st) :
    ValidTable k (onlineSwap hit (k a) (k b) st) := by
  induction st with
  | nil =>
    exact ⟨fun _ hp => by simp [onlineSwap] at hp, by simp [onlineSwap]⟩
  | cons hd tl ih =>
    rcases hd with ⟨key, val⟩
    rcases hv with ⟨hMem, hNodup⟩
    rcases hMem (key, val) (by simp) with ⟨i0, hi0⟩
    dsimp only at hi0
    have hTlMem : ∀ p ∈ tl, ∃ i, p.1 = k i := fun p hp => hMem p (by simp [hp])
    simp only [List.map_cons, List.nodup_cons] at hNodup
    have hRec := ih ⟨hTlMem, hNodup.2⟩
    refine ⟨?_, ?_⟩
    · intro p hp
      simp only [onlineSwap, List.map_cons, List.mem_cons] at hp
      rcases hp with rfl | hp'
      · refine ⟨swapIdx a b i0, ?_⟩
        dsimp only
        rw [hi0, route_on_key hit k hSep]
      · exact hRec.1 p hp'
    · simp only [onlineSwap, List.map_cons, List.nodup_cons]
      refine ⟨?_, hRec.2⟩
      intro hIn
      rw [List.mem_map] at hIn
      rcases hIn with ⟨p, hp, hEq⟩
      rw [List.mem_map] at hp
      rcases hp with ⟨q, hq, rfl⟩
      rcases hTlMem q hq with ⟨j0, hj0⟩
      dsimp only at hEq
      rw [hi0, hj0, route_on_key hit k hSep, route_on_key hit k hSep] at hEq
      have hSwapEq : swapIdx a b j0 = swapIdx a b i0 := key_inj hit k hSep hEq
      have hIdxEq : j0 = i0 := swapIdx_inj a b j0 i0 hSwapEq
      have hKeyIn : key ∈ tl.map Prod.fst := by
        rw [List.mem_map]
        exact ⟨q, hq, by rw [hj0, hIdxEq, hi0]⟩
      exact hNodup.1 hKeyIn

theorem onlineSet_query {I K V : Type} [DecidableEq I]
    (hit : K → K → Bool) (k : I → K)
    (hSep : ∀ i j, hit (k i) (k j) = true ↔ i = j)
    (z : V) (a : I) (v : V) (st : SlotTable K V) (hv : ValidTable k st) (q : I) :
    onlineQuery hit z (onlineSet hit (k a) v st) (k q) =
      if q = a then v else onlineQuery hit z st (k q) := by
  induction st with
  | nil =>
    by_cases hqa : q = a
    · subst hqa
      have h1 : hit (k q) (k q) = true := (hSep q q).mpr rfl
      simp [onlineSet, onlineQuery, h1]
    · have h1 : hit (k a) (k q) = false := by
        cases h : hit (k a) (k q)
        · rfl
        · exact absurd ((hSep a q).mp h).symm hqa
      simp [onlineSet, onlineQuery, h1, hqa]
  | cons hd tl ih =>
    rcases hd with ⟨key, val⟩
    rcases hv with ⟨hMem, hNodup⟩
    rcases hMem (key, val) (by simp) with ⟨i0, hi0⟩
    dsimp only at hi0
    have hTlMem : ∀ p ∈ tl, ∃ i, p.1 = k i := fun p hp => hMem p (by simp [hp])
    simp only [List.map_cons, List.nodup_cons] at hNodup
    have hRec := ih ⟨hTlMem, hNodup.2⟩
    unfold onlineSet
    by_cases hHitA : hit key (k a) = true
    · have hi0a : i0 = a := by
        rw [hi0] at hHitA
        exact (hSep i0 a).mp hHitA
      subst hi0a
      simp only [hHitA, ↓reduceIte, onlineQuery]
      by_cases hqa : q = i0
      · subst hqa
        have hq1 : hit key (k q) = true := by rw [hi0]; exact (hSep q q).mpr rfl
        simp [hq1]
      · have hq0 : hit key (k q) = false := by
          rw [hi0]
          cases h : hit (k i0) (k q)
          · rfl
          · exact absurd ((hSep i0 q).mp h).symm hqa
        simp [hq0, hqa]
    · have hFalseA : hit key (k a) = false := Bool.eq_false_iff.mpr hHitA
      have hi0ne : i0 ≠ a := by
        intro heq
        subst heq
        rw [hi0] at hHitA
        exact hHitA ((hSep i0 i0).mpr rfl)
      simp only [hFalseA, Bool.false_eq_true, ↓reduceIte, onlineQuery]
      by_cases hHitQ : hit key (k q) = true
      · have hi0q : i0 = q := by
          rw [hi0] at hHitQ
          exact (hSep i0 q).mp hHitQ
        subst hi0q
        simp [hHitQ, hi0ne]
      · have hFalseQ : hit key (k q) = false := Bool.eq_false_iff.mpr hHitQ
        simp [hFalseQ, hRec]

theorem onlineSwap_query {I K V : Type} [DecidableEq I]
    (hit : K → K → Bool) (k : I → K)
    (hSep : ∀ i j, hit (k i) (k j) = true ↔ i = j)
    (z : V) (a b : I) (st : SlotTable K V) (hv : ValidTable k st) (q : I) :
    onlineQuery hit z (onlineSwap hit (k a) (k b) st) (k q) =
      onlineQuery hit z st (k (swapIdx a b q)) := by
  induction st with
  | nil => rfl
  | cons hd tl ih =>
    rcases hd with ⟨key, val⟩
    rcases hv with ⟨hMem, hNodup⟩
    rcases hMem (key, val) (by simp) with ⟨i0, hi0⟩
    dsimp only at hi0
    have hTlMem : ∀ p ∈ tl, ∃ i, p.1 = k i := fun p hp => hMem p (by simp [hp])
    simp only [List.map_cons, List.nodup_cons] at hNodup
    have hRec := ih ⟨hTlMem, hNodup.2⟩
    simp only [onlineSwap, List.map_cons, onlineQuery]
    have hRoute : route hit key (k a) (k b) = k (swapIdx a b i0) := by
      rw [hi0]
      exact route_on_key hit k hSep a b i0
    rw [hRoute, hi0]
    have hBoolEq : hit (k (swapIdx a b i0)) (k q) = hit (k i0) (k (swapIdx a b q)) := by
      apply Bool.eq_iff_iff.mpr
      rw [hSep, hSep]
      constructor
      · intro h
        rw [← h, swapIdx_invol]
      · intro h
        rw [h, swapIdx_invol]
    rw [hBoolEq]
    cases hit (k i0) (k (swapIdx a b q))
    · exact hRec
    · rfl

theorem online_exec_all_words_aux {I K V : Type} [DecidableEq I]
    (hit : K → K → Bool) (k : I → K)
    (hSep : ∀ i j, hit (k i) (k j) = true ↔ i = j)
    (z : V) (w : List (Op I V)) (st : SlotTable K V) (hv : ValidTable k st) :
    ValidTable k (w.foldl (onlineStep hit k) st) ∧
    ∀ q : I,
      onlineQuery hit z (w.foldl (onlineStep hit k) st) (k q) =
        w.foldl specStep (fun i => onlineQuery hit z st (k i)) q := by
  induction w generalizing st with
  | nil =>
    exact ⟨hv, fun _ => rfl⟩
  | cons op rest ih =>
    cases op with
    | set a v =>
      have hv' := valid_onlineSet hit k hSep a v st hv
      have hRec := ih (onlineSet hit (k a) v st) hv'
      refine ⟨hRec.1, ?_⟩
      intro q
      simp only [List.foldl_cons, onlineStep]
      rw [hRec.2 q]
      have hEqFn : (fun i => onlineQuery hit z (onlineSet hit (k a) v st) (k i)) =
          specStep (fun i => onlineQuery hit z st (k i)) (.set a v) := by
        funext i
        exact onlineSet_query hit k hSep z a v st hv i
      rw [hEqFn]
    | swap a b =>
      have hv' := valid_onlineSwap hit k hSep a b st hv
      have hRec := ih (onlineSwap hit (k a) (k b) st) hv'
      refine ⟨hRec.1, ?_⟩
      intro q
      simp only [List.foldl_cons, onlineStep]
      rw [hRec.2 q]
      have hEqFn : (fun i => onlineQuery hit z (onlineSwap hit (k a) (k b) st) (k i)) =
          specStep (fun i => onlineQuery hit z st (k i)) (.swap a b) := by
        funext i
        exact onlineSwap_query hit k hSep z a b st hv i
      rw [hEqFn]

theorem online_exec_all_words {I K V : Type} [DecidableEq I]
    (hit : K → K → Bool) (k : I → K)
    (hSep : ∀ i j, hit (k i) (k j) = true ↔ i = j)
    (z : V) (w : List (Op I V)) (q : I) :
    onlineQuery hit z (w.foldl (onlineStep hit k) []) (k q) =
      w.foldl specStep (fun _ => z) q := by
  have hv0 : ValidTable k ([] : SlotTable K V) := ⟨fun _ hp => by simp at hp, by simp⟩
  have h := (online_exec_all_words_aux hit k hSep z w [] hv0).2 q
  simpa [onlineQuery] using h

def opUsesUniverse {I V : Type} (U : List I) : Op I V → Prop
  | .set a _ => a ∈ U
  | .swap a b => a ∈ U ∧ b ∈ U

theorem onlineSet_subset_keys {I K V : Type} (hit : K → K → Bool) (k : I → K) (U : List I)
    (a : I) (ha : a ∈ U) (v : V) (st : SlotTable K V)
    (hSub : ∀ x ∈ st.map Prod.fst, x ∈ U.map k) :
    ∀ x ∈ (onlineSet hit (k a) v st).map Prod.fst, x ∈ U.map k := by
  intro x hx
  rcases onlineSet_keys_sub hit (k a) v st x hx with rfl | hx2
  · exact List.mem_map.mpr ⟨a, ha, rfl⟩
  · exact hSub x hx2

theorem onlineSwap_subset_keys {I K V : Type} [DecidableEq I]
    (hit : K → K → Bool) (k : I → K)
    (hSep : ∀ i j, hit (k i) (k j) = true ↔ i = j)
    (U : List I) (a b : I) (ha : a ∈ U) (hb : b ∈ U)
    (st : SlotTable K V) (hv : ValidTable k st)
    (hSub : ∀ x ∈ st.map Prod.fst, x ∈ U.map k) :
    ∀ x ∈ (onlineSwap hit (k a) (k b) st).map Prod.fst, x ∈ U.map k := by
  intro x hx
  rw [List.mem_map] at hx
  rcases hx with ⟨p, hp, rfl⟩
  unfold onlineSwap at hp
  rw [List.mem_map] at hp
  rcases hp with ⟨q, hq, rfl⟩
  rcases hv.1 q hq with ⟨i0, hi0⟩
  dsimp only
  rw [hi0, route_on_key hit k hSep]
  unfold swapIdx
  by_cases h1 : i0 = a
  · simp only [h1, ↓reduceIte]; exact List.mem_map.mpr ⟨b, hb, rfl⟩
  · by_cases h2 : i0 = b
    · rw [ite_eq_right_iff.mpr (fun hc => absurd hc h1), ite_eq_left_iff.mpr (fun hc => absurd h2 hc)]
      exact List.mem_map.mpr ⟨a, ha, rfl⟩
    · rw [ite_eq_right_iff.mpr (fun hc => absurd hc h1), ite_eq_right_iff.mpr (fun hc => absurd hc h2)]
      rw [← hi0]
      exact hSub q.1 (List.mem_map.mpr ⟨q, hq, rfl⟩)

theorem online_memory_bounded_by_live_universe {I K V : Type} [DecidableEq I] [DecidableEq K]
    (hit : K → K → Bool) (k : I → K)
    (hSep : ∀ i j, hit (k i) (k j) = true ↔ i = j)
    (U : List I) (w : List (Op I V))
    (hW : ∀ op ∈ w, opUsesUniverse U op) :
    (w.foldl (onlineStep hit k) []).length ≤ U.length := by
  suffices h : ∀ (st : SlotTable K V),
      ValidTable k st →
      (∀ x ∈ st.map Prod.fst, x ∈ U.map k) →
      ValidTable k (w.foldl (onlineStep hit k) st) ∧
      (∀ x ∈ (w.foldl (onlineStep hit k) st).map Prod.fst, x ∈ U.map k) by
    have hv0 : ValidTable k ([] : SlotTable K V) := ⟨fun _ hp => by simp at hp, by simp⟩
    have hRes := h [] hv0 (fun _ hx => by simp at hx)
    have hLen := nodup_length_le_of_subset hRes.1.2 hRes.2
    simpa using hLen
  induction w with
  | nil =>
    intro st hv hSub
    exact ⟨hv, hSub⟩
  | cons op rest ih =>
    intro st hv hSub
    have hop : opUsesUniverse U op := hW op (by simp)
    have hRest : ∀ o ∈ rest, opUsesUniverse U o := fun o ho => hW o (by simp [ho])
    cases op with
    | set a v =>
      have hv' := valid_onlineSet hit k hSep a v st hv
      have hSub' := onlineSet_subset_keys hit k U a hop v st hSub
      exact ih hRest (onlineSet hit (k a) v st) hv' hSub'
    | swap a b =>
      have hv' := valid_onlineSwap hit k hSep a b st hv
      have hSub' := onlineSwap_subset_keys hit k hSep U a b hop.1 hop.2 st hv hSub
      exact ih hRest (onlineSwap hit (k a) (k b) st) hv' hSub'

end OnlineBoundedMemory

section GF32ReedSolomon

abbrev GF32 := Fin 32

def gf32Add (a b : GF32) : GF32 :=
  ⟨(a.val ^^^ b.val) % 32, Nat.mod_lt _ (by decide)⟩

def gf32MulStep (acc x y : Nat) : Nat → Nat
  | 0 => acc
  | n + 1 =>
      let acc' := if y % 2 = 1 then acc ^^^ x else acc
      let hi := x / 16
      let x' := ((x * 2) % 32) ^^^ (if hi = 1 then 5 else 0)
      gf32MulStep acc' x' (y / 2) n

def gf32Mul (a b : GF32) : GF32 :=
  ⟨gf32MulStep 0 a.val b.val 5 % 32, Nat.mod_lt _ (by decide)⟩

def gf32Zero : GF32 := ⟨0, by decide⟩
def gf32One : GF32 := ⟨1, by decide⟩

theorem gf32Add_comm : ∀ a b : GF32, gf32Add a b = gf32Add b a := by decide
theorem gf32Add_self : ∀ a : GF32, gf32Add a a = gf32Zero := by decide
theorem gf32Add_zero : ∀ a : GF32, gf32Add a gf32Zero = a := by decide
theorem gf32Zero_add : ∀ a : GF32, gf32Add gf32Zero a = a := by decide
theorem gf32Add_eq_zero_iff : ∀ a b : GF32, gf32Add a b = gf32Zero ↔ a = b := by decide
theorem gf32Mul_comm : ∀ a b : GF32, gf32Mul a b = gf32Mul b a := by decide
theorem gf32Mul_zero : ∀ a : GF32, gf32Mul a gf32Zero = gf32Zero := by decide
theorem gf32Zero_mul : ∀ a : GF32, gf32Mul gf32Zero a = gf32Zero := by decide
theorem gf32Mul_one : ∀ a : GF32, gf32Mul a gf32One = a := by decide
theorem gf32One_mul : ∀ a : GF32, gf32Mul gf32One a = a := by decide
theorem gf32_no_zero_div :
    ∀ a b : GF32, gf32Mul a b = gf32Zero → a = gf32Zero ∨ b = gf32Zero := by decide

theorem gf32_xor_lt32 : ∀ a b : Fin 32, (a.val ^^^ b.val) < 32 := by decide

theorem gf32Add_assoc (a b c : GF32) : gf32Add (gf32Add a b) c = gf32Add a (gf32Add b c) := by
  apply Fin.ext
  have h1 : (a.val ^^^ b.val) < 32 := gf32_xor_lt32 a b
  have h2 : (b.val ^^^ c.val) < 32 := gf32_xor_lt32 b c
  have h3 : ((a.val ^^^ b.val) ^^^ c.val) < 32 := gf32_xor_lt32 ⟨a.val ^^^ b.val, h1⟩ c
  have h4 : (a.val ^^^ (b.val ^^^ c.val)) < 32 := gf32_xor_lt32 a ⟨b.val ^^^ c.val, h2⟩
  simp only [gf32Add, Nat.mod_eq_of_lt h1, Nat.mod_eq_of_lt h2, Nat.mod_eq_of_lt h3,
    Nat.mod_eq_of_lt h4]
  exact Nat.xor_assoc a.val b.val c.val

def gf32ExpVal (e : Nat) : GF32 :=
  match e with
  | 0 => gf32One
  | n + 1 => gf32Mul (gf32ExpVal n) ⟨2, by decide⟩

def gf32LogVal (a : GF32) : Nat :=
  match (List.range 31).find? (fun e => gf32ExpVal e == a) with
  | some e => e
  | none => 0

theorem gf32_exp_log : ∀ a : GF32, a ≠ gf32Zero → gf32ExpVal (gf32LogVal a) = a := by decide
theorem gf32_mul_exp : ∀ i j : Fin 31, gf32Mul (gf32ExpVal i.val) (gf32ExpVal j.val) =
    gf32ExpVal ((i.val + j.val) % 31) := by decide
theorem gf32_log_lt : ∀ a : GF32, gf32LogVal a < 31 := by decide

theorem gf32Mul_assoc (a b c : GF32) :
    gf32Mul (gf32Mul a b) c = gf32Mul a (gf32Mul b c) := by
  by_cases ha : a = gf32Zero
  · subst ha; simp [gf32Zero_mul]
  by_cases hb : b = gf32Zero
  · subst hb; simp [gf32Zero_mul, gf32Mul_zero]
  by_cases hc : c = gf32Zero
  · subst hc; simp [gf32Mul_zero]
  have hA := gf32_exp_log a ha
  have hB := gf32_exp_log b hb
  have hC := gf32_exp_log c hc
  rw [← hA, ← hB, ← hC]
  let i : Fin 31 := ⟨gf32LogVal a, gf32_log_lt a⟩
  let j : Fin 31 := ⟨gf32LogVal b, gf32_log_lt b⟩
  let l : Fin 31 := ⟨gf32LogVal c, gf32_log_lt c⟩
  have hij := gf32_mul_exp i j
  have hjl := gf32_mul_exp j l
  change gf32Mul (gf32Mul (gf32ExpVal i.val) (gf32ExpVal j.val)) (gf32ExpVal l.val) =
         gf32Mul (gf32ExpVal i.val) (gf32Mul (gf32ExpVal j.val) (gf32ExpVal l.val))
  rw [hij, hjl]
  let ij : Fin 31 := ⟨(i.val + j.val) % 31, Nat.mod_lt _ (by decide)⟩
  let jl : Fin 31 := ⟨(j.val + l.val) % 31, Nat.mod_lt _ (by decide)⟩
  change gf32Mul (gf32ExpVal ij.val) (gf32ExpVal l.val) =
         gf32Mul (gf32ExpVal i.val) (gf32ExpVal jl.val)
  rw [gf32_mul_exp ij l, gf32_mul_exp i jl]
  congr 1
  change ((i.val + j.val) % 31 + l.val) % 31 = (i.val + (j.val + l.val) % 31) % 31
  omega

theorem gf32Mul_left_distrib_bit (a : GF32) :
    ∀ (y1 y2 : Fin 32), gf32Mul a (gf32Add y1 y2) = gf32Add (gf32Mul a y1) (gf32Mul a y2) := by
  intro y1 y2
  have hStep : ∀ (n : Nat) (x acc1 acc2 z1 z2 : Nat),
      gf32MulStep (acc1 ^^^ acc2) x (z1 ^^^ z2) n =
      gf32MulStep acc1 x z1 n ^^^ gf32MulStep acc2 x z2 n := by
    intro n
    induction n with
    | zero => intro _ _ _ _ _; rfl
    | succ n ih =>
      intro x acc1 acc2 z1 z2
      unfold gf32MulStep
      have hMod : (z1 ^^^ z2) % 2 = (z1 % 2) ^^^ (z2 % 2) := by
        have htb := Nat.testBit_xor z1 z2 0
        simp only [Nat.testBit_zero] at htb
        have hz1 : z1 % 2 = 0 ∨ z1 % 2 = 1 := by omega
        have hz2 : z2 % 2 = 0 ∨ z2 % 2 = 1 := by omega
        have hzz : (z1 ^^^ z2) % 2 = 0 ∨ (z1 ^^^ z2) % 2 = 1 := by omega
        rcases hz1 with h1 | h1 <;> rcases hz2 with h2 | h2 <;> rcases hzz with h3 | h3 <;>
          simp [h1, h2, h3] at htb ⊢
      have hDiv : (z1 ^^^ z2) / 2 = (z1 / 2) ^^^ (z2 / 2) := by
        apply Nat.eq_of_testBit_eq
        intro j
        rw [Nat.testBit_xor, Nat.testBit_div_two, Nat.testBit_div_two, Nat.testBit_div_two,
            Nat.testBit_xor]
      rw [hDiv]
      have hAcc :
          (if (z1 ^^^ z2) % 2 = 1 then (acc1 ^^^ acc2) ^^^ x else acc1 ^^^ acc2) =
          (if z1 % 2 = 1 then acc1 ^^^ x else acc1) ^^^
          (if z2 % 2 = 1 then acc2 ^^^ x else acc2) := by
        have hz1 : z1 % 2 = 0 ∨ z1 % 2 = 1 := by omega
        have hz2 : z2 % 2 = 0 ∨ z2 % 2 = 1 := by omega
        rcases hz1 with h1 | h1 <;> rcases hz2 with h2 | h2
        · rw [hMod, h1, h2]; simp
        · rw [hMod, h1, h2]; simp [Nat.xor_assoc]
        · rw [hMod, h1, h2]
          simp only [Nat.xor_zero, ↓reduceIte, Nat.zero_ne_one]
          rw [Nat.xor_assoc, Nat.xor_comm acc2 x, ← Nat.xor_assoc]
        · rw [hMod, h1, h2]
          simp only [Nat.xor_self, Nat.zero_ne_one, ↓reduceIte]
          have hxx : (acc1 ^^^ x) ^^^ (acc2 ^^^ x) = acc1 ^^^ acc2 := by
            rw [Nat.xor_assoc, ← Nat.xor_assoc x acc2 x, Nat.xor_comm x acc2,
                Nat.xor_assoc acc2 x x, Nat.xor_self, Nat.xor_zero]
          exact hxx.symm
      rw [hAcc]
      exact ih _ _ _ _ _
  apply Fin.ext
  have hbc : (y1.val ^^^ y2.val) < 32 := gf32_xor_lt32 y1 y2
  simp only [gf32Mul, gf32Add, Nat.mod_eq_of_lt hbc]
  have hS := hStep 5 a.val 0 0 y1.val y2.val
  simp only [Nat.zero_xor] at hS
  rw [hS]
  have hModXor : ∀ u v : Nat, (u ^^^ v) % 32 = ((u % 32) ^^^ (v % 32)) % 32 := by
    intro u v
    have hlt : ((u % 32) ^^^ (v % 32)) < 32 :=
      gf32_xor_lt32 ⟨u % 32, Nat.mod_lt u (by decide)⟩ ⟨v % 32, Nat.mod_lt v (by decide)⟩
    rw [Nat.mod_eq_of_lt hlt]
    apply Nat.eq_of_testBit_eq
    intro j
    have h32 : (32 : Nat) = 2 ^ 5 := rfl
    rw [h32, Nat.testBit_mod_two_pow, Nat.testBit_xor, Nat.testBit_xor,
        Nat.testBit_mod_two_pow, Nat.testBit_mod_two_pow]
    by_cases hj : j < 5
    · simp [hj]
    · simp [hj]
  exact hModXor _ _

theorem gf32Mul_left_distrib (a b c : GF32) :
    gf32Mul a (gf32Add b c) = gf32Add (gf32Mul a b) (gf32Mul a c) :=
  gf32Mul_left_distrib_bit a b c

theorem gf32Mul_right_distrib (a b c : GF32) :
    gf32Mul (gf32Add a b) c = gf32Add (gf32Mul a c) (gf32Mul b c) := by
  rw [gf32Mul_comm, gf32Mul_left_distrib, gf32Mul_comm c a, gf32Mul_comm c b]

def polyEval : List GF32 → GF32 → GF32
  | [], _ => gf32Zero
  | c :: cs, x => gf32Add c (gf32Mul x (polyEval cs x))

def polyAdd : List GF32 → List GF32 → List GF32
  | [], q => q
  | p, [] => p
  | a :: as, b :: bs => gf32Add a b :: polyAdd as bs

theorem polyEval_add (p q : List GF32) (x : GF32) :
    polyEval (polyAdd p q) x = gf32Add (polyEval p x) (polyEval q x) := by
  induction p generalizing q with
  | nil => simp [polyAdd, polyEval, gf32Zero_add]
  | cons a as ih =>
    cases q with
    | nil => simp [polyAdd, polyEval, gf32Add_zero]
    | cons b bs =>
      simp only [polyAdd, polyEval, ih, gf32Mul_left_distrib]
      rw [gf32Add_assoc, gf32Add_assoc]
      congr 1
      rw [← gf32Add_assoc b, gf32Add_comm b, gf32Add_assoc]

def polyDivLin : List GF32 → GF32 → GF32 × List GF32
  | [], _ => (gf32Zero, [])
  | [c], _ => (c, [])
  | c :: cs, r =>
      let res := polyDivLin cs r
      (gf32Add c (gf32Mul r res.1), res.1 :: res.2)

theorem polyDivLin_spec (p : List GF32) (r : GF32) :
    ∀ x : GF32,
      polyEval p x =
        gf32Add (polyDivLin p r).1 (gf32Mul (gf32Add x r) (polyEval (polyDivLin p r).2 x)) := by
  induction p with
  | nil =>
    intro x
    simp [polyDivLin, polyEval, gf32Mul_zero, gf32Add_zero]
  | cons c cs ih =>
    cases cs with
    | nil =>
      intro x
      simp [polyDivLin, polyEval, gf32Mul_zero, gf32Add_zero]
    | cons c2 cs2 =>
      intro x
      unfold polyDivLin
      dsimp only
      have hRec := ih x
      conv => lhs; unfold polyEval
      rw [hRec]
      conv => rhs; arg 2; arg 2; unfold polyEval
      let rem := (polyDivLin (c2 :: cs2) r).1
      let qv := polyEval (polyDivLin (c2 :: cs2) r).2 x
      change gf32Add c (gf32Mul x (gf32Add rem (gf32Mul (gf32Add x r) qv))) =
             gf32Add (gf32Add c (gf32Mul r rem)) (gf32Mul (gf32Add x r) (gf32Add rem (gf32Mul x qv)))
      rw [gf32Mul_left_distrib x rem (gf32Mul (gf32Add x r) qv)]
      rw [gf32Mul_left_distrib (gf32Add x r) rem (gf32Mul x qv)]
      rw [gf32Mul_right_distrib x r rem]
      rw [gf32Add_assoc c (gf32Mul r rem)]
      congr 1
      have hMulSwap : gf32Mul x (gf32Mul (gf32Add x r) qv) =
          gf32Mul (gf32Add x r) (gf32Mul x qv) := by
        rw [← gf32Mul_assoc, gf32Mul_comm x (gf32Add x r), gf32Mul_assoc]
      rw [hMulSwap]
      rw [← gf32Add_assoc (gf32Mul r rem) (gf32Add (gf32Mul x rem) (gf32Mul r rem))]
      rw [gf32Add_comm (gf32Mul r rem) (gf32Add (gf32Mul x rem) (gf32Mul r rem))]
      rw [gf32Add_assoc (gf32Mul x rem) (gf32Mul r rem) (gf32Mul r rem)]
      rw [gf32Add_self, gf32Add_zero]

theorem polyDivLin_length : ∀ (p : List GF32) (r : GF32),
    (polyDivLin p r).2.length = p.length - 1
  | [], _ => rfl
  | [_], _ => rfl
  | _ :: c2 :: cs2, r => by
    unfold polyDivLin
    have ih := polyDivLin_length (c2 :: cs2) r
    simp only [List.length_cons] at ih ⊢
    omega

def polyNonZero (p : List GF32) : Prop :=
  ∃ c ∈ p, c ≠ gf32Zero

theorem polyDivLin_allZero_implies_allZero (r : GF32) :
    ∀ (p : List GF32),
      (polyDivLin p r).1 = gf32Zero →
      (∀ a ∈ (polyDivLin p r).2, a = gf32Zero) →
      ∀ a ∈ p, a = gf32Zero
  | [], _, _, _, h => by simp at h
  | [c], hr, _, a, ha => by
    simp [polyDivLin] at hr
    simp at ha
    rw [ha, hr]
  | c :: c2 :: cs2, hr, hall, a, ha => by
    unfold polyDivLin at hr hall
    dsimp only at hr hall
    have hRem2 : (polyDivLin (c2 :: cs2) r).1 = gf32Zero := hall _ (by simp)
    have hTail2 : ∀ b ∈ (polyDivLin (c2 :: cs2) r).2, b = gf32Zero :=
      fun b hb => hall b (by simp [hb])
    have hcZero : c = gf32Zero := by
      rw [hRem2, gf32Mul_zero, gf32Add_zero] at hr
      exact hr
    rw [List.mem_cons] at ha
    rcases ha with rfl | ha'
    · exact hcZero
    · exact polyDivLin_allZero_implies_allZero r (c2 :: cs2) hRem2 hTail2 a ha'

theorem polyDivLin_nonzero (p : List GF32) (r : GF32)
    (hNz : polyNonZero p) (hRoot : polyEval p r = gf32Zero) :
    polyNonZero (polyDivLin p r).2 := by
  have hSpecR := polyDivLin_spec p r r
  rw [hRoot, gf32Add_self, gf32Zero_mul, gf32Add_zero] at hSpecR
  have hRemZero : (polyDivLin p r).1 = gf32Zero := hSpecR.symm
  exact Classical.byContradiction fun hNotNz => by
    have hAllQ : ∀ a ∈ (polyDivLin p r).2, a = gf32Zero := by
      intro a ha
      exact Classical.byContradiction fun hne => hNotNz ⟨a, ha, hne⟩
    rcases hNz with ⟨a0, ha0, ha0ne⟩
    exact ha0ne (polyDivLin_allZero_implies_allZero r p hRemZero hAllQ a0 ha0)

theorem poly_roots_lt_length :
    ∀ (k : Nat) (p : List GF32),
      p.length ≤ k →
      polyNonZero p →
      ∀ (pts : List GF32), pts.Nodup →
        (pts.filter (fun x => decide (polyEval p x = gf32Zero))).length < k
  | 0, p, hLen, hNz, _, _ => by
    have hp : p = [] := List.eq_nil_of_length_eq_zero (Nat.le_zero.mp hLen)
    subst hp
    rcases hNz with ⟨_, h, _⟩
    simp at h
  | k + 1, p, hLen, hNz, pts, hNodup => by
    cases hFilt : pts.filter (fun x => decide (polyEval p x = gf32Zero)) with
    | nil =>
      exact Nat.zero_lt_succ k
    | cons r rs =>
      have hrMem : r ∈ pts.filter (fun x => decide (polyEval p x = gf32Zero)) := by
        rw [hFilt]; simp
      have hrRoot : polyEval p r = gf32Zero := of_decide_eq_true (List.mem_filter.mp hrMem).2
      have hQNz := polyDivLin_nonzero p r hNz hrRoot
      have hQLen : (polyDivLin p r).2.length ≤ k := by
        rw [polyDivLin_length]
        omega
      have hRemZero : (polyDivLin p r).1 = gf32Zero := by
        have h := polyDivLin_spec p r r
        rw [hrRoot, gf32Add_self, gf32Zero_mul, gf32Add_zero] at h
        exact h.symm
      have hEraseNodup : (pts.erase r).Nodup := hNodup.erase r
      have hIH := poly_roots_lt_length k (polyDivLin p r).2 hQLen hQNz (pts.erase r) hEraseNodup
      have hFiltNodup : (r :: rs).Nodup := by
        rw [← hFilt]
        exact hNodup.filter _
      simp only [List.nodup_cons] at hFiltNodup
      have hSub : ∀ x ∈ rs,
          x ∈ (pts.erase r).filter (fun y => decide (polyEval (polyDivLin p r).2 y = gf32Zero)) := by
        intro x hx
        have hxMem : x ∈ pts.filter (fun y => decide (polyEval p y = gf32Zero)) := by
          rw [hFilt]; exact List.mem_cons_of_mem r hx
        have hxPts : x ∈ pts := (List.mem_filter.mp hxMem).1
        have hxRoot : polyEval p x = gf32Zero := of_decide_eq_true (List.mem_filter.mp hxMem).2
        have hxNe : x ≠ r := fun h => hFiltNodup.1 (h ▸ hx)
        have hxErase : x ∈ pts.erase r := (List.mem_erase_of_ne hxNe).mpr hxPts
        have hxQRoot : polyEval (polyDivLin p r).2 x = gf32Zero := by
          have hSp := polyDivLin_spec p r x
          rw [hxRoot, hRemZero, gf32Zero_add] at hSp
          rcases gf32_no_zero_div (gf32Add x r) (polyEval (polyDivLin p r).2 x) hSp.symm with hxr | hqx
          · exact absurd ((gf32Add_eq_zero_iff x r).mp hxr) hxNe
          · exact hqx
        exact List.mem_filter.mpr ⟨hxErase, decide_eq_true hxQRoot⟩
      have hRsLe : rs.length ≤
          ((pts.erase r).filter (fun y => decide (polyEval (polyDivLin p r).2 y = gf32Zero))).length :=
        nodup_length_le_of_subset hFiltNodup.2 hSub
      simp only [List.length_cons]
      omega

abbrev rsMsg (k : Nat) := { l : List GF32 // l.length = k }

def rsEval {k : Nat} (u : rsMsg k) (x : GF32) : GF32 :=
  polyEval u.val x

theorem polyAdd_length : ∀ (a b : List GF32), (polyAdd a b).length = max a.length b.length
  | [], b => by simp [polyAdd]
  | a :: as, [] => by simp [polyAdd]
  | _ :: as, _ :: bs => by
    simp only [polyAdd, List.length_cons, polyAdd_length as bs]
    omega

theorem polyAdd_nonzero_of_ne : ∀ (a b : List GF32), a.length = b.length → a ≠ b →
    polyNonZero (polyAdd a b)
  | [], [], _, hne => absurd rfl hne
  | _ :: _, [], hlen, _ => by simp at hlen
  | [], _ :: _, hlen, _ => by simp at hlen
  | x :: xs, y :: ys, hlen, hne => by
    by_cases hxy : x = y
    · subst hxy
      have hxs : xs ≠ ys := fun h => hne (by rw [h])
      have hlen' : xs.length = ys.length := by simp at hlen; exact hlen
      rcases polyAdd_nonzero_of_ne xs ys hlen' hxs with ⟨c, hc, hcnz⟩
      exact ⟨c, List.mem_cons_of_mem _ hc, hcnz⟩
    · refine ⟨gf32Add x y, by simp [polyAdd], ?_⟩
      intro hz
      exact hxy ((gf32Add_eq_zero_iff x y).mp hz)

theorem rs_max_agree {k : Nat} (pts : List GF32) (hNodup : pts.Nodup)
    (u v : rsMsg k) (hNe : u ≠ v) :
    (pts.filter (fun x => decide (rsEval u x = rsEval v x))).length < k := by
  let d := polyAdd u.val v.val
  have hLen : d.length ≤ k := by
    have hEq := polyAdd_length u.val v.val
    rw [u.property, v.property] at hEq
    change (polyAdd u.val v.val).length ≤ k
    rw [hEq, Nat.max_self]
    exact Nat.le_refl k
  have hValNe : u.val ≠ v.val := fun h => hNe (Subtype.ext h)
  have hNz : polyNonZero d := polyAdd_nonzero_of_ne u.val v.val (by rw [u.property, v.property]) hValNe
  have hFiltEq :
      pts.filter (fun x => decide (rsEval u x = rsEval v x)) =
      pts.filter (fun x => decide (polyEval d x = gf32Zero)) := by
    congr 1
    funext x
    apply Bool.eq_iff_iff.mpr
    rw [decide_eq_true_eq, decide_eq_true_eq]
    unfold rsEval
    change polyEval u.val x = polyEval v.val x ↔ polyEval (polyAdd u.val v.val) x = gf32Zero
    rw [polyEval_add, gf32Add_eq_zero_iff]
  rw [hFiltEq]
  exact poly_roots_lt_length k d hLen hNz pts hNodup

def rsPts (m : Nat) (hm : m ≤ 32) : List GF32 :=
  (List.finRange m).map (fun i => ⟨i.val, Nat.lt_of_lt_of_le i.isLt hm⟩)

theorem rsPts_nodup (m : Nat) (hm : m ≤ 32) : (rsPts m hm).Nodup := by
  unfold rsPts
  apply nodup_map_inj
  · intro a b hab
    have hv : a.val = b.val := congrArg (fun x : GF32 => x.val) hab
    exact Fin.ext hv
  · exact List.nodup_finRange m

theorem rsPts_length (m : Nat) (hm : m ≤ 32) : (rsPts m hm).length = m := by
  simp [rsPts]

def signedBlockDot (a2 : Int) (s1 s2 : GF32) : Int :=
  if s1 = s2 then a2 else if s1.val % 16 = s2.val % 16 then -a2 else 0

def unsignedBlockDot (a2 : Int) (s1 s2 : GF32) : Int :=
  if s1 = s2 then a2 else 0

def rsDot {k : Nat} (m : Nat) (hm : m ≤ 32) (bdot : GF32 → GF32 → Int) (u v : rsMsg k) : Int :=
  (rsPts m hm).foldl (fun acc x => acc + bdot (rsEval u x) (rsEval v x)) 0

theorem rsDot_self_bound {k : Nat} (m : Nat) (hm : m ≤ 32) (a2 : Int)
    (bdot : GF32 → GF32 → Int) (hSelf : ∀ s, bdot s s = a2) (u : rsMsg k) :
    rsDot m hm bdot u u = (m : Int) * a2 := by
  unfold rsDot
  have hConst : ∀ (xs : List GF32),
      xs.foldl (fun acc x => acc + bdot (rsEval u x) (rsEval u x)) 0 = (xs.length : Int) * a2 := by
    intro xs
    induction xs with
    | nil => simp
    | cons y ys ih =>
      rw [List.foldl_cons, Int.zero_add, hSelf, List.length_cons]
      rw [foldl_add_shift (fun x => bdot (rsEval u x) (rsEval u x)) ys a2]
      rw [ih]
      have hCast : ((ys.length + 1 : Nat) : Int) = (ys.length : Int) + 1 := by omega
      rw [hCast, Int.add_mul, Int.one_mul, Int.add_comm]
  rw [hConst, rsPts_length]

theorem rsDot_cross_bound {k : Nat} (m : Nat) (hm : m ≤ 32) (a2 : Int) (ha2 : 0 ≤ a2)
    (bdot : GF32 → GF32 → Int)
    (hSame : ∀ s, bdot s s = a2)
    (hDiff : ∀ s1 s2, s1 ≠ s2 → bdot s1 s2 ≤ 0)
    (u v : rsMsg k) (hNe : u ≠ v) :
    rsDot m hm bdot u v ≤ ((k - 1 : Nat) : Int) * a2 := by
  unfold rsDot
  have hSumLe : ∀ (xs : List GF32),
      xs.foldl (fun acc x => acc + bdot (rsEval u x) (rsEval v x)) 0 ≤
        ((xs.filter (fun x => decide (rsEval u x = rsEval v x))).length : Int) * a2 := by
    intro xs
    induction xs with
    | nil => simp
    | cons y ys ih =>
      rw [List.foldl_cons, Int.zero_add]
      rw [foldl_add_shift (fun x => bdot (rsEval u x) (rsEval v x)) ys]
      by_cases hEq : rsEval u y = rsEval v y
      · rw [List.filter_cons, decide_eq_true hEq]
        simp only [↓reduceIte, List.length_cons, hEq, hSame]
        have hCast : (((ys.filter (fun x => decide (rsEval u x = rsEval v x))).length + 1 : Nat) : Int) =
            ((ys.filter (fun x => decide (rsEval u x = rsEval v x))).length : Int) + 1 := by omega
        rw [hCast, Int.add_mul, Int.one_mul]
        omega
      · simp only [List.filter_cons, decide_eq_false hEq, Bool.false_eq_true, ↓reduceIte]
        have hNeg : bdot (rsEval u y) (rsEval v y) ≤ 0 := hDiff _ _ hEq
        omega
  have h1 := hSumLe (rsPts m hm)
  have hAgree := rs_max_agree (rsPts m hm) (rsPts_nodup m hm) u v hNe
  have hLeNat : ((rsPts m hm).filter (fun x => decide (rsEval u x = rsEval v x))).length ≤ k - 1 := by
    omega
  have hLeInt : (((rsPts m hm).filter (fun x => decide (rsEval u x = rsEval v x))).length : Int) ≤
      ((k - 1 : Nat) : Int) := Int.ofNat_le.mpr hLeNat
  have hMulLe : (((rsPts m hm).filter (fun x => decide (rsEval u x = rsEval v x))).length : Int) * a2 ≤
      ((k - 1 : Nat) : Int) * a2 := Int.mul_le_mul_of_nonneg_right hLeInt ha2
  exact Int.le_trans h1 hMulLe

def unsignedRS16Dot := rsDot (k := 9) 16 (by decide) (unsignedBlockDot 1)
def signedRS32_17Dot := rsDot (k := 17) 32 (by decide) (signedBlockDot 25)
def signedRS32_23Dot := rsDot (k := 23) 32 (by decide) (signedBlockDot 25)

theorem unsigned_rs_16_9_32_online_exact {V : Type}
    (z : V) (w : List (Op (rsMsg 9) V)) (q : rsMsg 9) :
    onlineQuery (clampedGateHit 16 unsignedRS16Dot) z
      (w.foldl (onlineStep (clampedGateHit 16 unsignedRS16Dot) id) []) q =
    w.foldl specStep (fun _ => z) q := by
  apply online_exec_all_words
  apply separated_clampedGateHit 16 unsignedRS16Dot id (by decide)
  · intro u
    have h := rsDot_self_bound (k := 9) 16 (by decide) 1 (unsignedBlockDot 1)
      (fun s => by simp [unsignedBlockDot]) u
    change 70 * 16 ≤ 100 * rsDot 16 (by decide) (unsignedBlockDot 1) u u
    rw [h]
    decide
  · intro u v hne
    have h := rsDot_cross_bound (k := 9) 16 (by decide) 1 (by decide) (unsignedBlockDot 1)
      (fun s => by simp [unsignedBlockDot]) (fun s1 s2 hn => by simp [unsignedBlockDot, hn]) u v hne
    change 100 * rsDot 16 (by decide) (unsignedBlockDot 1) u v ≤ 55 * 16
    omega

theorem signed_rs_32_17_32_online_exact {V : Type}
    (z : V) (w : List (Op (rsMsg 17) V)) (q : rsMsg 17) :
    onlineQuery (clampedGateHit 1024 signedRS32_17Dot) z
      (w.foldl (onlineStep (clampedGateHit 1024 signedRS32_17Dot) id) []) q =
    w.foldl specStep (fun _ => z) q := by
  apply online_exec_all_words
  apply separated_clampedGateHit 1024 signedRS32_17Dot id (by decide)
  · intro u
    have h := rsDot_self_bound (k := 17) 32 (by decide) 25 (signedBlockDot 25)
      (fun s => by simp [signedBlockDot]) u
    change 70 * 1024 ≤ 100 * rsDot 32 (by decide) (signedBlockDot 25) u u
    rw [h]
    decide
  · intro u v hne
    have h := rsDot_cross_bound (k := 17) 32 (by decide) 25 (by decide) (signedBlockDot 25)
      (fun s => by simp [signedBlockDot])
      (fun s1 s2 hn => by unfold signedBlockDot; simp [hn]; split <;> omega) u v hne
    change 100 * rsDot 32 (by decide) (signedBlockDot 25) u v ≤ 55 * 1024
    omega

theorem signed_rs_32_23_32_online_exact {V : Type}
    (z : V) (w : List (Op (rsMsg 23) V)) (q : rsMsg 23) :
    onlineQuery (clampedGateHit 1024 signedRS32_23Dot) z
      (w.foldl (onlineStep (clampedGateHit 1024 signedRS32_23Dot) id) []) q =
    w.foldl specStep (fun _ => z) q := by
  apply online_exec_all_words
  apply separated_clampedGateHit 1024 signedRS32_23Dot id (by decide)
  · intro u
    have h := rsDot_self_bound (k := 23) 32 (by decide) 25 (signedBlockDot 25)
      (fun s => by simp [signedBlockDot]) u
    change 70 * 1024 ≤ 100 * rsDot 32 (by decide) (signedBlockDot 25) u u
    rw [h]
    decide
  · intro u v hne
    have h := rsDot_cross_bound (k := 23) 32 (by decide) 25 (by decide) (signedBlockDot 25)
      (fun s => by simp [signedBlockDot])
      (fun s1 s2 hn => by unfold signedBlockDot; simp [hn]; split <;> omega) u v hne
    change 100 * rsDot 32 (by decide) (signedBlockDot 25) u v ≤ 55 * 1024
    omega

theorem capacity_unsigned_rs_16_9_32 : 32 ^ 9 = 35184372088832 := by decide
theorem capacity_signed_rs_32_17_32 : 32 ^ 17 = 38685626227668133590597632 := by decide
theorem capacity_signed_rs_32_23_32 : 32 ^ 23 = 41538374868278621028243970633760768 := by decide
theorem signed_rs_32_24_32_exceeds_threshold : ¬ (100 * (23 * 25) ≤ 55 * 1024) := by decide

end GF32ReedSolomon

section ExponentialScalingAllDims

def allWords : (n : Nat) → List (List Bool)
  | 0 => [[]]
  | n + 1 => (allWords n).map (false :: ·) ++ (allWords n).map (true :: ·)

theorem allWords_length (n : Nat) : (allWords n).length = 2 ^ n := by
  induction n with
  | zero => rfl
  | succ n ih =>
    simp only [allWords, List.length_append, List.length_map, ih, Nat.pow_succ]
    omega

theorem allWords_mem_length (n : Nat) : ∀ w ∈ allWords n, w.length = n := by
  induction n with
  | zero =>
    intro w hw
    simp [allWords] at hw
    rw [hw]; rfl
  | succ n ih =>
    intro w hw
    simp only [allWords, List.mem_append, List.mem_map] at hw
    rcases hw with ⟨u, hu, rfl⟩ | ⟨u, hu, rfl⟩
    · simp [ih u hu]
    · simp [ih u hu]

def hammingDist : List Bool → List Bool → Nat
  | [], _ => 0
  | _, [] => 0
  | a :: as, b :: bs => (if a == b then 0 else 1) + hammingDist as bs

def bitVecDot : List Bool → List Bool → Int
  | [], _ => 0
  | _, [] => 0
  | a :: as, b :: bs => (if a == b then (1 : Int) else -1) + bitVecDot as bs

theorem bitVecDot_self (u : List Bool) : bitVecDot u u = (u.length : Int) := by
  induction u with
  | nil => rfl
  | cons b bs ih =>
    simp only [bitVecDot, beq_self_eq_true, ↓reduceIte, ih, List.length_cons]
    omega

theorem bitVecDot_eq_len_sub_two_dist (u v : List Bool) (hLen : u.length = v.length) :
    bitVecDot u v = (u.length : Int) - 2 * (hammingDist u v : Int) := by
  induction u generalizing v with
  | nil =>
    cases v with
    | nil => rfl
    | cons _ _ => simp at hLen
  | cons a as ih =>
    cases v with
    | nil => simp at hLen
    | cons b bs =>
      simp only [List.length_cons] at hLen
      have hRec := ih bs (by omega)
      simp only [bitVecDot, hammingDist, List.length_cons]
      by_cases hab : (a == b) = true
      · simp only [hab, ↓reduceIte]
        omega
      · have hf : (a == b) = false := Bool.eq_false_iff.mpr hab
        simp only [hf, Bool.false_eq_true, ↓reduceIte]
        omega

def ballWords (n r : Nat) (c : List Bool) : List (List Bool) :=
  (allWords n).filter (fun w => decide (hammingDist c w ≤ r))

def weightWords : (n r : Nat) → Nat
  | 0, _ => 1
  | _ + 1, 0 => 1
  | n + 1, r + 1 => weightWords n (r + 1) + weightWords n r

theorem ballWords_length_eq (n r : Nat) :
    ∀ c : List Bool, c.length = n → (ballWords n r c).length = weightWords n r := by
  induction n generalizing r with
  | zero =>
    intro c hc
    have hnil : c = [] := List.eq_nil_of_length_eq_zero hc
    subst hnil
    simp [ballWords, allWords, hammingDist, weightWords]
  | succ n ih =>
    intro c hc
    cases c with
    | nil => simp at hc
    | cons b cs =>
      simp only [List.length_cons] at hc
      have hcs : cs.length = n := by omega
      unfold ballWords allWords
      rw [List.filter_append]
      simp only [List.length_append, List.filter_map, List.length_map]
      cases r with
      | zero =>
        cases b
        · have h0 := ih 0 cs hcs
          unfold ballWords at h0
          have h1 : (List.filter (fun x => decide (1 + hammingDist cs x ≤ 0)) (allWords n)).length = 0 := by
            have hEmpty : List.filter (fun x => decide (1 + hammingDist cs x ≤ 0)) (allWords n) = [] := by
              apply List.filter_eq_nil_iff.mpr
              intro x _
              simp
            rw [hEmpty]; rfl
          have hF0 : (fun x => decide (hammingDist (false :: cs) (false :: x) ≤ 0)) =
              (fun x => decide (hammingDist cs x ≤ 0)) := by
            funext x; simp [hammingDist]
          have hF1 : (fun x => decide (hammingDist (false :: cs) (true :: x) ≤ 0)) =
              (fun x => decide (1 + hammingDist cs x ≤ 0)) := by
            funext x; simp [hammingDist]
          simp only [Function.comp_def, hF0, hF1, h0, h1, Nat.add_zero, weightWords]
          cases n <;> rfl
        · have h0 : (List.filter (fun x => decide (1 + hammingDist cs x ≤ 0)) (allWords n)).length = 0 := by
            have hEmpty : List.filter (fun x => decide (1 + hammingDist cs x ≤ 0)) (allWords n) = [] := by
              apply List.filter_eq_nil_iff.mpr
              intro x _
              simp
            rw [hEmpty]; rfl
          have h1 := ih 0 cs hcs
          unfold ballWords at h1
          have hF0 : (fun x => decide (hammingDist (true :: cs) (false :: x) ≤ 0)) =
              (fun x => decide (1 + hammingDist cs x ≤ 0)) := by
            funext x; simp [hammingDist]
          have hF1 : (fun x => decide (hammingDist (true :: cs) (true :: x) ≤ 0)) =
              (fun x => decide (hammingDist cs x ≤ 0)) := by
            funext x; simp [hammingDist]
          simp only [Function.comp_def, hF0, hF1, h0, h1, Nat.zero_add, weightWords]
          cases n <;> rfl
      | succ r =>
        cases b
        · have h0 := ih (r + 1) cs hcs
          have h1 := ih r cs hcs
          unfold ballWords at h0 h1
          have hF0 : (fun x => decide (hammingDist (false :: cs) (false :: x) ≤ r + 1)) =
              (fun x => decide (hammingDist cs x ≤ r + 1)) := by
            funext x; simp [hammingDist]
          have hF1 : (fun x => decide (hammingDist (false :: cs) (true :: x) ≤ r + 1)) =
              (fun x => decide (hammingDist cs x ≤ r)) := by
            funext x; apply Bool.eq_iff_iff.mpr; simp [hammingDist]; omega
          simp only [Function.comp_def, hF0, hF1, h0, h1, weightWords]
        · have h0 := ih r cs hcs
          have h1 := ih (r + 1) cs hcs
          unfold ballWords at h0 h1
          have hF0 : (fun x => decide (hammingDist (true :: cs) (false :: x) ≤ r + 1)) =
              (fun x => decide (hammingDist cs x ≤ r)) := by
            funext x; apply Bool.eq_iff_iff.mpr; simp [hammingDist]; omega
          have hF1 : (fun x => decide (hammingDist (true :: cs) (true :: x) ≤ r + 1)) =
              (fun x => decide (hammingDist cs x ≤ r + 1)) := by
            funext x; simp [hammingDist]
          simp only [Function.comp_def, hF0, hF1, h0, h1, weightWords, Nat.add_comm]

theorem weightWords_binomial_bound (n r : Nat) :
    3 ^ (n - r) * weightWords n r ≤ 4 ^ n := by
  induction n generalizing r with
  | zero => simp [weightWords]
  | succ n ih =>
    cases r with
    | zero =>
      simp only [weightWords, Nat.sub_zero, Nat.mul_one]
      exact Nat.pow_le_pow_left (by decide) (n + 1)
    | succ r =>
      by_cases hle : r + 1 ≤ n + 1
      · simp only [weightWords, Nat.succ_sub_succ_eq_sub, Nat.mul_add]
        have h1 : 3 ^ (n - r) * weightWords n r ≤ 4 ^ n := ih r
        have h2 : 3 ^ (n - (r + 1)) * weightWords n (r + 1) ≤ 4 ^ n := ih (r + 1)
        by_cases hlt : r + 1 ≤ n
        · have hPow : 3 ^ (n - r) = 3 * 3 ^ (n - (r + 1)) := by
            have hSub : n - r = (n - (r + 1)) + 1 := by omega
            rw [hSub, Nat.pow_succ, Nat.mul_comm]
          have hA : 3 ^ (n - r) * weightWords n (r + 1) ≤ 3 * 4 ^ n := by
            rw [hPow, Nat.mul_assoc]
            exact Nat.mul_le_mul_left 3 h2
          have h4 : 4 ^ (n + 1) = 3 * 4 ^ n + 4 ^ n := by
            rw [Nat.pow_succ]; omega
          omega
        · have heq : r = n := by omega
          subst heq
          have hW : weightWords r (r + 1) ≤ 2 ^ r := by
            have hBall := ballWords_length_eq r (r + 1) (List.replicate r false) (by simp)
            rw [← hBall]
            have hFL := List.length_filter_le (fun w => decide (hammingDist (List.replicate r false) w ≤ r + 1)) (allWords r)
            rw [allWords_length] at hFL
            exact hFL
          have h2le4 : 2 ^ r ≤ 4 ^ r := Nat.pow_le_pow_left (by decide) r
          have hW1 : weightWords r r ≤ 4 ^ r := by
            have h0 := ih r
            simp only [Nat.sub_self, Nat.pow_zero, Nat.one_mul] at h0
            exact h0
          have hSub0 : r - r = 0 := Nat.sub_self r
          rw [hSub0, Nat.pow_zero, Nat.one_mul]
          have h4succ : 4 ^ (r + 1) = 4 ^ r * 4 := Nat.pow_succ 4 r
          omega
      · have hSub : n + 1 - (r + 1) = 0 := by omega
        rw [hSub, Nat.pow_zero, Nat.one_mul]
        have hBall := ballWords_length_eq (n + 1) (r + 1) (List.replicate (n + 1) false) (by simp)
        rw [← hBall]
        exact Nat.le_trans (List.length_filter_le _ _)
          (by rw [allWords_length]; exact Nat.pow_le_pow_left (by decide) (n + 1))

def greedyPack (r : Nat) : List (List Bool) → List (List Bool) → List (List Bool)
  | [], acc => acc
  | w :: rest, acc =>
      if acc.all (fun c => decide (r < hammingDist c w)) then
        greedyPack r rest (w :: acc)
      else
        greedyPack r rest acc

theorem hammingDist_symm : ∀ u v : List Bool, hammingDist u v = hammingDist v u
  | [], [] => rfl
  | [], _ :: _ => rfl
  | _ :: _, [] => rfl
  | a :: as, b :: bs => by
    simp only [hammingDist, hammingDist_symm as bs]
    cases a <;> cases b <;> rfl

theorem hammingDist_self (u : List Bool) : hammingDist u u = 0 := by
  induction u with
  | nil => rfl
  | cons b bs ih => simp [hammingDist, ih]

theorem greedyPack_subset (r : Nat) (ws acc : List (List Bool)) :
    ∀ c ∈ acc, c ∈ greedyPack r ws acc := by
  induction ws generalizing acc with
  | nil => intro c hc; exact hc
  | cons w rest ih =>
    intro c hc
    unfold greedyPack
    split
    · exact ih (w :: acc) c (List.mem_cons_of_mem w hc)
    · exact ih acc c hc

theorem greedyPack_from_pool (r : Nat) (pool ws acc : List (List Bool))
    (hWs : ∀ w ∈ ws, w ∈ pool) (hAcc : ∀ c ∈ acc, c ∈ pool) :
    ∀ c ∈ greedyPack r ws acc, c ∈ pool := by
  induction ws generalizing acc with
  | nil => exact hAcc
  | cons w rest ih =>
    unfold greedyPack
    have hRestWs : ∀ x ∈ rest, x ∈ pool := fun x hx => hWs x (by simp [hx])
    have hwPool : w ∈ pool := hWs w (by simp)
    by_cases hAll : acc.all (fun c => decide (r < hammingDist c w)) = true
    · simp only [hAll, ↓reduceIte]
      apply ih (w :: acc) hRestWs
      intro c hc
      rw [List.mem_cons] at hc
      rcases hc with rfl | hc'
      · exact hwPool
      · exact hAcc c hc'
    · have hf : acc.all (fun c => decide (r < hammingDist c w)) = false :=
        Bool.eq_false_iff.mpr hAll
      simp only [hf, Bool.false_eq_true, ↓reduceIte]
      exact ih acc hRestWs hAcc

theorem greedyPack_pairwise (r : Nat) (ws acc : List (List Bool))
    (hAcc : acc.Pairwise (fun u v => r < hammingDist u v)) :
    (greedyPack r ws acc).Pairwise (fun u v => r < hammingDist u v) := by
  induction ws generalizing acc with
  | nil => exact hAcc
  | cons w rest ih =>
    unfold greedyPack
    by_cases hAll : acc.all (fun c => decide (r < hammingDist c w)) = true
    · simp only [hAll, ↓reduceIte]
      apply ih
      rw [List.pairwise_cons]
      refine ⟨?_, hAcc⟩
      intro c hc
      rw [hammingDist_symm]
      exact of_decide_eq_true (List.all_eq_true.mp hAll c hc)
    · have hf : acc.all (fun c => decide (r < hammingDist c w)) = false :=
        Bool.eq_false_iff.mpr hAll
      simp only [hf, Bool.false_eq_true, ↓reduceIte]
      exact ih acc hAcc

theorem greedyPack_covers (r : Nat) (ws acc : List (List Bool)) :
    ∀ w ∈ ws, ∃ c ∈ greedyPack r ws acc, hammingDist c w ≤ r := by
  induction ws generalizing acc with
  | nil => intro _ h; simp at h
  | cons w rest ih =>
    intro x hx
    simp only [List.mem_cons] at hx
    unfold greedyPack
    by_cases hAll : acc.all (fun c => decide (r < hammingDist c w)) = true
    · simp only [hAll, ↓reduceIte]
      rcases hx with hEq | hx'
      · subst hEq
        refine ⟨x, greedyPack_subset r rest (x :: acc) x (by simp), ?_⟩
        rw [hammingDist_self]; exact Nat.zero_le r
      · exact ih (w :: acc) x hx'
    · have hf : acc.all (fun c => decide (r < hammingDist c w)) = false :=
        Bool.eq_false_iff.mpr hAll
      simp only [hf, Bool.false_eq_true, ↓reduceIte]
      rcases hx with rfl | hx'
      · have hNotAll : ∃ c ∈ acc, ¬ (r < hammingDist c x) :=
          Classical.byContradiction fun hNone => by
            apply hAll
            apply List.all_eq_true.mpr
            intro c hc
            exact Classical.byContradiction fun hF =>
              hNone ⟨c, hc, fun hGt => hF (decide_eq_true hGt)⟩
        rcases hNotAll with ⟨c, hc, hLe⟩
        exact ⟨c, greedyPack_subset r rest acc c hc, by omega⟩
      · exact ih acc x hx'

theorem allWords_nodup (n : Nat) : (allWords n).Nodup := by
  induction n with
  | zero => simp [allWords]
  | succ n ih =>
    simp only [allWords, List.nodup_append]
    refine ⟨?_, ?_, ?_⟩
    · exact nodup_map_inj (fun _ _ h => (List.cons.inj h).2) ih
    · exact nodup_map_inj (fun _ _ h => (List.cons.inj h).2) ih
    · intro x hx y hy
      rw [List.mem_map] at hx hy
      rcases hx with ⟨u, _, rfl⟩
      rcases hy with ⟨v, _, rfl⟩
      simp

theorem covering_card_bound (n r : Nat) (C : List (List Bool))
    (hLenC : ∀ c ∈ C, c.length = n)
    (hCov : ∀ w ∈ allWords n, ∃ c ∈ C, hammingDist c w ≤ r) :
    2 ^ n ≤ C.length * weightWords n r := by
  let unionList := C.flatMap (ballWords n r)
  have hSub : ∀ w ∈ allWords n, w ∈ unionList := by
    intro w hw
    rcases hCov w hw with ⟨c, hc, hdist⟩
    rw [List.mem_flatMap]
    exact ⟨c, hc, List.mem_filter.mpr ⟨hw, decide_eq_true hdist⟩⟩
  have hLe1 : (allWords n).length ≤ unionList.length :=
    nodup_length_le_of_subset (allWords_nodup n) hSub
  have hUnionLen : unionList.length = C.length * weightWords n r := by
    change (C.flatMap (ballWords n r)).length = C.length * weightWords n r
    clear hSub hLe1 hCov
    induction C with
    | nil => simp
    | cons c cs ih =>
      simp only [List.flatMap_cons, List.length_append, List.length_cons]
      rw [ballWords_length_eq n r c (hLenC c (by simp)), ih (fun x hx => hLenC x (by simp [hx]))]
      rw [Nat.add_mul, Nat.one_mul, Nat.add_comm]
  rw [allWords_length, hUnionLen] at hLe1
  exact hLe1

theorem exponential_capacity_all_dims (m : Nat) (hm : 0 < m) :
    ∃ C : List (List Bool),
      (∀ u ∈ C, u.length = 4 * m) ∧
      C.Nodup ∧
      (∀ u ∈ C, 70 * (4 * m : Int) ≤ 100 * bitVecDot u u) ∧
      (∀ u ∈ C, ∀ v ∈ C, u ≠ v → 100 * bitVecDot u v ≤ 55 * (4 * m : Int)) ∧
      27 ^ m ≤ 16 ^ m * C.length := by
  let n := 4 * m
  let C := greedyPack m (allWords n) []
  have hPool : ∀ c ∈ C, c ∈ allWords n :=
    greedyPack_from_pool m (allWords n) (allWords n) [] (fun _ h => h) (fun _ h => by simp at h)
  have hLenC : ∀ c ∈ C, c.length = n := fun c hc => allWords_mem_length n c (hPool c hc)
  have hPair : C.Pairwise (fun u v => m < hammingDist u v) :=
    greedyPack_pairwise m (allWords n) [] List.Pairwise.nil
  have hNodup : C.Nodup := by
    apply List.Pairwise.imp _ hPair
    intro u v hgt heq
    subst heq
    rw [hammingDist_self] at hgt
    omega
  have hDist : ∀ u ∈ C, ∀ v ∈ C, u ≠ v → m < hammingDist u v := by
    have hAux : ∀ (L : List (List Bool)), L.Pairwise (fun u v => m < hammingDist u v) →
        ∀ u ∈ L, ∀ v ∈ L, u ≠ v → m < hammingDist u v := by
      intro L
      induction L with
      | nil => intro _ _ h; simp at h
      | cons x xs ih =>
        intro hp
        rw [List.pairwise_cons] at hp
        intro u hu v hv hne
        simp only [List.mem_cons] at hu hv
        rcases hu with rfl | hu' <;> rcases hv with rfl | hv'
        · exact absurd rfl hne
        · exact hp.1 v hv'
        · rw [hammingDist_symm]; exact hp.1 u hu'
        · exact ih hp.2 u hu' v hv' hne
    exact hAux C hPair
  have hCov := greedyPack_covers m (allWords n) []
  have hCard : 2 ^ n ≤ C.length * weightWords n m :=
    covering_card_bound n m C hLenC hCov
  have hBin := weightWords_binomial_bound n m
  have hSub : n - m = 3 * m := by omega
  rw [hSub] at hBin
  have hExp : 27 ^ m ≤ 16 ^ m * C.length := by
    have h1 : 3 ^ (3 * m) * 2 ^ (4 * m) ≤ 3 ^ (3 * m) * (C.length * weightWords n m) :=
      Nat.mul_le_mul_left (3 ^ (3 * m)) hCard
    have h2 : 3 ^ (3 * m) * (C.length * weightWords n m) =
        C.length * (3 ^ (3 * m) * weightWords n m) := by
      rw [← Nat.mul_assoc, Nat.mul_comm (3 ^ (3 * m)) C.length, Nat.mul_assoc]
    have h3 : C.length * (3 ^ (3 * m) * weightWords n m) ≤ C.length * 4 ^ (4 * m) :=
      Nat.mul_le_mul_left C.length hBin
    have h4 : 3 ^ (3 * m) * 2 ^ (4 * m) ≤ C.length * 4 ^ (4 * m) :=
      Nat.le_trans h1 (h2 ▸ h3)
    have h3m : 3 ^ (3 * m) = 27 ^ m := Nat.pow_mul 3 3 m
    have h2m : 2 ^ (4 * m) = 16 ^ m := Nat.pow_mul 2 4 m
    have h4m : 4 ^ (4 * m) = 16 ^ m * 16 ^ m := by
      have hA : 4 ^ (4 * m) = (4 ^ 4) ^ m := Nat.pow_mul 4 4 m
      rw [hA]
      have hB : (256 : Nat) = 16 * 16 := rfl
      change (256 : Nat) ^ m = 16 ^ m * 16 ^ m
      rw [hB, Nat.mul_pow]
    rw [h3m, h2m, h4m] at h4
    have hPos : 0 < 16 ^ m := Nat.pow_pos (by decide)
    have hRearr : 27 ^ m * 16 ^ m ≤ (16 ^ m * C.length) * 16 ^ m := by
      have hEq : C.length * (16 ^ m * 16 ^ m) = (16 ^ m * C.length) * 16 ^ m := by
        rw [← Nat.mul_assoc, Nat.mul_comm C.length (16 ^ m)]
      omega
    exact Nat.le_of_mul_le_mul_right hRearr hPos
  refine ⟨C, hLenC, hNodup, ?_, ?_, hExp⟩
  · intro u hu
    rw [bitVecDot_self, hLenC u hu]
    omega
  · intro u hu v hv hne
    have hduv := hDist u hu v hv hne
    have hlenEq : u.length = v.length := by rw [hLenC u hu, hLenC v hv]
    rw [bitVecDot_eq_len_sub_two_dist u v hlenEq, hLenC u hu]
    omega

end ExponentialScalingAllDims

section RankinNegativeCoherenceBound

def vecDot {d : Nat} (u v : Fin d → Int) : Int :=
  (List.finRange d).foldl (fun acc i => acc + u i * v i) 0

def sumVecs {d : Nat} (us : List (Fin d → Int)) (i : Fin d) : Int :=
  us.foldl (fun acc u => acc + u i) 0

theorem foldl_nonneg {α : Type} (f : α → Int) (xs : List α) (h : ∀ x ∈ xs, 0 ≤ f x) :
    0 ≤ xs.foldl (fun acc x => acc + f x) 0 := by
  induction xs with
  | nil => exact Int.le_refl 0
  | cons y ys ih =>
    simp only [List.foldl_cons, Int.zero_add]
    rw [foldl_add_shift f ys (f y)]
    have hy := h y (by simp)
    have hys := ih (fun x hx => h x (by simp [hx]))
    omega

theorem int_mul_self_nonneg (x : Int) : 0 ≤ x * x := by
  cases Int.le_total 0 x with
  | inl h => exact Int.mul_nonneg h h
  | inr h => exact Int.mul_nonneg_of_nonpos_of_nonpos h h

theorem sum_sq_nonneg {d : Nat} (us : List (Fin d → Int)) :
    0 ≤ vecDot (sumVecs us) (sumVecs us) := by
  unfold vecDot
  apply foldl_nonneg
  intro i _
  exact int_mul_self_nonneg (sumVecs us i)

theorem vecDot_add_left {d : Nat} (u1 u2 v : Fin d → Int) :
    vecDot (fun i => u1 i + u2 i) v = vecDot u1 v + vecDot u2 v := by
  unfold vecDot
  generalize List.finRange d = xs
  induction xs with
  | nil => simp
  | cons i is ih =>
    simp only [List.foldl_cons, Int.zero_add]
    rw [foldl_add_shift (fun j => (u1 j + u2 j) * v j) is,
        foldl_add_shift (fun j => u1 j * v j) is,
        foldl_add_shift (fun j => u2 j * v j) is, ih, Int.add_mul]
    omega

theorem vecDot_add_right {d : Nat} (u v1 v2 : Fin d → Int) :
    vecDot u (fun i => v1 i + v2 i) = vecDot u v1 + vecDot u v2 := by
  unfold vecDot
  generalize List.finRange d = xs
  induction xs with
  | nil => simp
  | cons i is ih =>
    simp only [List.foldl_cons, Int.zero_add]
    rw [foldl_add_shift (fun j => u j * (v1 j + v2 j)) is,
        foldl_add_shift (fun j => u j * v1 j) is,
        foldl_add_shift (fun j => u j * v2 j) is, ih, Int.mul_add]
    omega

theorem vecDot_zero_left {d : Nat} (v : Fin d → Int) :
    vecDot (fun _ => 0) v = 0 := by
  unfold vecDot
  generalize List.finRange d = xs
  induction xs with
  | nil => rfl
  | cons i is ih =>
    rw [List.foldl_cons, Int.zero_mul, Int.zero_add]
    exact ih

theorem vecDot_comm {d : Nat} (u v : Fin d → Int) : vecDot u v = vecDot v u := by
  unfold vecDot
  generalize List.finRange d = xs
  induction xs with
  | nil => rfl
  | cons i is ih =>
    simp only [List.foldl_cons, Int.zero_add]
    rw [foldl_add_shift (fun j => u j * v j) is,
        foldl_add_shift (fun j => v j * u j) is, ih, Int.mul_comm]

theorem sumVecs_cons {d : Nat} (u : Fin d → Int) (us : List (Fin d → Int)) :
    sumVecs (u :: us) = fun i => u i + sumVecs us i := by
  funext i
  unfold sumVecs
  simp only [List.foldl_cons, Int.zero_add]
  exact foldl_add_shift (fun v => v i) us (u i)

theorem vecDot_sumVecs_right {d : Nat} (u : Fin d → Int) (us : List (Fin d → Int)) :
    vecDot u (sumVecs us) = us.foldl (fun acc v => acc + vecDot u v) 0 := by
  induction us with
  | nil =>
    rw [vecDot_comm]
    exact vecDot_zero_left u
  | cons v vs ih =>
    rw [sumVecs_cons, vecDot_add_right, ih]
    rw [List.foldl_cons, Int.zero_add]
    rw [foldl_add_shift (fun w => vecDot u w) vs (vecDot u v)]

theorem foldl_le_const {α : Type} (f : α → Int) (c : Int) (xs : List α)
    (h : ∀ x ∈ xs, f x ≤ c) :
    xs.foldl (fun acc x => acc + f x) 0 ≤ (xs.length : Int) * c := by
  induction xs with
  | nil => simp
  | cons y ys ih =>
    simp only [List.foldl_cons, Int.zero_add, List.length_cons]
    rw [foldl_add_shift f ys]
    have hy := h y (by simp)
    have hys := ih (fun x hx => h x (by simp [hx]))
    have hCast : ((ys.length + 1 : Nat) : Int) = (ys.length : Int) + 1 := by omega
    rw [hCast, Int.add_mul, Int.one_mul]
    omega

theorem rankin_gram_upper {d : Nat} (S eps : Int) (us : List (Fin d → Int))
    (hSelf : ∀ u ∈ us, vecDot u u = S)
    (hPair : us.Pairwise (fun u v => vecDot u v ≤ -eps)) :
    vecDot (sumVecs us) (sumVecs us) ≤
      (us.length : Int) * S - (us.length : Int) * ((us.length : Int) - 1) * eps := by
  induction us with
  | nil =>
    have hz : sumVecs ([] : List (Fin d → Int)) = fun _ => 0 := rfl
    rw [hz, vecDot_zero_left]
    simp
  | cons u vs ih =>
    rw [List.pairwise_cons] at hPair
    have hRec := ih (fun v hv => hSelf v (by simp [hv])) hPair.2
    rw [sumVecs_cons, vecDot_add_left, vecDot_add_right, vecDot_add_right]
    rw [vecDot_comm (sumVecs vs) u, vecDot_sumVecs_right]
    have hUself : vecDot u u = S := hSelf u (by simp)
    have hCross : vs.foldl (fun acc v => acc + vecDot u v) 0 ≤ (vs.length : Int) * (-eps) :=
      foldl_le_const (fun v => vecDot u v) (-eps) vs hPair.1
    rw [hUself]
    simp only [List.length_cons]
    have hCast : ((vs.length + 1 : Nat) : Int) = (vs.length : Int) + 1 := by omega
    rw [hCast]
    have hAlg :
        ((vs.length : Int) + 1) * S - ((vs.length : Int) + 1) * (((vs.length : Int) + 1) - 1) * eps =
        S + 2 * ((vs.length : Int) * (-eps)) +
          ((vs.length : Int) * S - (vs.length : Int) * ((vs.length : Int) - 1) * eps) := by
      have h1 : ((vs.length : Int) + 1) - 1 = (vs.length : Int) := by omega
      rw [h1]
      have h2 : ((vs.length : Int) + 1) * S = (vs.length : Int) * S + S := by
        rw [Int.add_mul, Int.one_mul]
      have h3 : ((vs.length : Int) + 1) * (vs.length : Int) * eps =
          (vs.length : Int) * ((vs.length : Int) - 1) * eps + 2 * ((vs.length : Int) * eps) := by
        have hSub : (vs.length : Int) + 1 = ((vs.length : Int) - 1) + 2 := by omega
        rw [hSub, Int.add_mul, Int.add_mul, Int.mul_comm ((vs.length : Int) - 1) (vs.length : Int)]
        rw [Int.mul_assoc 2]
      have h4 : (vs.length : Int) * (-eps) = -((vs.length : Int) * eps) := Int.mul_neg _ _
      rw [h2, h3, h4]
      omega
    rw [hAlg]
    omega

theorem rankin_obtuse_upper_bound {d : Nat} (S eps : Int) (us : List (Fin d → Int))
    (hPos : 0 < us.length)
    (hSelf : ∀ u ∈ us, vecDot u u = S)
    (hPair : us.Pairwise (fun u v => vecDot u v ≤ -eps)) :
    ((us.length : Int) - 1) * eps ≤ S := by
  have h1 := sum_sq_nonneg us
  have h2 := rankin_gram_upper S eps us hSelf hPair
  have h3 : (us.length : Int) * (((us.length : Int) - 1) * eps) ≤ (us.length : Int) * S := by
    have : (us.length : Int) * ((us.length : Int) - 1) * eps =
        (us.length : Int) * (((us.length : Int) - 1) * eps) := Int.mul_assoc _ _ _
    omega
  have hNPos : (0 : Int) < (us.length : Int) := by omega
  exact Int.le_of_mul_le_mul_left h3 hNPos

end RankinNegativeCoherenceBound

#print axioms separated_clampedGateHit
#print axioms separated_zero_fractional_support
#print axioms online_exec_all_words
#print axioms online_memory_bounded_by_live_universe
#print axioms onlineSwap_length
#print axioms unsigned_rs_16_9_32_online_exact
#print axioms signed_rs_32_17_32_online_exact
#print axioms signed_rs_32_23_32_online_exact
#print axioms capacity_unsigned_rs_16_9_32
#print axioms capacity_signed_rs_32_17_32
#print axioms capacity_signed_rs_32_23_32
#print axioms signed_rs_32_24_32_exceeds_threshold
#print axioms exponential_capacity_all_dims
#print axioms rankin_obtuse_upper_bound

end Paper2CapacityAndOnline
