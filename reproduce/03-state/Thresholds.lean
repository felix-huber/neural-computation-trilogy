import Std
set_option autoImplicit false
namespace Thresholds

-- xs lists positions in increasing order of threshold. With the reset removed,
-- the observed weight is one plus the number of skipped ranks for |D| < |xs|.
def skipped : List Nat → List Nat → Nat
  | [], _ => 0
  | x :: xs, d => if x ∈ d then (skipped xs d).succ else 0

def same (k : Nat) (xs ys : List Nat) : Prop :=
  ∀ d : List Nat, d.length ≤ k → skipped xs d = skipped ys d

private theorem erase {x : Nat} {xs : List Nat} (h : x ∉ xs) (d : List Nat) :
    skipped xs (d.erase x) = skipped xs d := by
  induction xs with
  | nil => rfl
  | cons y ys ih =>
    simp only [List.mem_cons, not_or] at h
    simp only [skipped, List.mem_erase_of_ne (Ne.symm h.1), ih h.2]

-- Repeated positions in a deletion list are allowed. Removing one occurrence
-- of x is enough to decrease the budget once position x has been handled.
theorem records {xs ys : List Nat} (k : Nat) (hx : xs.Nodup) (hy : ys.Nodup) :
    same k xs ys ↔ xs.take k = ys.take k := by
  induction k generalizing xs ys with
  | zero =>
    simp only [List.take_zero, iff_true]
    intro d bound
    have e : d = [] := List.eq_nil_of_length_eq_zero (by omega)
    subst d
    cases xs <;> cases ys <;> simp [skipped]
  | succ k ih =>
    cases xs with
    | nil =>
      cases ys with
      | nil => simp [same]
      | cons y ys =>
        constructor
        · intro h
          have t := h [y] (by simp)
          simp [skipped] at t
        · simp
    | cons x xs =>
      cases ys with
      | nil =>
        constructor
        · intro h
          have t := h [x] (by simp)
          simp [skipped] at t
        · simp
      | cons y ys =>
        rw [List.nodup_cons] at hx hy
        simp only [List.take_succ_cons, List.cons.injEq]
        constructor
        · intro h
          have hxy : x = y := by
            apply Classical.byContradiction
            intro ne
            have t := h [x] (by simp)
            simp [skipped, Ne.symm ne] at t
          subst y
          refine ⟨rfl, (ih hx.2 hy.2).mp ?_⟩
          intro d bound
          have t := h (x :: d) (by simp [bound])
          simp only [skipped, List.mem_cons, true_or, ite_true, Nat.succ.injEq] at t
          rw [← erase hx.1 (x :: d), ← erase hy.1 (x :: d), List.erase_cons_head] at t
          exact t
        · rintro ⟨rfl, he⟩ d bound
          by_cases h : x ∈ d
          · have len := List.length_erase_of_mem h
            have t := (ih hx.2 hy.2).mpr he (d.erase x) (by omega)
            rw [erase hx.1, erase hy.1] at t
            simp only [skipped, h, t]
          · simp [skipped, h]

#print axioms records
end Thresholds
