import Std
namespace Cut

-- c indexes behavior profiles and w ranges over suffixes still allowed.
-- The decoder returns the profile within radius, or refusal if none.
theorem exact_stop {C W : Type} (e : C → Nat) (extra : C → W → Nat) (t r : Nat)
    (bound : ∀ c w, extra c w ≤ r)
    (best : ∀ c, ∃ w, extra c w = 0)
    (worst : ∀ c, ∃ w, extra c w = r)
    (unique : ∀ a b w, e a + extra a w ≤ t → e b + extra b w ≤ t → a = b) :
    (∀ a x y, e a + extra a x ≤ t → e a + extra a y ≤ t) ↔
      (∀ a, t < e a) ∨ ∃ a, e a + r ≤ t := by
  constructor
  · intro stable
    by_cases h : ∀ a, t < e a
    · exact Or.inl h
    · apply Or.inr
      have ex : ∃ a, ¬ t < e a := Classical.byContradiction fun n =>
        h (fun a => Classical.byContradiction fun m => n ⟨a,m⟩)
      obtain ⟨a,ha⟩ := ex
      obtain ⟨x,hx⟩ := best a
      obtain ⟨y,hy⟩ := worst a
      exact ⟨a, by rw [← hy]; exact stable a x y (by omega)⟩
  · rintro (fail | ⟨b,hb⟩) a x y hx
    · have := fail a
      omega
    · have bx := bound b x
      have eq := unique a b x hx (by omega)
      subst a
      have := bound b y
      omega

-- The parity conditions for the three product differences force an odd extra point.
theorem parity (t a b c d : Nat)
    (u0 : 2*t+1 ≤ a+b) (u1 : 2*t+1 ≤ c+d)
    (v0 : 2*t+1 ≤ a+c) (v1 : 2*t+1 ≤ b+d)
    (s0 : 2*t+1 ≤ a+d) (s1 : 2*t+1 ≤ b+c) :
    4*t+3 ≤ a+b+c+d := by omega

-- Pairwise distances at the first two base lengths and on the period are finite inputs.
theorem periodic (t : Nat) (pos : 1 ≤ t) (h7 h8 h11 : Nat)
    (seven : 3 ≤ h7) (eight : 4 ≤ h8) (eleven : 5 ≤ h11) :
    (∃ j : Nat, 4*t+3 = 8*j+7 ∧ 2*t+1 ≤ j*h8+h7) ∨
    (∃ j : Nat, 4*t+3 = 8*j+11 ∧ 2*t+1 ≤ j*h8+h11) := by
  by_cases odd : t%2 = 1
  · have := Nat.mul_le_mul_left (t/2) eight
    exact Or.inl ⟨t/2, by omega, by omega⟩
  · have := Nat.mul_le_mul_left ((t-2)/2) eight
    exact Or.inr ⟨(t-2)/2, by omega, by omega⟩

#print axioms exact_stop
#print axioms parity
#print axioms periodic
end Cut
