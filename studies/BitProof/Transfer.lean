import Std
namespace Transfer

-- Arithmetic characterization of the two-versus-two split for odd p.
-- The equivalence with the four underlying symbols is derived in the note.
def splits (p a b u v : Nat) : Prop :=
  (u%2=1 ∨ v%2=1) ∧ p ∣ u*v + (a*v+b*u)
def squareCancels (p : Nat) : Prop := ∀ x : Nat, p ∣ x*x → p ∣ x

theorem certify (p u v : Nat) (odd : u%2=1 ∨ v%2=1) (hu : p ∣ u) (hv : p ∣ v) :
    ∀ a b, splits p a b u v := by
  intro a b
  exact ⟨odd,Nat.dvd_add (Nat.dvd_mul_right_of_dvd hu v)
    (Nat.dvd_add (Nat.dvd_mul_left_of_dvd hv a) (Nat.dvd_mul_left_of_dvd hu b))⟩

theorem two (p u v : Nat) (sq : squareCancels p)
    (h : splits p 0 0 u v) (g : splits p 1 1 u v) :
    ∀ a b, splits p a b u v := by
  have prod : p ∣ u*v := by simpa using h.2
  have sum : p ∣ v+u := (Nat.dvd_add_iff_right prod).mpr (by simpa using g.2)
  have both := Nat.dvd_mul_left_of_dvd sum u
  rw [Nat.mul_add] at both
  have hu := sq u ((Nat.dvd_add_iff_right prod).mpr both)
  exact certify p u v h.1 hu ((Nat.dvd_add_iff_left hu).mpr sum)

theorem three (p u v : Nat) (h : splits p 0 0 u v)
    (g : splits p 1 0 u v) (k : splits p 0 1 u v) :
    ∀ a b, splits p a b u v := by
  have prod : p ∣ u*v := by simpa using h.2
  exact certify p u v h.1 ((Nat.dvd_add_iff_right prod).mpr (by simpa using k.2))
    ((Nat.dvd_add_iff_right prod).mpr (by simpa using g.2))

theorem counter : splits 9 0 0 3 6 ∧ splits 9 1 1 3 6 ∧ ¬splits 9 1 0 3 6 := by
  unfold splits
  decide
#print axioms two
#print axioms three
#print axioms counter
end Transfer
