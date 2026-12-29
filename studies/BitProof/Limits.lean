-- Uses the definitions in Recovery.lean. Run via verify_proofs.py.
namespace Recovery
def collisionWord : Word := fun i => [0,0,1,2,10,3,10][i]!

theorem collision_valid : valid final30 collisionWord := by
  intro t ht
  have h : slots.all (fun j => decide (collisionWord j < final30.n)) := by decide
  exact of_decide_eq_true (List.all_eq_true.mp h t ht)

theorem zero_impossible (decode : Word → Bool → Nat) :
    ¬ (∀ y b, valid final30 y → ∀ i, fits final30 y b i → decode y b = i) := by
  intro h
  have u := h collisionWord false collision_valid 0 (by unfold fits; decide +kernel)
  have v := h collisionWord false collision_valid 61 (by unfold fits; decide +kernel)
  omega

def moved10 : Design :=
  ⟨10, fun i => [0,5,10,11,2,12,23][i]!,fun r => r 0 == r 1⟩
theorem moved_ok : Recoverable moved10 := sound moved10 (by native_decide)

-- A particular inconsistent view on the old layout. Negative test for the
-- same verifier used on the new layout, with the old tag still intact.
def old30 : Design :=
  ⟨30, fun i => [0,15,30,31,2,32,63][i]!,
    fun r => xor (r 0 == r 1) (r 0 == r 4)⟩
theorem reject : check old30 (neighbors old30 247) (row old30 247) [2,6] = false := by
  native_decide

#print axioms zero_impossible
#print axioms moved_ok
#print axioms reject
end Recovery
