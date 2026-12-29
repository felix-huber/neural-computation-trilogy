import Std
namespace Witness
set_option autoImplicit false

-- Four worlds in the n=30 panel. Each returns a product modulo 30.
def answer (a b q : Nat) := ((a + q/30)*(b+q%30)) % 30
def row (a b : Nat) := [0,15,30,31,2,32,63].map (answer a b)
def r0 := row 6 7
def r1 := row 6 27
def r2 := row 16 27
def r3 := row 26 27
def damaged := [12,12,9,26,24,3,0]
def errors (r : List Nat) := ((r.zip damaged).filter (fun p => p.1 != p.2)).length
def pattern (r : List Nat) := r.map fun v => r.map fun w => v == w

theorem admissible : errors r0 = 2 ∧ errors r1 = 2 ∧ errors r2 = 2 ∧ errors r3 = 2 := by decide
theorem same : pattern r0 = pattern r1 ∧ pattern r0 = pattern r2 ∧ pattern r0 = pattern r3 := by decide
def ambiguous (q : Nat) : Bool :=
  let a := answer 6 7 q
  let b := answer 6 27 q
  let c := answer 16 27 q
  let d := answer 26 27 q
  a == b || a == c || a == d || b == c || b == d || c == d

set_option maxHeartbeats 6000000 in
theorem collision : (List.range 900).all ambiguous = true := by decide +kernel

/-- Arbitrarily large equality-based advice cannot rescue this layout.
The third argument of the decoder is the single true oracle answer. -/
theorem impossible {T : Type} (write : List (List Bool) → T)
    (choose : List Nat → T → Nat) (decode : List Nat → T → Nat → Nat)
    (bound : choose damaged (write (pattern r0)) < 900) :
    let recover := fun a b =>
      let tag := write (pattern (row a b))
      decode damaged tag (answer a b (choose damaged tag))
    ¬ (recover 6 7 = 247 ∧ recover 6 27 = 267 ∧
       recover 16 27 = 567 ∧ recover 26 27 = 867) := by
  dsimp only
  intro h
  obtain ⟨h0,h1,h2,h3⟩ := h
  obtain ⟨e1,e2,e3⟩ := same
  unfold r0 r1 r2 r3 at *
  rw [← e1] at h1
  rw [← e2] at h2
  rw [← e3] at h3
  have hc := List.all_eq_true.mp collision _ (List.mem_range.mpr bound)
  simp only [ambiguous,Bool.or_eq_true,beq_iff_eq] at hc
  rcases hc with (((((c|c)|c)|c)|c)|c) <;> grind
#print axioms impossible
end Witness
