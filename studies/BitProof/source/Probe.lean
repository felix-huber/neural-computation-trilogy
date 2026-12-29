import Std
namespace Probe

/-- In a quartet, each of seven addresses has one minority world. If all
pairs have distance at least three, the majority word is within two of all. -/
theorem sharedWord (a b c d : Nat) (sz : a+b+c+d = 7)
    (ab : 3 ≤ a+b) (ac : 3 ≤ a+c) (ad : 3 ≤ a+d)
    (bc : 3 ≤ b+c) (bd : 3 ≤ b+d) (cd : 3 ≤ c+d) :
    a ≤ 2 ∧ b ≤ 2 ∧ c ≤ 2 ∧ d ≤ 2 := by omega

/-- A fixed second coordinate moved by p changes the product modulo 2p
exactly when the first factor is odd. The base product is arbitrary. -/
theorem contrast (p a z : Nat) (pos : 0 < p) :
    (z + a*p) % (2*p) = z % (2*p) ↔ a%2 = 0 := by
  have split : a*p = (a/2)*(2*p) + (a%2)*p := by
    conv => lhs; lhs; rw [← Nat.div_add_mod a 2]
    rw [Nat.add_mul, Nat.mul_comm 2 (a/2), Nat.mul_assoc]
  rw [split, ← Nat.add_assoc, Nat.add_right_comm, Nat.add_mul_mod_self_right]
  by_cases even : a%2 = 0
  · simp [even]
  · have odd : a%2 = 1 := by omega
    rw [odd, Nat.one_mul]
    have h := Nat.mod_lt z (by omega : 0 < 2*p)
    rw [← Nat.mod_add_mod z (2*p) p]
    by_cases small : z % (2*p) + p < 2*p
    · rw [Nat.mod_eq_of_lt small]; omega
    · rw [Nat.mod_eq_sub_mod (by omega : 2*p ≤ z % (2*p) + p),
           Nat.mod_eq_of_lt (by omega : z % (2*p) + p - 2*p < 2*p)]
      omega

theorem renamed {α : Type} (enc : Nat → α)
    (inj : ∀ i j, enc i = enc j → i = j) (p a b : Nat) (pos : 0 < p) :
    enc ((a*(b+p))%(2*p)) = enc ((a*b)%(2*p)) ↔ a%2=0 := by
  rw [Nat.mul_add]
  exact ⟨fun h => (contrast p a (a*b) pos).mp (inj _ _ h),
    fun h => congrArg enc ((contrast p a (a*b) pos).mpr h)⟩

#print axioms sharedWord
#print axioms renamed
end Probe
