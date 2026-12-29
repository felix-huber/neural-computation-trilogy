import Std
namespace Teaching
-- The region of interest consists of four products with offsets
-- (a,b), (a+5,b), (a,b+5), (a+5,b+5).
def bit (a b k : Nat) : Nat :=
  if a*b%10 = (a+k/10)*(b+k%10)%10 then 1 else 0
def balanced (g k : Nat) : Bool :=
  let a := g / 5
  let b := g % 5
  bit a b k + bit (a+5) b k + bit a (b+5) k + bit (a+5) (b+5) k == 2

def available := (List.range 100).filter fun k => ![0,1,10,11,2,12,23].contains k
def pass (gs : List Nat) := available.filter fun k => gs.all fun g => balanced g k
def full := List.range 25

set_option maxHeartbeats 10000000
theorem test_two : pass [0,6] = [5,50,55] := by decide +kernel
theorem test_all : pass full = [5,50,55] := by decide +kernel
theorem no_single : full.all (fun g => (pass [g]).length > 3) = true := by decide +kernel
theorem two_suffice : pass [0,6] = pass full := test_two.trans test_all.symm
theorem one_insufficient (g : Nat) (hg : g < 25) : pass [g] ≠ pass full := by
  have h := List.all_eq_true.mp no_single g (List.mem_range.mpr hg)
  intro eq
  rw [eq,test_all] at h
  contradiction
#print axioms two_suffice
#print axioms one_insufficient
end Teaching
