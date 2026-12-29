import Std
namespace Placement

def val (i q : Nat) :=
  if i < 10 then (i+q/10+q%10)%10
  else if i < 20 then (i+q/10-q%10)%10
  else ((i/10-2+q/10)*(i%10+q%10))%10
def candidates := [5,50,55].flatMap fun k => (List.range 6).map fun i => (k,i+1)
def separated (x : Nat × Nat) :=
  let slots := [0,1,10,11,2,12,23].set x.2 x.1
  (List.range 120).all fun i => (List.range i).all fun j =>
    decide ((slots.filter fun k => val i k != val j k).length ≥ 3)
theorem unique : candidates.filter separated = [(5,1)] := by native_decide
#print axioms unique
end Placement
