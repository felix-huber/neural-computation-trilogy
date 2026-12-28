import Std
set_option autoImplicit false
namespace Retain
variable {X G Y : Type}
def Enough (F : X → G → Y) (b : Nat) : Prop :=
  ∃ h : X → Fin (2^b), ∀ x y, h x = h y → ∀ g, F x g = F y g

theorem shared (F : X → G → Y) (b : Nat) (profiles : List (G → Y))
    (distinct : profiles.Nodup)
    (exactList : ∀ p, p ∈ profiles ↔ ∃ x, F x = p) :
    Enough F b ↔ profiles.length ≤ 2^b := by
  classical
  constructor
  · rintro ⟨h, decode⟩
    have nonempty : ∀ i : Fin profiles.length, ∃ x, F x = profiles.get i :=
      fun i => (exactList _).mp (List.get_mem _ i)
    let encode (i : Fin profiles.length) := h (Classical.choose (nonempty i))
    have injective : Function.Injective encode := by
      intro i j e
      have eq : profiles.get i = profiles.get j := by
        rw [← Classical.choose_spec (nonempty i), ← Classical.choose_spec (nonempty j)]
        exact funext (decode _ _ e)
      exact Fin.ext ((List.nodup_iff_eq_of_getElem_eq.mp distinct) _ _ i.isLt j.isLt eq)
    have nd : ((List.finRange profiles.length).map encode).Nodup :=
      List.Pairwise.map encode (fun a b ne eq => ne (injective eq))
        (List.nodup_finRange _)
    have card := nd.length_le_of_subset (l₂ := List.finRange (2^b))
      (fun {_} _ => List.mem_finRange _)
    simpa using card
  · intro bound
    have index : ∀ x, ∃ i : Fin profiles.length, profiles.get i = F x :=
      fun x => List.get_of_mem ((exactList _).mpr ⟨x,rfl⟩)
    refine ⟨fun x => Fin.castLE bound (Classical.choose (index x)), ?_⟩
    intro x y e g
    have eq : Classical.choose (index x) = Classical.choose (index y) :=
      Fin.ext (congrArg (@Fin.val (2^b)) e)
    rw [← Classical.choose_spec (index x), ← Classical.choose_spec (index y), eq]

#print axioms shared
end Retain
