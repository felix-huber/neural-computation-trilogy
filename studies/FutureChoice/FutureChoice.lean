import Mathlib.Data.Fintype.BigOperators
import Mathlib.Data.Fintype.Pi
import Mathlib.Tactic

namespace FutureChoice
variable {X S A I M R : Type}

/-- What an endpoint-only edit operator must preserve. -/
theorem transport [Nonempty S] (before after : X → S) :
    (∃ h : S → S, ∀ x, h (before x) = after x) ↔
    ∀ x y, before x = before y → after x = after y := by
  constructor
  · rintro ⟨h,hc⟩ x y he
    exact (hc x).symm.trans ((congrArg h he).trans (hc y))
  · intro h
    have choices : ∀ s, ∃ t, ∀ x, before x = s → t = after x := by
      intro s
      by_cases hs : ∃ y, before y = s
      · obtain ⟨y,hy⟩ := hs
        exact ⟨after y,fun x hx => h y x (hy.trans hx.symm)⟩
      · exact ⟨Classical.choice (inferInstance : Nonempty S),fun x hx => False.elim (hs ⟨x,hx⟩)⟩
    exact ⟨fun s => Classical.choose (choices s),
           fun x => Classical.choose_spec (choices (before x)) x rfl⟩

/-- A block is intact (none) or the same damaged transformation in both histories. -/
def chain (reset : S) (x : S) : List (Option (S → S)) → S
  | [] => x
  | none :: xs => chain reset reset xs
  | some f :: xs => chain reset (f x) xs

def damage : List (Option (S → S)) → ℕ
  | [] => 0
  | none :: xs => damage xs
  | some _ :: xs => damage xs + 1

theorem shield (reset x y : S) (blocks : List (Option (S → S)))
    (h : damage blocks < blocks.length) :
    chain reset x blocks = chain reset y blocks := by
  induction blocks generalizing x y with
  | nil => simp [damage] at h
  | cons a xs ih =>
    cases a with
    | none => rfl
    | some f =>
      simp only [damage,List.length_cons,Nat.add_lt_add_iff_right] at h
      exact ih (f x) (f y) h

/-- Even all low-order responses together cannot identify the pre-reset state. -/
theorem blind (reset : S) (B : I → List (Option (S → S)))
    (h : ∀ i, damage (B i) < (B i).length)
    (x y : S) (hne : x ≠ y) :
    ¬ ∃ decode : (I → S) → S, ∀ z, decode (fun i => chain reset z (B i)) = z := by
  rintro ⟨decode,hd⟩
  have he : (fun i => chain reset x (B i)) = (fun i => chain reset y (B i)) :=
    funext fun i => shield reset x y (B i) (h i)
  exact hne ((hd x).symm.trans ((congrArg decode he).trans (hd y)))

/-- A reply may depend on the requested index. The archive cannot. -/
theorem menuBound [Fintype I] [Fintype A] [Fintype M] [Fintype R]
    (store : (I → A) → M) (answer : (I → A) → I → R) (read : M → I → R → A)
    (valid : ∀ x i, read (store x) i (answer x i) = x i) :
    Fintype.card A ^ Fintype.card I ≤ Fintype.card M * Fintype.card R ^ Fintype.card I := by
  classical
  let code := fun x => (store x,answer x)
  have hi : Function.Injective code := by
    intro x y he
    have a : store x = store y := congrArg Prod.fst he
    have b : answer x = answer y := congrArg Prod.snd he
    funext i
    exact (valid x i).symm.trans (by rw [a,b,valid])
  simpa only [Fintype.card_fun,Fintype.card_prod] using Fintype.card_le_of_injective code hi

theorem lateChoice (d a b q : ℕ) (store : (Fin d → Fin (2^a)) → Fin (2^b))
    (answer : (Fin d → Fin (2^a)) → Fin d → Fin (2^q))
    (read : Fin (2^b) → Fin d → Fin (2^q) → Fin (2^a))
    (valid : ∀ x i, read (store x) i (answer x i) = x i) :
    a*d ≤ b+q*d := by
  have h := menuBound store answer read valid
  simp only [Fintype.card_fin, ← pow_mul, ← pow_add] at h
  exact (Nat.pow_le_pow_iff_right (by decide : 1 < 2)).mp h

/-- Split each item between an installed component and a later reply. -/
theorem split (x : I → M × R) (i : I) :
    ((fun j => (x j).1) i, (fun j => (x j).2) i) = x i := rfl

/-- A unit of edit propagation in the final frame. -/
theorem affineStep {K : Type} [Field K] (g u v w a b : K) (hg : g ≠ 0) :
    let suffix := fun z => u*z+v
    let baseline := suffix (g*w+a)
    let single := suffix w - baseline
    let earlier := suffix (g*(w+b)+a) - baseline
    suffix (w+b) - baseline = earlier / g + single := by
  dsimp
  field_simp
  ring

end FutureChoice
