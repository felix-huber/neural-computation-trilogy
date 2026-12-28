import Std
set_option autoImplicit false
set_option maxHeartbeats 600000
namespace OneDeletion

-- Exact rationals. The stored quantities exclude x and the unclipped product w*x.
def score (w x : Rat) : Rat := max (-1) (min 1 (w*x))
def step (w x y : Rat) : Rat × Rat × Rat × Rat :=
  let p := score w x
  let g := if -1 < w*x ∧ w*x < 1 then (p-y)*x else 0
  (p, (p-y)*(p-y)/2, g, w-g)
def nextW (w x y : Rat) : Rat := (step w x y).2.2.2
def data (b : Bool) : Rat := if b then 4 else 3
def block (w : Rat) (b : Bool) : Rat :=
  nextW (nextW (nextW w (1/2) 1) (data b) 1) (1/2) (-3/4)
def skipFirst (w : Rat) (b : Bool) : Rat :=
  nextW (nextW w (data b) 1) (1/2) (-3/4)
def ask (w : Rat) : Bool := decide (score w (1/8) > 7/16)
theorem common (b : Bool) :
    step 0 (1/2) 1 = (0,1/2,-1/2,1/2) ∧
    step (1/2) (data b) 1 = (1,0,0,1/2) ∧
    step (1/2) (1/2) (-3/4) = (1/4,1/2,1/2,0) ∧
    block 0 b = 0 := by cases b <;> decide +kernel
theorem trigger (b : Bool) : skipFirst 0 b = data b := by cases b <;> decide +kernel
theorem persist (b t : Bool) : block (data b) t = data b := by
  cases b <;> cases t <;> decide +kernel
theorem observes (b : Bool) : ask (data b) = b := by cases b <;> decide +kernel
theorem margin (b : Bool) : (score (data b) (1/8) - 7/16)^2 = 1/256 := by
  cases b <;> decide +kernel

def run (w : Rat) : List Bool → Rat
  | [] => w
  | b::bs => run (block w b) bs
def replay (w : Rat) : List Bool → Nat → Rat
  | [], _ => w
  | b::bs, 0 => run (skipFirst w b) bs
  | b::bs, j+1 => replay (block w b) bs j
theorem untouched (xs : List Bool) : run 0 xs = 0 := by
  induction xs with
  | nil => rfl
  | cons b bs ih => rw [run, (common b).2.2.2, ih]
theorem stay (xs : List Bool) (b : Bool) : run (data b) xs = data b := by
  induction xs with
  | nil => rfl
  | cons a xs ih => rw [run, persist b a, ih]
theorem answer (xs : List Bool) (j : Nat) (hj : j < xs.length) :
    ask (replay 0 xs j) = xs[j] := by
  induction xs generalizing j with
  | nil => simp at hj
  | cons b bs ih =>
    cases j with
    | zero => rw [replay,trigger,stay,observes]; rfl
    | succ i =>
      rw [replay,(common b).2.2.2]
      exact ih i (by simpa using hj)

def digits : Nat → Nat → List Bool
  | 0, _ => []
  | m+1, n => (n%2 == 1) :: digits m (n/2)
theorem size (m n : Nat) : (digits m n).length = m := by
  induction m generalizing n with
  | zero => rfl
  | succ m ih => simp [digits,ih]
theorem distinct (m a b : Nat) (ha : a < 2^m) (hb : b < 2^m)
    (e : digits m a = digits m b) : a = b := by
  induction m generalizing a b with
  | zero => simp at ha hb; omega
  | succ m ih =>
    rw [Nat.pow_succ] at ha hb
    simp only [digits,List.cons.injEq] at e
    have div := ih (a/2) (b/2) (by omega) (by omega) e.2
    have rem : a%2=1 ↔ b%2=1 := by
      have h := e.1
      simpa only [beq_iff_eq] using (show (a%2 == 1) = true ↔ (b%2 == 1) = true by rw [h])
    omega

def Enough (m b : Nat) : Prop :=
  ∃ (enc : Fin (2^m) → Fin (2^b)) (dec : Fin (2^b) → Nat → Bool),
    ∀ x j, j < m → dec (enc x) j = ask (replay 0 (digits m x.val) j)

theorem exactBits (m b : Nat) : Enough m b ↔ m ≤ b := by
  constructor
  · rintro ⟨enc,dec,ok⟩
    have inj : Function.Injective enc := by
      intro x y he
      apply Fin.ext
      apply distinct m x.val y.val x.isLt y.isLt
      apply List.ext_getElem
      · simp [size]
      · intro j hx hy
        have h : j < m := by simpa [size] using hx
        rw [← answer _ j hx, ← answer _ j hy, ← ok x j h, ← ok y j h, he]
    have nd : ((List.finRange (2^m)).map enc).Nodup :=
      List.Pairwise.map enc (fun a c ne eq => ne (inj eq)) (List.nodup_finRange _)
    have card := nd.length_le_of_subset (l₂ := List.finRange (2^b))
      (fun {_} _ => List.mem_finRange _)
    have le : 2^m ≤ (2:Nat)^b := by simpa using card
    apply Nat.le_of_not_gt
    intro hb
    exact (Nat.not_le_of_lt (Nat.pow_lt_pow_right (by decide : 1 < 2) hb)) le
  · intro h
    exact ⟨Fin.castLE (Nat.pow_le_pow_right (by decide : 0 < 2) h),
      fun x j => ask (replay 0 (digits m x.val) j), fun _ _ _ => rfl⟩
#print axioms common
#print axioms answer
#print axioms exactBits
end OneDeletion
