import Std
namespace Recovery
set_option autoImplicit false
abbrev Word := Nat → Nat
structure Design where
  n : Nat
  address : Nat → Nat
  tag : Word → Bool
def slots := List.range 7
def answer (d : Design) (i q : Nat) : Nat :=
  let n := d.n
  let u := q / n
  let v := q % n
  if i < n then (i+u+v)%n else if i < 2*n then (i+u-v)%n
  else ((i/n-2+u)*(i%n+v))%n
def row (d : Design) (i : Nat) : Word := fun t => answer d i (d.address t)
def pop (d : Design) := List.range (d.n*(d.n+2))
def questions (d : Design) := List.range (d.n*d.n)
def dist (l : List Nat) (r s : Word) : Nat := (l.filter fun t => r t != s t).length
def fits (d : Design) (y : Word) (b : Bool) (x : Nat) : Prop :=
  x ∈ pop d ∧ d.tag (row d x) = b ∧ dist slots (row d x) y ≤ 2
def valid (d : Design) (y : Word) : Prop := ∀ t ∈ slots, y t < d.n
def separates (d : Design) (p : Nat → Prop) (q : Nat) : Prop :=
  ∀ i j, p i → p j → answer d i q = answer d j q → i = j
def Recoverable (d : Design) : Prop :=
  ∀ y b, valid d y → (∃ i, fits d y b i) →
    ∃ q ∈ questions d, separates d (fits d y b) q

/-- A reader receives only y and b, then a single reply. -/
theorem reader (d : Design) (h : Recoverable d) (y : Word) (b : Bool)
    (v : valid d y) (r : ∃ i, fits d y b i) :
    ∃ q ∈ questions d, ∃ decode : Nat → Nat, ∀ i, fits d y b i →
      decode (answer d i q) = i := by
  classical
  obtain ⟨q,hq,s⟩ := h y b v r
  let P := fun a i => fits d y b i ∧ answer d i q = a
  refine ⟨q,hq,fun a => if e : ∃ i, P a i then Classical.choose e else 0,?_⟩
  intro i hi
  have e : ∃ j, P (answer d i q) j := ⟨i,hi,rfl⟩
  simp only [dite_eq_left e]
  exact s _ _ (Classical.choose_spec e).1 hi (Classical.choose_spec e).2

def good (d : Design) (xs : List Nat) (q : Nat) : Bool :=
    xs.all fun i => xs.all fun j => i == j || answer d i q != answer d j q
def apart (d : Design) (xs : List Nat) : Bool :=
  (decide (0 < d.n*d.n) && good d xs 0) || (questions d).any (good d xs)

theorem apart_sound (d : Design) (xs : List Nat) (h : apart d xs)
    (p : Nat → Prop) (sub : ∀ i, p i → i ∈ xs) :
    ∃ q ∈ questions d, separates d p q := by
  have anyq : (questions d).any (good d xs) = true := by
    rcases Bool.or_eq_true_iff.mp h with left|right
    · obtain ⟨a,c⟩ := Bool.and_eq_true_iff.mp left
      exact List.any_eq_true.mpr ⟨0,List.mem_range.mpr (of_decide_eq_true a),c⟩
    · exact right
  obtain ⟨q,hq,e⟩ := List.any_eq_true.mp anyq
  refine ⟨q,hq,?_⟩
  intro i j hi hj he
  have eq := List.all_eq_true.mp (List.all_eq_true.mp e i (sub i hi)) j (sub j hj)
  simpa [he] using eq

theorem triangle (l : List Nat) (x y z : Word) :
    dist l x z ≤ dist l x y + dist l z y := by
  induction l with
  | nil => simp [dist]
  | cons t ts ih =>
    have step (a b : Word) : dist (t::ts) a b = dist ts a b + if a t = b t then 0 else 1 := by
      by_cases e : a t = b t <;> simp [dist,e]
    rw [step,step,step]
    split <;> split <;> split <;> first | omega | grind

def neighbors (d : Design) (x : Nat) :=
  (pop d).filter fun i => d.tag (row d i) == d.tag (row d x) &&
    decide (dist slots (row d i) (row d x) ≤ 4)

def shortlist (d : Design) (xs : List Nat) (l : List Nat) (z : Word) :=
  xs.filter fun i => decide (dist l (row d i) z ≤ 2)

theorem subset (l : List Nat) (x y z : Word)
    (agree : ∀ t ∈ l, z t = y t) : dist l x z = dist l x y := by
  unfold dist
  exact congrArg List.length (List.filter_congr fun t ht => by rw [agree t ht])

/-- Complete the at most two unknown positions, stopping when a single
probe already works for the entire current superset. -/
def check (d : Design) (xs : List Nat) (z : Word) (l : List Nat) : Bool :=
  let known := slots.filter fun t => !(l.contains t)
  let c := shortlist d xs known z
  match l with
  | [] => apart d c
  | a::tail =>
    (c.length ≤ 5 && apart d c) ||
    (List.range d.n).all fun u => check d c (fun t => if t=a then u else z t) tail

theorem keep (d : Design) (y : Word) (b : Bool)
    (l : List Nat) (xs : List Nat) (z : Word)
    (sub : ∀ i, fits d y b i → i ∈ xs)
    (agree : ∀ t ∈ slots, t ∉ l → z t = y t) :
    ∀ i, fits d y b i → i ∈ shortlist d xs (slots.filter fun t => !(l.contains t)) z := by
  intro i hi
  apply List.mem_filter.mpr
  refine ⟨sub i hi,decide_eq_true ?_⟩
  rw [subset _ _ y z (by
    intro t ht
    simp at ht
    exact agree t ht.1 ht.2)]
  exact Nat.le_trans ((List.filter_sublist (l:=slots) (p:=fun t => !(l.contains t))).filter
    (fun t => row d i t != y t)).length_le hi.2.2

theorem check_sound (d : Design) (y : Word) (b : Bool) (v : valid d y)
    (l : List Nat) (xs : List Nat) (z : Word)
    (sub : ∀ i, fits d y b i → i ∈ xs)
    (inside : ∀ a ∈ l, a ∈ slots)
    (agree : ∀ t ∈ slots, t ∉ l → z t = y t)
    (h : check d xs z l) :
    ∃ q ∈ questions d, separates d (fits d y b) q := by
  induction l generalizing xs z with
  | nil =>
    rw [check] at h
    exact apart_sound d _ h _ (keep d y b [] xs z sub agree)
  | cons a l ih =>
    have c := keep d y b (a::l) xs z sub agree
    rw [check] at h
    rcases Bool.or_eq_true_iff.mp h with h | h
    · exact apart_sound d _ (Bool.and_eq_true_iff.mp h).2 _ c
    · have step := List.all_eq_true.mp h (y a) (List.mem_range.mpr (v a (inside a (by simp))))
      refine ih _ _ c (fun t ht => inside t (List.mem_cons_of_mem _ ht)) ?_ step
      intro t ht hn
      by_cases e : t = a
      · simp [e]
      · simp [e,agree t ht (by simp [e,hn])]

def masks : List (List Nat) :=
  [] :: slots.flatMap (fun i => [i] :: slots.map (fun j => [i,j]))

theorem listed (l : List Nat) (size : l.length ≤ 2) (inside : ∀ a ∈ l, a ∈ slots) :
    l ∈ masks := by
  match l with
  | [] => simp [masks]
  | [i] => exact List.mem_cons.mpr (.inr (List.mem_flatMap.mpr
      ⟨i,inside i (by simp),List.mem_cons.mpr (.inl rfl)⟩))
  | [i,j] => exact List.mem_cons.mpr (.inr (List.mem_flatMap.mpr
      ⟨i,inside i (by simp),List.mem_cons.mpr (.inr
        (List.mem_map.mpr ⟨j,inside j (by simp),rfl⟩))⟩))
  | _::_::_::_ => simp at size

def verify (d : Design) : Bool :=
  (pop d).all fun x =>
    let xs := neighbors d x
    masks.all (check d xs (row d x))

theorem sound (d : Design) (h : verify d) : Recoverable d := by
  intro y b v r
  obtain ⟨x,hx⟩ := r
  let l := slots.filter fun t => row d x t != y t
  have hl : ∀ t ∈ l, t ∈ slots := fun t ht => (List.mem_filter.mp ht).1
  have checked := List.all_eq_true.mp (List.all_eq_true.mp h x hx.1) l (listed l hx.2.2 hl)
  refine check_sound d y b v l (neighbors d x) (row d x) ?_ hl ?_ checked
  · intro i hi
    apply List.mem_filter.mpr
    refine ⟨hi.1,Bool.and_eq_true_iff.mpr ⟨by simp [hi.2.1,hx.2.1],decide_eq_true ?_⟩⟩
    exact Nat.le_trans (triangle slots (row d i) y (row d x)) (Nat.add_le_add hi.2.2 hx.2.2)
  · intro t ht hn
    apply Classical.byContradiction
    intro neq
    exact hn (List.mem_filter.mpr ⟨ht,by simp [neq]⟩)

def final30 : Design :=
  ⟨30, fun i => [0,15,30,31,10,32,213][i]!,
    fun r => xor (r 0 == r 1) (r 0 == r 4)⟩

#print axioms sound
#print axioms reader
theorem final_ok : Recoverable final30 := sound final30 (by native_decide)
#print axioms final_ok
end Recovery
