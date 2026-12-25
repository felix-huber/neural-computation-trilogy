namespace EditMonoid

inductive EditEntry (ι Val : Type) where
  | source (k : ι)
  | literal (v : Val)
  deriving DecidableEq, Repr

abbrev EditMap (ι Val : Type) := ι → EditEntry ι Val

inductive EditOp (ι Val : Type) where
  | keep
  | set (dst : ι) (v : Val)
  | copy (dst src : ι)
  | swap (a b : ι)
  deriving DecidableEq, Repr

def idMap {ι Val : Type} : EditMap ι Val :=
  fun j => EditEntry.source j

def composeEntry {ι Val : Type} (F : EditMap ι Val) : EditEntry ι Val → EditEntry ι Val
  | EditEntry.source k => F k
  | EditEntry.literal v => EditEntry.literal v

def composeMap {ι Val : Type} (F G : EditMap ι Val) : EditMap ι Val :=
  fun j => composeEntry F (G j)

def applyEntry {ι Val : Type} (s : ι → Val) : EditEntry ι Val → Val
  | EditEntry.source k => s k
  | EditEntry.literal v => v

def applyMap {ι Val : Type} (F : EditMap ι Val) (s : ι → Val) : ι → Val :=
  fun j => applyEntry s (F j)

def opToMap {ι Val : Type} [DecidableEq ι] : EditOp ι Val → EditMap ι Val
  | EditOp.keep => idMap
  | EditOp.set dst v => fun j => if j = dst then EditEntry.literal v else EditEntry.source j
  | EditOp.copy dst src => fun j => if j = dst then EditEntry.source src else EditEntry.source j
  | EditOp.swap a b => fun j =>
      if j = a then EditEntry.source b
      else if j = b then EditEntry.source a
      else EditEntry.source j

def stepArray {ι Val : Type} [DecidableEq ι] (s : ι → Val) : EditOp ι Val → (ι → Val)
  | EditOp.keep => s
  | EditOp.set dst v => fun j => if j = dst then v else s j
  | EditOp.copy dst src => fun j => if j = dst then s src else s j
  | EditOp.swap a b => fun j =>
      if j = a then s b
      else if j = b then s a
      else s j

def compileOps {ι Val : Type} [DecidableEq ι] : List (EditOp ι Val) → EditMap ι Val
  | [] => idMap
  | op :: rest => composeMap (opToMap op) (compileOps rest)

def exec_monoid {ι Val : Type} [DecidableEq ι] (ops : List (EditOp ι Val)) (s : ι → Val) : ι → Val :=
  applyMap (compileOps ops) s

def exec_array {ι Val : Type} [DecidableEq ι] : List (EditOp ι Val) → (ι → Val) → (ι → Val)
  | [], s => s
  | op :: rest, s => exec_array rest (stepArray s op)

def perturbSlot {ι Val : Type} [DecidableEq ι] (s : ι → Val) (k : ι) (w : Val) : ι → Val :=
  fun i => if i = k then w else s i

theorem composeMap_id_left {ι Val : Type} (F : EditMap ι Val) :
    composeMap idMap F = F := by
  funext j
  dsimp [composeMap]
  cases F j <;> rfl

theorem composeMap_id_right {ι Val : Type} (F : EditMap ι Val) :
    composeMap F idMap = F := by
  funext j
  rfl

theorem monoid_assoc {ι Val : Type} (F G H : EditMap ι Val) :
    composeMap (composeMap F G) H = composeMap F (composeMap G H) := by
  funext j
  dsimp [composeMap]
  cases H j with
  | source k => rfl
  | literal v => rfl

theorem applyMap_id {ι Val : Type} (s : ι → Val) :
    applyMap idMap s = s := by
  funext j
  rfl

theorem applyMap_compose {ι Val : Type} (F G : EditMap ι Val) (s : ι → Val) :
    applyMap (composeMap F G) s = applyMap G (applyMap F s) := by
  funext j
  dsimp [applyMap, composeMap]
  cases G j with
  | source k => rfl
  | literal v => rfl

theorem applyMap_opToMap {ι Val : Type} [DecidableEq ι] (op : EditOp ι Val) (s : ι → Val) :
    applyMap (opToMap op) s = stepArray s op := by
  cases op with
  | keep =>
      funext j
      rfl
  | set dst v =>
      funext j
      dsimp [applyMap, opToMap, stepArray]
      split <;> rfl
  | copy dst src =>
      funext j
      dsimp [applyMap, opToMap, stepArray]
      split <;> rfl
  | swap a b =>
      funext j
      dsimp [applyMap, opToMap, stepArray]
      split
      · rfl
      · split <;> rfl

theorem compileOps_append {ι Val : Type} [DecidableEq ι]
    (xs ys : List (EditOp ι Val)) :
    compileOps (xs ++ ys) = composeMap (compileOps xs) (compileOps ys) := by
  induction xs with
  | nil =>
      simpa [compileOps] using (composeMap_id_left (compileOps ys)).symm
  | cons op rest ih =>
      simp [compileOps, ih, monoid_assoc]

theorem array_equivalence {ι Val : Type} [DecidableEq ι]
    (ops : List (EditOp ι Val)) (s : ι → Val) :
    exec_monoid ops s = exec_array ops s := by
  induction ops generalizing s with
  | nil =>
      exact applyMap_id s
  | cons op rest ih =>
      calc
        exec_monoid (op :: rest) s
            = applyMap (composeMap (opToMap op) (compileOps rest)) s := rfl
        _   = applyMap (compileOps rest) (applyMap (opToMap op) s) :=
              applyMap_compose (opToMap op) (compileOps rest) s
        _   = applyMap (compileOps rest) (stepArray s op) := by
              rw [applyMap_opToMap]
        _   = exec_array rest (stepArray s op) := ih (stepArray s op)
        _   = exec_array (op :: rest) s := rfl

theorem causal_footprint_exact {ι Val : Type} [DecidableEq ι]
    (ops : List (EditOp ι Val)) (s : ι → Val) (k j : ι) (w : Val)
    (h_not_src : compileOps ops j ≠ EditEntry.source k) :
    exec_array ops (perturbSlot s k w) j = exec_array ops s j := by
  rw [← array_equivalence ops (perturbSlot s k w), ← array_equivalence ops s]
  dsimp [exec_monoid, applyMap]
  cases h : compileOps ops j with
  | literal v =>
      rfl
  | source m =>
      have hmk : m ≠ k := by
        intro heq
        apply h_not_src
        rw [h, heq]
      simp [applyEntry, perturbSlot, hmk]

def diagSetNum (S a M_i v : Int) : Int :=
  (S - a) * M_i + a * v

def outerProdSetNum (S a_i a_j M_i M_j v : Int) : Int :=
  S * S * M_i - a_i * (a_i * M_i + a_j * M_j) + S * a_i * v

theorem diag_expectation_zero_ghost
    (S a M_i v : Int) (hS : 0 < S) (ha0 : 0 ≤ a) (haS : a ≤ S) :
    0 < S * S ∧
    diagSetNum S 0 M_i v = S * M_i ∧
    diagSetNum S 0 0 v = 0 ∧
    S * min M_i v ≤ diagSetNum S a M_i v ∧
    diagSetNum S a M_i v ≤ S * max M_i v ∧
    diagSetNum S a 0 0 = 0 ∧
    (∀ a_i a_j M_j : Int, 0 < a_i → 0 < a_j → 0 < M_j →
      outerProdSetNum S a_i a_j 0 M_j 0 = -(a_i * a_j * M_j) ∧
      outerProdSetNum S a_i a_j 0 M_j 0 < 0) := by
  have hS2 : 0 < S * S := Int.mul_pos hS hS
  have hSa : 0 ≤ S - a := by omega
  have hminM : min M_i v ≤ M_i := Int.min_le_left M_i v
  have hminV : min M_i v ≤ v := Int.min_le_right M_i v
  have hMmax : M_i ≤ max M_i v := Int.le_max_left M_i v
  have hVmax : v ≤ max M_i v := Int.le_max_right M_i v
  have hlow1 : (S - a) * min M_i v ≤ (S - a) * M_i := Int.mul_le_mul_of_nonneg_left hminM hSa
  have hlow2 : a * min M_i v ≤ a * v := Int.mul_le_mul_of_nonneg_left hminV ha0
  have hlow : S * min M_i v ≤ diagSetNum S a M_i v := by
    have hsum : (S - a) * min M_i v + a * min M_i v ≤ (S - a) * M_i + a * v := Int.add_le_add hlow1 hlow2
    have hcomb : (S - a) * min M_i v + a * min M_i v = S * min M_i v := by
      rw [← Int.add_mul]
      have hsub : S - a + a = S := by omega
      rw [hsub]
    rw [hcomb] at hsum
    exact hsum
  have hhi1 : (S - a) * M_i ≤ (S - a) * max M_i v := Int.mul_le_mul_of_nonneg_left hMmax hSa
  have hhi2 : a * v ≤ a * max M_i v := Int.mul_le_mul_of_nonneg_left hVmax ha0
  have hhi : diagSetNum S a M_i v ≤ S * max M_i v := by
    have hsum : (S - a) * M_i + a * v ≤ (S - a) * max M_i v + a * max M_i v := Int.add_le_add hhi1 hhi2
    have hcomb : (S - a) * max M_i v + a * max M_i v = S * max M_i v := by
      rw [← Int.add_mul]
      have hsub : S - a + a = S := by omega
      rw [hsub]
    rw [hcomb] at hsum
    exact hsum
  refine ⟨hS2, ?_, ?_, hlow, hhi, ?_, ?_⟩
  · simp [diagSetNum]
  · simp [diagSetNum]
  · simp [diagSetNum]
  · intro a_i a_j M_j hai haj hMj
    have hprod1 : 0 < a_i * a_j := Int.mul_pos hai haj
    have hprod2 : 0 < a_i * a_j * M_j := Int.mul_pos hprod1 hMj
    have heq : outerProdSetNum S a_i a_j 0 M_j 0 = -(a_i * a_j * M_j) := by
      simp [outerProdSetNum, Int.mul_assoc]
    refine ⟨heq, ?_⟩
    rw [heq]
    omega

structure HarvardMachine (Hot Archive Scratch Query Reply LiveEvent : Type) where
  step : Hot → LiveEvent → Hot
  seedScratch : Hot → Archive → Query → Scratch
  runScratch : Scratch → Reply

def harvardConsult {Hot Archive Scratch Query Reply LiveEvent : Type}
    (M : HarvardMachine Hot Archive Scratch Query Reply LiveEvent)
    (H : Hot) (A : Archive) (q : Query) : Hot × Reply :=
  (H, M.runScratch (M.seedScratch H A q))

def consultMany {Hot Archive Scratch Query Reply LiveEvent : Type}
    (M : HarvardMachine Hot Archive Scratch Query Reply LiveEvent)
    (H : Hot) (A : Archive) : List Query → Hot
  | [] => H
  | q :: qs => consultMany M (harvardConsult M H A q).1 A qs

def runLiveEvents {Hot Archive Scratch Query Reply LiveEvent : Type}
    (M : HarvardMachine Hot Archive Scratch Query Reply LiveEvent)
    (H : Hot) : List LiveEvent → Hot
  | [] => H
  | u :: us => runLiveEvents M (M.step H u) us

theorem harvard_consult_invariance {Hot Archive Scratch Query Reply LiveEvent : Type}
    (M : HarvardMachine Hot Archive Scratch Query Reply LiveEvent)
    (H : Hot) (A : Archive) (q : Query) (u : LiveEvent) :
    M.step (harvardConsult M H A q).1 u = M.step H u := by
  rfl

theorem harvard_consult_trace_invariance {Hot Archive Scratch Query Reply LiveEvent : Type}
    (M : HarvardMachine Hot Archive Scratch Query Reply LiveEvent)
    (H : Hot) (A : Archive) (qs : List Query) (us : List LiveEvent) :
    runLiveEvents M (consultMany M H A qs) us = runLiveEvents M H us := by
  induction qs with
  | nil => rfl
  | cons q rest ih => exact ih

structure SaveState (S : Type) where
  live : S
  sp1 : Option S
  sp2 : Option S

def mkSaveState {S : Type} (s : S) : SaveState S :=
  { live := s, sp1 := none, sp2 := none }

def savepoint {S : Type} (st : SaveState S) : SaveState S :=
  match st.sp1, st.sp2 with
  | none, none => { live := st.live, sp1 := some st.live, sp2 := none }
  | some s1, none => { live := st.live, sp1 := some s1, sp2 := some st.live }
  | some s1, some s2 => { live := st.live, sp1 := some s1, sp2 := some s2 }
  | none, some _ => { live := st.live, sp1 := some st.live, sp2 := none }

def rollback {S : Type} (st : SaveState S) : SaveState S :=
  match st.sp1, st.sp2 with
  | some s1, some s2 => { live := s2, sp1 := some s1, sp2 := none }
  | some s1, none => { live := s1, sp1 := none, sp2 := none }
  | none, _ => st

def applyEditOnSave {S : Type} (f : S → S) (st : SaveState S) : SaveState S :=
  { st with live := f st.live }

theorem nested_savepoint_rollback_exact {ι Val : Type} [DecidableEq ι]
    (s0 : ι → Val)
    (pre_ops ops1 ops2 : List (EditOp ι Val)) :
    let sA := exec_array pre_ops s0
    let st_saveA := savepoint (mkSaveState sA)
    let st_edit1 := applyEditOnSave (exec_array ops1) st_saveA
    let st_saveB := savepoint st_edit1
    let st_edit2 := applyEditOnSave (exec_array ops2) st_saveB
    let st_rbB := rollback st_edit2
    let st_rbA := rollback st_rbB
    st_rbB.live = exec_array ops1 sA ∧
    st_rbB.sp1 = some sA ∧
    st_rbB.sp2 = none ∧
    st_rbA.live = sA ∧
    st_rbA.sp1 = none ∧
    st_rbA.sp2 = none ∧
    (∀ (j : ι) (v : Val), compileOps pre_ops j = EditEntry.literal v → st_rbA.live j = v) := by
  refine ⟨rfl, rfl, rfl, rfl, rfl, rfl, ?_⟩
  intro j v hlit
  show exec_array pre_ops s0 j = v
  rw [← array_equivalence pre_ops s0]
  dsimp [exec_monoid, applyMap]
  rw [hlit]
  rfl

abbrev CamBank (N : Nat) (Key Val : Type) := Fin N → Option (Key × Val)

inductive CamOp (Key Val : Type) where
  | keep
  | set (dst : Key) (v : Val)
  | copy (dst src : Key)
  | swap (a b : Key)
  deriving DecidableEq, Repr

def emptyCamBank {N : Nat} {Key Val : Type} : CamBank N Key Val :=
  fun _ => none

def findSlotAux {N : Nat} (p : Fin N → Bool) : (m : Nat) → m ≤ N → Option (Fin N)
  | 0, _ => none
  | m + 1, h =>
      match findSlotAux p m (Nat.le_of_succ_le h) with
      | some i => some i
      | none =>
          let idx : Fin N := ⟨m, h⟩
          if p idx then some idx else none

def findSlot {N : Nat} (p : Fin N → Bool) : Option (Fin N) :=
  findSlotAux p N (Nat.le_refl N)

theorem findSlotAux_some {N : Nat} (p : Fin N → Bool) :
    ∀ (m : Nat) (h : m ≤ N) (i : Fin N), findSlotAux p m h = some i → p i = true := by
  intro m
  induction m with
  | zero =>
      intro h i hs
      cases hs
  | succ m ih =>
      intro h i hs
      dsimp [findSlotAux] at hs
      cases hprev : findSlotAux p m (Nat.le_of_succ_le h) with
      | some j =>
          rw [hprev] at hs
          cases hs
          exact ih (Nat.le_of_succ_le h) i hprev
      | none =>
          rw [hprev] at hs
          by_cases hp : p ⟨m, h⟩ = true
          · rw [hp] at hs
            cases hs
            exact hp
          · have hpf : p ⟨m, h⟩ = false := by
              cases hval : p ⟨m, h⟩
              · rfl
              · exact absurd hval hp
            rw [hpf] at hs
            cases hs

theorem findSlotAux_none {N : Nat} (p : Fin N → Bool) :
    ∀ (m : Nat) (h : m ≤ N), findSlotAux p m h = none → ∀ i : Fin N, i.val < m → p i = false := by
  intro m
  induction m with
  | zero =>
      intro h _ i hi
      omega
  | succ m ih =>
      intro h hn i hi
      dsimp [findSlotAux] at hn
      cases hprev : findSlotAux p m (Nat.le_of_succ_le h) with
      | some j =>
          rw [hprev] at hn
          cases hn
      | none =>
          rw [hprev] at hn
          have hpm : p ⟨m, h⟩ = false := by
            cases hval : p ⟨m, h⟩
            · rfl
            · rw [hval] at hn
              cases hn
          by_cases hlt : i.val < m
          · exact ih (Nat.le_of_succ_le h) hprev i hlt
          · have heq : i = ⟨m, h⟩ := by
              apply Fin.ext
              dsimp
              omega
            rw [heq]
            exact hpm

theorem findSlot_some {N : Nat} (p : Fin N → Bool) (i : Fin N)
    (hs : findSlot p = some i) : p i = true :=
  findSlotAux_some p N (Nat.le_refl N) i hs

theorem findSlot_none_implies_all_false {N : Nat} (p : Fin N → Bool)
    (hn : findSlot p = none) (i : Fin N) : p i = false :=
  findSlotAux_none p N (Nat.le_refl N) hn i i.isLt

theorem findSlot_none_of_all_false {N : Nat} (p : Fin N → Bool)
    (hall : ∀ i : Fin N, p i = false) : findSlot p = none := by
  cases hf : findSlot p with
  | none => rfl
  | some i =>
      have ht := findSlot_some p i hf
      have hf2 := hall i
      rw [hf2] at ht
      cases ht

def slotHasKey {N : Nat} {Key Val : Type} [DecidableEq Key]
    (bank : CamBank N Key Val) (k : Key) (i : Fin N) : Bool :=
  match bank i with
  | some (k', _) => decide (k' = k)
  | none => false

def slotIsFree {N : Nat} {Key Val : Type} (bank : CamBank N Key Val) (i : Fin N) : Bool :=
  match bank i with
  | none => true
  | some _ => false

def lookupSlot {N : Nat} {Key Val : Type} [DecidableEq Key]
    (bank : CamBank N Key Val) (k : Key) : Option (Fin N) :=
  findSlot (slotHasKey bank k)

def firstFreeSlot {N : Nat} {Key Val : Type} (bank : CamBank N Key Val) : Option (Fin N) :=
  findSlot (slotIsFree bank)

def camLookup {N : Nat} {Key Val : Type} [DecidableEq Key]
    (bank : CamBank N Key Val) (k : Key) : Option Val :=
  match lookupSlot bank k with
  | none => none
  | some i =>
      match bank i with
      | some (_, v) => some v
      | none => none

def writeSlot {N : Nat} {Key Val : Type}
    (bank : CamBank N Key Val) (idx : Fin N) (entry : Option (Key × Val)) : CamBank N Key Val :=
  fun i => if i = idx then entry else bank i

def camSet {N : Nat} {Key Val : Type} [DecidableEq Key]
    (bank : CamBank N Key Val) (k : Key) (v : Val) : CamBank N Key Val :=
  match lookupSlot bank k with
  | some idx => writeSlot bank idx (some (k, v))
  | none =>
      match firstFreeSlot bank with
      | some idx => writeSlot bank idx (some (k, v))
      | none => bank

def camCopy {N : Nat} {Key Val : Type} [DecidableEq Key]
    (bank : CamBank N Key Val) (dst src : Key) : CamBank N Key Val :=
  match camLookup bank src with
  | none => bank
  | some v => camSet bank dst v

def camSwap {N : Nat} {Key Val : Type} [DecidableEq Key]
    (bank : CamBank N Key Val) (a b : Key) : CamBank N Key Val :=
  if a = b then
    bank
  else
    match lookupSlot bank a, lookupSlot bank b with
    | some ia, some ib =>
        match bank ia, bank ib with
        | some (_, va), some (_, vb) =>
            writeSlot (writeSlot bank ia (some (a, vb))) ib (some (b, va))
        | _, _ => bank
    | _, _ => bank

def camStep {N : Nat} {Key Val : Type} [DecidableEq Key]
    (bank : CamBank N Key Val) : CamOp Key Val → CamBank N Key Val
  | CamOp.keep => bank
  | CamOp.set dst v => camSet bank dst v
  | CamOp.copy dst src => camCopy bank dst src
  | CamOp.swap a b => camSwap bank a b

def camExec {N : Nat} {Key Val : Type} [DecidableEq Key]
    (bank : CamBank N Key Val) : List (CamOp Key Val) → CamBank N Key Val
  | [] => bank
  | op :: rest => camExec (camStep bank op) rest

def uniqueKeys {N : Nat} {Key Val : Type} (bank : CamBank N Key Val) : Prop :=
  ∀ (i j : Fin N) (k1 k2 : Key) (v1 v2 : Val),
    bank i = some (k1, v1) → bank j = some (k2, v2) → k1 = k2 → i = j

def isFullBank {N : Nat} {Key Val : Type} (bank : CamBank N Key Val) : Prop :=
  ∀ i : Fin N, bank i ≠ none

def occupiedKeysAux {N : Nat} {Key Val : Type} (bank : CamBank N Key Val) :
    (m : Nat) → m ≤ N → List Key
  | 0, _ => []
  | m + 1, h =>
      let rest := occupiedKeysAux bank m (Nat.le_of_succ_le h)
      match bank ⟨m, h⟩ with
      | none => rest
      | some (k, _) => k :: rest

def occupiedKeys {N : Nat} {Key Val : Type} (bank : CamBank N Key Val) : List Key :=
  occupiedKeysAux bank N (Nat.le_refl N)

theorem mem_occupiedKeysAux {N : Nat} {Key Val : Type} (bank : CamBank N Key Val) :
    ∀ (m : Nat) (h : m ≤ N) (k : Key),
      k ∈ occupiedKeysAux bank m h → ∃ (i : Fin N) (v : Val), i.val < m ∧ bank i = some (k, v) := by
  intro m
  induction m with
  | zero =>
      intro h k hm
      cases hm
  | succ m ih =>
      intro h k hm
      dsimp [occupiedKeysAux] at hm
      cases hslot : bank ⟨m, h⟩ with
      | none =>
          rw [hslot] at hm
          rcases ih (Nat.le_of_succ_le h) k hm with ⟨i, v, hlt, hbi⟩
          exact ⟨i, v, Nat.lt_succ_of_lt hlt, hbi⟩
      | some kv =>
          rcases kv with ⟨k0, v0⟩
          rw [hslot] at hm
          cases hm with
          | head =>
              exact ⟨⟨m, h⟩, v0, Nat.lt_succ_self m, hslot⟩
          | tail _ hmem =>
              rcases ih (Nat.le_of_succ_le h) k hmem with ⟨i, v, hlt, hbi⟩
              exact ⟨i, v, Nat.lt_succ_of_lt hlt, hbi⟩

theorem uniqueKeys_implies_nodupAux {N : Nat} {Key Val : Type} (bank : CamBank N Key Val)
    (huniq : uniqueKeys bank) :
    ∀ (m : Nat) (h : m ≤ N), (occupiedKeysAux bank m h).Nodup := by
  intro m
  induction m with
  | zero =>
      intro h
      exact List.nodup_nil
  | succ m ih =>
      intro h
      dsimp [occupiedKeysAux]
      cases hslot : bank ⟨m, h⟩ with
      | none =>
          exact ih (Nat.le_of_succ_le h)
      | some kv =>
          rcases kv with ⟨k0, v0⟩
          refine List.nodup_cons.mpr ⟨?_, ih (Nat.le_of_succ_le h)⟩
          intro hmem
          rcases mem_occupiedKeysAux bank m (Nat.le_of_succ_le h) k0 hmem with ⟨i, v, hlt, hbi⟩
          have heq : i = ⟨m, h⟩ := huniq i ⟨m, h⟩ k0 k0 v v0 hbi hslot rfl
          have hval : i.val = m := congrArg Fin.val heq
          omega

theorem unique_keys_implies_nodup {N : Nat} {Key Val : Type} (bank : CamBank N Key Val)
    (huniq : uniqueKeys bank) : (occupiedKeys bank).Nodup :=
  uniqueKeys_implies_nodupAux bank huniq N (Nat.le_refl N)

theorem lookupSlot_some_key {N : Nat} {Key Val : Type} [DecidableEq Key]
    (bank : CamBank N Key Val) (k : Key) (idx : Fin N)
    (hlook : lookupSlot bank k = some idx) : ∃ v : Val, bank idx = some (k, v) := by
  have ht := findSlot_some (slotHasKey bank k) idx hlook
  dsimp [slotHasKey] at ht
  cases hslot : bank idx with
  | none =>
      rw [hslot] at ht
      cases ht
  | some kv =>
      rcases kv with ⟨k', v'⟩
      rw [hslot] at ht
      have hkeq : k' = k := of_decide_eq_true ht
      exact ⟨v', by rw [hkeq]⟩

theorem lookupSlot_none_absent {N : Nat} {Key Val : Type} [DecidableEq Key]
    (bank : CamBank N Key Val) (k : Key)
    (hnone : lookupSlot bank k = none) (i : Fin N) (v : Val) :
    bank i ≠ some (k, v) := by
  intro heq
  have hf := findSlot_none_implies_all_false (slotHasKey bank k) hnone i
  dsimp [slotHasKey] at hf
  rw [heq] at hf
  simp at hf

theorem capacity_overflow_preserves_live {N : Nat} {Key Val : Type} [DecidableEq Key]
    (bank : CamBank N Key Val) (k_new : Key) (v_new : Val)
    (hfull : isFullBank bank)
    (hfresh : ∀ (i : Fin N) (v : Val), bank i ≠ some (k_new, v)) :
    camStep bank (CamOp.set k_new v_new) = bank ∧
    (∀ i : Fin N, camStep bank (CamOp.set k_new v_new) i = bank i) ∧
    (∀ k : Key, camLookup (camStep bank (CamOp.set k_new v_new)) k = camLookup bank k) ∧
    (∀ src : Key, camLookup bank src = none → camStep bank (CamOp.copy k_new src) = bank) ∧
    (∀ a : Key, camStep bank (CamOp.swap a a) = bank) := by
  have hlook_none : lookupSlot bank k_new = none := by
    apply findSlot_none_of_all_false
    intro i
    dsimp [slotHasKey]
    cases hslot : bank i with
    | none => rfl
    | some kv =>
        rcases kv with ⟨k', v'⟩
        by_cases hkeq : k' = k_new
        · rw [hkeq] at hslot
          exact absurd hslot (hfresh i v')
        · simp [hkeq]
  have hfree_none : firstFreeSlot bank = none := by
    apply findSlot_none_of_all_false
    intro i
    dsimp [slotIsFree]
    cases hslot : bank i with
    | none => exact absurd hslot (hfull i)
    | some _ => rfl
  have hset_eq : camStep bank (CamOp.set k_new v_new) = bank := by
    dsimp [camStep, camSet]
    rw [hlook_none, hfree_none]
  refine ⟨hset_eq, ?_, ?_, ?_, ?_⟩
  · intro i
    rw [hset_eq]
  · intro k
    rw [hset_eq]
  · intro src hsrc
    dsimp [camStep, camCopy]
    rw [hsrc]
  · intro a
    dsimp [camStep, camSwap]
    simp

theorem camSet_preserves_uniqueKeys {N : Nat} {Key Val : Type} [DecidableEq Key]
    (bank : CamBank N Key Val) (huniq : uniqueKeys bank) (k : Key) (v : Val) :
    uniqueKeys (camSet bank k v) := by
  dsimp [camSet]
  cases hlook : lookupSlot bank k with
  | some idx =>
      rcases lookupSlot_some_key bank k idx hlook with ⟨v0, hidx⟩
      intro i j k1 k2 v1 v2 hi hj hkeq
      dsimp [writeSlot] at hi hj
      by_cases hi_idx : i = idx
      · by_cases hj_idx : j = idx
        · exact hi_idx.trans hj_idx.symm
        · simp [hi_idx] at hi
          simp [hj_idx] at hj
          rcases hi with ⟨hk1, _⟩
          have heq_j : j = idx := huniq j idx k2 k v2 v0 hj hidx (hkeq.symm.trans hk1.symm)
          exact absurd heq_j hj_idx
      · by_cases hj_idx : j = idx
        · simp [hi_idx] at hi
          simp [hj_idx] at hj
          rcases hj with ⟨hk2, _⟩
          have heq_i : i = idx := huniq i idx k1 k v1 v0 hi hidx (hkeq.trans hk2.symm)
          exact absurd heq_i hi_idx
        · simp [hi_idx] at hi
          simp [hj_idx] at hj
          exact huniq i j k1 k2 v1 v2 hi hj hkeq
  | none =>
      cases hfree : firstFreeSlot bank with
      | none =>
          exact huniq
      | some idx =>
          intro i j k1 k2 v1 v2 hi hj hkeq
          dsimp [writeSlot] at hi hj
          by_cases hi_idx : i = idx
          · by_cases hj_idx : j = idx
            · exact hi_idx.trans hj_idx.symm
            · simp [hi_idx] at hi
              simp [hj_idx] at hj
              rcases hi with ⟨hk1, _⟩
              have hk2 : k2 = k := hkeq.symm.trans hk1.symm
              rw [hk2] at hj
              exact absurd hj (lookupSlot_none_absent bank k hlook j v2)
          · by_cases hj_idx : j = idx
            · simp [hi_idx] at hi
              simp [hj_idx] at hj
              rcases hj with ⟨hk2, _⟩
              have hk1 : k1 = k := hkeq.trans hk2.symm
              rw [hk1] at hi
              exact absurd hi (lookupSlot_none_absent bank k hlook i v1)
            · simp [hi_idx] at hi
              simp [hj_idx] at hj
              exact huniq i j k1 k2 v1 v2 hi hj hkeq

theorem camSwap_preserves_uniqueKeys {N : Nat} {Key Val : Type} [DecidableEq Key]
    (bank : CamBank N Key Val) (huniq : uniqueKeys bank) (a b : Key) :
    uniqueKeys (camSwap bank a b) := by
  dsimp [camSwap]
  by_cases hab : a = b
  · simp [hab]
    exact huniq
  · simp [hab]
    cases hla : lookupSlot bank a with
    | none => exact huniq
    | some ia =>
        cases hlb : lookupSlot bank b with
        | none => exact huniq
        | some ib =>
            rcases lookupSlot_some_key bank a ia hla with ⟨va0, hia0⟩
            rcases lookupSlot_some_key bank b ib hlb with ⟨vb0, hib0⟩
            dsimp only
            rw [hia0, hib0]
            dsimp only
            have hsame_key : ∀ (i : Fin N) (k' : Key) (v' : Val),
                writeSlot (writeSlot bank ia (some (a, vb0))) ib (some (b, va0)) i = some (k', v') →
                ∃ v_old : Val, bank i = some (k', v_old) := by
              intro i k' v' hwi
              dsimp [writeSlot] at hwi
              by_cases hib : i = ib
              · simp [hib] at hwi
                rcases hwi with ⟨hbk, _⟩
                rw [hib, ← hbk]
                exact ⟨vb0, hib0⟩
              · simp [hib] at hwi
                by_cases hia : i = ia
                · simp [hia] at hwi
                  rcases hwi with ⟨hak, _⟩
                  rw [hia, ← hak]
                  exact ⟨va0, hia0⟩
                · simp [hia] at hwi
                  exact ⟨v', hwi⟩
            intro i j k1 k2 v1 v2 hi hj hkeq
            rcases hsame_key i k1 v1 hi with ⟨vo1, hbi⟩
            rcases hsame_key j k2 v2 hj with ⟨vo2, hbj⟩
            exact huniq i j k1 k2 vo1 vo2 hbi hbj hkeq

theorem unique_keys_preserved {N : Nat} {Key Val : Type} [DecidableEq Key]
    (bank : CamBank N Key Val) (huniq : uniqueKeys bank) (op : CamOp Key Val) :
    uniqueKeys (camStep bank op) := by
  cases op with
  | keep =>
      exact huniq
  | set dst v =>
      exact camSet_preserves_uniqueKeys bank huniq dst v
  | copy dst src =>
      dsimp [camStep, camCopy]
      cases camLookup bank src with
      | none => exact huniq
      | some v => exact camSet_preserves_uniqueKeys bank huniq dst v
  | swap a b =>
      exact camSwap_preserves_uniqueKeys bank huniq a b

theorem emptyCamBank_uniqueKeys {N : Nat} {Key Val : Type} :
    uniqueKeys (@emptyCamBank N Key Val) := by
  intro i _ _ _ _ _ hi
  cases hi

theorem unique_keys_preserved_stream {N : Nat} {Key Val : Type} [DecidableEq Key]
    (bank : CamBank N Key Val) (ops : List (CamOp Key Val))
    (huniq : uniqueKeys bank) :
    uniqueKeys (camExec bank ops) ∧ (occupiedKeys (camExec bank ops)).Nodup := by
  induction ops generalizing bank with
  | nil =>
      exact ⟨huniq, unique_keys_implies_nodup bank huniq⟩
  | cons op rest ih =>
      exact ih (camStep bank op) (unique_keys_preserved bank huniq op)

def mapOpKey {Key Val : Type} (π : Key → Key) : EditOp Key Val → EditOp Key Val
  | EditOp.keep => EditOp.keep
  | EditOp.set dst v => EditOp.set (π dst) v
  | EditOp.copy dst src => EditOp.copy (π dst) (π src)
  | EditOp.swap a b => EditOp.swap (π a) (π b)

def mapOpKeys {Key Val : Type} (π : Key → Key) (ops : List (EditOp Key Val)) : List (EditOp Key Val) :=
  ops.map (mapOpKey π)

def renameState {Key Val : Type} (π_inv : Key → Key) (s : Key → Val) : Key → Val :=
  fun k => s (π_inv k)

theorem stepArray_renaming_equivariance {Key Val : Type} [DecidableEq Key]
    (π π_inv : Key → Key)
    (h_left : ∀ k, π_inv (π k) = k)
    (h_right : ∀ k, π (π_inv k) = k)
    (op : EditOp Key Val) (s : Key → Val) :
    stepArray (renameState π_inv s) (mapOpKey π op) = renameState π_inv (stepArray s op) := by
  have hiff : ∀ (k x : Key), k = π x ↔ π_inv k = x := by
    intro k x
    constructor
    · intro hk
      rw [hk, h_left]
    · intro hk
      rw [← hk, h_right]
  cases op with
  | keep =>
      rfl
  | set dst v =>
      funext k
      simp only [stepArray, mapOpKey, renameState, hiff]
  | copy dst src =>
      funext k
      simp only [stepArray, mapOpKey, renameState, hiff, h_left]
  | swap a b =>
      funext k
      simp only [stepArray, mapOpKey, renameState, hiff, h_left]

theorem exec_array_renaming_equivariance {Key Val : Type} [DecidableEq Key]
    (π π_inv : Key → Key)
    (h_left : ∀ k, π_inv (π k) = k)
    (h_right : ∀ k, π (π_inv k) = k)
    (ops : List (EditOp Key Val)) (s : Key → Val) :
    exec_array (mapOpKeys π ops) (renameState π_inv s) = renameState π_inv (exec_array ops s) := by
  induction ops generalizing s with
  | nil =>
      rfl
  | cons op rest ih =>
      dsimp [mapOpKeys, List.map, exec_array]
      rw [stepArray_renaming_equivariance π π_inv h_left h_right op s]
      exact ih (stepArray s op)

theorem renaming_equivariance {Key Val : Type} [DecidableEq Key]
    (π π_inv : Key → Key)
    (h_left : ∀ k, π_inv (π k) = k)
    (h_right : ∀ k, π (π_inv k) = k)
    (ops : List (EditOp Key Val)) (s : Key → Val) :
    exec_array (mapOpKeys π ops) (renameState π_inv s) = renameState π_inv (exec_array ops s) ∧
    exec_monoid (mapOpKeys π ops) (renameState π_inv s) = renameState π_inv (exec_monoid ops s) ∧
    (∀ k : Key, exec_array (mapOpKeys π ops) (renameState π_inv s) (π k) = exec_array ops s k) := by
  have harr := exec_array_renaming_equivariance π π_inv h_left h_right ops s
  refine ⟨harr, ?_, ?_⟩
  · rw [array_equivalence, array_equivalence]
    exact harr
  · intro k
    rw [harr]
    dsimp [renameState]
    rw [h_left]

end EditMonoid

#print axioms EditMonoid.monoid_assoc
#print axioms EditMonoid.array_equivalence
#print axioms EditMonoid.causal_footprint_exact
#print axioms EditMonoid.diag_expectation_zero_ghost
#print axioms EditMonoid.harvard_consult_invariance
#print axioms EditMonoid.harvard_consult_trace_invariance
#print axioms EditMonoid.nested_savepoint_rollback_exact
#print axioms EditMonoid.capacity_overflow_preserves_live
#print axioms EditMonoid.unique_keys_preserved
#print axioms EditMonoid.unique_keys_preserved_stream
#print axioms EditMonoid.renaming_equivariance
