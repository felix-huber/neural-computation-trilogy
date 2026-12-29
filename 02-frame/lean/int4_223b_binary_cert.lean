namespace Int4_223B_BinaryCert

set_option maxHeartbeats 4000000
set_option maxRecDepth 16384

def binarySha256 : String := "3d11a28c8adaa3ef06cbfe47b6471eb0684696cb0dde90cc07826120d2300c7a"
def sourceCkptSha256 : String := "1113df1186c5333bb8b085bab5405af079e3e09baabbb458dd4fe2289b0df75b"

def rawBytes223 : List Nat := [143, 136, 143, 136, 143, 136, 143, 152, 127, 120, 143, 151, 127, 120, 95, 232, 143, 129, 143, 120, 143, 136, 143, 129, 143, 136, 143, 136, 143, 136, 143, 136, 143, 152, 127, 137, 159, 135, 143, 119, 190, 24, 143, 143, 143, 137, 143, 136, 143, 129, 143, 136, 23, 143, 73, 252, 43, 251, 136, 24, 241, 136, 143, 129, 143, 24, 143, 248, 122, 26, 136, 31, 145, 218, 127, 70, 177, 168, 17, 225, 221, 236, 211, 50, 1, 255, 238, 51, 51, 51, 3, 129, 136, 248, 136, 136, 143, 136, 24, 248, 136, 136, 248, 129, 136, 143, 136, 136, 129, 129, 136, 143, 136, 15, 15, 17, 52, 139, 50, 107, 51, 82, 52, 252, 51, 190, 51, 33, 53, 178, 47, 115, 48, 25, 53, 226, 51, 127, 48, 241, 54, 36, 53, 20, 52, 204, 52, 137, 52, 44, 52, 62, 51, 137, 54, 20, 48, 52, 48, 104, 52, 23, 52, 254, 48, 147, 53, 85, 47, 252, 48, 8, 52, 97, 53, 175, 49, 134, 49, 214, 50, 238, 52, 72, 52, 29, 52, 33, 50, 101, 52, 243, 54, 202, 55, 50, 51, 244, 50, 180, 49, 213, 50, 108, 49, 85, 50, 222, 50, 57, 50, 211, 49, 233, 49, 170, 50, 232, 49, 73, 60, 244, 56]

def unitQ24 : Int := 16777216
def unitQ48 : Int := 281474976710656

def byteAt (bs : List Nat) (i : Nat) : Nat :=
  bs.getD i 0

def unpackInt4Nibble (bs : List Nat) (base idx : Nat) : Int :=
  let b := byteAt bs (base + idx / 2)
  let nib := if idx % 2 == 0 then b % 16 else (b / 16) % 16
  Int.ofNat nib - 8

def getVec4 (bs : List Nat) (base row : Nat) : List Int :=
  [unpackInt4Nibble bs base (4 * row), unpackInt4Nibble bs base (4 * row + 1),
   unpackInt4Nibble bs base (4 * row + 2), unpackInt4Nibble bs base (4 * row + 3)]

def getI (xs : List Int) (i : Nat) : Int :=
  xs.getD i 0

def vecNormSq (v : List Int) : Int :=
  let a := getI v 0; let b := getI v 1; let c := getI v 2; let d := getI v 3
  a * a + b * b + c * c + d * d

def fp16ValidPosNormal (bs : List Nat) (off : Nat) : Bool :=
  let u16 := byteAt bs off + 256 * byteAt bs (off + 1)
  let sign := u16 / 32768
  let exp := (u16 / 1024) % 32
  sign == 0 && 1 <= exp && exp <= 30

def fp16ToQ24 (bs : List Nat) (off : Nat) : Int :=
  let u16 := byteAt bs off + 256 * byteAt bs (off + 1)
  let exp := (u16 / 1024) % 32
  let mant := u16 % 1024
  Int.ofNat ((1024 + mant) * (2 ^ (exp - 1)))

def quatLeftInt (q : List Int) : List (List Int) :=
  let w := getI q 0; let x := getI q 1; let y := getI q 2; let z := getI q 3
  [[w, -x, -y, -z], [x, w, -z, y], [y, z, w, -x], [z, -y, x, w]]

def quatRightInt (q : List Int) : List (List Int) :=
  let w := getI q 0; let x := getI q 1; let y := getI q 2; let z := getI q 3
  [[w, -x, -y, -z], [x, w, z, -y], [y, -z, w, x], [z, y, -x, w]]

def reflInt (v : List Int) (g : Int) : List (List Int) :=
  let v0 := getI v 0; let v1 := getI v 1; let v2 := getI v 2; let v3 := getI v 3
  let nv2 := v0 * v0 + v1 * v1 + v2 * v2 + v3 * v3
  if nv2 == 0 || g == 0 then
    [[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1]]
  else
    [ [nv2 - 2 * v0 * v0, -2 * v0 * v1, -2 * v0 * v2, -2 * v0 * v3],
      [-2 * v1 * v0, nv2 - 2 * v1 * v1, -2 * v1 * v2, -2 * v1 * v3],
      [-2 * v2 * v0, -2 * v2 * v1, nv2 - 2 * v2 * v2, -2 * v2 * v3],
      [-2 * v3 * v0, -2 * v3 * v1, -2 * v3 * v2, nv2 - 2 * v3 * v3] ]

def matEntry (m : List (List Int)) (r c : Nat) : Int :=
  getI (m.getD r []) c

def matMul4 (a b : List (List Int)) : List (List Int) :=
  [0, 1, 2, 3].map fun r =>
    [0, 1, 2, 3].map fun c =>
      matEntry a r 0 * matEntry b 0 c + matEntry a r 1 * matEntry b 1 c +
      matEntry a r 2 * matEntry b 2 c + matEntry a r 3 * matEntry b 3 c

def absI (x : Int) : Int := if x >= 0 then x else -x

def allPerms4 : List (List Nat) := [[0, 1, 2, 3], [0, 1, 3, 2], [0, 2, 1, 3], [0, 2, 3, 1], [0, 3, 1, 2], [0, 3, 2, 1], [1, 0, 2, 3], [1, 0, 3, 2], [1, 2, 0, 3], [1, 2, 3, 0], [1, 3, 0, 2], [1, 3, 2, 0], [2, 0, 1, 3], [2, 0, 3, 1], [2, 1, 0, 3], [2, 1, 3, 0], [2, 3, 0, 1], [2, 3, 1, 0], [3, 0, 1, 2], [3, 0, 2, 1], [3, 1, 0, 2], [3, 1, 2, 0], [3, 2, 0, 1], [3, 2, 1, 0]]

def permScore (m : List (List Int)) (p : List Nat) : Int :=
  absI (matEntry m 0 (p.getD 0 0)) +
  absI (matEntry m 1 (p.getD 1 0)) +
  absI (matEntry m 2 (p.getD 2 0)) +
  absI (matEntry m 3 (p.getD 3 0))

def bestAndSecondPermAux (m : List (List Int)) (bestP : List Nat) (bestS secondS : Int) :
    List (List Nat) → List Nat × Int
  | [] => (bestP, bestS - secondS)
  | p :: ps =>
      let s := permScore m p
      if s > bestS then bestAndSecondPermAux m p s bestS ps
      else if s > secondS then bestAndSecondPermAux m bestP bestS s ps
      else bestAndSecondPermAux m bestP bestS secondS ps

def opMatInt (bs : List Nat) (op : Nat) : List (List Int) :=
  let ql := getVec4 bs 0 op
  let qr := getVec4 bs 26 op
  let vr := getVec4 bs 52 op
  let gr := if unpackInt4Nibble bs 78 op >= 0 then 1 else 0
  matMul4 (matMul4 (quatLeftInt ql) (reflInt vr gr)) (quatRightInt qr)

def unpackedOpPermWithMargin (bs : List Nat) (op : Nat) : List Nat × Int :=
  let m := opMatInt bs op
  bestAndSecondPermAux m [0, 1, 2, 3] (-1) (-2) allPerms4

def unpackedOpPerm (bs : List Nat) (op : Nat) : List Nat :=
  (unpackedOpPermWithMargin bs op).1

def opPermMargin (bs : List Nat) (op : Nat) : Int :=
  (unpackedOpPermWithMargin bs op).2

def unpackedWriteAxisWithMargin (bs : List Nat) (r : Nat) : Nat × Int :=
  let w := getVec4 bs 91 r
  let a0 := absI (getI w 0); let a1 := absI (getI w 1)
  let a2 := absI (getI w 2); let a3 := absI (getI w 3)
  let step1 : Nat × Int × Int := if a1 > a0 then (1, a1, a0) else (0, a0, a1)
  let step2 : Nat × Int × Int :=
    if a2 > step1.2.1 then (2, a2, step1.2.1)
    else if a2 > step1.2.2 then (step1.1, step1.2.1, a2)
    else step1
  let step3 : Nat × Int × Int :=
    if a3 > step2.2.1 then (3, a3, step2.2.1)
    else if a3 > step2.2.2 then (step2.1, step2.2.1, a3)
    else step2
  (step3.1, step3.2.1 - step3.2.2)

def unpackedWriteAxis (bs : List Nat) (r : Nat) : Nat :=
  (unpackedWriteAxisWithMargin bs r).1

def writeAxisMargin (bs : List Nat) (r : Nat) : Int :=
  (unpackedWriteAxisWithMargin bs r).2

def wgScaleQ24 (bs : List Nat) : Int := fp16ToQ24 bs 195
def msRawQ24 (bs : List Nat) : Int := unpackInt4Nibble bs 113 0 * fp16ToQ24 bs 219
def mbRawQ24 (bs : List Nat) : Int := unpackInt4Nibble bs 114 0 * fp16ToQ24 bs 221
def scaleLoQ24 (bs : List Nat) : Int := msRawQ24 bs + unitQ24
def biasLoQ24 (bs : List Nat) : Int := mbRawQ24 bs
def biasHiQ24 (bs : List Nat) : Int := mbRawQ24 bs + unitQ24

def unpackedWriteGateQ24 (bs : List Nat) (op : Nat) : Int :=
  unpackInt4Nibble bs 85 op * wgScaleQ24 bs

def unpackedWriteGateBinary (bs : List Nat) (op : Nat) : Bool :=
  decide (scaleLoQ24 bs * unpackedWriteGateQ24 bs op - biasHiQ24 bs * unitQ24 >= unitQ48)

def swapPairPerm (i j : Nat) : List Nat :=
  [0, 1, 2, 3].map fun r => if r == i then j else if r == j then i else r

def expectedOpPerm (op : Nat) : List Nat :=
  match op with
  | 4 => swapPairPerm 0 1
  | 5 => swapPairPerm 0 2
  | 6 => swapPairPerm 0 3
  | 7 => swapPairPerm 1 2
  | 8 => swapPairPerm 1 3
  | 9 => swapPairPerm 2 3
  | 11 => swapPairPerm 0 2
  | _ => [0, 1, 2, 3]

theorem binary_223b_layout_and_scales_valid :
    rawBytes223.length = 223 ∧
    rawBytes223.all (fun b => b < 256) = true ∧
    byteAt rawBytes223 84 / 16 = 0 ∧
    byteAt rawBytes223 90 / 16 = 0 ∧
    byteAt rawBytes223 113 / 16 = 0 ∧
    byteAt rawBytes223 114 / 16 = 0 ∧
    (List.range 54).all (fun k => fp16ValidPosNormal rawBytes223 (115 + 2 * k)) = true ∧
    (List.range 13).all (fun op =>
      decide (vecNormSq (getVec4 rawBytes223 0 op) > 0) &&
      decide (vecNormSq (getVec4 rawBytes223 26 op) > 0) &&
      decide (vecNormSq (getVec4 rawBytes223 52 op) > 0)) = true := by
  decide

theorem binary_223b_sparsemax_enclosure_exact :
    msRawQ24 rawBytes223 >= 0 ∧
    mbRawQ24 rawBytes223 >= 0 ∧
    scaleLoQ24 rawBytes223 - biasHiQ24 rawBytes223 >= unitQ24 ∧
    -biasLoQ24 rawBytes223 <= -unitQ24 ∧
    scaleLoQ24 rawBytes223 >= unitQ24 := by
  decide

theorem binary_223b_write_gates_enclosure_exact :
    (∀ r : Fin 4,
      unpackedWriteGateQ24 rawBytes223 r.val > 0 ∧
      scaleLoQ24 rawBytes223 * unpackedWriteGateQ24 rawBytes223 r.val - biasHiQ24 rawBytes223 * unitQ24 >= unitQ48) ∧
    (∀ o : Fin 7,
      unpackedWriteGateQ24 rawBytes223 (4 + o.val) < 0 ∧
      scaleLoQ24 rawBytes223 * unpackedWriteGateQ24 rawBytes223 (4 + o.val) - biasLoQ24 rawBytes223 * unitQ24 <= -unitQ48) := by
  decide

theorem binary_223b_write_axis_strict_unique :
    ∀ r : Fin 4,
      unpackedWriteAxis rawBytes223 r.val = r.val ∧
      writeAxisMargin rawBytes223 r.val > 0 := by
  decide

theorem binary_223b_op_perms_strict_unique :
    ∀ op : Fin 13,
      unpackedOpPerm rawBytes223 op.val = expectedOpPerm op.val ∧
      opPermMargin rawBytes223 op.val > 0 := by
  decide

inductive Inst where
  | write (r : Fin 4) (v : Nat)
  | swap (sw : Fin 6)
  | noop
  | condBranch

def swapReg (a b : Fin 4) (f : Fin 4 → α) (r : Fin 4) : α :=
  if r == a then f b else if r == b then f a else f r

def swapFinPair (sw : Fin 6) : Fin 4 × Fin 4 :=
  match sw with
  | ⟨0, _⟩ => (⟨0, by decide⟩, ⟨1, by decide⟩)
  | ⟨1, _⟩ => (⟨0, by decide⟩, ⟨2, by decide⟩)
  | ⟨2, _⟩ => (⟨0, by decide⟩, ⟨3, by decide⟩)
  | ⟨3, _⟩ => (⟨1, by decide⟩, ⟨2, by decide⟩)
  | ⟨4, _⟩ => (⟨1, by decide⟩, ⟨3, by decide⟩)
  | ⟨5, _⟩ => (⟨2, by decide⟩, ⟨3, by decide⟩)

def permToFn (p : List Nat) (r : Fin 4) : Fin 4 :=
  let v := p.getD r.val 0
  if h : v < 4 then ⟨v, h⟩ else ⟨0, by decide⟩

def applyOpFrame (bs : List Nat) (op : Fin 13) (p : Fin 4 → Fin 4) : Fin 4 → Fin 4 :=
  fun r => p (permToFn (unpackedOpPerm bs op.val) r)

def writeBank (bank : Fin 4 → Nat) (slot : Fin 4) (v : Nat) (k : Fin 4) : Nat :=
  if k == slot then v else bank k

def neuralStep (bs : List Nat) (st : (Fin 4 → Fin 4) × (Fin 4 → Nat)) (inst : Inst) :
    (Fin 4 → Fin 4) × (Fin 4 → Nat) :=
  let (p, bank) := st
  match inst with
  | Inst.write r v =>
      let op : Fin 13 := ⟨r.val, by omega⟩
      let p' := applyOpFrame bs op p
      let wSlot : Fin 4 :=
        let a := unpackedWriteAxis bs r.val
        if h : a < 4 then p' ⟨a, h⟩ else p' r
      let bank' := if unpackedWriteGateBinary bs r.val then writeBank bank wSlot v else bank
      (p', bank')
  | Inst.swap sw =>
      let op : Fin 13 := ⟨4 + sw.val, by omega⟩
      (applyOpFrame bs op p, bank)
  | Inst.noop =>
      (applyOpFrame bs ⟨10, by decide⟩ p, bank)
  | Inst.condBranch =>
      let v0 := bank (p ⟨0, by decide⟩)
      let v1 := bank (p ⟨1, by decide⟩)
      let op : Fin 13 := if v0 % 2 == v1 % 2 then ⟨11, by decide⟩ else ⟨12, by decide⟩
      (applyOpFrame bs op p, bank)

def refStep (regs : Fin 4 → Nat) (inst : Inst) : Fin 4 → Nat :=
  match inst with
  | Inst.write r v => fun x => if x == r then v else regs x
  | Inst.swap sw =>
      let (a, b) := swapFinPair sw
      swapReg a b regs
  | Inst.noop => regs
  | Inst.condBranch =>
      if regs ⟨0, by decide⟩ % 2 == regs ⟨1, by decide⟩ % 2 then
        swapReg ⟨0, by decide⟩ ⟨2, by decide⟩ regs
      else
        regs

def neuralRun (bs : List Nat) (st : (Fin 4 → Fin 4) × (Fin 4 → Nat)) : List Inst → (Fin 4 → Fin 4) × (Fin 4 → Nat)
  | [] => st
  | i :: is => neuralRun bs (neuralStep bs st i) is

def refRun (regs : Fin 4 → Nat) : List Inst → (Fin 4 → Nat)
  | [] => regs
  | i :: is => refRun (refStep regs i) is

def neuralExec (bs : List Nat) (prog : List Inst) (q : Fin 4) : Nat :=
  let (p, bank) := neuralRun bs (id, fun _ => 0) prog
  bank (p q)

def refExec (prog : List Inst) (q : Fin 4) : Nat :=
  refRun (fun _ => 0) prog q

def IsBij (p : Fin 4 → Fin 4) : Prop :=
  ∀ a b : Fin 4, p a = p b → a = b

def Aligned (p : Fin 4 → Fin 4) (bank : Fin 4 → Nat) (regs : Fin 4 → Nat) : Prop :=
  IsBij p ∧ ∀ r : Fin 4, bank (p r) = regs r

theorem expected_id_fn (op : Fin 13) (h : unpackedOpPerm rawBytes223 op.val = [0, 1, 2, 3]) :
    ∀ r : Fin 4, permToFn (unpackedOpPerm rawBytes223 op.val) r = r := by
  rw [h]
  decide

theorem swap_perm_matches (sw : Fin 6) :
    ∀ r : Fin 4,
      let (a, b) := swapFinPair sw
      permToFn (unpackedOpPerm rawBytes223 (4 + sw.val)) r =
        if r == a then b else if r == b then a else r := by
  have h0 : unpackedOpPerm rawBytes223 4 = expectedOpPerm 4 := (binary_223b_op_perms_strict_unique ⟨4, by decide⟩).1
  have h1 : unpackedOpPerm rawBytes223 5 = expectedOpPerm 5 := (binary_223b_op_perms_strict_unique ⟨5, by decide⟩).1
  have h2 : unpackedOpPerm rawBytes223 6 = expectedOpPerm 6 := (binary_223b_op_perms_strict_unique ⟨6, by decide⟩).1
  have h3 : unpackedOpPerm rawBytes223 7 = expectedOpPerm 7 := (binary_223b_op_perms_strict_unique ⟨7, by decide⟩).1
  have h4 : unpackedOpPerm rawBytes223 8 = expectedOpPerm 8 := (binary_223b_op_perms_strict_unique ⟨8, by decide⟩).1
  have h5 : unpackedOpPerm rawBytes223 9 = expectedOpPerm 9 := (binary_223b_op_perms_strict_unique ⟨9, by decide⟩).1
  match sw with
  | ⟨0, _⟩ => change ∀ r : Fin 4, permToFn (unpackedOpPerm rawBytes223 4) r = _; rw [h0]; decide
  | ⟨1, _⟩ => change ∀ r : Fin 4, permToFn (unpackedOpPerm rawBytes223 5) r = _; rw [h1]; decide
  | ⟨2, _⟩ => change ∀ r : Fin 4, permToFn (unpackedOpPerm rawBytes223 6) r = _; rw [h2]; decide
  | ⟨3, _⟩ => change ∀ r : Fin 4, permToFn (unpackedOpPerm rawBytes223 7) r = _; rw [h3]; decide
  | ⟨4, _⟩ => change ∀ r : Fin 4, permToFn (unpackedOpPerm rawBytes223 8) r = _; rw [h4]; decide
  | ⟨5, _⟩ => change ∀ r : Fin 4, permToFn (unpackedOpPerm rawBytes223 9) r = _; rw [h5]; decide

theorem branch_taken_perm_matches :
    ∀ r : Fin 4,
      permToFn (unpackedOpPerm rawBytes223 11) r =
        if r == (⟨0, by decide⟩ : Fin 4) then ⟨2, by decide⟩
        else if r == (⟨2, by decide⟩ : Fin 4) then ⟨0, by decide⟩
        else r := by
  have h : unpackedOpPerm rawBytes223 11 = expectedOpPerm 11 := (binary_223b_op_perms_strict_unique ⟨11, by decide⟩).1
  rw [h]
  decide

theorem swap_involutive_inj :
    ∀ a b x y : Fin 4,
      (if x == a then b else if x == b then a else x) =
      (if y == a then b else if y == b then a else y) → x = y := by
  decide

theorem swapReg_isBij (a b : Fin 4) (p : Fin 4 → Fin 4) (hP : IsBij p) :
    IsBij (swapReg a b p) := by
  intro x y hxy
  have hxy' : p (if x == a then b else if x == b then a else x) =
              p (if y == a then b else if y == b then a else y) := by
    simp only [swapReg] at hxy
    by_cases hxa : x == a <;> by_cases hxb : x == b <;> by_cases hya : y == a <;> by_cases hyb : y == b <;> simp_all
  exact swap_involutive_inj a b x y (hP _ _ hxy')

theorem write_op_is_id (r : Fin 4) : unpackedOpPerm rawBytes223 r.val = [0, 1, 2, 3] := by
  have h0 := (binary_223b_op_perms_strict_unique ⟨0, by decide⟩).1
  have h1 := (binary_223b_op_perms_strict_unique ⟨1, by decide⟩).1
  have h2 := (binary_223b_op_perms_strict_unique ⟨2, by decide⟩).1
  have h3 := (binary_223b_op_perms_strict_unique ⟨3, by decide⟩).1
  match r with
  | ⟨0, _⟩ => exact h0
  | ⟨1, _⟩ => exact h1
  | ⟨2, _⟩ => exact h2
  | ⟨3, _⟩ => exact h3

theorem neuralStep_preserves_aligned (p : Fin 4 → Fin 4) (bank regs : Fin 4 → Nat) (inst : Inst)
    (h : Aligned p bank regs) :
    let (p', bank') := neuralStep rawBytes223 (p, bank) inst
    Aligned p' bank' (refStep regs inst) := by
  rcases h with ⟨hBij, hAlign⟩
  cases inst with
  | write r v =>
      have hop : unpackedOpPerm rawBytes223 r.val = [0, 1, 2, 3] := write_op_is_id r
      have hP' : applyOpFrame rawBytes223 ⟨r.val, by omega⟩ p = p := by
        funext x
        simp [applyOpFrame, expected_id_fn ⟨r.val, by omega⟩ hop x]
      have hwg : unpackedWriteGateBinary rawBytes223 r.val = true := by
        have h1 := (binary_223b_write_gates_enclosure_exact.1 r).2
        simp [unpackedWriteGateBinary, h1]
      have hwa : unpackedWriteAxis rawBytes223 r.val = r.val := (binary_223b_write_axis_strict_unique r).1
      simp only [neuralStep, refStep, hP', hwg, hwa, r.isLt, dite_true, Fin.eta]
      refine ⟨hBij, ?_⟩
      intro x
      by_cases hxr : x = r
      · subst hxr
        simp [writeBank]
      · have hne : p x ≠ p r := fun heq => hxr (hBij x r heq)
        have hb1 : (p x == p r) = false := beq_false_of_ne hne
        have hb2 : (x == r) = false := beq_false_of_ne hxr
        simp [writeBank, hb1, hb2, hAlign x]
  | swap sw =>
      have hP' : applyOpFrame rawBytes223 ⟨4 + sw.val, by omega⟩ p = swapReg (swapFinPair sw).1 (swapFinPair sw).2 p := by
        funext x
        have hs := swap_perm_matches sw x
        simp only [applyOpFrame, swapReg]
        rcases hpair : swapFinPair sw with ⟨a, b⟩
        rw [hpair] at hs
        simp only [hs]
        by_cases hxa : x == a <;> by_cases hxb : x == b <;> simp [hxa, hxb]
      simp only [neuralStep, refStep, hP']
      rcases hpair : swapFinPair sw with ⟨a, b⟩
      refine ⟨swapReg_isBij a b p hBij, ?_⟩
      intro x
      simp only [swapReg]
      by_cases hxa : x == a <;> by_cases hxb : x == b <;> simp [hxa, hxb, hAlign]
  | noop =>
      have hop : unpackedOpPerm rawBytes223 10 = [0, 1, 2, 3] := (binary_223b_op_perms_strict_unique ⟨10, by decide⟩).1
      have hP' : applyOpFrame rawBytes223 ⟨10, by decide⟩ p = p := by
        funext x
        simp [applyOpFrame, expected_id_fn ⟨10, by decide⟩ hop x]
      simp only [neuralStep, refStep, hP']
      exact ⟨hBij, hAlign⟩
  | condBranch =>
      simp only [neuralStep, refStep, hAlign ⟨0, by decide⟩, hAlign ⟨1, by decide⟩]
      by_cases hc : (regs ⟨0, by decide⟩ % 2 == regs ⟨1, by decide⟩ % 2) = true
      · simp only [hc, ite_true]
        have hP' : applyOpFrame rawBytes223 ⟨11, by decide⟩ p = swapReg ⟨0, by decide⟩ ⟨2, by decide⟩ p := by
          funext x
          have hs := branch_taken_perm_matches x
          simp only [applyOpFrame, swapReg, hs]
          by_cases hx0 : x = 0 <;> by_cases hx2 : x = 2 <;> simp [hx0, hx2]
        rw [hP']
        refine ⟨swapReg_isBij ⟨0, by decide⟩ ⟨2, by decide⟩ p hBij, ?_⟩
        intro x
        simp only [swapReg]
        by_cases hx0 : x = 0 <;> by_cases hx2 : x = 2 <;> simp [hx0, hx2, hAlign]
      · simp only [hc, Bool.false_eq_true, ite_false]
        have hop : unpackedOpPerm rawBytes223 12 = [0, 1, 2, 3] := (binary_223b_op_perms_strict_unique ⟨12, by decide⟩).1
        have hP' : applyOpFrame rawBytes223 ⟨12, by decide⟩ p = p := by
          funext x
          simp [applyOpFrame, expected_id_fn ⟨12, by decide⟩ hop x]
        rw [hP']
        exact ⟨hBij, hAlign⟩

theorem neuralRun_preserves_aligned (prog : List Inst) :
    ∀ p bank regs, Aligned p bank regs →
      let (p', bank') := neuralRun rawBytes223 (p, bank) prog
      Aligned p' bank' (refRun regs prog) := by
  induction prog with
  | nil =>
      intro p bank regs h
      exact h
  | cons inst rest ih =>
      intro p bank regs h
      have h1 := neuralStep_preserves_aligned p bank regs inst h
      rcases hst : neuralStep rawBytes223 (p, bank) inst with ⟨p1, bank1⟩
      rw [hst] at h1
      simpa [neuralRun, refRun, hst] using ih p1 bank1 (refStep regs inst) h1

theorem binary_223b_exec_exact_all_programs (prog : List Inst) (q : Fin 4) :
    neuralExec rawBytes223 prog q = refExec prog q := by
  have h0 : Aligned id (fun _ => 0) (fun _ => 0) := by
    refine ⟨fun a b hab => hab, fun _ => rfl⟩
  have hfin := neuralRun_preserves_aligned prog id (fun _ => 0) (fun _ => 0) h0
  rcases hrun : neuralRun rawBytes223 (id, fun _ => 0) prog with ⟨pf, bankf⟩
  rw [hrun] at hfin
  simpa [neuralExec, refExec, hrun] using hfin.2 q

def concreteTestVectors : List (List Inst × Fin 4 × Nat) :=
  [([Inst.write ⟨0, by decide⟩ 100, Inst.write ⟨1, by decide⟩ 200, Inst.write ⟨2, by decide⟩ 301, Inst.write ⟨3, by decide⟩ 401, Inst.condBranch, Inst.swap ⟨3, by decide⟩, Inst.noop, Inst.swap ⟨5, by decide⟩], (⟨0, by decide⟩ : Fin 4), 301), ([Inst.write ⟨0, by decide⟩ 101, Inst.write ⟨1, by decide⟩ 200, Inst.write ⟨2, by decide⟩ 301, Inst.write ⟨3, by decide⟩ 401, Inst.condBranch, Inst.swap ⟨3, by decide⟩, Inst.noop, Inst.swap ⟨5, by decide⟩], (⟨0, by decide⟩ : Fin 4), 101), ([Inst.write ⟨0, by decide⟩ 100, Inst.write ⟨1, by decide⟩ 200, Inst.write ⟨2, by decide⟩ 301, Inst.write ⟨3, by decide⟩ 401, Inst.condBranch, Inst.swap ⟨3, by decide⟩, Inst.noop, Inst.swap ⟨5, by decide⟩], (⟨2, by decide⟩ : Fin 4), 401), ([Inst.write ⟨0, by decide⟩ 101, Inst.write ⟨1, by decide⟩ 200, Inst.write ⟨2, by decide⟩ 301, Inst.write ⟨3, by decide⟩ 401, Inst.condBranch, Inst.swap ⟨3, by decide⟩, Inst.noop, Inst.swap ⟨5, by decide⟩], (⟨2, by decide⟩ : Fin 4), 401), ([Inst.write ⟨0, by decide⟩ 11, Inst.write ⟨1, by decide⟩ 22, Inst.write ⟨2, by decide⟩ 33, Inst.write ⟨3, by decide⟩ 44, Inst.swap ⟨0, by decide⟩, Inst.swap ⟨4, by decide⟩, Inst.write ⟨1, by decide⟩ 99, Inst.swap ⟨2, by decide⟩], (⟨3, by decide⟩ : Fin 4), 22), ([Inst.write ⟨0, by decide⟩ 7, Inst.write ⟨1, by decide⟩ 9, Inst.write ⟨2, by decide⟩ 14, Inst.write ⟨3, by decide⟩ 28, Inst.condBranch, Inst.condBranch, Inst.swap ⟨1, by decide⟩, Inst.write ⟨2, by decide⟩ 77], (⟨0, by decide⟩ : Fin 4), 7), ([Inst.write ⟨0, by decide⟩ 5, Inst.write ⟨1, by decide⟩ 8, Inst.write ⟨2, by decide⟩ 13, Inst.write ⟨3, by decide⟩ 21, Inst.swap ⟨0, by decide⟩, Inst.swap ⟨1, by decide⟩, Inst.swap ⟨2, by decide⟩, Inst.swap ⟨3, by decide⟩, Inst.swap ⟨4, by decide⟩, Inst.swap ⟨5, by decide⟩], (⟨1, by decide⟩ : Fin 4), 13), ([Inst.write ⟨0, by decide⟩ 123456, Inst.write ⟨1, by decide⟩ 654321, Inst.write ⟨2, by decide⟩ 777777, Inst.write ⟨3, by decide⟩ 888888, Inst.condBranch, Inst.write ⟨0, by decide⟩ 999999, Inst.swap ⟨0, by decide⟩, Inst.condBranch], (⟨2, by decide⟩ : Fin 4), 654321)]

theorem binary_223b_concrete_vectors_match_runtime :
    concreteTestVectors.length = 8 ∧
    concreteTestVectors.all (fun tv =>
      neuralExec rawBytes223 tv.1 tv.2.1 == tv.2.2 &&
      refExec tv.1 tv.2.1 == tv.2.2) = true := by
  decide

def cfBaseProg : List Inst := [Inst.write ⟨0, by decide⟩ 100, Inst.write ⟨1, by decide⟩ 200, Inst.write ⟨2, by decide⟩ 301, Inst.write ⟨3, by decide⟩ 401, Inst.condBranch, Inst.swap ⟨3, by decide⟩, Inst.noop, Inst.swap ⟨5, by decide⟩]
def cfFlipProg : List Inst := [Inst.write ⟨0, by decide⟩ 101, Inst.write ⟨1, by decide⟩ 200, Inst.write ⟨2, by decide⟩ 301, Inst.write ⟨3, by decide⟩ 401, Inst.condBranch, Inst.swap ⟨3, by decide⟩, Inst.noop, Inst.swap ⟨5, by decide⟩]

theorem interior_guard_flip_counterfactual_separation :
    neuralExec rawBytes223 cfBaseProg ⟨0, by decide⟩ ≠
    neuralExec rawBytes223 cfFlipProg ⟨0, by decide⟩ ∧
    neuralExec rawBytes223 cfBaseProg ⟨0, by decide⟩ = refExec cfBaseProg ⟨0, by decide⟩ ∧
    neuralExec rawBytes223 cfFlipProg ⟨0, by decide⟩ = refExec cfFlipProg ⟨0, by decide⟩ := by
  decide

#print axioms binary_223b_layout_and_scales_valid
#print axioms binary_223b_sparsemax_enclosure_exact
#print axioms binary_223b_write_gates_enclosure_exact
#print axioms binary_223b_write_axis_strict_unique
#print axioms binary_223b_op_perms_strict_unique
#print axioms binary_223b_exec_exact_all_programs
#print axioms binary_223b_concrete_vectors_match_runtime
#print axioms interior_guard_flip_counterfactual_separation

end Int4_223B_BinaryCert
