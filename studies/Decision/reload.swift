let db = try SkillLibraryStore(path: ":memory:")
typealias Engine = EditableDecisionManifoldEngine
func loadBack(_ eng: Engine) throws -> Engine {
    eng.persistToState5(db)
    let item = db.listActiveCompiledTools().first { $0.language == "editable_manifold_v1" }!
    return try Engine(compiled: JSONDecoder().decode(CompiledEditableManifold.self, from: Data(item.code.utf8)))
}
func vector(_ i:Int)->[Double] { (0..<6).map { Double((i>>$0)&1) } }
let scores=(0..<64).map { i in let v=oracle(vector(i)); return penalty(v.scores,v.slacks) }
let win=scores.map { $0.firstIndex(of:$0.max()!)! }
for h in 0...6 {
 let tests=(0..<64).filter { $0.nonzeroBitCount<=h }
 let classes=Set((0..<64).map { m in tests.map { t in win[m ^ t] } })
 print("depth",h,classes.count)
}
let e = Engine.makeDefaultFamilyOutingEngine()
for i in [0,1,5] { _ = e.setEdit(variableIndex:i,value:1) }
_ = e.revokeEdit(variableIndex:0)
let r = try loadBack(e)
print("saved",e.activeDeltas,e.evaluate(deltas:e.activeDeltas).winningOption,"restored",r.activeDeltas,r.evaluate(deltas:r.activeDeltas).winningOption,"injected",r.evaluate(deltas:[1,1,0,0,0,1],autoProbeIfUncertified:false).winningOption)

var lost=0, changed=0, supplied=0
for m in 0..<64 {
    let a=Engine.makeDefaultFamilyOutingEngine()
    for i in 0..<6 where vector(m)[i]>0 { _=a.setEdit(variableIndex:i,value:1) }
    let b=try loadBack(a)
    if a.activeDeltas != b.activeDeltas {lost+=1}
    if b.evaluate(deltas:b.activeDeltas).winningIndex != win[m] {changed+=1}
    if b.evaluate(deltas:a.activeDeltas).winningIndex != win[m] {supplied+=1}
}
print(lost,changed,supplied)
precondition([lost,changed,supplied]==[63,60,0])
var legacy=[Int]()
var packed=[UInt8](repeating:0,count:16)
for m in 0..<64 {
    let v=vector(m)
    var s=oracle(v).scores
    s[0]+=28*v[0]*v[1]*v[5]
    s[3]-=22*v[0]*v[1]*v[5]
    if s.firstIndex(of:s.max()!)! != win[m] {legacy.append(m)}
    packed[m/4] |= UInt8(win[m]) << (2*(m%4))
}
print("changed score rules",legacy)
for j in 0..<64 {
    for k in 0..<64 {
        let index=j^k
        precondition(Int(packed[index/4] >> (2*(index%4)) & 3)==win[index])
    }
}
print("packed",packed)
var wrong=[Int](repeating:0,count:4),bad=wrong,uncert=wrong,scoreDiff=wrong
for m in 0..<64 {
 let a=Engine.makeDefaultFamilyOutingEngine()
 let u=vector(m)
 for i in 0..<6 where u[i]>0 { _=a.setEdit(variableIndex:i,value:1) }
 let b=try loadBack(a)
 let snap=b.manifold
 for j in 0..<6 {
    let v=vector(m ^ (1<<j))
    for k in 0...3 {
       let r=Engine(compiled:snap,oracle: k>=2 ? oracle:nil,slackPenaltyTransform:k%2==1 ? penalty:nil)
       for i in 0..<6 where u[i]>0 { _=r.setEdit(variableIndex:i,value:1) }
       let p=r.setEdit(variableIndex:j,value:v[j])
       if p.winningIndex != win[m ^ (1<<j)] {wrong[k]+=1; if p.certifiedSafe {bad[k]+=1}}
       if !p.certifiedSafe {uncert[k]+=1}
       if p.effectiveScores != scores[m ^ (1<<j)] {scoreDiff[k]+=1}
    }
 }
}
print("wrong",wrong,"badCert",bad,"uncertified",uncert,"scoreDiff",scoreDiff)
precondition(wrong==[18,18,0,0] && bad==[0,0,0,0] && scoreDiff==[172,116,96,0])
print("PASS")
