import Foundation
typealias Engine = EditableDecisionManifoldEngine
func fields(_ mask: Int) -> [Double] { (0..<6).map { Double((mask >> $0) & 1) } }
let dir = URL(fileURLWithPath:CommandLine.arguments[2])
if CommandLine.arguments[1]=="save" {
    for m in 0..<64 {
        let engine=Engine.makeDefaultFamilyOutingEngine()
        let c=engine.certifyForSafeEviction()
        precondition(c.certified && c.verifiedWorlds==64 && c.disagreements==0)
        for i in 0..<6 where fields(m)[i]>0 { _=engine.setEdit(variableIndex:i,value:1) }
        let name=UUID().uuidString
        let n=try engine.saveDurableSnapshot(to:dir.appendingPathComponent(name))
        print(name,m,n)
    }
} else {
    let files=try FileManager.default.contentsOfDirectory(at:dir,includingPropertiesForKeys:nil)
    precondition(files.count==64)
    for file in files {
        for mask in 0..<64 {
            let engine=try Engine.loadOfflinePostDeath(from:file)
            var val=engine.evaluate(deltas:engine.activeDeltas,autoProbeIfUncertified:false)
            for i in 0..<6 where mask & (1<<i) != 0 {
                val=engine.activeDeltas[i] == 0 ? engine.setEdit(variableIndex:i,value:1) : engine.revokeEdit(variableIndex:i)
            }
            print(file.lastPathComponent,mask,engine.activeDeltas.map{String(Int($0))}.joined(),val.winningIndex,val.effectiveScores.map{String(Int($0))}.joined(separator:","))
            precondition(val.effectiveScores.allSatisfy{$0.isFinite && $0.rounded()==$0} && engine.activeDeltas.allSatisfy{$0==0 || $0==1})
        }
    }
}
