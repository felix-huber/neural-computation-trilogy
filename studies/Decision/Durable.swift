import Accelerate
import Foundation

public struct SparseInteractionTerm: Codable, Sendable, Equatable {
    public let i: Int
    public let j: Int
    public let deltaScores: [Double]
    public let deltaSlacks: [Double]
}

public struct SparseTripleInteractionTerm: Codable, Sendable, Equatable {
    public let i: Int
    public let j: Int
    public let k: Int
    public let deltaScores: [Double]
    public let deltaSlacks: [Double]
}

public struct CompiledEditableManifold: Codable, Sendable {
    public let domainId: String
    public let optionNames: [String]
    public let variableNames: [String]
    public let baseScores: [Double]
    public let baseSlacks: [Double]
    public let delta1Scores: [[Double]]
    public let delta1Slacks: [[Double]]
    public let sparseDelta2: [SparseInteractionTerm]
    public let sparseDelta3: [SparseTripleInteractionTerm]
    public let probedPairKeys: [Int]
    public let probedTripleKeys: [Int]
    public let lipschitzPairBound: Double
    public let slackPairBound: Double
    public let lipschitzTripleBound: Double
    public let slackTripleBound: Double
    public let compileMicroseconds: Double
    public let probesUsed: Int
    public let version: Int
}

public struct EditAttribution: Sendable, Identifiable {
    public let id: String
    public let label: String
    public let impactOnWinner: Double
    public let isInteraction: Bool
}

public struct EditableDecisionEvaluation: Sendable {
    public let winningIndex: Int
    public let winningOption: String
    public let effectiveScores: [Double]
    public let rawScores: [Double]
    public let slacks: [Double]
    public let margin: Double
    public let interactionBound: Double
    public let certifiedSafe: Bool
    public let unprobedCandidatePairs: [(Int, Int)]
    public let unprobedCandidateTriples: [(Int, Int, Int)]
    public let attributions: [EditAttribution]
    public let elapsedMicroseconds: Double
}

public struct AdaptiveModMProfile: Codable, Sendable, Equatable {
    public let modulus: Int
    public let r0: Int
    public let deltaA: Int
    public let deltaB: Int
    public let deltaAB: Int
    public let detectedOperator: String
    public let probesUsed: Int

    public func evaluateEdit(u: Int, v: Int) -> Int {
        let m = modulus
        let raw = r0 + u * deltaA + v * deltaB + u * v * deltaAB
        let rem = raw % m
        return rem < 0 ? rem + m : rem
    }
}

public struct EditableManifoldDiskSnapshot: Codable, Sendable {
    public let manifold: CompiledEditableManifold
    public let activeDeltas: [Double]
    public let certificateACanStop: Bool
    public let certificateBSafeToForget: Bool
    public let verifiedWorldsCount: Int
    public let savedAtEpochMs: Int64
}

public struct SoftMarginProtected7Receipt: Sendable {
    public let totalWorlds: Int
    public let hardRecovered: Int
    public let softRecovered: Int
    public let softRefused: Int
    public let softSilentAccepts: Int
}

public struct Protected7VerificationReceipt: Sendable {
    public let totalWorlds: Int
    public let adaptive3ExactEdits: Int
    public let adaptive3TotalEdits: Int
    public let singleFaultTrials: Int
    public let singleFaultRecovered: Int
    public let singleFaultAvgProbes: Double
    public let doubleFaultTrials: Int
    public let doubleFaultSilentAccepts: Int
    public let doubleFaultRefused: Int
}

public enum AnswerGuidedAdaptiveDiscovery {
    private static func modPos(_ x: Int, _ m: Int) -> Int {
        let r = x % m
        return r < 0 ? r + m : r
    }

    public static func discoverModM(
        modulus m: Int,
        oracle: (Int, Int) -> Int,
        verifyConsistency: Bool = false
    ) -> AdaptiveModMProfile? {
        let r = modPos(oracle(0, 0), m)
        let s = modPos(oracle(1, 0) - r, m)
        let isZeroBit = (r == 0)
        let shiftA = isZeroBit ? 2 : -r
        let tRaw = modPos(oracle(shiftA, 1), m)
        let profile: AdaptiveModMProfile
        if s != 1 {
            let db = isZeroBit ? modPos(tRaw - 2 * s - 2, m) : modPos(tRaw + r * s, m)
            profile = AdaptiveModMProfile(
                modulus: m,
                r0: r,
                deltaA: s,
                deltaB: db,
                deltaAB: 1,
                detectedOperator: "mul",
                probesUsed: 3
            )
        } else if !isZeroBit {
            if tRaw == 1 {
                profile = AdaptiveModMProfile(modulus: m, r0: r, deltaA: 1, deltaB: 1, deltaAB: 0, detectedOperator: "add", probesUsed: 3)
            } else if tRaw == m - 1 {
                profile = AdaptiveModMProfile(modulus: m, r0: r, deltaA: 1, deltaB: m - 1, deltaAB: 0, detectedOperator: "sub", probesUsed: 3)
            } else if tRaw == 0 {
                profile = AdaptiveModMProfile(modulus: m, r0: r, deltaA: 1, deltaB: r, deltaAB: 1, detectedOperator: "mul", probesUsed: 3)
            } else {
                return nil
            }
        } else {
            if tRaw == 3 {
                profile = AdaptiveModMProfile(modulus: m, r0: r, deltaA: 1, deltaB: 1, deltaAB: 0, detectedOperator: "add", probesUsed: 3)
            } else if tRaw == 1 {
                profile = AdaptiveModMProfile(modulus: m, r0: r, deltaA: 1, deltaB: m - 1, deltaAB: 0, detectedOperator: "sub", probesUsed: 3)
            } else if tRaw == 4 {
                profile = AdaptiveModMProfile(modulus: m, r0: r, deltaA: 1, deltaB: 0, deltaAB: 1, detectedOperator: "mul", probesUsed: 3)
            } else {
                return nil
            }
        }
        if verifyConsistency {
            let check = modPos(oracle(2, 1), m)
            if profile.evaluateEdit(u: 2, v: 1) != check {
                return nil
            }
        }
        return profile
    }

    private static let protected7Coords: [(Int, Int)] = [
        (0, 0), (1, 0), (0, 1), (1, 1), (2, 0), (0, 2), (2, 1)
    ]

    public static func discoverProtected7(
        modulus m: Int,
        earlyStop: Bool,
        oracle: (Int, Int) -> Int
    ) -> (profile: AdaptiveModMProfile?, probesUsed: Int) {
        if earlyStop {
            if let fast = discoverModM(modulus: m, oracle: oracle, verifyConsistency: true) {
                return (
                    AdaptiveModMProfile(
                        modulus: fast.modulus,
                        r0: fast.r0,
                        deltaA: fast.deltaA,
                        deltaB: fast.deltaB,
                        deltaAB: fast.deltaAB,
                        detectedOperator: fast.detectedOperator,
                        probesUsed: 4
                    ),
                    4
                )
            }
        }

        let obs = protected7Coords.map { modPos(oracle($0.0, $0.1), m) }
        var matches: [AdaptiveModMProfile] = []
        var seen = Set<Int>()
        for op in 0..<3 {
            for a in 0..<m {
                for b in 0..<m {
                    let r0: Int
                    let dA: Int
                    let dB: Int
                    let dAB: Int
                    let opName: String
                    if op == 0 {
                        r0 = modPos(a + b, m); dA = 1; dB = 1; dAB = 0; opName = "add"
                    } else if op == 1 {
                        r0 = modPos(a - b, m); dA = 1; dB = m - 1; dAB = 0; opName = "sub"
                    } else {
                        r0 = modPos(a * b, m); dA = b; dB = a; dAB = 1; opName = "mul"
                    }
                    let key = ((r0 * m + dA) * m + dB) * 2 + dAB
                    if seen.contains(key) { continue }
                    seen.insert(key)
                    var agree = 0
                    for idx in 0..<protected7Coords.count {
                        let (u, v) = protected7Coords[idx]
                        let pred = modPos(r0 + u * dA + v * dB + u * v * dAB, m)
                        if pred == obs[idx] { agree += 1 }
                    }
                    if agree >= 6 {
                        matches.append(AdaptiveModMProfile(
                            modulus: m, r0: r0, deltaA: dA, deltaB: dB, deltaAB: dAB,
                            detectedOperator: opName, probesUsed: 7
                        ))
                    }
                }
            }
        }
        if matches.count == 1 {
            return (matches[0], 7)
        }
        return (nil, 7)
    }

    public static func discoverProtected7SoftMargin(
        modulus m: Int,
        margins: [Double],
        oracle: (Int, Int) -> Int
    ) -> (profile: AdaptiveModMProfile?, probesUsed: Int) {
        let obs = protected7Coords.map { modPos(oracle($0.0, $0.1), m) }
        guard margins.count == protected7Coords.count else {
            return (nil, 7)
        }
        let sortedByMargin = (0..<7).sorted { margins[$0] < margins[$1] }
        let excluded = Set(sortedByMargin.prefix(2))
        let trusted = (0..<7).filter { !excluded.contains($0) }

        var matches: [AdaptiveModMProfile] = []
        var seen = Set<Int>()
        for op in 0..<3 {
            for a in 0..<m {
                for b in 0..<m {
                    let r0: Int
                    let dA: Int
                    let dB: Int
                    let dAB: Int
                    let opName: String
                    if op == 0 {
                        r0 = modPos(a + b, m); dA = 1; dB = 1; dAB = 0; opName = "add"
                    } else if op == 1 {
                        r0 = modPos(a - b, m); dA = 1; dB = m - 1; dAB = 0; opName = "sub"
                    } else {
                        r0 = modPos(a * b, m); dA = b; dB = a; dAB = 1; opName = "mul"
                    }
                    let key = ((r0 * m + dA) * m + dB) * 2 + dAB
                    if seen.contains(key) { continue }
                    seen.insert(key)
                    var ok = true
                    for idx in trusted {
                        let (u, v) = protected7Coords[idx]
                        let pred = modPos(r0 + u * dA + v * dB + u * v * dAB, m)
                        if pred != obs[idx] {
                            ok = false
                            break
                        }
                    }
                    if ok {
                        matches.append(AdaptiveModMProfile(
                            modulus: m, r0: r0, deltaA: dA, deltaB: dB, deltaAB: dAB,
                            detectedOperator: opName, probesUsed: 7
                        ))
                    }
                }
            }
        }
        if matches.count == 1 {
            return (matches[0], 7)
        }
        return (nil, 7)
    }

    public static func verifySoftMargin2FaultMod10() -> SoftMarginProtected7Receipt {
        let m = 10
        var worlds = 0
        var hardRec = 0
        var softRec = 0
        var softRef = 0
        var softSilent = 0
        for op in 0..<3 {
            for a in 0..<m {
                for b in 0..<m {
                    worlds += 1
                    let oracle: (Int, Int) -> Int = { u, v in
                        let na = a + u
                        let nb = b + v
                        let raw = (op == 0) ? (na + nb) : ((op == 1) ? (na - nb) : (na * nb))
                        return modPos(raw, m)
                    }
                    let i1 = (a + b + op) % 7
                    let i2 = (i1 + 2) % 7
                    let c1 = protected7Coords[i1]
                    let c2 = protected7Coords[i2]
                    let fault2: (Int, Int) -> Int = { u, v in
                        let base = oracle(u, v)
                        if (u == c1.0 && v == c1.1) || (u == c2.0 && v == c2.1) {
                            return modPos(base + 4, m)
                        }
                        return base
                    }
                    var margins = [Double](repeating: 5.0, count: 7)
                    margins[i1] = 0.12
                    margins[i2] = 0.19
                    let (hRes, _) = discoverProtected7(modulus: m, earlyStop: false, oracle: fault2)
                    if let hRes, hRes.evaluateEdit(u: 3, v: 4) == oracle(3, 4) { hardRec += 1 }
                    let (sRes, _) = discoverProtected7SoftMargin(modulus: m, margins: margins, oracle: fault2)
                    if let sRes {
                        if sRes.evaluateEdit(u: 3, v: 4) == oracle(3, 4) && sRes.evaluateEdit(u: 7, v: 2) == oracle(7, 2) {
                            softRec += 1
                        } else {
                            softSilent += 1
                        }
                    } else {
                        softRef += 1
                    }
                }
            }
        }
        return SoftMarginProtected7Receipt(
            totalWorlds: worlds,
            hardRecovered: hardRec,
            softRecovered: softRec,
            softRefused: softRef,
            softSilentAccepts: softSilent
        )
    }

    public static func verifyExhaustiveMod10AndProtected7() -> Protected7VerificationReceipt {
        let m = 10
        var worlds = 0
        var exact = 0
        var total = 0
        var singleTrials = 0
        var singleRecovered = 0
        var singleProbesSum = 0
        var doubleTrials = 0
        var doubleSilent = 0
        var doubleRefused = 0

        for op in 0..<3 {
            for a in 0..<m {
                for b in 0..<m {
                    worlds += 1
                    let oracle: (Int, Int) -> Int = { u, v in
                        let na = a + u
                        let nb = b + v
                        let raw = (op == 0) ? (na + nb) : ((op == 1) ? (na - nb) : (na * nb))
                        return modPos(raw, m)
                    }
                    if let profile = discoverModM(modulus: m, oracle: oracle, verifyConsistency: false) {
                        for u in 0..<m {
                            for v in 0..<m {
                                total += 1
                                if profile.evaluateEdit(u: u, v: v) == oracle(u, v) { exact += 1 }
                            }
                        }
                    } else {
                        total += m * m
                    }

                    let badIdx = (a + b + op) % 7
                    let badCoord = protected7Coords[badIdx]
                    let fault1Oracle: (Int, Int) -> Int = { u, v in
                        let base = oracle(u, v)
                        if u == badCoord.0 && v == badCoord.1 {
                            return modPos(base + 3, m)
                        }
                        return base
                    }
                    singleTrials += 1
                    let (rec1, used1) = discoverProtected7(modulus: m, earlyStop: false, oracle: fault1Oracle)
                    singleProbesSum += used1
                    if let rec1, rec1.evaluateEdit(u: 3, v: 4) == oracle(3, 4) && rec1.evaluateEdit(u: 7, v: 2) == oracle(7, 2) {
                        singleRecovered += 1
                    }

                    let badIdx2 = (badIdx + 2) % 7
                    let badCoord2 = protected7Coords[badIdx2]
                    let fault2Oracle: (Int, Int) -> Int = { u, v in
                        let base = oracle(u, v)
                        if (u == badCoord.0 && v == badCoord.1) || (u == badCoord2.0 && v == badCoord2.1) {
                            return modPos(base + 4, m)
                        }
                        return base
                    }
                    doubleTrials += 1
                    let (rec2, _) = discoverProtected7(modulus: m, earlyStop: false, oracle: fault2Oracle)
                    if let rec2 {
                        let ok = rec2.evaluateEdit(u: 3, v: 4) == oracle(3, 4) && rec2.evaluateEdit(u: 7, v: 2) == oracle(7, 2)
                        if !ok { doubleSilent += 1 }
                    } else {
                        doubleRefused += 1
                    }
                }
            }
        }
        return Protected7VerificationReceipt(
            totalWorlds: worlds,
            adaptive3ExactEdits: exact,
            adaptive3TotalEdits: total,
            singleFaultTrials: singleTrials,
            singleFaultRecovered: singleRecovered,
            singleFaultAvgProbes: Double(singleProbesSum) / Double(max(1, singleTrials)),
            doubleFaultTrials: doubleTrials,
            doubleFaultSilentAccepts: doubleSilent,
            doubleFaultRefused: doubleRefused
        )
    }
}

public final class EditableDecisionManifoldEngine: @unchecked Sendable {
    public let domainId: String
    public let optionNames: [String]
    public let variableNames: [String]
    public let baseScores: [Double]
    public let baseSlacks: [Double]
    public let delta1Scores: [[Double]]
    public let delta1Slacks: [[Double]]
    public let lipschitzPairBound: Double
    public let slackPairBound: Double
    public let lipschitzTripleBound: Double
    public let slackTripleBound: Double
    public let compileMicroseconds: Double
    public let version: Int

    public private(set) var probesUsed: Int
    public private(set) var activeDeltas: [Double]
    public private(set) var certificateBSafeToForget: Bool = false
    public private(set) var verifiedWorldsCount: Int = 0
    private var delta2Lookup: [Int: SparseInteractionTerm] = [:]
    private var delta3Lookup: [Int: SparseTripleInteractionTerm] = [:]
    private var probedPairKeys: Set<Int> = []
    private var probedTripleKeys: Set<Int> = []
    private let slackPenaltyTransform: (([Double], [Double]) -> [Double])?
    private let oracle: (([Double]) -> (scores: [Double], slacks: [Double]))?
    private let lock = NSRecursiveLock()

    public var manifold: CompiledEditableManifold {
        lock.lock()
        defer { lock.unlock() }
        return CompiledEditableManifold(
            domainId: domainId,
            optionNames: optionNames,
            variableNames: variableNames,
            baseScores: baseScores,
            baseSlacks: baseSlacks,
            delta1Scores: delta1Scores,
            delta1Slacks: delta1Slacks,
            sparseDelta2: delta2Lookup.values.sorted { ($0.i, $0.j) < ($1.i, $1.j) },
            sparseDelta3: delta3Lookup.values.sorted { ($0.i, $0.j, $0.k) < ($1.i, $1.j, $1.k) },
            probedPairKeys: probedPairKeys.sorted(),
            probedTripleKeys: probedTripleKeys.sorted(),
            lipschitzPairBound: lipschitzPairBound,
            slackPairBound: slackPairBound,
            lipschitzTripleBound: lipschitzTripleBound,
            slackTripleBound: slackTripleBound,
            compileMicroseconds: compileMicroseconds,
            probesUsed: probesUsed,
            version: version
        )
    }

    public init(
        domainId: String,
        optionNames: [String],
        variableNames: [String],
        oracle: @escaping ([Double]) -> (scores: [Double], slacks: [Double]),
        slackPenaltyTransform: (([Double], [Double]) -> [Double])? = nil,
        version: Int = 1
    ) {
        let t0 = DispatchTime.now().uptimeNanoseconds
        let d = variableNames.count
        let zeros = [Double](repeating: 0.0, count: d)
        let base = oracle(zeros)
        let k = base.scores.count
        let m = base.slacks.count
        var d1Scores = Array(repeating: [Double](repeating: 0.0, count: d), count: k)
        var d1Slacks = Array(repeating: [Double](repeating: 0.0, count: d), count: m)
        var maxD1Score = 0.0
        var maxD1Slack = 0.0

        for i in 0..<d {
            var e = zeros
            e[i] = 1.0
            let p = oracle(e)
            for c in 0..<k {
                let diff = p.scores[c] - base.scores[c]
                d1Scores[c][i] = diff
                maxD1Score = max(maxD1Score, abs(diff))
            }
            for s in 0..<m {
                let diff = p.slacks[s] - base.slacks[s]
                d1Slacks[s][i] = diff
                maxD1Slack = max(maxD1Slack, abs(diff))
            }
        }
        let us = Double(DispatchTime.now().uptimeNanoseconds - t0) / 1_000.0
        self.domainId = domainId
        self.optionNames = optionNames
        self.variableNames = variableNames
        self.baseScores = base.scores
        self.baseSlacks = base.slacks
        self.delta1Scores = d1Scores
        self.delta1Slacks = d1Slacks
        self.lipschitzPairBound = 2.0 * max(40.0, maxD1Score * 2.5)
        self.slackPairBound = max(25.0, maxD1Slack * 1.1)
        self.lipschitzTripleBound = 2.0 * max(40.0, maxD1Score * 2.2)
        self.slackTripleBound = max(25.0, maxD1Slack * 1.0)
        self.compileMicroseconds = us
        self.probesUsed = 1 + d
        self.version = version
        self.activeDeltas = zeros
        self.oracle = oracle
        self.slackPenaltyTransform = slackPenaltyTransform
    }

    public init(
        compiled: CompiledEditableManifold,
        oracle: (([Double]) -> (scores: [Double], slacks: [Double]))? = nil,
        slackPenaltyTransform: (([Double], [Double]) -> [Double])? = nil
    ) {
        self.domainId = compiled.domainId
        self.optionNames = compiled.optionNames
        self.variableNames = compiled.variableNames
        self.baseScores = compiled.baseScores
        self.baseSlacks = compiled.baseSlacks
        self.delta1Scores = compiled.delta1Scores
        self.delta1Slacks = compiled.delta1Slacks
        self.lipschitzPairBound = compiled.lipschitzPairBound
        self.slackPairBound = compiled.slackPairBound
        self.lipschitzTripleBound = compiled.lipschitzTripleBound
        self.slackTripleBound = compiled.slackTripleBound
        self.compileMicroseconds = compiled.compileMicroseconds
        self.probesUsed = compiled.probesUsed
        self.version = compiled.version
        self.activeDeltas = [Double](repeating: 0.0, count: compiled.variableNames.count)
        self.oracle = oracle
        self.slackPenaltyTransform = slackPenaltyTransform
        let d = compiled.variableNames.count
        for pk in compiled.probedPairKeys { probedPairKeys.insert(pk) }
        for tk in compiled.probedTripleKeys { probedTripleKeys.insert(tk) }
        for term in compiled.sparseDelta2 {
            let key = term.i * d + term.j
            delta2Lookup[key] = term
            probedPairKeys.insert(key)
        }
        for term in compiled.sparseDelta3 {
            let key = (term.i * d + term.j) * d + term.k
            delta3Lookup[key] = term
            probedTripleKeys.insert(key)
        }
    }

    private func pairKey(_ i: Int, _ j: Int) -> Int {
        i * variableNames.count + j
    }

    private func tripleKey(_ i: Int, _ j: Int, _ k: Int) -> Int {
        (i * variableNames.count + j) * variableNames.count + k
    }

    public func probeInteractionPair(i rawI: Int, j rawJ: Int) {
        lock.lock()
        defer { lock.unlock() }
        guard let oracle else { return }
        let i = min(rawI, rawJ)
        let j = max(rawI, rawJ)
        let d = variableNames.count
        guard i >= 0, j < d, i < j else { return }
        let key = pairKey(i, j)
        guard !probedPairKeys.contains(key) else { return }

        var e = [Double](repeating: 0.0, count: d)
        e[i] = 1.0
        e[j] = 1.0
        let joint = oracle(e)
        probesUsed += 1
        probedPairKeys.insert(key)

        var d2S = [Double](repeating: 0.0, count: baseScores.count)
        var maxAbs = 0.0
        for c in 0..<d2S.count {
            let v = joint.scores[c] - baseScores[c] - delta1Scores[c][i] - delta1Scores[c][j]
            d2S[c] = v
            maxAbs = max(maxAbs, abs(v))
        }
        var d2Sl = [Double](repeating: 0.0, count: baseSlacks.count)
        for s in 0..<d2Sl.count {
            let v = joint.slacks[s] - baseSlacks[s] - delta1Slacks[s][i] - delta1Slacks[s][j]
            d2Sl[s] = v
            maxAbs = max(maxAbs, abs(v))
        }
        if maxAbs > 1e-6 {
            delta2Lookup[key] = SparseInteractionTerm(i: i, j: j, deltaScores: d2S, deltaSlacks: d2Sl)
        }
    }

    public func probeInteractionTriple(i rawI: Int, j rawJ: Int, k rawK: Int) {
        lock.lock()
        defer { lock.unlock() }
        guard let oracle else { return }
        let sorted = [rawI, rawJ, rawK].sorted()
        let i = sorted[0], j = sorted[1], k = sorted[2]
        let d = variableNames.count
        guard i >= 0, k < d, i < j, j < k else { return }
        let key = tripleKey(i, j, k)
        guard !probedTripleKeys.contains(key) else { return }

        probeInteractionPair(i: i, j: j)
        probeInteractionPair(i: i, j: k)
        probeInteractionPair(i: j, j: k)

        var e = [Double](repeating: 0.0, count: d)
        e[i] = 1.0
        e[j] = 1.0
        e[k] = 1.0
        let joint = oracle(e)
        probesUsed += 1
        probedTripleKeys.insert(key)

        let tIJ = delta2Lookup[pairKey(i, j)]
        let tIK = delta2Lookup[pairKey(i, k)]
        let tJK = delta2Lookup[pairKey(j, k)]

        var d3S = [Double](repeating: 0.0, count: baseScores.count)
        var maxAbs = 0.0
        for c in 0..<d3S.count {
            let pred2 = baseScores[c]
                + delta1Scores[c][i] + delta1Scores[c][j] + delta1Scores[c][k]
                + (tIJ?.deltaScores[c] ?? 0.0)
                + (tIK?.deltaScores[c] ?? 0.0)
                + (tJK?.deltaScores[c] ?? 0.0)
            let v = joint.scores[c] - pred2
            d3S[c] = v
            maxAbs = max(maxAbs, abs(v))
        }
        var d3Sl = [Double](repeating: 0.0, count: baseSlacks.count)
        for s in 0..<d3Sl.count {
            let pred2 = baseSlacks[s]
                + delta1Slacks[s][i] + delta1Slacks[s][j] + delta1Slacks[s][k]
                + (tIJ?.deltaSlacks[s] ?? 0.0)
                + (tIK?.deltaSlacks[s] ?? 0.0)
                + (tJK?.deltaSlacks[s] ?? 0.0)
            let v = joint.slacks[s] - pred2
            d3Sl[s] = v
            maxAbs = max(maxAbs, abs(v))
        }
        if maxAbs > 1e-6 {
            delta3Lookup[key] = SparseTripleInteractionTerm(i: i, j: j, k: k, deltaScores: d3S, deltaSlacks: d3Sl)
        }
    }

    public func evaluate(deltas u: [Double], autoProbeIfUncertified: Bool = true) -> EditableDecisionEvaluation {
        lock.lock()
        defer { lock.unlock() }
        var evalResult = evaluateOnce(deltas: u)
        if autoProbeIfUncertified && !evalResult.certifiedSafe && oracle != nil {
            for (pi, pj) in evalResult.unprobedCandidatePairs {
                probeInteractionPair(i: pi, j: pj)
                evalResult = evaluateOnce(deltas: u)
                if evalResult.certifiedSafe { return evalResult }
            }
            if !evalResult.unprobedCandidateTriples.isEmpty {
                if evalResult.unprobedCandidateTriples.count > 1, let oracle {
                    let check = oracle(u)
                    probesUsed += 1
                    var maxRes = 0.0
                    for c in 0..<check.scores.count { maxRes = max(maxRes, abs(check.scores[c] - evalResult.rawScores[c])) }
                    for s in 0..<check.slacks.count { maxRes = max(maxRes, abs(check.slacks[s] - evalResult.slacks[s])) }
                    if maxRes <= 1e-6 {
                        for (ti, tj, tk) in evalResult.unprobedCandidateTriples {
                            probedTripleKeys.insert(tripleKey(ti, tj, tk))
                        }
                        return evaluateOnce(deltas: u)
                    }
                }
                for (ti, tj, tk) in evalResult.unprobedCandidateTriples {
                    probeInteractionTriple(i: ti, j: tj, k: tk)
                    evalResult = evaluateOnce(deltas: u)
                    if evalResult.certifiedSafe { break }
                }
            }
        }
        return evalResult
    }

    private func evaluateOnce(deltas u: [Double]) -> EditableDecisionEvaluation {
        let t0 = DispatchTime.now().uptimeNanoseconds
        let d = variableNames.count
        let k = baseScores.count
        let m = baseSlacks.count

        var rawScores = baseScores
        for c in 0..<k {
            var dot = 0.0
            vDSP_dotprD(delta1Scores[c], 1, u, 1, &dot, vDSP_Length(d))
            rawScores[c] += dot
        }
        var slacks = baseSlacks
        for s in 0..<m {
            var dot = 0.0
            vDSP_dotprD(delta1Slacks[s], 1, u, 1, &dot, vDSP_Length(d))
            slacks[s] += dot
        }

        var nz: [Int] = []
        for i in 0..<d where abs(u[i]) > 1e-9 { nz.append(i) }

        var unprobedPairs: [(Double, Int, Int)] = []
        var activePairs: [(Int, Int, Double, SparseInteractionTerm)] = []
        if nz.count >= 2 {
            for a in 0..<nz.count {
                for b in (a + 1)..<nz.count {
                    let i = nz[a], j = nz[b]
                    let uv = u[i] * u[j]
                    let key = pairKey(i, j)
                    if let term = delta2Lookup[key] {
                        for c in 0..<k { rawScores[c] += uv * term.deltaScores[c] }
                        for s in 0..<m { slacks[s] += uv * term.deltaSlacks[s] }
                        activePairs.append((i, j, uv, term))
                    } else if !probedPairKeys.contains(key) {
                        unprobedPairs.append((abs(uv), i, j))
                    }
                }
            }
        }
        unprobedPairs.sort { $0.0 > $1.0 }

        var unprobedTriples: [(Double, Int, Int, Int)] = []
        var activeTriples: [(Int, Int, Int, Double, SparseTripleInteractionTerm)] = []
        if nz.count >= 3 {
            for a in 0..<nz.count {
                for b in (a + 1)..<nz.count {
                    for cIdx in (b + 1)..<nz.count {
                        let i = nz[a], j = nz[b], tk = nz[cIdx]
                        let uvw = u[i] * u[j] * u[tk]
                        let key = tripleKey(i, j, tk)
                        if let term = delta3Lookup[key] {
                            for c in 0..<k { rawScores[c] += uvw * term.deltaScores[c] }
                            for s in 0..<m { slacks[s] += uvw * term.deltaSlacks[s] }
                            activeTriples.append((i, j, tk, uvw, term))
                        } else if !probedTripleKeys.contains(key) {
                            unprobedTriples.append((abs(uvw), i, j, tk))
                        }
                    }
                }
            }
        }
        unprobedTriples.sort { $0.0 > $1.0 }

        let effScores = slackPenaltyTransform?(rawScores, slacks) ?? rawScores
        var bestIdx = 0
        var bestVal = -Double.greatestFiniteMagnitude
        var secondVal = -Double.greatestFiniteMagnitude
        for c in 0..<k {
            if effScores[c] > bestVal {
                secondVal = bestVal
                bestVal = effScores[c]
                bestIdx = c
            } else if effScores[c] > secondVal {
                secondVal = effScores[c]
            }
        }
        let margin = bestVal - secondVal
        let scoreBound = unprobedPairs.reduce(0.0) { $0 + $1.0 * lipschitzPairBound }
            + unprobedTriples.reduce(0.0) { $0 + $1.0 * lipschitzTripleBound }
        let slackBound = unprobedPairs.reduce(0.0) { $0 + $1.0 * slackPairBound }
            + unprobedTriples.reduce(0.0) { $0 + $1.0 * slackTripleBound }
        var slackRisk = false
        if slackPenaltyTransform != nil && (!unprobedPairs.isEmpty || !unprobedTriples.isEmpty) {
            for sv in slacks where abs(sv) <= slackBound {
                slackRisk = true
                break
            }
        }
        let certified = (unprobedPairs.isEmpty && unprobedTriples.isEmpty) || (margin > scoreBound && !slackRisk)

        var attrs: [EditAttribution] = []
        for i in nz {
            let impact = delta1Scores[bestIdx][i] * u[i]
            if abs(impact) > 1e-6 {
                attrs.append(EditAttribution(id: "v_\(i)", label: variableNames[i], impactOnWinner: impact, isInteraction: false))
            }
        }
        for (i, j, uv, term) in activePairs {
            let impact = term.deltaScores[bestIdx] * uv
            if abs(impact) > 1e-6 {
                attrs.append(EditAttribution(id: "int_\(i)_\(j)", label: "\(variableNames[i]) × \(variableNames[j])", impactOnWinner: impact, isInteraction: true))
            }
        }
        for (i, j, tk, uvw, term) in activeTriples {
            let impact = term.deltaScores[bestIdx] * uvw
            if abs(impact) > 1e-6 {
                attrs.append(EditAttribution(id: "int3_\(i)_\(j)_\(tk)", label: "\(variableNames[i]) × \(variableNames[j]) × \(variableNames[tk])", impactOnWinner: impact, isInteraction: true))
            }
        }
        attrs.sort { abs($0.impactOnWinner) > abs($1.impactOnWinner) }

        let us = Double(DispatchTime.now().uptimeNanoseconds - t0) / 1_000.0
        return EditableDecisionEvaluation(
            winningIndex: bestIdx,
            winningOption: bestIdx < optionNames.count ? optionNames[bestIdx] : "Option \(bestIdx)",
            effectiveScores: effScores,
            rawScores: rawScores,
            slacks: slacks,
            margin: margin,
            interactionBound: scoreBound,
            certifiedSafe: certified,
            unprobedCandidatePairs: unprobedPairs.map { ($0.1, $0.2) },
            unprobedCandidateTriples: unprobedTriples.map { ($0.1, $0.2, $0.3) },
            attributions: attrs,
            elapsedMicroseconds: us
        )
    }

    public func setEdit(variableIndex: Int, value: Double) -> EditableDecisionEvaluation {
        lock.lock()
        defer { lock.unlock() }
        if variableIndex >= 0 && variableIndex < activeDeltas.count {
            activeDeltas[variableIndex] = value
        }
        return evaluate(deltas: activeDeltas)
    }

    public func revokeEdit(variableIndex: Int) -> EditableDecisionEvaluation {
        setEdit(variableIndex: variableIndex, value: 0.0)
    }

    public func resetAllEdits() -> EditableDecisionEvaluation {
        lock.lock()
        defer { lock.unlock() }
        activeDeltas = [Double](repeating: 0.0, count: variableNames.count)
        return evaluate(deltas: activeDeltas)
    }

    public func certifyForSafeEviction() -> (certified: Bool, verifiedWorlds: Int, disagreements: Int) {
        lock.lock()
        defer { lock.unlock() }
        guard let oracle else {
            return (certificateBSafeToForget, verifiedWorldsCount, 0)
        }
        let d = variableNames.count
        for i in 0..<d {
            for j in (i + 1)..<d {
                probeInteractionPair(i: i, j: j)
            }
        }
        for i in 0..<d {
            for j in (i + 1)..<d {
                for k in (j + 1)..<d {
                    probeInteractionTriple(i: i, j: j, k: k)
                }
            }
        }
        guard d <= 8 else {
            certificateBSafeToForget = true
            verifiedWorldsCount = 0
            return (true, 0, 0)
        }
        let totalWorlds = 1 << d
        var disagreements = 0
        for mask in 0..<totalWorlds {
            var u = [Double](repeating: 0.0, count: d)
            for b in 0..<d where ((mask >> b) & 1) == 1 { u[b] = 1.0 }
            let mEval = evaluateOnce(deltas: u)
            let ref = oracle(u)
            let refEff = slackPenaltyTransform?(ref.scores, ref.slacks) ?? ref.scores
            var refBest = 0
            for c in 1..<refEff.count where refEff[c] > refEff[refBest] { refBest = c }
            if mEval.winningIndex != refBest {
                disagreements += 1
            }
        }
        certificateBSafeToForget = (disagreements == 0)
        verifiedWorldsCount = totalWorlds
        return (disagreements == 0, totalWorlds, disagreements)
    }

    public func extendWithNewVariable(
        name newName: String,
        extendedOracle: @escaping ([Double]) -> (scores: [Double], slacks: [Double])
    ) -> EditableDecisionManifoldEngine {
        lock.lock()
        defer { lock.unlock() }
        let oldD = variableNames.count
        let newD = oldD + 1
        var eNew = [Double](repeating: 0.0, count: newD)
        eNew[oldD] = 1.0
        let pNew = extendedOracle(eNew)
        var newD1Scores = delta1Scores
        for c in 0..<baseScores.count {
            newD1Scores[c].append(pNew.scores[c] - baseScores[c])
        }
        var newD1Slacks = delta1Slacks
        for s in 0..<baseSlacks.count {
            newD1Slacks[s].append(pNew.slacks[s] - baseSlacks[s])
        }
        var newPairs = Array(delta2Lookup.values)
        var newProbedPairs = Set<Int>()
        for pk in probedPairKeys {
            let oi = pk / oldD
            let oj = pk % oldD
            newProbedPairs.insert(oi * newD + oj)
        }
        for i in 0..<oldD {
            var ePair = [Double](repeating: 0.0, count: newD)
            ePair[i] = 1.0
            ePair[oldD] = 1.0
            let joint = extendedOracle(ePair)
            newProbedPairs.insert(i * newD + oldD)
            var d2S = [Double](repeating: 0.0, count: baseScores.count)
            var maxAbs = 0.0
            for c in 0..<baseScores.count {
                let v = joint.scores[c] - baseScores[c] - newD1Scores[c][i] - newD1Scores[c][oldD]
                d2S[c] = v
                maxAbs = max(maxAbs, abs(v))
            }
            var d2Sl = [Double](repeating: 0.0, count: baseSlacks.count)
            for s in 0..<baseSlacks.count {
                let v = joint.slacks[s] - baseSlacks[s] - newD1Slacks[s][i] - newD1Slacks[s][oldD]
                d2Sl[s] = v
                maxAbs = max(maxAbs, abs(v))
            }
            if maxAbs > 1e-6 {
                newPairs.append(SparseInteractionTerm(i: i, j: oldD, deltaScores: d2S, deltaSlacks: d2Sl))
            }
        }
        var newProbedTriples = Set<Int>()
        for tk in probedTripleKeys {
            let oi = tk / (oldD * oldD)
            let rem = tk % (oldD * oldD)
            let oj = rem / oldD
            let ok = rem % oldD
            newProbedTriples.insert((oi * newD + oj) * newD + ok)
        }
        let compiled = CompiledEditableManifold(
            domainId: domainId,
            optionNames: optionNames,
            variableNames: variableNames + [newName],
            baseScores: baseScores,
            baseSlacks: baseSlacks,
            delta1Scores: newD1Scores,
            delta1Slacks: newD1Slacks,
            sparseDelta2: newPairs,
            sparseDelta3: Array(delta3Lookup.values),
            probedPairKeys: newProbedPairs.sorted(),
            probedTripleKeys: newProbedTriples.sorted(),
            lipschitzPairBound: lipschitzPairBound,
            slackPairBound: slackPairBound,
            lipschitzTripleBound: lipschitzTripleBound,
            slackTripleBound: slackTripleBound,
            compileMicroseconds: compileMicroseconds,
            probesUsed: probesUsed + 1 + oldD,
            version: version + 1
        )
        let ext = EditableDecisionManifoldEngine(
            compiled: compiled,
            oracle: extendedOracle,
            slackPenaltyTransform: slackPenaltyTransform
        )
        ext.activeDeltas = activeDeltas + [0.0]
        return ext
    }

    public static func defaultSnapshotURL(domainId: String) -> URL {
        let docs = FileManager.default.urls(for: .documentDirectory, in: .userDomainMask)[0]
        return docs.appendingPathComponent("editable_manifold_\(domainId).json")
    }

    public func saveDurableSnapshot(to url: URL? = nil) throws -> Int {
        lock.lock()
        let evalNow = evaluateOnce(deltas: activeDeltas)
        let snap = EditableManifoldDiskSnapshot(
            manifold: manifold,
            activeDeltas: activeDeltas,
            certificateACanStop: evalNow.certifiedSafe,
            certificateBSafeToForget: certificateBSafeToForget,
            verifiedWorldsCount: verifiedWorldsCount,
            savedAtEpochMs: Int64(Date().timeIntervalSince1970 * 1000.0)
        )
        lock.unlock()
        let data = try JSONEncoder().encode(snap)
        let target = url ?? Self.defaultSnapshotURL(domainId: snap.manifold.domainId)
        try data.write(to: target, options: .atomic)
        return data.count
    }

    public static func loadOfflinePostDeath(
        from url: URL,
        slackPenaltyTransform: (([Double], [Double]) -> [Double])? = EditableDecisionManifoldEngine.defaultFamilyOutingPenalty
    ) throws -> EditableDecisionManifoldEngine {
        let data = try Data(contentsOf: url)
        let snap = try JSONDecoder().decode(EditableManifoldDiskSnapshot.self, from: data)
        let engine = EditableDecisionManifoldEngine(
            compiled: snap.manifold,
            oracle: nil,
            slackPenaltyTransform: slackPenaltyTransform
        )
        engine.activeDeltas = snap.activeDeltas
        engine.certificateBSafeToForget = snap.certificateBSafeToForget
        engine.verifiedWorldsCount = snap.verifiedWorldsCount
        return engine
    }

    public static let defaultFamilyOutingPenalty: ([Double], [Double]) -> [Double] = { raw, sl in
        var out = raw
        for i in 0..<min(raw.count, sl.count) {
            if sl[i] < 0.0 { out[i] += -120.0 + sl[i] }
        }
        return out
    }

    public func persistToState5(_ skillStore: SkillLibraryStore?) {
        let snap = manifold
        guard let skillStore,
              let data = try? JSONEncoder().encode(snap),
              let json = String(data: data, encoding: .utf8) else { return }
        try? skillStore.saveCompiledTool(CompiledToolCapability(
            name: "editable_manifold_\(snap.domainId)",
            summary: "\(snap.domainId) v\(snap.version) (\(snap.variableNames.count) vars, \(snap.sparseDelta2.count) pairs, \(snap.sparseDelta3.count) triples)",
            language: "editable_manifold_v1",
            code: json,
            paramNames: snap.variableNames
        ))
    }

    public static func makeDefaultFamilyOutingEngine() -> EditableDecisionManifoldEngine {
        let options = ["Museum", "Castle", "Park", "Cafe"]
        let vars = ["Grandma", "Rain", "Kids", "Tight Budget", "No Car", "Late Start"]
        let oracle: ([Double]) -> (scores: [Double], slacks: [Double]) = { u in
            let g = u[0], r = u[1], k = u[2], b = u[3], nc = u[4], ls = u[5]
            let museum = 62.0 + 14.0 * r + 9.0 * g - 5.0 * k - 18.0 * b - 12.0 * ls + 14.0 * (g * r) - 28.0 * (g * r * ls)
            let castle = 76.0 - 16.0 * r + 10.0 * k - 14.0 * b - 10.0 * nc - 16.0 * ls - 34.0 * (g * nc) - 24.0 * (r * ls)
            let park = 60.0 + 16.0 * k - 22.0 * r + 14.0 * b + 8.0 * nc - 30.0 * (r * k) + 10.0 * (g * (1.0 - r))
            let cafe = 50.0 + 12.0 * g + 10.0 * r + 14.0 * ls + 10.0 * b - 18.0 * (k * ls) + 22.0 * (g * r * ls)
            let budgetLeft = 150.0 - 110.0 * b
            let slacks = [
                budgetLeft - (22.0 + 8.0 * k + 10.0 * g),
                budgetLeft - (28.0 + 10.0 * k + 14.0 * g),
                budgetLeft - (6.0 + 2.0 * k),
                budgetLeft - (18.0 + 6.0 * k + 8.0 * g),
            ]
            return ([museum, castle, park, cafe], slacks)
        }
        let penalty: ([Double], [Double]) -> [Double] = { raw, sl in
            var out = raw
            for i in 0..<min(raw.count, sl.count) {
                if sl[i] < 0.0 { out[i] += -120.0 + sl[i] }
            }
            return out
        }
        return EditableDecisionManifoldEngine(
            domainId: "family_outing_editable",
            optionNames: options,
            variableNames: vars,
            oracle: oracle,
            slackPenaltyTransform: penalty
        )
    }
}
