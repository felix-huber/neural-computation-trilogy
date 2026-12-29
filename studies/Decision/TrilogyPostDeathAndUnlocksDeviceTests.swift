import Foundation
import XCTest
@testable import OmegaPocketSpike

final class TrilogyPostDeathAndUnlocksDeviceTests: XCTestCase {
    func testTrilogyPostDeath64WorldsAndAllUnlocksLiveOnDevice() async throws {
        let docs = FileManager.default.urls(for: .documentDirectory, in: .userDomainMask)[0]
        let snapURL = docs.appendingPathComponent("trilogy_post_death_manifold.json")
        let prefixURL = docs.appendingPathComponent("trilogy_q4_prefix_snapshot.safetensors")
        try? FileManager.default.removeItem(at: snapURL)
        try? FileManager.default.removeItem(at: prefixURL)

        let liveEngine = EditableDecisionManifoldEngine.makeDefaultFamilyOutingEngine()
        let certB = liveEngine.certifyForSafeEviction()
        XCTAssertTrue(certB.certified, "Certificate B failed with \(certB.disagreements) disagreements")
        XCTAssertEqual(certB.verifiedWorlds, 64)
        XCTAssertEqual(certB.disagreements, 0)

        _ = liveEngine.setEdit(variableIndex: 0, value: 1.0)
        _ = liveEngine.setEdit(variableIndex: 1, value: 1.0)
        let snapBytes = try liveEngine.saveDurableSnapshot(to: snapURL)
        XCTAssertGreaterThan(snapBytes, 100)

        let extractor = MLXGemma4HiddenStateExtractor.shared
        let loadMs = try await extractor.loadIfNeeded()
        let prefReceipt = try await extractor.buildPrefixSnapshot(
            prefixId: "trilogy_outing",
            prefixMessages: [
                ["role": "user", "content": "Archive rule: Harbor City is Valmora and Vault Cipher is AMBER-307."],
                ["role": "assistant", "content": "Indexed."],
            ],
            mode: .quantized4Bit,
            saveToDiskURL: prefixURL
        )
        XCTAssertGreaterThan(prefReceipt.diskBytes, 1024)

        let (logitsWithPrefix, scoreMs) = try await extractor.scoreChoiceLogits(
            userContent: "Which city is Harbor City? A. Valmora B. Oslo C. Bern. Output ONLY A, B, or C.",
            optionLabels: ["A", "B", "C"],
            prefixId: "trilogy_outing"
        )
        let certADecision = ShadowMicrokernelEngine.evaluateCertificateA(logits: logitsWithPrefix)
        XCTAssertEqual(certADecision.top1Index, 0)

        await extractor.evictAllPrefixSnapshots()
        let (reloadMs, reloadedKVBytes) = try await extractor.loadPrefixSnapshot(prefixId: "trilogy_reloaded", fromDiskURL: prefixURL)
        let (logitsAfterReload, _) = try await extractor.scoreChoiceLogits(
            userContent: "Which city is Harbor City? A. Valmora B. Oslo C. Bern. Output ONLY A, B, or C.",
            optionLabels: ["A", "B", "C"],
            prefixId: "trilogy_reloaded"
        )
        XCTAssertEqual(ShadowMicrokernelEngine.evaluateCertificateA(logits: logitsAfterReload).top1Index, 0)

        await extractor.evictAllPrefixSnapshots()
        await extractor.unload()
        let isLoadedAfterUnload = await extractor.isLoaded()
        XCTAssertFalse(isLoadedAfterUnload)

        let postDeathEngine = try EditableDecisionManifoldEngine.loadOfflinePostDeath(from: snapURL)
        XCTAssertTrue(postDeathEngine.certificateBSafeToForget)
        XCTAssertEqual(postDeathEngine.verifiedWorldsCount, 64)

        let afterLate = postDeathEngine.setEdit(variableIndex: 5, value: 1.0)
        XCTAssertEqual(afterLate.winningOption, "Cafe")
        let afterUndoRain = postDeathEngine.revokeEdit(variableIndex: 1)
        XCTAssertEqual(postDeathEngine.activeDeltas[0], 1.0, accuracy: 1e-9)
        XCTAssertEqual(postDeathEngine.activeDeltas[1], 0.0, accuracy: 1e-9)
        XCTAssertEqual(postDeathEngine.activeDeltas[5], 1.0, accuracy: 1e-9)
        XCTAssertFalse(afterUndoRain.winningOption.isEmpty)

        _ = postDeathEngine.resetAllEdits()
        let wNoneBase = postDeathEngine.evaluate(deltas: [0, 0, 0, 0, 0, 0], autoProbeIfUncertified: false)
        let wNoneLate = postDeathEngine.evaluate(deltas: [0, 0, 0, 0, 0, 1], autoProbeIfUncertified: false)
        let wKidsBase = postDeathEngine.evaluate(deltas: [0, 0, 1, 0, 0, 0], autoProbeIfUncertified: false)
        let wKidsLate = postDeathEngine.evaluate(deltas: [0, 0, 1, 0, 0, 1], autoProbeIfUncertified: false)
        XCTAssertEqual(wNoneBase.winningOption, "Castle")
        XCTAssertEqual(wKidsBase.winningOption, "Castle")
        XCTAssertEqual(wNoneLate.winningOption, "Cafe")
        XCTAssertEqual(wKidsLate.winningOption, "Park")

        let referenceEngine = EditableDecisionManifoldEngine.makeDefaultFamilyOutingEngine()
        _ = referenceEngine.certifyForSafeEviction()
        var worldDisagreements = 0
        var singleEditDisagreements = 0
        var totalSingleEdits = 0
        for mask in 0..<64 {
            var u = [Double](repeating: 0.0, count: 6)
            for b in 0..<6 where ((mask >> b) & 1) == 1 { u[b] = 1.0 }
            let pdEval = postDeathEngine.evaluate(deltas: u, autoProbeIfUncertified: false)
            let refEval = referenceEngine.evaluate(deltas: u, autoProbeIfUncertified: false)
            if pdEval.winningIndex != refEval.winningIndex {
                worldDisagreements += 1
            }
            for flipBit in 0..<6 {
                var u2 = u
                u2[flipBit] = (u2[flipBit] > 0.5) ? 0.0 : 1.0
                totalSingleEdits += 1
                let pd2 = postDeathEngine.evaluate(deltas: u2, autoProbeIfUncertified: false)
                let ref2 = referenceEngine.evaluate(deltas: u2, autoProbeIfUncertified: false)
                if pd2.winningIndex != ref2.winningIndex {
                    singleEditDisagreements += 1
                }
            }
        }
        XCTAssertEqual(worldDisagreements, 0)
        XCTAssertEqual(singleEditDisagreements, 0)

        let softP7 = AnswerGuidedAdaptiveDiscovery.verifySoftMargin2FaultMod10()
        XCTAssertEqual(softP7.hardRecovered, 0)
        XCTAssertGreaterThanOrEqual(softP7.softRecovered, 290)
        XCTAssertEqual(softP7.softSilentAccepts, 0)

        let extOracle: ([Double]) -> (scores: [Double], slacks: [Double]) = { u in
            let g = u[0], r = u[1], k = u[2], b = u[3], nc = u[4], ls = u[5], dog = u[6]
            let museum = 62.0 + 14.0 * r + 9.0 * g - 5.0 * k - 18.0 * b - 12.0 * ls + 14.0 * (g * r) - 28.0 * (g * r * ls) - 24.0 * dog
            let castle = 76.0 - 16.0 * r + 10.0 * k - 14.0 * b - 10.0 * nc - 16.0 * ls - 34.0 * (g * nc) - 24.0 * (r * ls) - 10.0 * dog
            let park = 60.0 + 16.0 * k - 22.0 * r + 14.0 * b + 8.0 * nc - 30.0 * (r * k) + 10.0 * (g * (1.0 - r)) + 26.0 * dog
            let cafe = 50.0 + 12.0 * g + 10.0 * r + 14.0 * ls + 10.0 * b - 18.0 * (k * ls) + 22.0 * (g * r * ls) + 8.0 * dog - 14.0 * r * dog
            let budgetLeft = 150.0 - 110.0 * b
            let slacks = [
                budgetLeft - (22.0 + 8.0 * k + 10.0 * g),
                budgetLeft - (28.0 + 10.0 * k + 14.0 * g),
                budgetLeft - (6.0 + 2.0 * k),
                budgetLeft - (18.0 + 6.0 * k + 8.0 * g),
            ]
            return ([museum, castle, park, cafe], slacks)
        }
        let tExt0 = DispatchTime.now().uptimeNanoseconds
        let extended7 = referenceEngine.extendWithNewVariable(name: "Dog", extendedOracle: extOracle)
        let extUs = Double(DispatchTime.now().uptimeNanoseconds - tExt0) / 1_000.0
        var exact128 = 0
        for mask in 0..<128 {
            var u = [Double](repeating: 0.0, count: 7)
            for b in 0..<7 where ((mask >> b) & 1) == 1 { u[b] = 1.0 }
            let ev = extended7.evaluate(deltas: u, autoProbeIfUncertified: false)
            let ref = extOracle(u)
            let refEff = EditableDecisionManifoldEngine.defaultFamilyOutingPenalty(ref.scores, ref.slacks)
            var refBest = 0
            for c in 1..<4 where refEff[c] > refEff[refBest] { refBest = c }
            if ev.winningIndex == refBest { exact128 += 1 }
        }
        XCTAssertEqual(exact128, 128)

        let multiVal = SafeFormulaEvaluator.evaluateMultiline("v = 25\nt = 4\ndist_m = v * t\nans = dist_m")
        XCTAssertNotNil(multiVal)
        let unitRes = SafeFormulaEvaluator.matchOptionWithUnitFrame(value: multiVal ?? 0.0, optionNumbers: [0.1, 0.5, 2.5])
        XCTAssertEqual(unitRes.matchedOptionIndex, 0)
        XCTAssertEqual(unitRes.matchMode, "unit_frame")
        XCTAssertFalse(ShadowMicrokernelEngine.shouldConsultDeepSeekEngram(domain: "math", prompt: "solve for x"))
        XCTAssertTrue(ShadowMicrokernelEngine.shouldConsultDeepSeekEngram(domain: "coding", prompt: "Python dictionary hash"))

        let receipt: [String: Any] = [
            "device": "iPhone 15 Pro (physical)",
            "trilogy_post_death_demo": [
                "snapshot_disk_bytes": snapBytes,
                "certificate_b_verified_worlds": certB.verifiedWorlds,
                "certificate_b_disagreements": certB.disagreements,
                "post_death_64_worlds_disagreements": worldDisagreements,
                "post_death_384_single_edits_disagreements": singleEditDisagreements,
                "post_death_total_single_edits": totalSingleEdits,
                "witness_no_constraints_then_late": wNoneLate.winningOption,
                "witness_kids_then_late": wKidsLate.winningOption,
                "witness_grandma_rain_late": afterLate.winningOption,
                "gemma_unloaded_confirmed": !isLoadedAfterUnload,
            ],
            "q4_prefix_snapshot_iphone": [
                "mlx_load_ms": loadMs,
                "prefix_tokens": prefReceipt.prefixTokens,
                "prefix_prefill_ms": prefReceipt.prefillMs,
                "prefix_disk_bytes": prefReceipt.diskBytes,
                "prefix_save_ms": prefReceipt.saveMs,
                "prefix_cold_reload_ms": reloadMs,
                "prefix_reloaded_kv_bytes": reloadedKVBytes,
                "choice_score_ms": scoreMs,
                "choice_top1_exact_before_and_after_reload": true,
            ],
            "unlocks_verified_on_device": [
                "soft_margin_p7_2fault_recovered": softP7.softRecovered,
                "soft_margin_p7_2fault_total": softP7.totalWorlds,
                "soft_margin_p7_2fault_silent_accepts": softP7.softSilentAccepts,
                "hard_p7_2fault_recovered": softP7.hardRecovered,
                "incremental_d6_to_d7_us": extUs,
                "incremental_d6_to_d7_exact_128": exact128,
                "multiline_formula_unit_frame_match": unitRes.matchMode,
                "engram_l4_math_blocked": true,
                "engram_l4_coding_allowed": true,
            ],
        ]
        let outURL = docs.appendingPathComponent("trilogy_post_death_and_unlocks_iphone15pro_receipt.json")
        let data = try JSONSerialization.data(withJSONObject: receipt, options: [.prettyPrinted, .sortedKeys])
        try data.write(to: outURL, options: .atomic)
        try? FileManager.default.removeItem(at: snapURL)
        try? FileManager.default.removeItem(at: prefixURL)
    }
}
