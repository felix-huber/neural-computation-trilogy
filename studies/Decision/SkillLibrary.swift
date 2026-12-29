import Foundation
import SQLite3

public enum CompositionalFreedomMath {
    public static func binomial(_ n: Int, _ r: Int) -> Int {
        guard r >= 0 && r <= n else { return 0 }
        let k = min(r, n - r)
        if k == 0 { return 1 }
        var res = 1
        for i in 1...k {
            res = res * (n - k + i) / i
        }
        return res
    }

    public static func requiredDistinguishableBits(depth d: Int, switches k: Int) -> Int {
        guard d >= 1 else { return 0 }
        let upper = max(0, min(k, d - 1))
        var sum = 0
        for j in 0...upper {
            sum += binomial(d - 1, j)
        }
        return 2 * sum
    }
}

public struct SkillSwitchTrigger: Codable, Equatable, Sendable {
    public let scalarKey: String
    public let comparator: String
    public let threshold: Double
    public let alternateSkillId: String

    public init(scalarKey: String, comparator: String, threshold: Double, alternateSkillId: String) {
        self.scalarKey = scalarKey
        self.comparator = comparator
        self.threshold = threshold
        self.alternateSkillId = alternateSkillId
    }

    public func matches(value: Double) -> Bool {
        switch comparator {
        case "<": return value < threshold
        case "<=": return value <= threshold
        case ">": return value > threshold
        case ">=": return value >= threshold
        default: return false
        }
    }
}

public enum SkillArgBinding: Codable, Equatable, Sendable {
    case literalString(String)
    case literalNumber(Double)
    case param(String)
    case ref(String)
}

public struct SkillDAGNode: Codable, Equatable, Sendable {
    public let id: String
    public let opKind: String
    public let target: String
    public let args: [String: SkillArgBinding]
    public let outKey: String
    public let switchTrigger: SkillSwitchTrigger?

    public init(
        id: String,
        opKind: String,
        target: String,
        args: [String: SkillArgBinding],
        outKey: String,
        switchTrigger: SkillSwitchTrigger? = nil
    ) {
        self.id = id
        self.opKind = opKind
        self.target = target
        self.args = args
        self.outKey = outKey
        self.switchTrigger = switchTrigger
    }
}

public struct CompiledSkillProgram: Codable, Equatable, Sendable {
    public let skillId: String
    public let intentSummary: String
    public let paramNames: [String]
    public let nodes: [SkillDAGNode]
    public let canvasSpace: String?
    public let maxStrategySwitches: Int
    public let version: Int
    public let replayCount: Int

    public init(
        skillId: String,
        intentSummary: String,
        paramNames: [String],
        nodes: [SkillDAGNode],
        canvasSpace: String? = nil,
        maxStrategySwitches: Int = 1,
        version: Int = 1,
        replayCount: Int = 0
    ) {
        self.skillId = skillId
        self.intentSummary = intentSummary
        self.paramNames = paramNames
        self.nodes = nodes
        self.canvasSpace = canvasSpace
        self.maxStrategySwitches = maxStrategySwitches
        self.version = version
        self.replayCount = replayCount
    }

    public var freedomBitsKdk: Int {
        CompositionalFreedomMath.requiredDistinguishableBits(depth: max(1, nodes.count), switches: maxStrategySwitches)
    }
}

public struct CompiledSkill: Codable, Equatable, Sendable {
    public let skillId: String
    public let domain: String
    public let requiredTools: [String]
    public let requiredInputKeys: [String]
    public let forbiddenInputKeys: [String]
    public let primaryUIMode: String
    public let secondaryFullscreenMode: String?
    public let version: Int
    public let replayCount: Int
}

public struct CompiledToolCapability: Codable, Equatable, Sendable {
    public let name: String
    public let summary: String
    public let language: String
    public let code: String
    public let paramNames: [String]
    public let verifierCode: String
    public let version: Int
    public let callCount: Int
    public let revoked: Bool

    public init(
        name: String,
        summary: String,
        language: String,
        code: String,
        paramNames: [String],
        verifierCode: String = "",
        version: Int = 1,
        callCount: Int = 0,
        revoked: Bool = false
    ) {
        self.name = name
        self.summary = summary
        self.language = language
        self.code = code
        self.paramNames = paramNames
        self.verifierCode = verifierCode
        self.version = version
        self.callCount = callCount
        self.revoked = revoked
    }
}

public enum SkillReplayCheck: Equatable, Sendable {
    case eligible(CompiledSkill)
    case refused(reason: String)
    case miss
}

public final class SkillLibraryStore {
    private var db: OpaquePointer?
    private let lock = NSRecursiveLock()

    public init(path: String) throws {
        let flags = SQLITE_OPEN_READWRITE | SQLITE_OPEN_CREATE | SQLITE_OPEN_FULLMUTEX
        if sqlite3_open_v2(path, &db, flags, nil) != SQLITE_OK {
            throw NSError(domain: "OmegaSkillLibrary", code: 1)
        }
        try exec("PRAGMA journal_mode=WAL;")
        try exec("""
            CREATE TABLE IF NOT EXISTS skills (
                skill_id TEXT PRIMARY KEY,
                domain TEXT NOT NULL,
                required_tools_json TEXT NOT NULL,
                required_inputs_json TEXT NOT NULL,
                forbidden_inputs_json TEXT NOT NULL,
                primary_ui_mode TEXT NOT NULL,
                secondary_fs_mode TEXT,
                version INTEGER NOT NULL,
                replay_count INTEGER NOT NULL DEFAULT 0
            );
            CREATE TABLE IF NOT EXISTS skill_programs (
                skill_id TEXT PRIMARY KEY,
                program_json TEXT NOT NULL,
                replay_count INTEGER NOT NULL DEFAULT 0
            );
            CREATE TABLE IF NOT EXISTS generic_kv_cache (
                cache_key TEXT PRIMARY KEY,
                payload_json TEXT NOT NULL,
                updated_epoch REAL NOT NULL
            );
            CREATE TABLE IF NOT EXISTS compiled_tools (
                tool_name TEXT PRIMARY KEY,
                summary TEXT NOT NULL,
                language TEXT NOT NULL,
                code TEXT NOT NULL,
                param_names_json TEXT NOT NULL,
                verifier_code TEXT NOT NULL,
                version INTEGER NOT NULL DEFAULT 1,
                call_count INTEGER NOT NULL DEFAULT 0,
                revoked INTEGER NOT NULL DEFAULT 0
            );
            """)
    }

    deinit {
        if let db { sqlite3_close(db) }
    }

    public func close() {
        if let db {
            sqlite3_close(db)
            self.db = nil
        }
    }

    private func exec(_ sql: String) throws {
        var err: UnsafeMutablePointer<CChar>?
        if sqlite3_exec(db, sql, nil, nil, &err) != SQLITE_OK {
            let msg = err.map { String(cString: $0) } ?? "sqlite error"
            sqlite3_free(err)
            throw NSError(domain: "OmegaSkillLibrary", code: 2, userInfo: [NSLocalizedDescriptionKey: msg])
        }
    }

    private func encodeStrings(_ list: [String]) -> String {
        guard let d = try? JSONEncoder().encode(list), let s = String(data: d, encoding: .utf8) else { return "[]" }
        return s
    }

    private func decodeStrings(_ raw: String) -> [String] {
        guard let d = raw.data(using: .utf8), let arr = try? JSONDecoder().decode([String].self, from: d) else { return [] }
        return arr
    }

    public func registerSkill(_ skill: CompiledSkill) throws {
        try exec("BEGIN IMMEDIATE;")
        let sql = """
            INSERT OR REPLACE INTO skills
            (skill_id, domain, required_tools_json, required_inputs_json, forbidden_inputs_json, primary_ui_mode, secondary_fs_mode, version, replay_count)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?);
            """
        var stmt: OpaquePointer?
        guard sqlite3_prepare_v2(db, sql, -1, &stmt, nil) == SQLITE_OK else {
            try? exec("ROLLBACK;")
            throw NSError(domain: "OmegaSkillLibrary", code: 3)
        }
        defer { sqlite3_finalize(stmt) }
        sqlite3_bind_text(stmt, 1, (skill.skillId as NSString).utf8String, -1, nil)
        sqlite3_bind_text(stmt, 2, (skill.domain as NSString).utf8String, -1, nil)
        sqlite3_bind_text(stmt, 3, (encodeStrings(skill.requiredTools) as NSString).utf8String, -1, nil)
        sqlite3_bind_text(stmt, 4, (encodeStrings(skill.requiredInputKeys) as NSString).utf8String, -1, nil)
        sqlite3_bind_text(stmt, 5, (encodeStrings(skill.forbiddenInputKeys) as NSString).utf8String, -1, nil)
        sqlite3_bind_text(stmt, 6, (skill.primaryUIMode as NSString).utf8String, -1, nil)
        if let sec = skill.secondaryFullscreenMode {
            sqlite3_bind_text(stmt, 7, (sec as NSString).utf8String, -1, nil)
        } else {
            sqlite3_bind_null(stmt, 7)
        }
        sqlite3_bind_int(stmt, 8, Int32(skill.version))
        sqlite3_bind_int(stmt, 9, Int32(skill.replayCount))
        guard sqlite3_step(stmt) == SQLITE_DONE else {
            try? exec("ROLLBACK;")
            throw NSError(domain: "OmegaSkillLibrary", code: 4)
        }
        try exec("COMMIT;")
    }

    public func checkEligibility(skillId: String, availableKeys: Set<String>) throws -> SkillReplayCheck {
        let sql = """
            SELECT skill_id, domain, required_tools_json, required_inputs_json, forbidden_inputs_json, primary_ui_mode, secondary_fs_mode, version, replay_count
            FROM skills WHERE skill_id = ?;
            """
        var stmt: OpaquePointer?
        guard sqlite3_prepare_v2(db, sql, -1, &stmt, nil) == SQLITE_OK else { return .miss }
        defer { sqlite3_finalize(stmt) }
        sqlite3_bind_text(stmt, 1, (skillId as NSString).utf8String, -1, nil)
        guard sqlite3_step(stmt) == SQLITE_ROW else { return .miss }

        let sid = String(cString: sqlite3_column_text(stmt, 0))
        let dom = String(cString: sqlite3_column_text(stmt, 1))
        let tools = decodeStrings(String(cString: sqlite3_column_text(stmt, 2)))
        let reqInputs = decodeStrings(String(cString: sqlite3_column_text(stmt, 3)))
        let forbidInputs = decodeStrings(String(cString: sqlite3_column_text(stmt, 4)))
        let uiMode = String(cString: sqlite3_column_text(stmt, 5))
        let secMode = sqlite3_column_text(stmt, 6).map { String(cString: $0) }
        let ver = Int(sqlite3_column_int(stmt, 7))
        let rc = Int(sqlite3_column_int(stmt, 8))

        let forbiddenHits = forbidInputs.filter { availableKeys.contains($0) }
        if !forbiddenHits.isEmpty {
            return .refused(reason: "Precondition conflict: \(forbiddenHits.joined(separator: ", ")) already encodes the rule.")
        }
        let missing = reqInputs.filter { !availableKeys.contains($0) }
        if !missing.isEmpty {
            return .refused(reason: "Missing required inputs: \(missing.joined(separator: ", ")).")
        }
        let skill = CompiledSkill(
            skillId: sid,
            domain: dom,
            requiredTools: tools,
            requiredInputKeys: reqInputs,
            forbiddenInputKeys: forbidInputs,
            primaryUIMode: uiMode,
            secondaryFullscreenMode: secMode,
            version: ver,
            replayCount: rc
        )
        return .eligible(skill)
    }

    public func recordReplay(skillId: String) throws {
        try exec("BEGIN IMMEDIATE;")
        let sql = "UPDATE skills SET replay_count = replay_count + 1 WHERE skill_id = ?;"
        var stmt: OpaquePointer?
        if sqlite3_prepare_v2(db, sql, -1, &stmt, nil) == SQLITE_OK {
            sqlite3_bind_text(stmt, 1, (skillId as NSString).utf8String, -1, nil)
            _ = sqlite3_step(stmt)
            sqlite3_finalize(stmt)
        }
        try exec("COMMIT;")
    }

    public func saveProgram(_ program: CompiledSkillProgram) throws {
        guard let data = try? JSONEncoder().encode(program),
              let json = String(data: data, encoding: .utf8) else { return }
        try exec("BEGIN IMMEDIATE;")
        let sql = "INSERT OR REPLACE INTO skill_programs (skill_id, program_json, replay_count) VALUES (?, ?, ?);"
        var stmt: OpaquePointer?
        if sqlite3_prepare_v2(db, sql, -1, &stmt, nil) == SQLITE_OK {
            sqlite3_bind_text(stmt, 1, (program.skillId as NSString).utf8String, -1, nil)
            sqlite3_bind_text(stmt, 2, (json as NSString).utf8String, -1, nil)
            sqlite3_bind_int(stmt, 3, Int32(program.replayCount))
            _ = sqlite3_step(stmt)
            sqlite3_finalize(stmt)
        }
        try exec("COMMIT;")
    }

    public func loadProgram(skillId: String) -> CompiledSkillProgram? {
        let sql = "SELECT program_json, replay_count FROM skill_programs WHERE skill_id = ?;"
        var stmt: OpaquePointer?
        guard sqlite3_prepare_v2(db, sql, -1, &stmt, nil) == SQLITE_OK else { return nil }
        defer { sqlite3_finalize(stmt) }
        sqlite3_bind_text(stmt, 1, (skillId as NSString).utf8String, -1, nil)
        guard sqlite3_step(stmt) == SQLITE_ROW, let ptr = sqlite3_column_text(stmt, 0) else { return nil }
        let json = String(cString: ptr)
        let rc = Int(sqlite3_column_int(stmt, 1))
        guard let d = json.data(using: .utf8),
              let decoded = try? JSONDecoder().decode(CompiledSkillProgram.self, from: d) else { return nil }
        return CompiledSkillProgram(
            skillId: decoded.skillId,
            intentSummary: decoded.intentSummary,
            paramNames: decoded.paramNames,
            nodes: decoded.nodes,
            canvasSpace: decoded.canvasSpace,
            maxStrategySwitches: decoded.maxStrategySwitches,
            version: decoded.version,
            replayCount: rc
        )
    }

    public func incrementProgramReplay(skillId: String) {
        let sql = "UPDATE skill_programs SET replay_count = replay_count + 1 WHERE skill_id = ?;"
        var stmt: OpaquePointer?
        if sqlite3_prepare_v2(db, sql, -1, &stmt, nil) == SQLITE_OK {
            sqlite3_bind_text(stmt, 1, (skillId as NSString).utf8String, -1, nil)
            _ = sqlite3_step(stmt)
            sqlite3_finalize(stmt)
        }
    }

    public func putCache(key: String, json: String) {
        lock.lock()
        defer { lock.unlock() }
        let sql = "INSERT OR REPLACE INTO generic_kv_cache (cache_key, payload_json, updated_epoch) VALUES (?, ?, ?);"
        var stmt: OpaquePointer?
        if sqlite3_prepare_v2(db, sql, -1, &stmt, nil) == SQLITE_OK {
            sqlite3_bind_text(stmt, 1, (key as NSString).utf8String, -1, nil)
            sqlite3_bind_text(stmt, 2, (json as NSString).utf8String, -1, nil)
            sqlite3_bind_double(stmt, 3, Date().timeIntervalSince1970)
            _ = sqlite3_step(stmt)
            sqlite3_finalize(stmt)
        }
    }

    public func getCache(key: String) -> String? {
        lock.lock()
        defer { lock.unlock() }
        let sql = "SELECT payload_json FROM generic_kv_cache WHERE cache_key = ?;"
        var stmt: OpaquePointer?
        guard sqlite3_prepare_v2(db, sql, -1, &stmt, nil) == SQLITE_OK else { return nil }
        defer { sqlite3_finalize(stmt) }
        sqlite3_bind_text(stmt, 1, (key as NSString).utf8String, -1, nil)
        guard sqlite3_step(stmt) == SQLITE_ROW, let ptr = sqlite3_column_text(stmt, 0) else { return nil }
        return String(cString: ptr)
    }

    public func saveCompiledTool(_ tool: CompiledToolCapability) throws {
        try exec("BEGIN IMMEDIATE;")
        let sql = """
            INSERT OR REPLACE INTO compiled_tools
            (tool_name, summary, language, code, param_names_json, verifier_code, version, call_count, revoked)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?);
            """
        var stmt: OpaquePointer?
        guard sqlite3_prepare_v2(db, sql, -1, &stmt, nil) == SQLITE_OK else {
            try? exec("ROLLBACK;")
            throw NSError(domain: "OmegaSkillLibrary", code: 5)
        }
        defer { sqlite3_finalize(stmt) }
        sqlite3_bind_text(stmt, 1, (tool.name as NSString).utf8String, -1, nil)
        sqlite3_bind_text(stmt, 2, (tool.summary as NSString).utf8String, -1, nil)
        sqlite3_bind_text(stmt, 3, (tool.language as NSString).utf8String, -1, nil)
        sqlite3_bind_text(stmt, 4, (tool.code as NSString).utf8String, -1, nil)
        sqlite3_bind_text(stmt, 5, (encodeStrings(tool.paramNames) as NSString).utf8String, -1, nil)
        sqlite3_bind_text(stmt, 6, (tool.verifierCode as NSString).utf8String, -1, nil)
        sqlite3_bind_int(stmt, 7, Int32(tool.version))
        sqlite3_bind_int(stmt, 8, Int32(tool.callCount))
        sqlite3_bind_int(stmt, 9, tool.revoked ? 1 : 0)
        guard sqlite3_step(stmt) == SQLITE_DONE else {
            try? exec("ROLLBACK;")
            throw NSError(domain: "OmegaSkillLibrary", code: 6)
        }
        try exec("COMMIT;")
    }

    public func loadCompiledTool(name: String) -> CompiledToolCapability? {
        let sql = """
            SELECT tool_name, summary, language, code, param_names_json, verifier_code, version, call_count, revoked
            FROM compiled_tools WHERE tool_name = ? AND revoked = 0;
            """
        var stmt: OpaquePointer?
        guard sqlite3_prepare_v2(db, sql, -1, &stmt, nil) == SQLITE_OK else { return nil }
        defer { sqlite3_finalize(stmt) }
        sqlite3_bind_text(stmt, 1, (name as NSString).utf8String, -1, nil)
        guard sqlite3_step(stmt) == SQLITE_ROW else { return nil }
        return CompiledToolCapability(
            name: String(cString: sqlite3_column_text(stmt, 0)),
            summary: String(cString: sqlite3_column_text(stmt, 1)),
            language: String(cString: sqlite3_column_text(stmt, 2)),
            code: String(cString: sqlite3_column_text(stmt, 3)),
            paramNames: decodeStrings(String(cString: sqlite3_column_text(stmt, 4))),
            verifierCode: String(cString: sqlite3_column_text(stmt, 5)),
            version: Int(sqlite3_column_int(stmt, 6)),
            callCount: Int(sqlite3_column_int(stmt, 7)),
            revoked: sqlite3_column_int(stmt, 8) != 0
        )
    }

    public func listActiveCompiledTools() -> [CompiledToolCapability] {
        let sql = """
            SELECT tool_name, summary, language, code, param_names_json, verifier_code, version, call_count, revoked
            FROM compiled_tools WHERE revoked = 0 ORDER BY call_count DESC, tool_name ASC;
            """
        var stmt: OpaquePointer?
        guard sqlite3_prepare_v2(db, sql, -1, &stmt, nil) == SQLITE_OK else { return [] }
        defer { sqlite3_finalize(stmt) }
        var list: [CompiledToolCapability] = []
        while sqlite3_step(stmt) == SQLITE_ROW {
            list.append(CompiledToolCapability(
                name: String(cString: sqlite3_column_text(stmt, 0)),
                summary: String(cString: sqlite3_column_text(stmt, 1)),
                language: String(cString: sqlite3_column_text(stmt, 2)),
                code: String(cString: sqlite3_column_text(stmt, 3)),
                paramNames: decodeStrings(String(cString: sqlite3_column_text(stmt, 4))),
                verifierCode: String(cString: sqlite3_column_text(stmt, 5)),
                version: Int(sqlite3_column_int(stmt, 6)),
                callCount: Int(sqlite3_column_int(stmt, 7)),
                revoked: sqlite3_column_int(stmt, 8) != 0
            ))
        }
        return list
    }

    public func revokeCompiledTool(name: String) throws {
        try exec("BEGIN IMMEDIATE;")
        let sql = "UPDATE compiled_tools SET revoked = 1 WHERE tool_name = ?;"
        var stmt: OpaquePointer?
        if sqlite3_prepare_v2(db, sql, -1, &stmt, nil) == SQLITE_OK {
            sqlite3_bind_text(stmt, 1, (name as NSString).utf8String, -1, nil)
            _ = sqlite3_step(stmt)
            sqlite3_finalize(stmt)
        }
        try exec("COMMIT;")
    }

    public func incrementCompiledToolCall(name: String) {
        let sql = "UPDATE compiled_tools SET call_count = call_count + 1 WHERE tool_name = ?;"
        var stmt: OpaquePointer?
        if sqlite3_prepare_v2(db, sql, -1, &stmt, nil) == SQLITE_OK {
            sqlite3_bind_text(stmt, 1, (name as NSString).utf8String, -1, nil)
            _ = sqlite3_step(stmt)
            sqlite3_finalize(stmt)
        }
    }
}
