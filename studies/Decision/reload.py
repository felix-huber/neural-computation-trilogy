from pathlib import Path
import subprocess
here=Path(__file__).resolve().parent
engine=(here/"EditableDecisionManifold.swift").read_text()
start=engine.index("        let oracle:",engine.index("public static func makeDefaultFamilyOutingEngine"))
end=engine.index("        return EditableDecisionManifoldEngine(",start)
source="\n".join([(here/"SkillLibrary.swift").read_text(),engine,engine[start:end],(here/"reload.swift").read_text()])
subprocess.run(["swift","-"],input=source,text=True,check=True)
