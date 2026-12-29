from pathlib import Path
import tempfile,subprocess,sys,json
assert __debug__
root=Path(__file__).resolve().parent
verifier=Path.home()/".codex/skills/ios-verification-kit/scripts/verify_xcresult.py"
record=json.loads(subprocess.check_output([sys.executable,verifier,"--xcresult",sys.argv[1],"--min-executed","1","--max-runtime-warnings","0","--require-device-model","iPhone 15 Pro"]))
assert record["status"]=="PASS" and record["passed_tests"]==1
with tempfile.TemporaryDirectory() as scratch:
    folder=Path(scratch)/"attachments"
    subprocess.run(["xcrun","xcresulttool","export","attachments","--path",sys.argv[1],"--output-path",folder],check=True,capture_output=True)
    matches=[p for p in folder.iterdir() if p.is_file() and p.read_bytes()==next(root.glob("trilogy_post*json")).read_bytes()]
    print("Matching receipt attachments",len(matches))
print(json.dumps({k:record[k] for k in ["xcresult_sha256","device_models_found","passed_tests","failed_tests","runtime_warnings_count","status"]}|{"identical_attachments":len(matches)}))
