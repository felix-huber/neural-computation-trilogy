"""Clean-room replay of this research example on a single CPU. No network."""
from pathlib import Path
from tempfile import TemporaryDirectory
import json,shutil,subprocess,sys
assert __debug__
root=Path(__file__).resolve().parent
def run(folder,*args):
    return subprocess.check_output([sys.executable,'-B',*args],cwd=folder,text=True).strip()
with TemporaryDirectory() as work:
    p=Path(work)
    for name in ['query.py','codec.py','million.bin']:
        shutil.copyfile(root/name,p/name)
    raw=run(p,'query.py')
    after=run(p,'query.py','1048575=69')
    print('decoded without source',raw,after)
    for name in ['verify.py','rewind.py']:
        shutil.copyfile(root/name,p/name)
        run(p,name)
    for name in ['counts.json','rewind.json']:
        assert json.loads((root/name).read_text())==json.loads((p/name).read_text())
        print('matched',name)
    doc=json.loads((p/'counts.json').read_text())
    assert bytes.fromhex(doc['large']['blob_hex'])==(p/'million.bin').read_bytes()
    assert [raw,after]==doc['large']['standalone']
    if '--symbolic' not in sys.argv:
        for name in ['bridge.py','weights.py','train.py','clock.json',*(f'D_{s}.pt' for s in [101,202,303,404,505])]:
            shutil.copyfile(root/name,p/name)
        run(p,'bridge.py')
        assert json.loads((p/'bridge.json').read_text())==json.loads((root/'bridge.json').read_text())
        print('matched bridge.json')

