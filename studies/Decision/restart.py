from pathlib import Path
from tempfile import TemporaryDirectory
import subprocess
from worlds import score,win
assert __debug__
root=Path(__file__).resolve().parent
with TemporaryDirectory() as scratch:
    folder=Path(scratch)
    data=folder/"data"
    data.mkdir()
    main=folder/"main.swift"
    main.write_bytes((root/"snapshot.swift").read_bytes())
    exe=folder/"probe"
    subprocess.run(["swiftc",root/"SkillLibrary.swift",root/"Durable.swift",main,"-o",exe],check=True)
    records=subprocess.check_output([exe,"save",data],text=True).splitlines()
    cases={key:(int(m),int(n)) for key,m,n in (r.split() for r in records)}
    assert len(cases)==64 and set(m for m,n in cases.values())==set(range(64))
    seen=set()
    for r in subprocess.check_output([exe,"read",data],text=True).splitlines():
        key,mask,flags,winner,scores=r.split()
        goal=cases[key][0]^int(mask)
        assert flags==format(goal,"06b")[::-1]
        assert int(winner)==win(goal) and list(map(int,scores.split(",")))==score(goal)
        seen.add((key,int(mask)))
    assert seen=={(key,i) for key in cases for i in range(64)}
    sizes=[n for m,n in cases.values()]
    print("separate process snapshots",len(cases),"bytes",min(sizes),max(sizes),"verified",len(seen))
