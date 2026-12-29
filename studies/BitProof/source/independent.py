from pathlib import Path
import tempfile,subprocess
with tempfile.TemporaryDirectory() as d:
    p=Path(d)/'decode'
    subprocess.run(['clang++','-O3','-std=c++17','decode.cpp','-o',p],check=True)
    subprocess.run([p],check=True)
