import subprocess,sys,json,os
from pathlib import Path
for name in sys.argv[1:]:
 a=json.loads(Path("rust.json").read_text())
 a[a.index("-o")+1]=str(Path(name+".so").resolve())
 a=[str(Path(name+".o").resolve()) if v.endswith(".rcgu.o") else v for v in a]
 subprocess.run([os.environ['CC_aarch64_unknown_linux_gnu'],*a],check=True)
 libs=subprocess.check_output(["nm","-D",name+".so"],text=True)
 assert "PyInit_tokenizers" in libs and " U llvm." not in libs
