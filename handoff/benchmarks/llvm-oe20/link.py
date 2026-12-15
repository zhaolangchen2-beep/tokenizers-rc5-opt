#!/usr/bin/python3.11
import sys,os,json,shutil,pathlib
out=pathlib.Path(os.environ["D"])
args=sys.argv[1:]
if any(x.endswith("libtokenizers.so") for x in args):
 saved=[]
 for i,x in enumerate(args):
  flag="-Wl,--version-script="
  stem=x.removeprefix(flag)
  if (x.startswith(flag) or x.endswith((".o",".a",".rlib"))) and os.path.isfile(stem):
   p=out/(str(i)+"-"+os.path.basename(stem))
   shutil.copyfile(stem,p)
   x=(flag if x.startswith(flag) else "")+str(p)
  saved.append(x)
 (out/"link.json").write_text(json.dumps(saved))
os.execv(os.environ["CC_aarch64_unknown_linux_gnu"],["aarch64-cc",*args])
