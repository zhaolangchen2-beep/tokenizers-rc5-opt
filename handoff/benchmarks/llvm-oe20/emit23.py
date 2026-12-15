import ctypes as c,sys,os
from pathlib import Path
L=c.CDLL(sys.argv[1])
p=c.c_void_p
t=c.c_char_p
i=c.c_int
def fn(n,r,*a):
 f=getattr(L,"LLVM"+n)
 f.argtypes=a
 f.restype=r
 return f
for sub in ["TargetInfo","Target","TargetMC","AsmPrinter","AsmParser"]:
 fn("InitializeAArch64"+sub,None)()
ctx=fn("ContextCreate",p)()
err=t()
mod=p()
buf=p()
def ok(x):
 if x: raise RuntimeError(err.value[:600])
ok(fn("CreateMemoryBufferWithContentsOfFile",i,t,p,p)(os.fsencode(sys.argv[2]),c.byref(buf),c.byref(err)))
ok(fn("ParseIRInContext",i,p,p,p,p)(ctx,buf,c.byref(mod),c.byref(err)))
ok(fn("VerifyModule",i,p,i,p)(mod,2,c.byref(err)))
target=p()
triple=b"aarch64-unknown-linux-gnu"
ok(fn("GetTargetFromTriple",i,t,p,p)(triple,c.byref(target),c.byref(err)))
tm=fn("CreateTargetMachine",p,p,t,t,t,i,i,i)(target,triple,sys.argv[3].encode(),b"+crc",3,2,0)
ok(fn("TargetMachineEmitToFile",i,p,p,t,i,p)(tm,mod,os.fsencode(sys.argv[4]),1,c.byref(err)))
