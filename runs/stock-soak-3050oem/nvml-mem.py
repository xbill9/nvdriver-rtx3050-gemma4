"""nvml-mem.py get | set <MHz> : memory clock offset through NVIDIA's own library (set needs root)."""
import ctypes as c, sys
n=c.CDLL("libnvidia-ml.so.1"); n.nvmlErrorString.restype=c.c_char_p; n.nvmlInit_v2(); h=c.c_void_p(); n.nvmlDeviceGetHandleByIndex_v2(0,c.byref(h))
e=lambda r:n.nvmlErrorString(r).decode()
if sys.argv[1]=="set": print("set",sys.argv[2],e(n.nvmlDeviceSetMemClkVfOffset(h,int(sys.argv[2]))))
v=c.c_int(); r=n.nvmlDeviceGetMemClkVfOffset(h,c.byref(v)); print("offset",v.value,e(r))
a,b=c.c_int(),c.c_int(); r=n.nvmlDeviceGetMemClkMinMaxVfOffset(h,c.byref(a),c.byref(b)); print("allowed",a.value,b.value,e(r))
