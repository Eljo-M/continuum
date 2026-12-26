"""Independent reference. No Torch or kernel imports."""
import math
import numpy as np
import struct

F=np.float32
def fp8(b):
    if not 0<=b<=126:
        raise ValueError('scale outside nonnegative E4M3FN range')
    expo,m=divmod(int(b),8)
    return math.ldexp(8+m,expo-10) if expo else m/512

def fp4(b):
    if not 0<=b<=15:
        raise ValueError('invalid nibble')
    exponent,mant=divmod(b&7,2)
    mag=math.ldexp(2+mant,exponent-2) if exponent else mant/2
    return math.copysign(mag,-1 if b&8 else 1)

TABLE8=np.array([fp8(i) for i in range(127)],dtype=np.float32)
TABLE4=np.array([fp4(i) for i in range(16)],dtype=np.float32)
def decoded(p,s,g,shape):
    length=math.prod(shape)
    if len(p)!=(length+1)//2 or len(s)!=(length+15)//16:
        raise ValueError("bad length")
    codes=np.empty(len(p)*2,dtype='u1')
    codes[::2]=p%16
    codes[1::2]=p//16
    groups=TABLE8[s]*F(g)
    return (TABLE4[codes[:length]]*groups.repeat(16)[:length]).reshape(shape)

def nearest(z,table):
    # The lowest code with even LSB wins exact midpoint ties.
    return min(range(len(table)),key=lambda i:(abs(float(table[i])-z), i&1))

def encode(values):
    vals=[F(v) for v in values]
    if not all(map(math.isfinite,vals)):raise ValueError("nonfinite")
    peak=max(map(abs,vals),default=0)
    global_scale=max(F(float(peak)/2688),F(2.**-149)) if peak else F(1)
    codes=[]
    scales=[]
    for start in range(0,len(vals),16):
        group=vals[start:start+16]
        m=max(map(abs,group))
        target=F(float(m)/(6*float(global_scale))) if peak<2.**-114 else F(m/F(6*float(global_scale)))
        if global_scale==2.**-149 and m:target=max(1.,target)
        s=nearest(min(448.,float(target)),TABLE8)
        scales.append(s)
        step=F(float(TABLE8[s])*float(global_scale))
        for x in group:
            if not step:relative=0.
            else:
                with np.errstate(over='ignore'):
                    inv=F(1./float(step))
                relative=F(float(x)*float(inv)) if math.isfinite(inv) else F(float(x)/float(step))
            sign=int(np.signbit(x))*8
            codes.append(sign+nearest(abs(float(relative)),TABLE4[:8]))
    if len(codes)%2:codes.append(0)
    return bytes(a+16*b for a,b in zip(codes[::2],codes[1::2])),bytes(scales),struct.pack('<f',float(global_scale))
