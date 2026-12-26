"""Validated NVFP4 inference path for the archived CONTINUUM v2.8 implementation.

The storage layout remains the original flat sequence of 16-value groups.
Preparation synchronizes for weight validation. Inference requires no scalar read.
Callers must order their input writes before preparation and each forward call.
Dense matmul suppresses local autocast. Keep the process-wide matmul policy
stable during calls and graph construction. Reduced FP32 policies are refused
on the dense FP32 path. The Triton route has its own explicit input precision.
CPU calls require gradual underflow. Keep denormal handling consistent on
the calling thread and all CPU workers for the lifetime of the operation.
"""
from __future__ import annotations

from contextlib import nullcontext
from math import prod, isfinite
from struct import pack, unpack
import torch
from . import _wire as v28

_WIDE = (torch.float16, torch.bfloat16, torch.float32)
_MIN = 2.**-149
_MAX_G = unpack('f', pack('f', torch.finfo(torch.float32).max / 2688.))[0]
_LIMIT = (1<<31)-1

def _shape(shape, *, matrix=False):
    if type(shape) not in (tuple, list, torch.Size) or (matrix and len(shape)!=2):
        raise TypeError("expected an explicit shape")
    if any(type(i) is not int or i < int(matrix) or i > _LIMIT for i in shape):
        raise ValueError("invalid dimension")
    if prod(shape)>_LIMIT:
        raise ValueError("32-bit linear indexing limit exceeded")
    return tuple(shape)

def _require_gradual_cpu():
    """Check this thread without changing its floating-point environment.

    Exercise both FP32 input and output conversion. A denormal input can
    contribute a normal product. Testing the output magnitude is too late.
    """
    encoded = b'\x01\x00\x00\x00'
    if unpack('<f', encoded)[0] != _MIN or pack('<f', _MIN) != encoded:
        raise ValueError("CPU inference requires gradual FP32 underflow. "
                         "Disable denormal flushing on the calling and worker threads "
                         "before preparing inputs or running a plan.")

def _tensor(x, dtypes, name):
    if not isinstance(x, torch.Tensor) or x.layout != torch.strided or x.device.type not in ('cpu','cuda'):
        raise TypeError(f"{name} needs a dense CPU or CUDA tensor")
    if x.dtype not in dtypes:
        raise TypeError(f"{name} has unsupported dtype {x.dtype}")
    if x.requires_grad:
        raise ValueError("inference only, detach inputs explicitly")
    if x.device.type == 'cpu':
        _require_gradual_cpu()
    return x

def _device(device):
    return torch.cuda.device(device) if device.type=='cuda' else nullcontext()

def _require_full_precision(device):
    """Inspect only the active matmul backend, never modify process-wide flags.

    The generic precision getter can raise when the CUDA and CPU policies
    differ. On recent PyTorch the per-op getter includes inherited settings.
    Older versions expose the relevant CUDA flag or global FP32 preference.
    """
    if device.type == 'cuda':
        matmul = torch.backends.cuda.matmul
    else:
        matmul = getattr(torch.backends.mkldnn, 'matmul', None)
    mode = getattr(matmul, 'fp32_precision', None)
    if mode is None:
        if device.type == 'cuda':
            mode = 'tf32' if matmul.allow_tf32 else 'ieee'
        else:
            mode = torch.get_float32_matmul_precision()
    if mode not in ('none', 'ieee', 'highest'):
        raise ValueError(
            f"dense_fp32 requires full precision on {device.type}, "
            f"but the matmul policy is {mode!r}. Configure IEEE precision "
            "before running inference or capturing a graph."
        )

def _record(t):
    if t.is_cuda:
        if t.is_neg():
            # Some PyTorch versions dispatch record_stream like a write for
            # a lazy negative view. A separate empty alias has the same
            # allocator block without the overlapping view or its sign bit.
            t=torch.empty(0,device=t.device,dtype=t.dtype).set_(
                t.untyped_storage(),0,(0,),(1,))
        t.record_stream(torch.cuda.current_stream(t.device))

def _copy(x):
    _record(x)
    return x.detach().clone(memory_format=torch.contiguous_format)

def pack_nvfp4(x):
    """Pack finite FP16/BF16/FP32 inference values. Preserve the v2.8 wire format."""
    _tensor(x,_WIDE,'weights')
    _shape(x.shape)
    if not x.numel():
        return (torch.empty(0, dtype=torch.uint8, device=x.device),
                torch.empty(0, dtype=torch.uint8, device=x.device),
                torch.tensor(1.0, dtype=torch.float32, device=x.device))
    with _device(x.device):
        _record(x)
        flat=x.reshape(-1).to(torch.float32)
        peak=flat.abs().amax()
        host_peak=peak.item()
        if not isfinite(host_peak):
            raise ValueError("weights must be finite")
        # For ordinary values preserve the original multiply-by-reciprocal rounding.
        # An outlier in another block can still make a local scale tiny.
        g=v28._compute_global_scale_f32(peak).clamp_min(_MIN)
        blocks=torch.nn.functional.pad(flat,(0,(-flat.numel())%16)).view(-1,16)
        maxima=blocks.abs().amax(1)
        target=maxima/(6.0*g)
        if host_peak and host_peak < 2.**-114:
            # Avoid losing subnormal divisors and impossible sub-half-ulp scales.
            target=(maxima.double()/(6.0*g.double())).float()
            if g.item()==_MIN:
                target=torch.where(maxima>0, target.clamp_min(1.), target)
        s=v28._f32_to_e4m3fn_u8(target)
        scale=v28._e4m3fn_u8_to_f32(s)*g
        nonzero=scale>0
        divisor=torch.where(nonzero,scale,1.)
        if host_peak and host_peak < 2.**-104:
            inv=divisor.reciprocal()
            scaled=torch.where(torch.isfinite(inv)[:,None],blocks*inv[:,None],
                               (blocks.double()/divisor.double()[:,None]).float())
            # Canonical signed zero if the group was rounded to zero.
            scaled=torch.where(nonzero[:,None],scaled,blocks*0.)
        else:
            inv=torch.where(nonzero,divisor.reciprocal(),0.)
            scaled=blocks*inv[:,None]
        nbits=v28._f32_to_e2m1(scaled).flatten()[:flat.numel()]
        if nbits.numel()%2:
            nbits=torch.nn.functional.pad(nbits,(0,1))
        return nbits[::2] | (nbits[1::2]<<4), s, g

def _validate(p,s,g,shape):
    n=prod(shape)
    for x, size, name in ((p, (n+1)//2,'packed'),(s,(n+15)//16,'block scales')):
        _tensor(x,(torch.uint8,),name)
        if x.ndim!=1 or x.numel()!=size:
            raise ValueError(f"invalid {name} extent")
    _tensor(g,(torch.float32,),'global scale')
    if g.ndim!=0 or p.device!=s.device or p.device!=g.device:
        raise ValueError("require one scalar and a single device")
    if any(t.is_neg() for t in (p,s,g)):
        raise ValueError("wire buffers must have explicit values without lazy sign metadata")
    with _device(p.device):
        p,s,g=(_copy(x) for x in (p,s,g))
        value=g.item()
        if not (0<value<=_MAX_G):
            raise ValueError("global scale is nonpositive, nonfinite or outside the encoder range")
        if s.numel() and s.amax().item()>126:
            raise ValueError("block scale must be a nonnegative finite E4M3FN byte")
        if n%2 and p[-1].item()>>4:
            raise ValueError("nonzero padding nibble")
        return p,s,g,value

def unpack_nvfp4(p,s,g,orig_shape):
    shape=_shape(orig_shape)
    p,s,g,_=_validate(p,s,g,shape)
    return v28.unpack_nvfp4(p,s,g,shape)

class PreparedWeight:
    """Private copy of packed weights. Treat all private slots as implementation details."""
    __slots__=('_p','_s','_g','_global','_shape','_event','_dense','_backend','_capture_ready')

    def __init__(self,packed,scales,global_scale,shape):
        self._shape=_shape(shape,matrix=True)
        self._p,self._s,self._g,self._global=_validate(packed,scales,global_scale,self._shape)
        self._event=None
        self._capture_ready=False
        self._dense=None
        n,k=self._shape
        with _device(self.device):
            # The smallest nonzero FP8 scale is 2^-9. Avoid a hardware flush of
            # a subnormal effective scale or FP4 magnitude on the fast path.
            if self._global < 2.**-116:
                self._backend='dense_fp64_tiny'
            elif (self.device.type=='cuda' and v28.TRITON_AVAILABLE
                  and torch.cuda.get_device_capability(self.device)>=(8,9)
                  and (n+31)//32<=65535):
                self._backend='triton'
            else:
                self._backend='dense_fp32'
            if self._backend!='triton':
                self._dense=v28.unpack_nvfp4(self._p,self._s,self._g,self._shape)
                if self._backend=='dense_fp64_tiny':
                    self._dense=self._dense.double()
            if self.device.type=='cuda':
                self._event=torch.cuda.Event()
                self._event.record(torch.cuda.current_stream(self.device))

    @classmethod
    def from_tensor(cls,x):
        _tensor(x,_WIDE,'weights')
        shape=_shape(x.shape,matrix=True)
        return cls(*pack_nvfp4(x),shape)

    @property
    def device(self):return self._p.device

    @property
    def shape(self):return self._shape

    @property
    def backend(self):return self._backend

    def prepare_for_capture(self):
        """Finish preparation once outside CUDA graph capture. Keep this object alive
        through the final replay and warm up the shape/dtype on a side stream first.
        """
        if self._event is None:
            raise ValueError("capture requires a CUDA plan")
        with _device(self.device):
            if torch.cuda.is_current_stream_capturing():
                raise RuntimeError("prepare_for_capture must be called before graph capture")
            self._event.synchronize()
            self._capture_ready=True
        return self

    def _wait(self):
        if self._event is not None:
            if not self._capture_ready:
                if torch.cuda.is_current_stream_capturing():
                    raise RuntimeError("call prepare_for_capture() before capturing a weight")
                torch.cuda.current_stream(self.device).wait_event(self._event)
            for t in (self._p,self._s,self._g,self._dense):
                if t is not None:
                    _record(t)

    def snapshot(self):
        with _device(self.device):
            self._wait()
            return tuple(_copy(x) for x in (self._p,self._s,self._g))

    def __call__(self,a,*,input_precision='ieee'):
        _tensor(a,_WIDE,'activations')
        if a.ndim!=2 or a.device!=self.device or a.shape[1]!=self.shape[1]:
            raise ValueError("activation shape/device mismatch")
        if type(input_precision) is not str or input_precision not in ('ieee','tf32','tf32x3'):
            raise ValueError("invalid input precision")
        # Enforce the same route contract for empty and nonempty batches.
        if self._dense is not None:
            if input_precision != 'ieee':
                raise ValueError("TF32 mode is only supported by the Triton path")
            if self._dense.dtype == torch.float32:
                _require_full_precision(a.device)
        m,k=a.shape
        n=self.shape[0]
        _shape((m,k))
        _shape((m,n))
        if m==0:
            return torch.empty((0,n),device=a.device,dtype=torch.float32)
        with _device(self.device):
            self._wait()
            _record(a)
            if self._dense is not None:
                # float() on the result cannot recover input bits lost by
                # autocast. The context restores this thread's state on exit.
                with torch.autocast(device_type=a.device.type, enabled=False):
                    return (a.to(self._dense.dtype) @ self._dense.T).float()
            # A contiguous tensor can carry a logical negative flag.
            # Triton only sees the storage pointer and the explicit strides.
            ac=a.resolve_neg().contiguous()
            out=torch.empty((m,n),device=a.device,dtype=torch.float32)
            v28._nvfp4_matmul_kernel[(v28.triton.cdiv(m,32),v28.triton.cdiv(n,32))](
                ac,self._p,self._s,out,self._global,m,n,k,
                ac.stride(0),ac.stride(1),out.stride(0),out.stride(1),
                BLOCK_M=32,BLOCK_N=32,BLOCK_K=32,INPUT_PRECISION=input_precision)
            return out

def nvfp4_matmul(a,b_packed,b_scales,b_global_scale,out_features,*,input_precision='ieee'):
    _tensor(a,_WIDE,'activations')
    if a.ndim!=2:
        raise ValueError("expected rank-two activations")
    plan=PreparedWeight(b_packed,b_scales,b_global_scale,(out_features,a.shape[1]))
    return plan(a,input_precision=input_precision)

def pack_nvfp4_min_error(x,*,chunk_groups=64):
    """Opt-in offline packing. Search all 127 finite nonnegative block-scale
    codes at the same global scale. Score the actual FP32 decoded weights
    using FP64 squared error. This optimizes a weight metric, not task accuracy.
    No data from calibration or held-out inference enters the search.
    """
    if type(chunk_groups) is not int or not 1<=chunk_groups<=256:
        raise ValueError("chunk_groups must be in [1,256]")
    _tensor(x,_WIDE,'weights')
    _shape(x.shape)
    if not x.numel():
        return pack_nvfp4(x)
    with _device(x.device):
        _record(x)
        flat=x.reshape(-1).float()
        peak=flat.abs().amax()
        if not isfinite(peak.item()):
            raise ValueError("weights must be finite")
        g=v28._compute_global_scale_f32(peak).clamp_min(_MIN)
        levels=v28._e4m3fn_u8_to_f32(torch.arange(127,device=x.device,dtype=torch.uint8))*g
        # Even codes first for midpoint ties. Code 0 is canonical for empty groups.
        order=torch.tensor([0,2,4,6,1,3,5,7],dtype=torch.uint8,device=x.device)
        magnitudes=v28._e2m1_lut(x.device)[order.long()]
        candidates=(levels[:,None]*magnitudes).double()
        blocks=torch.nn.functional.pad(flat,(0,(-flat.numel())%16)).view(-1,16)
        scale_codes=torch.empty(len(blocks),dtype=torch.uint8,device=x.device)
        codes=torch.empty_like(blocks,dtype=torch.uint8)
        for start in range(0,len(blocks),chunk_groups):
            group=blocks[start:start+chunk_groups]
            distance=group.abs().double()[:,None,:,None]-candidates[None,:,None,:]
            sq,idx=distance.square_().min(dim=-1)
            best=sq.sum(dim=-1).argmin(dim=1)
            sl=slice(start,start+len(group))
            scale_codes[sl]=best.to(torch.uint8)
            winners=idx[torch.arange(len(group),device=x.device),best]
            codes[sl]=order[winners]|(torch.signbit(group).to(torch.uint8)<<3)
        codes=codes.flatten()[:flat.numel()]
        if codes.numel()%2:codes=torch.nn.functional.pad(codes,(0,1))
        return codes[::2]|(codes[1::2]<<4),scale_codes,g
