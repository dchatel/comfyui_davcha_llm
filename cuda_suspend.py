"""
Suspend a loaded llama.cpp model to pinned RAM and resume it without rebuilding anything.

ggml-cuda allocates every buffer through a function table. While a model is loading or running, that entry is
replaced so each buffer sits on a reserved address range backed by detachable VRAM. Suspending copies the content to
RAM and releases the VRAM; resuming backs the same addresses with new VRAM, so llama.cpp and its KV cache never notice.
"""
import atexit
import contextlib
import ctypes
import logging
import os
import sys
import comfy.model_management
import llama_cpp

SIZE = ctypes.c_size_t
PTR = ctypes.c_void_p
U64 = ctypes.c_uint64
ALLOC_BUFFER = ctypes.CFUNCTYPE(PTR, PTR, SIZE)
FREE_BUFFER = ctypes.CFUNCTYPE(None, PTR)
ALLOC_BUFFER_SLOT = 1  # ggml_backend_buffer_type_i: get_name, alloc_buffer, ...
USAGE_WEIGHTS = 1
VRAM_GRANULARITY = 2 * 1024 * 1024

class AllocationProp(ctypes.Structure):
    _fields_ = [("type", ctypes.c_int), ("handle_types", ctypes.c_int), ("location_type", ctypes.c_int), ("location_id", ctypes.c_int),
                ("win32_attributes", PTR), ("compression", ctypes.c_ubyte), ("rdma", ctypes.c_ubyte), ("usage", ctypes.c_ushort), ("reserved", ctypes.c_ubyte * 4)]

class AccessDesc(ctypes.Structure):
    _fields_ = [("location_type", ctypes.c_int), ("location_id", ctypes.c_int), ("flags", ctypes.c_int)]

class CudaError(RuntimeError):
    pass

def cuda(name, *args):
    error = getattr(driver, name)(*args)
    if error != 0:
        raise CudaError(f"{name} failed with CUDA error {error}")

@contextlib.contextmanager
def cuda_context():
    cuda("cuCtxPushCurrent_v2", primary_context)
    try:
        yield
    finally:
        driver.cuCtxPopCurrent_v2(ctypes.byref(PTR()))

class Region:
    """A fixed GPU address range whose VRAM can be released and given back."""
    def __init__(self, size):
        self.size = -(-size // VRAM_GRANULARITY) * VRAM_GRANULARITY
        self.address = U64()
        self.vram = None
        self.host = None
        self.host_valid = False
        self.usage = None
        cuda("cuMemAddressReserve", ctypes.byref(self.address), SIZE(self.size), SIZE(0), U64(0), U64(0))
        try:
            self.map()
        except CudaError:
            self.free()
            raise

    def map(self):
        vram = U64()
        cuda("cuMemCreate", ctypes.byref(vram), SIZE(self.size), ctypes.byref(AllocationProp(type=1, location_type=1, location_id=device_index)), U64(0))
        self.vram = vram
        cuda("cuMemMap", self.address, SIZE(self.size), SIZE(0), vram, U64(0))
        cuda("cuMemSetAccess", self.address, SIZE(self.size), ctypes.byref(AccessDesc(1, device_index, 3)), SIZE(1))

    def unmap(self):
        if self.vram is not None:
            driver.cuMemUnmap(self.address, SIZE(self.size))
            driver.cuMemRelease(self.vram)
            self.vram = None

    def save(self):
        if self.host is None:
            host = PTR()
            cuda("cuMemHostAlloc", ctypes.byref(host), SIZE(self.size), 0)
            self.host = host
            comfy.model_management.TOTAL_PINNED_MEMORY += self.size
        # Weights never change, so their copy stays good
        if not self.host_valid:
            cuda("cuMemcpyDtoH_v2", self.host, self.address, SIZE(self.size))
            self.host_valid = self.usage.value == USAGE_WEIGHTS

    def restore(self):
        cuda("cuMemcpyHtoDAsync_v2", self.address, self.host, SIZE(self.size), PTR(0))

    def free(self):
        self.unmap()
        driver.cuMemAddressFree(self.address, SIZE(self.size))
        if self.host is not None:
            driver.cuMemFreeHost(self.host)
            self.host = None
            comfy.model_management.TOTAL_PINNED_MEMORY -= self.size

class SuspendableBuffers:
    """The GPU buffers llama.cpp allocates inside capture()."""
    def __init__(self):
        self.regions = {}
        self.suspended = False

    @contextlib.contextmanager
    def capture(self):
        global capturing
        previous, capturing = capturing, self
        try:
            yield
        finally:
            capturing = previous

    def suspend(self):
        """Returns False when nothing was captured or RAM is short, in which case the model stays loaded."""
        regions = list(self.regions.values())
        missing = sum(r.size for r in regions if r.host is None)
        if not regions or not comfy.model_management.ensure_pin_budget(missing) or not comfy.model_management.ensure_pin_registerable(missing):
            return False
        with cuda_context():
            cuda("cuCtxSynchronize")
            try:
                for region in regions:
                    region.save()
            except CudaError as e:
                logging.warning(f"[DavchaLLM] Could not suspend the model: {e}")
                return False
            for region in regions:
                region.unmap()
        self.suspended = True
        return True

    def resume(self):
        with cuda_context():
            try:
                self.map_regions()
            except CudaError:
                # VRAM cached by PyTorch counts as free for ComfyUI but not for the driver
                comfy.model_management.soft_empty_cache()
                self.map_regions()
            for region in self.regions.values():
                region.restore()
            cuda("cuCtxSynchronize")
        self.suspended = False

    def map_regions(self):
        try:
            for region in self.regions.values():
                region.map()
        except CudaError:
            for region in self.regions.values():
                region.unmap()
            raise

    def allocate(self, buffer_type, size):
        with cuda_context():
            region = Region(size)
        buffer = original_alloc(buffer_type, VRAM_GRANULARITY)
        if not buffer:
            with cuda_context():
                region.free()
            return None

        # ggml_backend_buffer: {iface (free_buffer first), buft, context, size, usage}; context: {device, dev_ptr, name}
        fields = ctypes.cast(buffer, ctypes.POINTER(U64))
        context = ctypes.cast(fields[size_field - 1], ctypes.POINTER(U64))
        placeholder = context[1]
        original_free = FREE_BUFFER(fields[0])
        region.usage = ctypes.c_int.from_address(buffer + 8 * (size_field + 1))

        def free_buffer(freed):
            context[1] = placeholder
            original_free(freed)
            with cuda_context():
                region.free()
            del self.regions[buffer]

        region.free_callback = FREE_BUFFER(free_buffer)
        fields[size_field] = size
        context[1] = region.address.value
        fields[0] = ctypes.cast(region.free_callback, PTR).value
        self.regions[buffer] = region
        return buffer

def alloc_buffer(buffer_type, size):
    if capturing is None or size == 0:
        return original_alloc(buffer_type, size)
    try:
        return capturing.allocate(buffer_type, size)
    except CudaError as e:
        logging.warning(f"[DavchaLLM] GPU buffer of {size / 1024 ** 2:.0f} MB: {e}")
        return None

def find_size_field(buffer_type):
    """Locate `size` in ggml_backend_buffer, and check that the fields around it are the expected ones."""
    ggml_base.ggml_backend_buffer_get_base.argtypes = [PTR]
    ggml_base.ggml_backend_buffer_get_base.restype = PTR
    candidates = set(range(8, 20))
    for size in (4096, 12288, 20480):
        buffer = original_alloc(buffer_type, size)
        if not buffer:
            return None
        fields = ctypes.cast(buffer, ctypes.POINTER(U64))
        candidates = {i for i in candidates if fields[i] == size and fields[i - 2] == buffer_type}
        candidates = {i for i in candidates if ctypes.cast(fields[i - 1], ctypes.POINTER(U64))[1] == ggml_base.ggml_backend_buffer_get_base(buffer)}
        FREE_BUFFER(fields[0])(buffer)
    return candidates.pop() if len(candidates) == 1 else None

def install():
    """Without this hook nothing is captured, and models are unloaded and reloaded normally."""
    global driver, primary_context, device_index, ggml_base, original_alloc, size_field
    device = comfy.model_management.get_torch_device()
    lib = os.path.join(os.path.dirname(llama_cpp.__file__), "lib")
    if sys.platform != "win32" or device.type != "cuda" or not os.path.exists(os.path.join(lib, "ggml-cuda.dll")):
        return
    driver = ctypes.WinDLL("nvcuda.dll")
    device_index = device.index
    primary_context = PTR()
    cuda("cuInit", 0)
    cuda("cuDevicePrimaryCtxRetain", ctypes.byref(primary_context), device_index)

    ggml_base = ctypes.CDLL(os.path.join(lib, "ggml-base.dll"), winmode=0)
    ggml_cuda = ctypes.CDLL(os.path.join(lib, "ggml-cuda.dll"), winmode=0)
    ggml_cuda.ggml_backend_cuda_buffer_type.restype = PTR
    buffer_type = ggml_cuda.ggml_backend_cuda_buffer_type(device_index)
    table = ctypes.cast(buffer_type, ctypes.POINTER(PTR))
    original_address = table[ALLOC_BUFFER_SLOT]
    original_alloc = ALLOC_BUFFER(original_address)
    size_field = find_size_field(buffer_type)
    if size_field is None:
        logging.warning("[DavchaLLM] Unknown llama.cpp buffer layout, models will be reloaded from disk instead of suspended to RAM.")
        return
    table[ALLOC_BUFFER_SLOT] = ctypes.cast(alloc_callback, PTR).value
    atexit.register(table.__setitem__, ALLOC_BUFFER_SLOT, original_address)

capturing = None
alloc_callback = ALLOC_BUFFER(alloc_buffer)
install()
