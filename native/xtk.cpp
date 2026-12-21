// TRACK-XSOMA (xm campaign): the one-kernel tail of the lean imagined step, called from the JAX programs through the XLA FFI.
// The CUDA C text comes from Python at run time (xsoma/tailgen.py writes it from the simulator's constants, xsoma/tailk.py
// hands it over with xtk_set_source). It is compiled by NVRTC at the first call (no nvcc) and launched with the driver API on
// the stream that XLA hands to the handler, so XLA can record the launches into its CUDA graphs (register the handlers with
// the command-buffer trait). The recipe is TRACK-LEARNER's (xmimic native/xmk.cpp).
//   xs_tail_fwd  in : S, Y, A, AL, CX (one row per world), TAB, C             out: S1, FE, R, DN, EX
//   xs_tail_bwd  in : S, Y, S1, EX, A, AL, CX, TAB, C, GS1, GFE, GR, GDN       out: GS, GY, GA, GAL
// One thread block = 32 rows x `lanes` warps.
#include <cuda.h>
#include <nvrtc.h>

#include <cstdio>
#include <cstdlib>
#include <map>
#include <mutex>
#include <string>
#include <vector>

#include "xla/ffi/api/ffi.h"

namespace ffi = xla::ffi;

struct Mod { CUfunction fwd, bwd, wmfwd, wmbwd, obsfwd, obsbwd; };
static std::mutex MU;
static std::map<CUcontext, Mod> MODS;
static std::string SRC, PTX, ERR;

extern "C" void xtk_set_source(const char* text) { std::lock_guard<std::mutex> lock(MU); SRC = text; PTX.clear(); MODS.clear(); }
extern "C" const char* xtk_last_error() { return ERR.c_str(); }

static bool compile_ptx(const std::string& src, std::string& ptx, int major, int minor) {
  char arch[64];
  snprintf(arch, sizeof arch, "--gpu-architecture=compute_%d%d", major, minor);
  const char* fm = getenv("XTK_FMAD");  // generation 9: fused multiply-add is ON by default (XTK_FMAD=0: off, the fp32 rounding of XLA's own kernels)
  const char* fmath = getenv("XTK_FASTMATH");
  const bool fastmath = (fmath != nullptr && fmath[0] == '1');
  const char* opts[3];
  int nopts = 0;
  opts[nopts++] = arch;
  if (fastmath) opts[nopts++] = "--use_fast_math";
  else if (fm != nullptr && fm[0] == '0') opts[nopts++] = "--fmad=false";
  nvrtcProgram prog;
  if (nvrtcCreateProgram(&prog, src.c_str(), "xtk_kernels.cu", 0, nullptr, nullptr) != NVRTC_SUCCESS) { ERR = "nvrtcCreateProgram failed"; return false; }
  if (nvrtcCompileProgram(prog, nopts, opts) != NVRTC_SUCCESS) {
    size_t ls = 0; nvrtcGetProgramLogSize(prog, &ls); std::string lg(ls, 0); nvrtcGetProgramLog(prog, &lg[0]);
    ERR = "NVRTC compile failed: " + lg.substr(0, 4000); return false;
  }
  size_t ps = 0; nvrtcGetPTXSize(prog, &ps); ptx.assign(ps, 0); nvrtcGetPTX(prog, &ptx[0]); nvrtcDestroyProgram(&prog);
  return true;
}

static const Mod* get_mod() {
  CUcontext ctx = nullptr;
  if (cuCtxGetCurrent(&ctx) != CUDA_SUCCESS || ctx == nullptr) { ERR = "xtk: no current CUDA context"; return nullptr; }
  std::lock_guard<std::mutex> lock(MU);
  auto it = MODS.find(ctx);
  if (it != MODS.end()) return &it->second;
  if (SRC.empty()) { ERR = "xtk: no kernel text (xtk_set_source was not called)"; return nullptr; }
  if (PTX.empty()) {
    CUdevice dev; int ma = 8, mi = 0;
    if (cuCtxGetDevice(&dev) == CUDA_SUCCESS) {
      cuDeviceGetAttribute(&ma, CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR, dev);
      cuDeviceGetAttribute(&mi, CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR, dev);
    }
    if (!compile_ptx(SRC, PTX, ma, mi)) {
      if (ma < 10 || !compile_ptx(SRC, PTX, 9, 0)) return nullptr;  // Blackwell forward-compat with CUDA 12.x NVRTC
    }
  }
  CUmodule m; Mod md{};
  if (cuModuleLoadData(&m, PTX.c_str()) != CUDA_SUCCESS) { ERR = "xtk: cuModuleLoadData failed"; return nullptr; }
  if (cuModuleGetFunction(&md.fwd, m, "xs_tail_fwd") != CUDA_SUCCESS || cuModuleGetFunction(&md.bwd, m, "xs_tail_bwd") != CUDA_SUCCESS ||
      cuModuleGetFunction(&md.wmfwd, m, "xs_tail_wm_fwd") != CUDA_SUCCESS || cuModuleGetFunction(&md.wmbwd, m, "xs_tail_wm_bwd") != CUDA_SUCCESS) {
    ERR = "xtk: cuModuleGetFunction failed"; return nullptr;
  }
  cuModuleGetFunction(&md.obsfwd, m, "xs_tail_obs_fwd");
  cuModuleGetFunction(&md.obsbwd, m, "xs_tail_obs_bwd");
  return &(MODS[ctx] = md);
}

static bool rows(const ffi::AnyBuffer& b, int B) { return b.element_type() == ffi::DataType::F32 && b.dimensions().size() >= 1 && b.dimensions()[0] == B; }
static bool rows_bf16(const ffi::AnyBuffer& b, int B) { return b.element_type() == ffi::DataType::BF16 && b.dimensions().size() >= 1 && b.dimensions()[0] == B; }

static ffi::Error launch(bool bwd, CUstream stream, int B, int lanes, std::vector<void*>& p) {
  if (lanes < 1 || lanes > 32) return ffi::Error::InvalidArgument("xs_tail: lanes must be 1 to 32");
  const Mod* m = get_mod();
  if (m == nullptr) return ffi::Error::Internal(ERR);
  std::vector<void*> args;
  for (auto& x : p) args.push_back(&x);
  args.push_back(&B);
  static const bool one = [] { const char* e = getenv("XTK_ONE"); return e != nullptr && e[0] == '1'; }();  // timing experiment (tailgen XS_TAIL_ONE)
  if (cuLaunchKernel(bwd ? m->bwd : m->fwd, one ? ((B + 31) / 32) * lanes : (B + 31) / 32, 1, 1, one ? 32 : 32 * lanes, 1, 1, 0, stream, args.data(), nullptr) != CUDA_SUCCESS)
    return ffi::Error::Internal("xs_tail: launch failed");
  return ffi::Error::Success();
}

static ffi::Error FwdImpl(CUstream stream, int32_t lanes, ffi::AnyBuffer S, ffi::AnyBuffer Y, ffi::AnyBuffer A, ffi::AnyBuffer AL, ffi::AnyBuffer CX,
                          ffi::AnyBuffer TAB, ffi::AnyBuffer C, ffi::Result<ffi::AnyBuffer> S1, ffi::Result<ffi::AnyBuffer> FE, ffi::Result<ffi::AnyBuffer> R,
                          ffi::Result<ffi::AnyBuffer> DN, ffi::Result<ffi::AnyBuffer> EX) {
  if (S.dimensions().size() != 2) return ffi::Error::InvalidArgument("xs_tail_fwd: S must be (B, n)");
  int B = (int)S.dimensions()[0];
  if (!rows(S, B) || !rows(Y, B) || !rows(A, B) || !rows(AL, B) || !rows(CX, B) || !rows(*S1, B) || !rows(*FE, B) || !rows(*R, B) || !rows(*DN, B) || !rows(*EX, B) ||
      TAB.element_type() != ffi::DataType::F32 || C.element_type() != ffi::DataType::F32)
    return ffi::Error::InvalidArgument("xs_tail_fwd: operands must be float32 with one row per world");
  std::vector<void*> p = {S.untyped_data(), Y.untyped_data(), A.untyped_data(), AL.untyped_data(), CX.untyped_data(), TAB.untyped_data(), C.untyped_data(),
                          S1->untyped_data(), FE->untyped_data(), R->untyped_data(), DN->untyped_data(), EX->untyped_data()};
  return launch(false, stream, B, lanes, p);
}

XLA_FFI_DEFINE_HANDLER_SYMBOL(XtkTailFwd, FwdImpl,
                              ffi::Ffi::Bind()
                                  .Ctx<ffi::PlatformStream<CUstream>>()
                                  .Attr<int32_t>("lanes")
                                  .Arg<ffi::AnyBuffer>().Arg<ffi::AnyBuffer>().Arg<ffi::AnyBuffer>().Arg<ffi::AnyBuffer>().Arg<ffi::AnyBuffer>()
                                  .Arg<ffi::AnyBuffer>().Arg<ffi::AnyBuffer>()
                                  .Ret<ffi::AnyBuffer>().Ret<ffi::AnyBuffer>().Ret<ffi::AnyBuffer>().Ret<ffi::AnyBuffer>().Ret<ffi::AnyBuffer>());

static ffi::Error BwdImpl(CUstream stream, int32_t lanes, ffi::AnyBuffer S, ffi::AnyBuffer Y, ffi::AnyBuffer S1, ffi::AnyBuffer EX, ffi::AnyBuffer A,
                          ffi::AnyBuffer AL, ffi::AnyBuffer CX, ffi::AnyBuffer TAB, ffi::AnyBuffer C, ffi::AnyBuffer GS1, ffi::AnyBuffer GFE, ffi::AnyBuffer GR,
                          ffi::AnyBuffer GDN, ffi::Result<ffi::AnyBuffer> GS, ffi::Result<ffi::AnyBuffer> GY, ffi::Result<ffi::AnyBuffer> GA,
                          ffi::Result<ffi::AnyBuffer> GAL) {
  if (S.dimensions().size() != 2) return ffi::Error::InvalidArgument("xs_tail_bwd: S must be (B, n)");
  int B = (int)S.dimensions()[0];
  if (!rows(S, B) || !rows(Y, B) || !rows(S1, B) || !rows(EX, B) || !rows(A, B) || !rows(AL, B) || !rows(CX, B) || !rows(GS1, B) || !rows(GFE, B) || !rows(GR, B) ||
      !rows(GDN, B) || !rows(*GS, B) || !rows(*GY, B) || !rows(*GA, B) || !rows(*GAL, B) || TAB.element_type() != ffi::DataType::F32 ||
      C.element_type() != ffi::DataType::F32)
    return ffi::Error::InvalidArgument("xs_tail_bwd: operands must be float32 with one row per world");
  std::vector<void*> p = {S.untyped_data(), Y.untyped_data(), S1.untyped_data(), EX.untyped_data(), A.untyped_data(), AL.untyped_data(), CX.untyped_data(),
                          TAB.untyped_data(), C.untyped_data(), GS1.untyped_data(), GFE.untyped_data(), GR.untyped_data(), GDN.untyped_data(),
                          GS->untyped_data(), GY->untyped_data(), GA->untyped_data(), GAL->untyped_data()};
  return launch(true, stream, B, lanes, p);
}

XLA_FFI_DEFINE_HANDLER_SYMBOL(XtkTailBwd, BwdImpl,
                              ffi::Ffi::Bind()
                                  .Ctx<ffi::PlatformStream<CUstream>>()
                                  .Attr<int32_t>("lanes")
                                  .Arg<ffi::AnyBuffer>().Arg<ffi::AnyBuffer>().Arg<ffi::AnyBuffer>().Arg<ffi::AnyBuffer>().Arg<ffi::AnyBuffer>()
                                  .Arg<ffi::AnyBuffer>().Arg<ffi::AnyBuffer>().Arg<ffi::AnyBuffer>().Arg<ffi::AnyBuffer>().Arg<ffi::AnyBuffer>()
                                  .Arg<ffi::AnyBuffer>().Arg<ffi::AnyBuffer>().Arg<ffi::AnyBuffer>()
                                  .Ret<ffi::AnyBuffer>().Ret<ffi::AnyBuffer>().Ret<ffi::AnyBuffer>().Ret<ffi::AnyBuffer>());

static ffi::Error launch_wm(bool bwd, CUstream stream, int B, int lanes, std::vector<void*>& p) {
  if (lanes < 1 || lanes > 32) return ffi::Error::InvalidArgument("xs_tail_wm: lanes must be 1 to 32");
  const Mod* m = get_mod();
  if (m == nullptr) return ffi::Error::Internal(ERR);
  std::vector<void*> args;
  for (auto& x : p) args.push_back(&x);
  args.push_back(&B);
  if (cuLaunchKernel(bwd ? m->wmbwd : m->wmfwd, (B + 31) / 32, 1, 1, 32 * lanes, 1, 1, 0, stream, args.data(), nullptr) != CUDA_SUCCESS)
    return ffi::Error::Internal("xs_tail_wm: launch failed");
  return ffi::Error::Success();
}

static ffi::Error WmFwdImpl(CUstream stream, int32_t lanes, ffi::AnyBuffer S, ffi::AnyBuffer Y, ffi::AnyBuffer TAB, ffi::AnyBuffer C,
                            ffi::Result<ffi::AnyBuffer> S1, ffi::Result<ffi::AnyBuffer> FE) {
  if (S.dimensions().size() != 2) return ffi::Error::InvalidArgument("xs_tail_wm_fwd: S must be (B, n)");
  int B = (int)S.dimensions()[0];
  if (!rows(S, B) || !rows(Y, B) || !rows(*S1, B) || !rows(*FE, B) || TAB.element_type() != ffi::DataType::F32 || C.element_type() != ffi::DataType::F32)
    return ffi::Error::InvalidArgument("xs_tail_wm_fwd: operands must be float32");
  std::vector<void*> p = {S.untyped_data(), Y.untyped_data(), TAB.untyped_data(), C.untyped_data(), S1->untyped_data(), FE->untyped_data()};
  return launch_wm(false, stream, B, lanes, p);
}

XLA_FFI_DEFINE_HANDLER_SYMBOL(XtkTailWmFwd, WmFwdImpl,
                              ffi::Ffi::Bind()
                                  .Ctx<ffi::PlatformStream<CUstream>>()
                                  .Attr<int32_t>("lanes")
                                  .Arg<ffi::AnyBuffer>().Arg<ffi::AnyBuffer>().Arg<ffi::AnyBuffer>().Arg<ffi::AnyBuffer>()
                                  .Ret<ffi::AnyBuffer>().Ret<ffi::AnyBuffer>());

static ffi::Error WmBwdImpl(CUstream stream, int32_t lanes, ffi::AnyBuffer S, ffi::AnyBuffer Y, ffi::AnyBuffer S1, ffi::AnyBuffer TAB, ffi::AnyBuffer C,
                            ffi::AnyBuffer GS1, ffi::AnyBuffer GFE, ffi::Result<ffi::AnyBuffer> GS, ffi::Result<ffi::AnyBuffer> GY) {
  if (S.dimensions().size() != 2) return ffi::Error::InvalidArgument("xs_tail_wm_bwd: S must be (B, n)");
  int B = (int)S.dimensions()[0];
  if (!rows(S, B) || !rows(Y, B) || !rows(S1, B) || !rows(GS1, B) || !rows(GFE, B) || !rows(*GS, B) || !rows(*GY, B) ||
      TAB.element_type() != ffi::DataType::F32 || C.element_type() != ffi::DataType::F32)
    return ffi::Error::InvalidArgument("xs_tail_wm_bwd: operands must be float32");
  std::vector<void*> p = {S.untyped_data(), Y.untyped_data(), S1.untyped_data(), TAB.untyped_data(), C.untyped_data(),
                          GS1.untyped_data(), GFE.untyped_data(), GS->untyped_data(), GY->untyped_data()};
  return launch_wm(true, stream, B, lanes, p);
}

XLA_FFI_DEFINE_HANDLER_SYMBOL(XtkTailWmBwd, WmBwdImpl,
                              ffi::Ffi::Bind()
                                  .Ctx<ffi::PlatformStream<CUstream>>()
                                  .Attr<int32_t>("lanes")
                                  .Arg<ffi::AnyBuffer>().Arg<ffi::AnyBuffer>().Arg<ffi::AnyBuffer>().Arg<ffi::AnyBuffer>().Arg<ffi::AnyBuffer>()
                                  .Arg<ffi::AnyBuffer>().Arg<ffi::AnyBuffer>()
                                  .Ret<ffi::AnyBuffer>().Ret<ffi::AnyBuffer>());

static ffi::Error launch_obs(bool bwd, CUstream stream, int B, int lanes, std::vector<void*>& p) {
  if (lanes < 1 || lanes > 32) return ffi::Error::InvalidArgument("xs_tail_obs: lanes must be 1 to 32");
  const Mod* m = get_mod();
  if (m == nullptr) return ffi::Error::Internal(ERR);
  CUfunction f = bwd ? m->obsbwd : m->obsfwd;
  if (f == nullptr) return ffi::Error::Internal("xs_tail_obs: kernel missing (set XS_TAIL_OBS=1 before loading)");
  std::vector<void*> args;
  for (auto& x : p) args.push_back(&x);
  args.push_back(&B);
  static const bool one = [] { const char* e = getenv("XTK_ONE"); return e != nullptr && e[0] == '1'; }();
  if (cuLaunchKernel(f, one ? ((B + 31) / 32) * lanes : (B + 31) / 32, 1, 1, one ? 32 : 32 * lanes, 1, 1, 0, stream, args.data(), nullptr) != CUDA_SUCCESS)
    return ffi::Error::Internal("xs_tail_obs: launch failed");
  return ffi::Error::Success();
}

static ffi::Error ObsFwdImpl(CUstream stream, int32_t lanes, ffi::AnyBuffer S, ffi::AnyBuffer Y, ffi::AnyBuffer A, ffi::AnyBuffer AL, ffi::AnyBuffer CX,
                             ffi::AnyBuffer CXN, ffi::AnyBuffer TAB, ffi::AnyBuffer C, ffi::Result<ffi::AnyBuffer> S1, ffi::Result<ffi::AnyBuffer> FE,
                             ffi::Result<ffi::AnyBuffer> R, ffi::Result<ffi::AnyBuffer> DN, ffi::Result<ffi::AnyBuffer> EX,
                             ffi::Result<ffi::AnyBuffer> OBS) {
  if (S.dimensions().size() != 2) return ffi::Error::InvalidArgument("xs_tail_obs_fwd: S must be (B, n)");
  int B = (int)S.dimensions()[0];
  if (!rows(S, B) || !rows(Y, B) || !rows(A, B) || !rows(AL, B) || !rows(CX, B) || !rows(CXN, B) || !rows(*S1, B) || !rows(*FE, B) || !rows(*R, B) ||
      !rows(*DN, B) || !rows(*EX, B) || !rows_bf16(*OBS, B) || TAB.element_type() != ffi::DataType::F32 || C.element_type() != ffi::DataType::F32)
    return ffi::Error::InvalidArgument("xs_tail_obs_fwd: bad operand types/shapes");
  std::vector<void*> p = {S.untyped_data(), Y.untyped_data(), A.untyped_data(), AL.untyped_data(), CX.untyped_data(), CXN.untyped_data(),
                          TAB.untyped_data(), C.untyped_data(), S1->untyped_data(), FE->untyped_data(), R->untyped_data(), DN->untyped_data(),
                          EX->untyped_data(), OBS->untyped_data()};
  return launch_obs(false, stream, B, lanes, p);
}

XLA_FFI_DEFINE_HANDLER_SYMBOL(XtkTailObsFwd, ObsFwdImpl,
                              ffi::Ffi::Bind()
                                  .Ctx<ffi::PlatformStream<CUstream>>()
                                  .Attr<int32_t>("lanes")
                                  .Arg<ffi::AnyBuffer>().Arg<ffi::AnyBuffer>().Arg<ffi::AnyBuffer>().Arg<ffi::AnyBuffer>().Arg<ffi::AnyBuffer>()
                                  .Arg<ffi::AnyBuffer>().Arg<ffi::AnyBuffer>().Arg<ffi::AnyBuffer>()
                                  .Ret<ffi::AnyBuffer>().Ret<ffi::AnyBuffer>().Ret<ffi::AnyBuffer>().Ret<ffi::AnyBuffer>().Ret<ffi::AnyBuffer>()
                                  .Ret<ffi::AnyBuffer>());

static ffi::Error ObsBwdImpl(CUstream stream, int32_t lanes, ffi::AnyBuffer S, ffi::AnyBuffer Y, ffi::AnyBuffer S1, ffi::AnyBuffer EX, ffi::AnyBuffer A,
                             ffi::AnyBuffer AL, ffi::AnyBuffer CX, ffi::AnyBuffer CXN, ffi::AnyBuffer TAB, ffi::AnyBuffer C, ffi::AnyBuffer GS1,
                             ffi::AnyBuffer GFE, ffi::AnyBuffer GR, ffi::AnyBuffer GDN, ffi::AnyBuffer GOBS,
                             ffi::Result<ffi::AnyBuffer> GS, ffi::Result<ffi::AnyBuffer> GY, ffi::Result<ffi::AnyBuffer> GA,
                             ffi::Result<ffi::AnyBuffer> GAL) {
  if (S.dimensions().size() != 2) return ffi::Error::InvalidArgument("xs_tail_obs_bwd: S must be (B, n)");
  int B = (int)S.dimensions()[0];
  if (!rows(S, B) || !rows(Y, B) || !rows(S1, B) || !rows(EX, B) || !rows(A, B) || !rows(AL, B) || !rows(CX, B) || !rows(CXN, B) ||
      !rows(GS1, B) || !rows(GFE, B) || !rows(GR, B) || !rows(GDN, B) || !rows_bf16(GOBS, B) ||
      !rows(*GS, B) || !rows(*GY, B) || !rows(*GA, B) || !rows(*GAL, B) ||
      TAB.element_type() != ffi::DataType::F32 || C.element_type() != ffi::DataType::F32)
    return ffi::Error::InvalidArgument("xs_tail_obs_bwd: bad operand types/shapes");
  std::vector<void*> p = {S.untyped_data(), Y.untyped_data(), S1.untyped_data(), EX.untyped_data(), A.untyped_data(), AL.untyped_data(),
                          CX.untyped_data(), CXN.untyped_data(), TAB.untyped_data(), C.untyped_data(), GS1.untyped_data(), GFE.untyped_data(),
                          GR.untyped_data(), GDN.untyped_data(), GOBS.untyped_data(),
                          GS->untyped_data(), GY->untyped_data(), GA->untyped_data(), GAL->untyped_data()};
  return launch_obs(true, stream, B, lanes, p);
}

XLA_FFI_DEFINE_HANDLER_SYMBOL(XtkTailObsBwd, ObsBwdImpl,
                              ffi::Ffi::Bind()
                                  .Ctx<ffi::PlatformStream<CUstream>>()
                                  .Attr<int32_t>("lanes")
                                  .Arg<ffi::AnyBuffer>().Arg<ffi::AnyBuffer>().Arg<ffi::AnyBuffer>().Arg<ffi::AnyBuffer>().Arg<ffi::AnyBuffer>()
                                  .Arg<ffi::AnyBuffer>().Arg<ffi::AnyBuffer>().Arg<ffi::AnyBuffer>().Arg<ffi::AnyBuffer>().Arg<ffi::AnyBuffer>()
                                  .Arg<ffi::AnyBuffer>().Arg<ffi::AnyBuffer>().Arg<ffi::AnyBuffer>().Arg<ffi::AnyBuffer>().Arg<ffi::AnyBuffer>()
                                  .Ret<ffi::AnyBuffer>().Ret<ffi::AnyBuffer>().Ret<ffi::AnyBuffer>().Ret<ffi::AnyBuffer>());

// ---------------------------------------------------------------- second kernel set: the normalized dense layers (xsoma/lnk.py)
//   xs_ln_fwd  in : U (B, N), BIAS, GAIN, SHIFT (N)            out: A (B, N)
//   xs_ln_bwd  in : DA, U (B, N), BIAS, GAIN, SHIFT            out: DH (B, N), SCR (blocks, 2, N)
// The text holds the kernels xl_fwd_<kid> and xl_bwd_<kid>. One thread block = `threads` threads and `rb` rows.
static std::string SRC2, PTX2;
static std::map<CUcontext, CUmodule> MODS2;
static std::map<std::pair<CUcontext, std::string>, CUfunction> FNS2;

extern "C" void xtk_set_source2(const char* text) { std::lock_guard<std::mutex> lock(MU); SRC2 = text; PTX2.clear(); MODS2.clear(); FNS2.clear(); }

static CUfunction get_fn2(const char* name) {
  CUcontext ctx = nullptr;
  if (cuCtxGetCurrent(&ctx) != CUDA_SUCCESS || ctx == nullptr) { ERR = "xtk: no current CUDA context"; return nullptr; }
  std::lock_guard<std::mutex> lock(MU);
  auto key = std::make_pair(ctx, std::string(name));
  auto it = FNS2.find(key);
  if (it != FNS2.end()) return it->second;
  auto im = MODS2.find(ctx);
  if (im == MODS2.end()) {
    if (SRC2.empty()) { ERR = "xtk: no LayerNorm kernel text (xtk_set_source2 was not called)"; return nullptr; }
    if (PTX2.empty()) {
      CUdevice dev; int ma = 8, mi = 0;
      if (cuCtxGetDevice(&dev) == CUDA_SUCCESS) {
        cuDeviceGetAttribute(&ma, CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR, dev);
        cuDeviceGetAttribute(&mi, CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR, dev);
      }
      if (!compile_ptx(SRC2, PTX2, ma, mi)) {
        if (ma < 10 || !compile_ptx(SRC2, PTX2, 9, 0)) return nullptr;  // Blackwell forward-compat with CUDA 12.x NVRTC
      }
    }
    CUmodule m;
    if (cuModuleLoadData(&m, PTX2.c_str()) != CUDA_SUCCESS) { ERR = "xtk: cuModuleLoadData failed (LayerNorm kernels)"; return nullptr; }
    im = MODS2.emplace(ctx, m).first;
  }
  CUfunction f = nullptr;
  if (cuModuleGetFunction(&f, im->second, name) != CUDA_SUCCESS) { ERR = std::string("xtk: no kernel ") + name; return nullptr; }
  FNS2[key] = f;
  return f;
}

static ffi::Error ln_launch(const char* stem, CUstream stream, int kid, int rb, int threads, int B, std::vector<void*>& p) {
  if (rb < 1 || threads < 32 || threads > 1024 || threads % 32 != 0) return ffi::Error::InvalidArgument("xs_ln: rb or threads out of range");
  char name[48];
  snprintf(name, sizeof name, "%s_%d", stem, kid);
  CUfunction f = get_fn2(name);
  if (f == nullptr) return ffi::Error::Internal(ERR);
  std::vector<void*> args;
  for (auto& x : p) args.push_back(&x);
  args.push_back(&B);
  if (cuLaunchKernel(f, (B + rb - 1) / rb, 1, 1, threads, 1, 1, 0, stream, args.data(), nullptr) != CUDA_SUCCESS)
    return ffi::Error::Internal("xs_ln: launch failed");
  return ffi::Error::Success();
}

static ffi::Error LnFwdImpl(CUstream stream, int32_t kid, int32_t rb, int32_t threads, ffi::AnyBuffer U, ffi::AnyBuffer BD, ffi::AnyBuffer G, ffi::AnyBuffer LB,
                            ffi::Result<ffi::AnyBuffer> A) {
  if (U.dimensions().size() != 2 || A->dimensions().size() != 2 || A->dimensions()[0] != U.dimensions()[0] || A->dimensions()[1] != U.dimensions()[1] ||
      BD.element_count() != (size_t)U.dimensions()[1] || G.element_count() != BD.element_count() || LB.element_count() != BD.element_count() ||
      BD.element_type() != ffi::DataType::F32 || G.element_type() != ffi::DataType::F32 || LB.element_type() != ffi::DataType::F32)
    return ffi::Error::InvalidArgument("xs_ln_fwd: U and A must be (B, N), BIAS, GAIN and SHIFT float32 (N)");
  std::vector<void*> p = {U.untyped_data(), BD.untyped_data(), G.untyped_data(), LB.untyped_data(), A->untyped_data()};
  return ln_launch("xl_fwd", stream, kid, rb, threads, (int)U.dimensions()[0], p);
}

XLA_FFI_DEFINE_HANDLER_SYMBOL(XtkLnFwd, LnFwdImpl,
                              ffi::Ffi::Bind()
                                  .Ctx<ffi::PlatformStream<CUstream>>()
                                  .Attr<int32_t>("kid").Attr<int32_t>("rb").Attr<int32_t>("threads")
                                  .Arg<ffi::AnyBuffer>().Arg<ffi::AnyBuffer>().Arg<ffi::AnyBuffer>().Arg<ffi::AnyBuffer>()
                                  .Ret<ffi::AnyBuffer>());

static ffi::Error LnBwdImpl(CUstream stream, int32_t kid, int32_t rb, int32_t threads, ffi::AnyBuffer DA, ffi::AnyBuffer U, ffi::AnyBuffer BD, ffi::AnyBuffer G,
                            ffi::AnyBuffer LB, ffi::Result<ffi::AnyBuffer> DH, ffi::Result<ffi::AnyBuffer> SCR) {
  if (U.dimensions().size() != 2 || DA.dimensions().size() != 2 || DH->dimensions().size() != 2 || DA.dimensions()[0] != U.dimensions()[0] ||
      DA.dimensions()[1] != U.dimensions()[1] || DH->dimensions()[0] != U.dimensions()[0] || DH->dimensions()[1] != U.dimensions()[1] ||
      BD.element_count() != (size_t)U.dimensions()[1] || G.element_count() != BD.element_count() || LB.element_count() != BD.element_count() ||
      BD.element_type() != ffi::DataType::F32 || G.element_type() != ffi::DataType::F32 || LB.element_type() != ffi::DataType::F32 ||
      U.element_type() != DH->element_type() || SCR->element_type() != ffi::DataType::F32)
    return ffi::Error::InvalidArgument("xs_ln_bwd: DA, U and DH must be (B, N), U and DH of one type, BIAS, GAIN, SHIFT and SCR float32");
  std::vector<void*> p = {DA.untyped_data(), U.untyped_data(), BD.untyped_data(), G.untyped_data(), LB.untyped_data(), DH->untyped_data(), SCR->untyped_data()};
  return ln_launch("xl_bwd", stream, kid, rb, threads, (int)U.dimensions()[0], p);
}

XLA_FFI_DEFINE_HANDLER_SYMBOL(XtkLnBwd, LnBwdImpl,
                              ffi::Ffi::Bind()
                                  .Ctx<ffi::PlatformStream<CUstream>>()
                                  .Attr<int32_t>("kid").Attr<int32_t>("rb").Attr<int32_t>("threads")
                                  .Arg<ffi::AnyBuffer>().Arg<ffi::AnyBuffer>().Arg<ffi::AnyBuffer>().Arg<ffi::AnyBuffer>().Arg<ffi::AnyBuffer>()
                                  .Ret<ffi::AnyBuffer>().Ret<ffi::AnyBuffer>());

// ---------------------------------------------------------------- third kernel set: fused world-model input (xsoma/wmink.py)
static std::string SRC3, PTX3;
static std::map<CUcontext, CUmodule> MODS3;
static std::map<std::pair<CUcontext, std::string>, CUfunction> FNS3;

extern "C" void xtk_set_source3(const char* text) { std::lock_guard<std::mutex> lock(MU); SRC3 = text; PTX3.clear(); MODS3.clear(); FNS3.clear(); }

static CUfunction get_fn3(const char* name) {
  CUcontext ctx = nullptr;
  if (cuCtxGetCurrent(&ctx) != CUDA_SUCCESS || ctx == nullptr) { ERR = "xtk: no current CUDA context"; return nullptr; }
  std::lock_guard<std::mutex> lock(MU);
  auto key = std::make_pair(ctx, std::string(name));
  auto it = FNS3.find(key);
  if (it != FNS3.end()) return it->second;
  auto im = MODS3.find(ctx);
  if (im == MODS3.end()) {
    if (SRC3.empty()) { ERR = "xtk: no wm_in kernel text (xtk_set_source3 was not called)"; return nullptr; }
    if (PTX3.empty()) {
      CUdevice dev; int ma = 8, mi = 0;
      if (cuCtxGetDevice(&dev) == CUDA_SUCCESS) {
        cuDeviceGetAttribute(&ma, CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR, dev);
        cuDeviceGetAttribute(&mi, CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR, dev);
      }
      if (!compile_ptx(SRC3, PTX3, ma, mi)) {
        if (ma < 10 || !compile_ptx(SRC3, PTX3, 9, 0)) return nullptr;
      }
    }
    CUmodule m;
    if (cuModuleLoadData(&m, PTX3.c_str()) != CUDA_SUCCESS) { ERR = "xtk: cuModuleLoadData failed (wm_in kernels)"; return nullptr; }
    im = MODS3.emplace(ctx, m).first;
  }
  CUfunction f = nullptr;
  if (cuModuleGetFunction(&f, im->second, name) != CUDA_SUCCESS) { ERR = std::string("xtk: no kernel ") + name; return nullptr; }
  FNS3[key] = f;
  return f;
}

static ffi::Error WmInFwdImpl(CUstream stream, int32_t j, int32_t ns, int32_t nxi, int32_t use_blend, int32_t rpb,
                              float act_scale, float act_clip, float dec,
                              ffi::AnyBuffer Fe, ffi::AnyBuffer S, ffi::AnyBuffer A, ffi::AnyBuffer AL, ffi::AnyBuffer AP2,
                              ffi::AnyBuffer delay, ffi::AnyBuffer im_b, ffi::AnyBuffer ii_b, ffi::AnyBuffer def_q, ffi::AnyBuffer xi_bf,
                              ffi::Result<ffi::AnyBuffer> X) {
  int B = (int)S.dimensions()[0];
  if (rpb < 1 || rpb > 32 || !rows(Fe, B) || !rows(S, B) || !rows(A, B) || !rows(AL, B) || !rows(AP2, B) || !rows(delay, B) ||
      !rows_bf16(xi_bf, B) || !rows_bf16(*X, B))
    return ffi::Error::InvalidArgument("xs_wmin_fwd: bad operand shapes/types");
  CUfunction f = get_fn3("xs_wmin_fwd");
  if (f == nullptr) return ffi::Error::Internal(ERR);
  void* pFe = Fe.untyped_data(), *pS = S.untyped_data(), *pA = A.untyped_data(), *pAL = AL.untyped_data(), *pAP2 = AP2.untyped_data();
  void* pD = delay.untyped_data(), *pIm = im_b.untyped_data(), *pIi = ii_b.untyped_data(), *pDq = def_q.untyped_data(), *pXi = xi_bf.untyped_data(), *pX = X->untyped_data();
  void* args[] = {&pFe, &pS, &pA, &pAL, &pAP2, &pD, &pIm, &pIi, &pDq, &pXi, &pX, &B, &j, &ns, &nxi, &use_blend, &act_scale, &act_clip, &dec};
  if (cuLaunchKernel(f, (B + rpb - 1) / rpb, 1, 1, 32, rpb, 1, 0, stream, args, nullptr) != CUDA_SUCCESS)
    return ffi::Error::Internal("xs_wmin_fwd: launch failed");
  return ffi::Error::Success();
}

XLA_FFI_DEFINE_HANDLER_SYMBOL(XtkWmInFwd, WmInFwdImpl,
                              ffi::Ffi::Bind()
                                  .Ctx<ffi::PlatformStream<CUstream>>()
                                  .Attr<int32_t>("j").Attr<int32_t>("ns").Attr<int32_t>("nxi").Attr<int32_t>("use_blend").Attr<int32_t>("rpb")
                                  .Attr<float>("act_scale").Attr<float>("act_clip").Attr<float>("dec")
                                  .Arg<ffi::AnyBuffer>().Arg<ffi::AnyBuffer>().Arg<ffi::AnyBuffer>().Arg<ffi::AnyBuffer>().Arg<ffi::AnyBuffer>()
                                  .Arg<ffi::AnyBuffer>().Arg<ffi::AnyBuffer>().Arg<ffi::AnyBuffer>().Arg<ffi::AnyBuffer>().Arg<ffi::AnyBuffer>()
                                  .Ret<ffi::AnyBuffer>());

static ffi::Error WmInBwdImpl(CUstream stream, int32_t j, int32_t ns, int32_t nxi, int32_t rpb,
                              float act_scale, float act_clip, float dec,
                              ffi::AnyBuffer GX, ffi::AnyBuffer A, ffi::AnyBuffer AL, ffi::AnyBuffer delay, ffi::AnyBuffer ii_b,
                              ffi::Result<ffi::AnyBuffer> GFE, ffi::Result<ffi::AnyBuffer> GS, ffi::Result<ffi::AnyBuffer> GA, ffi::Result<ffi::AnyBuffer> GAL) {
  int B = (int)GX.dimensions()[0];
  int32_t use_blend = 0;
  if (rpb < 1 || rpb > 32 || !rows_bf16(GX, B) || !rows(A, B) || !rows(AL, B) || !rows(delay, B) ||
      !rows(*GFE, B) || !rows(*GS, B) || !rows(*GA, B) || !rows(*GAL, B))
    return ffi::Error::InvalidArgument("xs_wmin_bwd: bad operand shapes/types");
  CUfunction f = get_fn3("xs_wmin_bwd");
  if (f == nullptr) return ffi::Error::Internal(ERR);
  void* pGX = GX.untyped_data(), *pA = A.untyped_data(), *pAL = AL.untyped_data(), *pAP2 = nullptr, *pD = delay.untyped_data(), *pIi = ii_b.untyped_data();
  void* pGFE = GFE->untyped_data(), *pGS = GS->untyped_data(), *pGA = GA->untyped_data(), *pGAL = GAL->untyped_data(), *pGAP2 = nullptr;
  void* args[] = {&pGX, &pA, &pAL, &pAP2, &pD, &pIi, &pGFE, &pGS, &pGA, &pGAL, &pGAP2, &B, &j, &ns, &nxi, &use_blend, &act_scale, &act_clip, &dec};
  if (cuLaunchKernel(f, (B + rpb - 1) / rpb, 1, 1, 32, rpb, 1, 0, stream, args, nullptr) != CUDA_SUCCESS)
    return ffi::Error::Internal("xs_wmin_bwd: launch failed");
  return ffi::Error::Success();
}

XLA_FFI_DEFINE_HANDLER_SYMBOL(XtkWmInBwd, WmInBwdImpl,
                              ffi::Ffi::Bind()
                                  .Ctx<ffi::PlatformStream<CUstream>>()
                                  .Attr<int32_t>("j").Attr<int32_t>("ns").Attr<int32_t>("nxi").Attr<int32_t>("rpb")
                                  .Attr<float>("act_scale").Attr<float>("act_clip").Attr<float>("dec")
                                  .Arg<ffi::AnyBuffer>().Arg<ffi::AnyBuffer>().Arg<ffi::AnyBuffer>().Arg<ffi::AnyBuffer>().Arg<ffi::AnyBuffer>()
                                  .Ret<ffi::AnyBuffer>().Ret<ffi::AnyBuffer>().Ret<ffi::AnyBuffer>().Ret<ffi::AnyBuffer>());

static ffi::Error WmInBlendBwdImpl(CUstream stream, int32_t j, int32_t ns, int32_t nxi, int32_t rpb,
                                   float act_scale, float act_clip, float dec,
                                   ffi::AnyBuffer GX, ffi::AnyBuffer A, ffi::AnyBuffer AL, ffi::AnyBuffer AP2, ffi::AnyBuffer delay, ffi::AnyBuffer ii_b,
                                   ffi::Result<ffi::AnyBuffer> GFE, ffi::Result<ffi::AnyBuffer> GS, ffi::Result<ffi::AnyBuffer> GA,
                                   ffi::Result<ffi::AnyBuffer> GAL, ffi::Result<ffi::AnyBuffer> GAP2) {
  int B = (int)GX.dimensions()[0];
  int32_t use_blend = 1;
  if (rpb < 1 || rpb > 32 || !rows_bf16(GX, B) || !rows(A, B) || !rows(AL, B) || !rows(AP2, B) || !rows(delay, B) ||
      !rows(*GFE, B) || !rows(*GS, B) || !rows(*GA, B) || !rows(*GAL, B) || !rows(*GAP2, B))
    return ffi::Error::InvalidArgument("xs_wmin_blend_bwd: bad operand shapes/types");
  CUfunction f = get_fn3("xs_wmin_bwd");
  if (f == nullptr) return ffi::Error::Internal(ERR);
  void* pGX = GX.untyped_data(), *pA = A.untyped_data(), *pAL = AL.untyped_data(), *pAP2 = AP2.untyped_data(), *pD = delay.untyped_data(), *pIi = ii_b.untyped_data();
  void* pGFE = GFE->untyped_data(), *pGS = GS->untyped_data(), *pGA = GA->untyped_data(), *pGAL = GAL->untyped_data(), *pGAP2 = GAP2->untyped_data();
  void* args[] = {&pGX, &pA, &pAL, &pAP2, &pD, &pIi, &pGFE, &pGS, &pGA, &pGAL, &pGAP2, &B, &j, &ns, &nxi, &use_blend, &act_scale, &act_clip, &dec};
  if (cuLaunchKernel(f, (B + rpb - 1) / rpb, 1, 1, 32, rpb, 1, 0, stream, args, nullptr) != CUDA_SUCCESS)
    return ffi::Error::Internal("xs_wmin_blend_bwd: launch failed");
  return ffi::Error::Success();
}

XLA_FFI_DEFINE_HANDLER_SYMBOL(XtkWmInBlendBwd, WmInBlendBwdImpl,
                              ffi::Ffi::Bind()
                                  .Ctx<ffi::PlatformStream<CUstream>>()
                                  .Attr<int32_t>("j").Attr<int32_t>("ns").Attr<int32_t>("nxi").Attr<int32_t>("rpb")
                                  .Attr<float>("act_scale").Attr<float>("act_clip").Attr<float>("dec")
                                  .Arg<ffi::AnyBuffer>().Arg<ffi::AnyBuffer>().Arg<ffi::AnyBuffer>().Arg<ffi::AnyBuffer>().Arg<ffi::AnyBuffer>().Arg<ffi::AnyBuffer>()
                                  .Ret<ffi::AnyBuffer>().Ret<ffi::AnyBuffer>().Ret<ffi::AnyBuffer>().Ret<ffi::AnyBuffer>().Ret<ffi::AnyBuffer>());

static ffi::Error WmInFitFwdImpl(CUstream stream, int32_t j, int32_t ns, int32_t nxi, int32_t rpb,
                                 ffi::AnyBuffer Fe, ffi::AnyBuffer S, ffi::AnyBuffer q_tgt, ffi::AnyBuffer xi,
                                 ffi::AnyBuffer im, ffi::AnyBuffer ii, ffi::Result<ffi::AnyBuffer> X) {
  int B = (int)S.dimensions()[0];
  if (rpb < 1 || rpb > 32 || !rows(Fe, B) || !rows(S, B) || !rows(q_tgt, B) || !rows(xi, B) || !rows_bf16(*X, B))
    return ffi::Error::InvalidArgument("xs_wmin_fit_fwd: bad operand shapes/types");
  CUfunction f = get_fn3("xs_wmin_fit_fwd");
  if (f == nullptr) return ffi::Error::Internal(ERR);
  void* pFe = Fe.untyped_data(), *pS = S.untyped_data(), *pT = q_tgt.untyped_data(), *pXi = xi.untyped_data();
  void* pIm = im.untyped_data(), *pIi = ii.untyped_data(), *pX = X->untyped_data();
  void* args[] = {&pFe, &pS, &pT, &pXi, &pIm, &pIi, &pX, &B, &j, &ns, &nxi};
  if (cuLaunchKernel(f, (B + rpb - 1) / rpb, 1, 1, 32, rpb, 1, 0, stream, args, nullptr) != CUDA_SUCCESS)
    return ffi::Error::Internal("xs_wmin_fit_fwd: launch failed");
  return ffi::Error::Success();
}

XLA_FFI_DEFINE_HANDLER_SYMBOL(XtkWmInFitFwd, WmInFitFwdImpl,
                              ffi::Ffi::Bind()
                                  .Ctx<ffi::PlatformStream<CUstream>>()
                                  .Attr<int32_t>("j").Attr<int32_t>("ns").Attr<int32_t>("nxi").Attr<int32_t>("rpb")
                                  .Arg<ffi::AnyBuffer>().Arg<ffi::AnyBuffer>().Arg<ffi::AnyBuffer>().Arg<ffi::AnyBuffer>().Arg<ffi::AnyBuffer>().Arg<ffi::AnyBuffer>()
                                  .Ret<ffi::AnyBuffer>());

static ffi::Error WmInFitBwdImpl(CUstream stream, int32_t j, int32_t ns, int32_t nxi, int32_t rpb,
                                 ffi::AnyBuffer GX, ffi::AnyBuffer ii,
                                 ffi::Result<ffi::AnyBuffer> GFE, ffi::Result<ffi::AnyBuffer> GS) {
  int B = (int)GX.dimensions()[0];
  if (rpb < 1 || rpb > 32 || !rows_bf16(GX, B) || !rows(*GFE, B) || !rows(*GS, B))
    return ffi::Error::InvalidArgument("xs_wmin_fit_bwd: bad operand shapes/types");
  CUfunction f = get_fn3("xs_wmin_fit_bwd");
  if (f == nullptr) return ffi::Error::Internal(ERR);
  void* pGX = GX.untyped_data(), *pIi = ii.untyped_data(), *pGFE = GFE->untyped_data(), *pGS = GS->untyped_data();
  void* args[] = {&pGX, &pIi, &pGFE, &pGS, &B, &j, &ns, &nxi};
  if (cuLaunchKernel(f, (B + rpb - 1) / rpb, 1, 1, 32, rpb, 1, 0, stream, args, nullptr) != CUDA_SUCCESS)
    return ffi::Error::Internal("xs_wmin_fit_bwd: launch failed");
  return ffi::Error::Success();
}

XLA_FFI_DEFINE_HANDLER_SYMBOL(XtkWmInFitBwd, WmInFitBwdImpl,
                              ffi::Ffi::Bind()
                                  .Ctx<ffi::PlatformStream<CUstream>>()
                                  .Attr<int32_t>("j").Attr<int32_t>("ns").Attr<int32_t>("nxi").Attr<int32_t>("rpb")
                                  .Arg<ffi::AnyBuffer>().Arg<ffi::AnyBuffer>()
                                  .Ret<ffi::AnyBuffer>().Ret<ffi::AnyBuffer>());
