// XLA's device description as a launch setting (preloaded library, no change of jaxlib; ported from xmimic/native/xmdev.cpp).
// Rule: ONE persistent cache folder per description (JAX's cache key does not know the description).
#ifndef _GNU_SOURCE
#define _GNU_SOURCE
#endif
#include <dlfcn.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
extern "C" {
typedef int (*attr_fn)(int*, int, int);
typedef void* (*dlsym_fn)(void*, const char*);
static attr_fn real_attr = nullptr;
static dlsym_fn real_dlsym = nullptr;
static void find_dlsym() {
  if (real_dlsym) return;
  const char* vers[] = {"GLIBC_2.34", "GLIBC_2.2.5", "GLIBC_2.17"};
  for (int i = 0; i < 3 && !real_dlsym; i++) real_dlsym = (dlsym_fn)dlvsym(RTLD_NEXT, "dlsym", vers[i]);
}
int xs_cuDeviceGetAttribute(int* pi, int attrib, int dev) {
  if (!real_attr) return 999;
  int rc = real_attr(pi, attrib, dev);
  char name[64];
  snprintf(name, sizeof name, "XS_CUATTR_%d", attrib);
  const char* v = getenv(name);
  if (v && rc == 0) *pi = atoi(v);
  return rc;
}
void* dlsym(void* handle, const char* name) {
  find_dlsym();
  if (!real_dlsym) return nullptr;
  void* p = real_dlsym(handle, name);
  if (p && name && strcmp(name, "cuDeviceGetAttribute") == 0 && getenv("XS_CUATTR_ON")) {
    real_attr = (attr_fn)p;
    return (void*)&xs_cuDeviceGetAttribute;
  }
  return p;
}
}
