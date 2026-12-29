// Blood's runtime looks up optional glibc features with dlsym, which on Debian 11 lives in libdl.
// cc.sh wraps the call, so the binary needs no libdl. The two allocator hooks are linked directly.
// Every other name is optional: __libc_single_threaded came with glibc 2.32, and stack sampling
// would load an unwinder that isn't in the link. From driver/adapter/runtime_symbols.c in the
// 24 December research folder.
#include <malloc.h>
#include <stddef.h>
#include <string.h>

void *__wrap_dlsym(void *handle, const char *name) {
    if (handle != NULL || name == NULL) return NULL;
    if (strcmp(name, "mallopt") == 0) return (void *)&mallopt;
    if (strcmp(name, "malloc_trim") == 0) return (void *)&malloc_trim;
    return NULL;
}
