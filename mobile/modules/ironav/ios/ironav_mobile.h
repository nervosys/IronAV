// The C side of crates/ironav-mobile/src/apple.rs. Answers are freed with ironav_string_free.
#pragma once
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct Engine IronavEngine;

/// NULL when the engine cannot start. It lives as long as the process.
IronavEngine *ironav_create(void);
/// `layer` is a CAMetalLayer that stays alive until ironav_detach returns.
void ironav_attach(const IronavEngine *engine, void *layer, uint32_t width, uint32_t height);
void ironav_resize(const IronavEngine *engine, uint32_t width, uint32_t height);
void ironav_detach(const IronavEngine *engine);

/// These wait for their result: never call them on the main thread.
void ironav_close(const IronavEngine *engine);
char *ironav_open(const IronavEngine *engine, const char *path, const char *options);
char *ironav_command(const IronavEngine *engine, const char *request);

char *ironav_status(const IronavEngine *engine);
void ironav_string_free(char *answer);

#ifdef __cplusplus
}
#endif
