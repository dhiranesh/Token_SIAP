#ifndef TOKEN_SIAP_C_API_H
#define TOKEN_SIAP_C_API_H

#include <stddef.h>
#include <stdint.h>

#if defined(_WIN32) || defined(__CYGWIN__)
#  ifdef TOKEN_SIAP_BUILD_DLL
#    define TS_API __declspec(dllexport)
#  else
#    define TS_API __declspec(dllimport)
#  endif
#else
#  define TS_API __attribute__((visibility("default")))
#endif

#ifdef __cplusplus
extern "C" {
#endif

typedef struct TokenSiapHandle TokenSiapHandle;

TS_API TokenSiapHandle* ts_create(void);
TS_API void ts_destroy(TokenSiapHandle* handle);

/* Returns 1 on success, 0 on failure. */
TS_API int ts_load(TokenSiapHandle* handle, const char* vocab_path, const char* merges_path);

/* Encodes UTF-8 text into a heap-allocated int32 array. Free with ts_free_ids(). */
TS_API int32_t* ts_encode_alloc(const TokenSiapHandle* handle, const char* text, size_t text_len, size_t* out_len);
TS_API void ts_free_ids(int32_t* ids);

/* Decodes int32 token IDs into a heap-allocated UTF-8 byte buffer (NUL-terminated). Free with ts_free_str(). */
TS_API char* ts_decode_alloc(const TokenSiapHandle* handle, const int32_t* ids, size_t count, size_t* out_len);
TS_API void ts_free_str(char* str);

TS_API void ts_add_special_token(TokenSiapHandle* handle, const char* token, size_t token_len, int32_t id);
TS_API int32_t ts_special_token_id(const TokenSiapHandle* handle, const char* token, size_t token_len);

TS_API int32_t ts_vocab_size(const TokenSiapHandle* handle);
TS_API const char* ts_simd_backend(const TokenSiapHandle* handle);

#ifdef __cplusplus
}
#endif

#endif /* TOKEN_SIAP_C_API_H */
