#ifndef TOKEN_SIAP_BUILD_DLL
#define TOKEN_SIAP_BUILD_DLL
#endif
#include "token_siap_c.h"
#include "tokenizer_v2.h"

#include <cstdlib>
#include <cstring>
#include <string>
#include <string_view>
#include <vector>

struct TokenSiapHandle {
    QwenTokenizerV2 tok;
};

extern "C" {

TS_API TokenSiapHandle* ts_create(void) {
    try {
        return new TokenSiapHandle();
    } catch (...) {
        return nullptr;
    }
}

TS_API void ts_destroy(TokenSiapHandle* handle) {
    delete handle;
}

TS_API int ts_load(TokenSiapHandle* handle, const char* vocab_path, const char* merges_path) {
    if (!handle || !vocab_path || !merges_path) return 0;
    try {
        return handle->tok.load(vocab_path, merges_path) ? 1 : 0;
    } catch (...) {
        return 0;
    }
}

TS_API int32_t* ts_encode_alloc(const TokenSiapHandle* handle, const char* text, size_t text_len, size_t* out_len) {
    if (out_len) *out_len = 0;
    if (!handle || (!text && text_len > 0)) return nullptr;
    try {
        std::string_view sv = text_len > 0 ? std::string_view(text, text_len) : std::string_view();
        std::vector<int> ids = handle->tok.encode(sv);
        if (out_len) *out_len = ids.size();
        if (ids.empty()) return nullptr;
        int32_t* buf = static_cast<int32_t*>(std::malloc(ids.size() * sizeof(int32_t)));
        if (!buf) {
            if (out_len) *out_len = 0;
            return nullptr;
        }
        for (size_t i = 0; i < ids.size(); ++i) {
            buf[i] = static_cast<int32_t>(ids[i]);
        }
        return buf;
    } catch (...) {
        if (out_len) *out_len = 0;
        return nullptr;
    }
}

TS_API void ts_free_ids(int32_t* ids) {
    std::free(ids);
}

TS_API char* ts_decode_alloc(const TokenSiapHandle* handle, const int32_t* ids, size_t count, size_t* out_len) {
    if (out_len) *out_len = 0;
    if (!handle || (!ids && count > 0)) return nullptr;
    try {
        std::string decoded;
        if (count > 0) {
            // int and int32_t match on all 32/64-bit desktop/server targets we support
            static_assert(sizeof(int) == sizeof(int32_t), "Expected 32-bit int");
            decoded = handle->tok.decode_span(reinterpret_cast<const int*>(ids), static_cast<uint32_t>(count));
        }
        char* buf = static_cast<char*>(std::malloc(decoded.size() + 1));
        if (!buf) return nullptr;
        if (!decoded.empty()) {
            std::memcpy(buf, decoded.data(), decoded.size());
        }
        buf[decoded.size()] = '\0';
        if (out_len) *out_len = decoded.size();
        return buf;
    } catch (...) {
        if (out_len) *out_len = 0;
        return nullptr;
    }
}

TS_API void ts_free_str(char* str) {
    std::free(str);
}

TS_API void ts_add_special_token(TokenSiapHandle* handle, const char* token, size_t token_len, int32_t id) {
    if (!handle || !token || token_len == 0) return;
    try {
        handle->tok.add_special_token(std::string_view(token, token_len), static_cast<int>(id));
    } catch (...) {
    }
}

TS_API int32_t ts_special_token_id(const TokenSiapHandle* handle, const char* token, size_t token_len) {
    if (!handle || !token || token_len == 0) return -1;
    try {
        return static_cast<int32_t>(handle->tok.special_token_id(std::string_view(token, token_len)));
    } catch (...) {
        return -1;
    }
}

TS_API int32_t ts_vocab_size(const TokenSiapHandle* handle) {
    if (!handle) return 0;
    return static_cast<int32_t>(handle->tok.vocab_size());
}

TS_API const char* ts_simd_backend(const TokenSiapHandle* handle) {
    if (!handle) return "not initialized";
    std::string_view backend = handle->tok.simd_backend();
    return backend.data() ? backend.data() : "unknown";
}

} /* extern "C" */
