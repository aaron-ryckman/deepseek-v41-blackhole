#include <stdint.h>
#include <string.h>
#include <sys/mman.h>

/* One call copies every chosen row. The caller releases the GIL around it. */
void engram_gather(const uint8_t *source, uint8_t *dest, uint64_t row_bytes,
                   const int64_t *rows, uint64_t count) {
    for (uint64_t i = 0; i < count; ++i) {
        memcpy(dest + i * row_bytes, source + (uint64_t)rows[i] * row_bytes, (size_t)row_bytes);
    }
}

/* One CDLL call advises both mappings without holding Python's GIL. The
 * caller validates the row indices and retains all mappings until return. */
uint64_t engram_advise(const uint8_t *weight, uint64_t weight_row_bytes,
                      const uint8_t *scale, uint64_t scale_row_bytes,
                      const int64_t *rows, uint64_t count, uint64_t page_bytes) {
    uint64_t failures = 0;
    if (page_bytes == 0) return count * 2;
    const uint8_t *sources[2] = {weight, scale};
    const uint64_t widths[2] = {weight_row_bytes, scale_row_bytes};
    for (uint64_t table = 0; table < 2; ++table) {
        for (uint64_t i = 0; i < count; ++i) {
            uintptr_t start = (uintptr_t)sources[table] + (uint64_t)rows[i] * widths[table];
            uintptr_t page = start - start % page_bytes;
            if (madvise((void *)page, (size_t)(start - page + widths[table]), MADV_WILLNEED) != 0) {
                ++failures;
            }
        }
    }
    return failures;
}
