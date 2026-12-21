/* Demand-shadow heat scan for the adaptive victim half-life.
 *
 * One decayed heat per candidate per expert, and one resident set per
 * candidate per owner. A miss always admits. The victim is the lowest heat,
 * and the lower expert id wins a tie. A shared decay factor is used only when
 * every member is already stored at the scan clock. Otherwise each member
 * decays from its own stored clock.
 */
#include <math.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

#define PER_DIE 96
#define N_EXPERT 384
#define MAX_H 8
#define MAX_OWNERS 8

typedef struct Scan {
    int32_t n_layers;
    int32_t n_owners;
    int32_t n_h;
    int32_t table_steps;
    const double *decays;
    const double *tables;
    double *heat;
    int64_t *clk;
    uint8_t *mask;
    int32_t *mem;
    int32_t *nmem;
    int64_t *synced;
    int32_t *cap;
} Scan;

static size_t heat_index(const Scan *scan, int32_t layer, int32_t cand) {
    return ((size_t)layer * (size_t)scan->n_h + (size_t)cand) * (size_t)N_EXPERT;
}

static size_t owner_index(const Scan *scan, int32_t layer, int32_t cand, int32_t owner) {
    return (((size_t)layer * (size_t)scan->n_h + (size_t)cand) * (size_t)scan->n_owners + (size_t)owner);
}

static double factor_of(const Scan *scan, int32_t cand, int64_t delta) {
    if (delta <= 0) {
        return 1.0;
    }
    if (delta < (int64_t)scan->table_steps) {
        return scan->tables[(size_t)cand * (size_t)scan->table_steps + (size_t)delta];
    }
    return pow(scan->decays[cand], (double)delta);
}

static void bump(Scan *scan, int32_t layer, int32_t cand, int32_t expert, int64_t clock) {
    size_t base = heat_index(scan, layer, cand);
    int64_t stored = scan->clk[base + (size_t)expert];
    double *heat = &scan->heat[base + (size_t)expert];
    if (stored < 0) {
        *heat = 1.0;
    } else {
        int64_t delta = clock - stored;
        if (delta > 0) {
            *heat = *heat * factor_of(scan, cand, delta) + 1.0;
        } else {
            *heat = *heat + 1.0;
        }
    }
    scan->clk[base + (size_t)expert] = clock;
}

static double materialize(Scan *scan, int32_t layer, int32_t cand, int32_t expert, int64_t clock) {
    size_t base = heat_index(scan, layer, cand);
    int64_t stored = scan->clk[base + (size_t)expert];
    double *heat = &scan->heat[base + (size_t)expert];
    if (stored < 0) {
        return 0.0;
    }
    int64_t delta = clock - stored;
    if (delta <= 0) {
        return *heat;
    }
    double value = *heat * factor_of(scan, cand, delta);
    *heat = value;
    scan->clk[base + (size_t)expert] = clock;
    return value;
}

Scan *scan_new(int32_t n_layers, int32_t n_owners, int32_t n_h) {
    if (n_layers <= 0 || n_owners <= 0 || n_owners > MAX_OWNERS || n_h <= 0 || n_h > MAX_H) {
        return NULL;
    }
    Scan *scan = calloc(1, sizeof(Scan));
    if (scan == NULL) {
        return NULL;
    }
    scan->n_layers = n_layers;
    scan->n_owners = n_owners;
    scan->n_h = n_h;
    size_t heats = (size_t)n_layers * (size_t)n_h * (size_t)N_EXPERT;
    size_t groups = (size_t)n_layers * (size_t)n_h * (size_t)n_owners;
    size_t slots = groups * (size_t)PER_DIE;
    scan->heat = calloc(heats, sizeof(double));
    scan->clk = malloc(heats * sizeof(int64_t));
    scan->mask = calloc(slots, sizeof(uint8_t));
    scan->mem = calloc(slots, sizeof(int32_t));
    scan->nmem = calloc(groups, sizeof(int32_t));
    scan->synced = malloc(groups * sizeof(int64_t));
    scan->cap = calloc((size_t)n_layers * (size_t)n_owners, sizeof(int32_t));
    if (scan->heat == NULL || scan->clk == NULL || scan->mask == NULL || scan->mem == NULL ||
        scan->nmem == NULL || scan->synced == NULL || scan->cap == NULL) {
        free(scan->heat);
        free(scan->clk);
        free(scan->mask);
        free(scan->mem);
        free(scan->nmem);
        free(scan->synced);
        free(scan->cap);
        free(scan);
        return NULL;
    }
    for (size_t i = 0; i < heats; i++) {
        scan->clk[i] = -1;
    }
    for (size_t i = 0; i < groups; i++) {
        scan->synced[i] = -1;
    }
    return scan;
}

void scan_free(Scan *scan) {
    if (scan == NULL) {
        return;
    }
    free(scan->heat);
    free(scan->clk);
    free(scan->mask);
    free(scan->mem);
    free(scan->nmem);
    free(scan->synced);
    free(scan->cap);
    free(scan);
}

void scan_bind(Scan *scan, const double *decays, const double *tables, int32_t table_steps) {
    scan->decays = decays;
    scan->tables = tables;
    scan->table_steps = table_steps;
}

void scan_set_heat(Scan *scan, int32_t layer, int32_t expert, double value, int64_t clock) {
    if (layer < 0 || layer >= scan->n_layers || expert < 0 || expert >= N_EXPERT) {
        return;
    }
    for (int32_t cand = 0; cand < scan->n_h; cand++) {
        size_t at = heat_index(scan, layer, cand) + (size_t)expert;
        scan->heat[at] = value;
        scan->clk[at] = clock;
    }
}

void scan_init_group(Scan *scan, int32_t layer, int32_t cand, int32_t owner, int32_t cap,
                     const int32_t *members, int32_t n, int64_t clock) {
    if (layer < 0 || layer >= scan->n_layers || cand < 0 || cand >= scan->n_h || owner < 0 ||
        owner >= scan->n_owners) {
        return;
    }
    scan->cap[(size_t)layer * (size_t)scan->n_owners + (size_t)owner] = cap;
    size_t group = owner_index(scan, layer, cand, owner);
    uint8_t *mask = scan->mask + group * (size_t)PER_DIE;
    int32_t *mem = scan->mem + group * (size_t)PER_DIE;
    memset(mask, 0, PER_DIE);
    int32_t kept = 0;
    int same = 1;
    int32_t base = owner * PER_DIE;
    for (int32_t i = 0; i < n; i++) {
        int32_t expert = members[i];
        if (expert < base || expert >= base + PER_DIE) {
            continue;
        }
        int32_t local = expert - base;
        if (mask[local]) {
            continue;
        }
        mask[local] = 1;
        mem[kept++] = expert;
        size_t at = heat_index(scan, layer, cand) + (size_t)expert;
        if (scan->clk[at] != clock) {
            same = 0;
        }
    }
    scan->nmem[group] = kept;
    scan->synced[group] = (kept == 0 || same) ? clock : (int64_t)-1;
}

static void evict_one(Scan *scan, int32_t layer, int32_t cand, int32_t owner, int64_t clock) {
    size_t group = owner_index(scan, layer, cand, owner);
    int32_t nmem = scan->nmem[group];
    if (nmem <= 0) {
        return;
    }
    int32_t *mem = scan->mem + group * (size_t)PER_DIE;
    int32_t best_i = 0;
    int32_t best_e = mem[0];
    double best_h;
    if (scan->synced[group] == clock) {
        size_t base = heat_index(scan, layer, cand);
        best_h = scan->heat[base + (size_t)best_e];
        for (int32_t index = 1; index < nmem; index++) {
            int32_t other = mem[index];
            double heat = scan->heat[base + (size_t)other];
            if (heat < best_h || (heat == best_h && other < best_e)) {
                best_h = heat;
                best_e = other;
                best_i = index;
            }
        }
    } else {
        best_h = materialize(scan, layer, cand, best_e, clock);
        for (int32_t index = 1; index < nmem; index++) {
            int32_t other = mem[index];
            double heat = materialize(scan, layer, cand, other, clock);
            if (heat < best_h || (heat == best_h && other < best_e)) {
                best_h = heat;
                best_e = other;
                best_i = index;
            }
        }
        scan->synced[group] = clock;
    }
    int32_t last = mem[nmem - 1];
    nmem -= 1;
    if (best_i != nmem) {
        mem[best_i] = last;
    }
    scan->nmem[group] = nmem;
    scan->mask[group * (size_t)PER_DIE + (size_t)(best_e - owner * PER_DIE)] = 0;
}

void scan_observe(Scan *scan, int32_t layer, const int32_t *experts, int32_t n, int64_t clock,
                  int32_t *miss_add) {
    for (int32_t cand = 0; cand < scan->n_h; cand++) {
        miss_add[cand] = 0;
    }
    if (scan->tables == NULL || layer < 0 || layer >= scan->n_layers) {
        return;
    }
    int32_t n_h = scan->n_h;
    int32_t n_owners = scan->n_owners;
    for (int32_t i = 0; i < n; i++) {
        int32_t expert = experts[i];
        if (expert < 0 || expert >= N_EXPERT) {
            continue;
        }
        int32_t owner = expert / PER_DIE;
        int in_owner = owner < n_owners;
        int32_t local = in_owner ? expert - owner * PER_DIE : 0;
        int32_t missed[MAX_H];
        int32_t nmiss = 0;
        for (int32_t cand = 0; cand < n_h; cand++) {
            bump(scan, layer, cand, expert, clock);
            if (in_owner && scan->mask[owner_index(scan, layer, cand, owner) * (size_t)PER_DIE + (size_t)local] == 0) {
                missed[nmiss++] = cand;
            }
        }
        if (nmiss == 0) {
            continue;
        }
        for (int32_t k = 0; k < nmiss; k++) {
            int32_t cand = missed[k];
            miss_add[cand] += 1;
            if (!in_owner) {
                continue;
            }
            int32_t cap = scan->cap[(size_t)layer * (size_t)n_owners + (size_t)owner];
            if (cap <= 0) {
                continue;
            }
            size_t group = owner_index(scan, layer, cand, owner);
            if (scan->nmem[group] >= cap) {
                evict_one(scan, layer, cand, owner, clock);
            }
            if (scan->nmem[group] < cap) {
                uint8_t *mask = scan->mask + group * (size_t)PER_DIE;
                mask[local] = 1;
                scan->mem[group * (size_t)PER_DIE + (size_t)scan->nmem[group]] = expert;
                scan->nmem[group] += 1;
            }
        }
    }
}

double scan_heat(Scan *scan, int32_t layer, int32_t cand, int32_t expert, int64_t clock) {
    if (scan->tables == NULL || layer < 0 || layer >= scan->n_layers || cand < 0 || cand >= scan->n_h ||
        expert < 0 || expert >= N_EXPERT) {
        return 0.0;
    }
    return materialize(scan, layer, cand, expert, clock);
}

int32_t scan_members(Scan *scan, int32_t layer, int32_t cand, int32_t owner, int32_t *out, int32_t max_out) {
    if (layer < 0 || layer >= scan->n_layers || cand < 0 || cand >= scan->n_h || owner < 0 ||
        owner >= scan->n_owners) {
        return 0;
    }
    size_t group = owner_index(scan, layer, cand, owner);
    int32_t nmem = scan->nmem[group];
    int32_t copy = nmem < max_out ? nmem : max_out;
    const int32_t *mem = scan->mem + group * (size_t)PER_DIE;
    for (int32_t i = 0; i < copy; i++) {
        out[i] = mem[i];
    }
    return nmem;
}
