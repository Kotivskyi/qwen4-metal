// Modified from chenwainuo/qwen4_fast for Qwen4 Ora 3.5 on Apple M3.
#include <thread>
#include <system_error>
// qwen4_fast_metal: Zero-Python, Single-Binary Objective-C++ / Metal 3.1 Inference Engine
// for Qwen4-35B-A3B (GSQ-RCO-IQ3_XXS) + DFlash2 on Apple Silicon (M1 / M2 / M3 / M4, 16 GB - 512 GB).

#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include <sys/sysctl.h>
#include <mach/mach.h>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cstdint>
#include <cmath>
#include <string>
#include <vector>
#include <array>
#include <unordered_map>
#include <algorithm>
#include <chrono>
#include <fstream>
#include <iostream>
#include <sstream>

#include "model_format_iq.hpp"

// NVMe-streamed storage (POSIX pread + F_RDAHEAD=0 + F_NOCACHE + hot in-RAM LRU caches)
// for PLE n-gram table (10.73 GiB), embed_tokens (0.95 GiB), DFlash2 codebooks (0.24 GiB),
// and dynamic cold MoE experts on 16 GB Apple Silicon Macs.

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cmath>
#include <string>
#include <vector>
#include <atomic>
#include <algorithm>
#include <functional>

#include <fcntl.h>
#include <unistd.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <dispatch/dispatch.h>

#include "model_format_iq.hpp"

namespace q4metal {

static inline uint16_t f32_to_bf16_rn(float f) {
    uint32_t u;
    std::memcpy(&u, &f, 4);
    if ((u & 0x7FFFFFFFu) > 0x7F800000u) return (uint16_t)((u >> 16) | 0x0040u);
    uint32_t lsb = (u >> 16) & 1u;
    u += 0x7FFFu + lsb;
    return (uint16_t)(u >> 16);
}

static inline float bf16_to_f32(uint16_t b) {
    uint32_t u = (uint32_t)b << 16;
    float f;
    std::memcpy(&f, &u, 4);
    return f;
}

static inline float fp16_to_f32(uint16_t h) {
    _Float16 fh;
    std::memcpy(&fh, &h, 2);
    return (float)fh;
}

static inline void pread_exact(int fd, void* dst, size_t nbytes, uint64_t offset) {
    uint8_t* p = reinterpret_cast<uint8_t*>(dst);
    size_t done = 0;
    while (done < nbytes) {
        ssize_t got = ::pread(fd, p + done, nbytes - done, (off_t)(offset + done));
        if (got <= 0) {
            std::fprintf(stderr, "[NVMe] pread failed at off=%llu len=%zu\n",
                         (unsigned long long)(offset + done), nbytes - done);
            std::exit(1);
        }
        done += (size_t)got;
    }
}

static inline int open_nvme_nocache(const std::string& path, bool nocache = true) {
    int fd = ::open(path.c_str(), O_RDONLY);
    if (fd < 0) {
        std::fprintf(stderr, "[NVMe] Cannot open %s\n", path.c_str());
        std::exit(1);
    }
#ifdef F_RDAHEAD
    ::fcntl(fd, F_RDAHEAD, 0);
#endif
#ifdef F_NOCACHE
    if (nocache) ::fcntl(fd, F_NOCACHE, 1);
#endif
    return fd;
}

// Parse GGUF header to locate raw IQ4_NL PLE tensor offset (mirrors engine_iq.cu)
static inline uint64_t find_gguf_first_tensor_offset(const std::string& path, uint64_t& out_nbytes) {
    FILE* f = std::fopen(path.c_str(), "rb");
    if (!f) { std::fprintf(stderr, "Cannot open PLE GGUF %s\n", path.c_str()); std::exit(1); }
    auto rd_u32 = [&]() { uint32_t v = 0; if (std::fread(&v, 4, 1, f) != 1) std::exit(1); return v; };
    auto rd_u64 = [&]() { uint64_t v = 0; if (std::fread(&v, 8, 1, f) != 1) std::exit(1); return v; };
    auto skip_str = [&]() { uint64_t l = rd_u64(); fseeko(f, (off_t)l, SEEK_CUR); };
    std::function<void(uint32_t)> skip_val = [&](uint32_t vt) {
        if (vt == 0 || vt == 1 || vt == 7) fseeko(f, 1, SEEK_CUR);
        else if (vt == 2 || vt == 3)       fseeko(f, 2, SEEK_CUR);
        else if (vt == 4 || vt == 5 || vt == 6) fseeko(f, 4, SEEK_CUR);
        else if (vt == 10 || vt == 11 || vt == 12) fseeko(f, 8, SEEK_CUR);
        else if (vt == 8) skip_str();
        else if (vt == 9) {
            uint32_t et = rd_u32(); uint64_t n = rd_u64();
            for (uint64_t i = 0; i < n; ++i) skip_val(et);
        }
    };
    char magic[4];
    if (std::fread(magic, 1, 4, f) != 4 || std::memcmp(magic, "GGUF", 4) != 0) {
        std::fprintf(stderr, "Not a valid GGUF: %s\n", path.c_str()); std::exit(1);
    }
    rd_u32();
    uint64_t nt = rd_u64(), nkv = rd_u64();
    uint64_t align = 32;
    for (uint64_t i = 0; i < nkv; ++i) {
        uint64_t kl = rd_u64();
        std::string k(kl, '\0');
        if (std::fread(&k[0], 1, kl, f) != kl) std::exit(1);
        uint32_t vt = rd_u32();
        if (k == "general.alignment" && vt == 4) align = rd_u32();
        else skip_val(vt);
    }
    uint64_t toff = 0, numel = 1;
    uint32_t tt = 0;
    for (uint64_t i = 0; i < nt; ++i) {
        skip_str();
        uint32_t nd = rd_u32();
        uint64_t ne = 1;
        for (uint32_t d = 0; d < nd; ++d) ne *= rd_u64();
        uint32_t t = rd_u32();
        uint64_t o = rd_u64();
        if (i == 0) { toff = o; numel = ne; tt = t; }
    }
    uint64_t cur = (uint64_t)ftello(f);
    uint64_t data_start = (cur + align - 1) & ~(align - 1);
    std::fclose(f);
    out_nbytes = (numel / q4iq::ggml_blck_size(tt)) * q4iq::ggml_type_size(tt);
    return data_start + toff;
}

static constexpr int8_t KVALUES_IQ4NL[16] = {
    -127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113
};

// ============================================================================
// 1. PLE IQ4_NL NVMe Store + Direct-Mapped Hot N-Gram Cache (or RAM mmap >=48GB)
//    Each row = 128 elems = 4 * block_iq4_nl (4 * 18 = 72 bytes).
// ============================================================================
struct PleNvmeStore {
    static constexpr size_t ROW_BYTES = 4 * 18; // 72 bytes

    struct CacheSlot {
        int64_t row_id = -1;
        uint8_t raw[ROW_BYTES];
    };

    int fd = -1;
    uint64_t data_off = 0;
    uint64_t total_bytes = 0;
    bool use_mmap = false;
    const uint8_t* mmap_base = nullptr;
    size_t mmap_len = 0;

    int64_t mult[3]{};
    int64_t offs[16]{};
    int64_t vsz[16]{};
    int64_t prev_toks[2] = {q4iq::PLE_EOS_ID, q4iq::PLE_EOS_ID};

    std::vector<CacheSlot> cache;
    size_t cache_mask = 0;

    std::atomic<uint64_t> stat_hits{0};
    std::atomic<uint64_t> stat_misses{0};
    std::atomic<uint64_t> stat_ssd_bytes{0};

    void init(const std::string& gguf_path,
              const int64_t* m3, const int64_t* o16, const int64_t* v16,
              bool ram_resident, size_t cache_mb) {
        std::memcpy(mult, m3, sizeof(mult));
        std::memcpy(offs, o16, sizeof(offs));
        std::memcpy(vsz, v16, sizeof(vsz));
        data_off = find_gguf_first_tensor_offset(gguf_path, total_bytes);
        use_mmap = ram_resident;

        if (use_mmap) {
            fd = ::open(gguf_path.c_str(), O_RDONLY);
            if (fd < 0) { std::fprintf(stderr, "Cannot open PLE %s\n", gguf_path.c_str()); std::exit(1); }
            struct stat st{};
            ::fstat(fd, &st);
            mmap_len = (size_t)st.st_size;
            void* p = ::mmap(nullptr, mmap_len, PROT_READ, MAP_PRIVATE, fd, 0);
            if (p == MAP_FAILED) { std::fprintf(stderr, "PLE mmap failed\n"); std::exit(1); }
            ::madvise(p, mmap_len, MADV_WILLNEED);
            mmap_base = reinterpret_cast<const uint8_t*>(p) + data_off;
        } else {
            fd = open_nvme_nocache(gguf_path, true);
            size_t slots = 1;
            size_t target = (cache_mb << 20) / sizeof(CacheSlot);
            while ((slots << 1) <= target) slots <<= 1;
            if (slots < 1024) slots = 1024;
            cache.resize(slots);
            cache_mask = slots - 1;
        }
    }

    ~PleNvmeStore() {
        if (use_mmap && mmap_base) {
            ::munmap((void*)(mmap_base - data_off), mmap_len);
        }
        if (fd >= 0) ::close(fd);
    }

    void reset() {
        prev_toks[0] = q4iq::PLE_EOS_ID;
        prev_toks[1] = q4iq::PLE_EOS_ID;
    }

    void commit_tokens(const int64_t* tok_ids, int commit_n) {
        if (commit_n <= 0) return;
        if (commit_n >= 2) {
            prev_toks[0] = tok_ids[commit_n - 2];
            prev_toks[1] = tok_ids[commit_n - 1];
        } else {
            prev_toks[0] = prev_toks[1];
            prev_toks[1] = tok_ids[0];
        }
    }

    static inline void dequant_row_iq4nl_to_bf16(const uint8_t* raw72, uint16_t* dst128) {
        for (int blk = 0; blk < 4; ++blk) {
            const uint8_t* bp = raw72 + blk * 18;
            uint16_t d16;
            std::memcpy(&d16, bp, 2);
            float scale = fp16_to_f32(d16);
            const uint8_t* qs = bp + 2;
            uint16_t* out = dst128 + blk * 32;
            for (int j = 0; j < 16; ++j) {
                uint8_t b = qs[j];
                out[j]      = f32_to_bf16_rn(scale * (float)KVALUES_IQ4NL[b & 0xF]);
                out[j + 16] = f32_to_bf16_rn(scale * (float)KVALUES_IQ4NL[b >> 4]);
            }
        }
    }

    inline int64_t compute_row(const int64_t* tok_ids, int b, int h) const {
        int64_t t0 = tok_ids[b];
        int64_t t1 = (b >= 1) ? tok_ids[b - 1] : prev_toks[1];
        int64_t t2 = (b >= 2) ? tok_ids[b - 2] : ((b == 1) ? prev_toks[1] : prev_toks[0]);
        if (t1 == q4iq::PLE_EOS_ID) t2 = q4iq::PLE_EOS_ID;
        int64_t mixed = (t0 * mult[0]) ^ (t1 * mult[1]);
        if (h >= 8) mixed ^= (t2 * mult[2]);
        int64_t vs = vsz[h];
        int64_t rem = mixed % vs;
        if (rem < 0) rem += vs;
        return rem + offs[h];
    }

    // Lookup [B, 16] PLE rows and write dequantized BF16 into ple_emb_out [B, 2048]
    void lookup_batch(const int64_t* tok_ids, int B, uint16_t* ple_emb_out) {
        if (use_mmap) {
            for (int b = 0; b < B; ++b) {
                for (int h = 0; h < 16; ++h) {
                    int64_t row = compute_row(tok_ids, b, h);
                    dequant_row_iq4nl_to_bf16(mmap_base + (size_t)row * ROW_BYTES,
                                              ple_emb_out + (size_t)b * 2048 + h * 128);
                }
            }
            return;
        }

        const int total = B * 16;
        struct MissItem { int idx; int64_t row; size_t slot; };
        std::vector<MissItem> misses;
        misses.reserve(total);

        for (int idx = 0; idx < total; ++idx) {
            int b = idx >> 4;
            int h = idx & 15;
            int64_t row = compute_row(tok_ids, b, h);
            size_t slot = ((uint64_t)row * 0x9E3779B97F4A7C15ULL >> 24) & cache_mask;
            if (cache[slot].row_id == row) {
                stat_hits.fetch_add(1, std::memory_order_relaxed);
                dequant_row_iq4nl_to_bf16(cache[slot].raw, ple_emb_out + (size_t)b * 2048 + h * 128);
            } else {
                misses.push_back({idx, row, slot});
            }
        }

        if (!misses.empty()) {
            const size_t nm = misses.size();
            stat_misses.fetch_add(nm, std::memory_order_relaxed);
            if(B>=64 && nm>=64){
                // Map each miss to its first occurrence, then issue one direct
                // read per distinct row. Keep logical hit/miss counts unchanged.
                std::unordered_map<int64_t,size_t> first;
                first.reserve(nm);
                std::vector<size_t> source(nm), unique;
                unique.reserve(nm);
                for(size_t i=0;i<nm;i++){
                    auto pos=first.emplace(misses[i].row,i);
                    source[i]=pos.first->second;
                    if(pos.second)unique.push_back(i);
                }
                stat_ssd_bytes.fetch_add(unique.size()*ROW_BYTES,std::memory_order_relaxed);
                std::vector<uint8_t> tmp(nm*ROW_BYTES);
                auto raw=tmp.data();
                auto entries=misses.data();
                auto order=unique.data();
                int file=fd;
                uint64_t start=data_off;
                const size_t readers=std::min<size_t>(32,unique.size());
                std::atomic<size_t> next{0};
                auto work=[&](){
                    while(true){
                        size_t u=next.fetch_add(1,std::memory_order_relaxed);
                        if(u>=unique.size())break;
                    size_t i=order[u];
                    pread_exact(file,raw+i*ROW_BYTES,ROW_BYTES,start+uint64_t(entries[i].row)*ROW_BYTES);
                    dequant_row_iq4nl_to_bf16(raw+i*ROW_BYTES,ple_emb_out+size_t(entries[i].idx)*128);
                    }
                };
                std::vector<std::thread> pool;
                pool.reserve(readers);
                try {
                    for(size_t t=1;t<readers;t++)pool.emplace_back(work);
                } catch(const std::system_error&) {
                    // The caller drains any remaining work with the available readers.
                }
                work();
                for(auto &t:pool)t.join();

                for(size_t i=0;i<nm;i++){
                    size_t src=source[i];
                    if(src!=i)std::memcpy(ple_emb_out+size_t(entries[i].idx)*128,
                                          ple_emb_out+size_t(entries[src].idx)*128,128*sizeof(uint16_t));
                    auto &dst=cache[entries[i].slot];
                    dst.row_id=entries[i].row;
                    std::memcpy(dst.raw,raw+src*ROW_BYTES,ROW_BYTES);
                }
                return;
            }
            stat_ssd_bytes.fetch_add(nm * ROW_BYTES, std::memory_order_relaxed);
            std::vector<uint8_t> tmp(nm * ROW_BYTES);

            if (nm >= 4) {
                uint8_t* tmp_ptr = tmp.data();
                const MissItem* miss_ptr = misses.data();
                int fd_cap = fd;
                uint64_t off_cap = data_off;
                dispatch_apply(nm, dispatch_get_global_queue(QOS_CLASS_USER_INTERACTIVE, 0), ^(size_t i) {
                    pread_exact(fd_cap, tmp_ptr + i * ROW_BYTES, ROW_BYTES,
                                off_cap + (uint64_t)miss_ptr[i].row * ROW_BYTES);
                    int b = miss_ptr[i].idx >> 4;
                    int h = miss_ptr[i].idx & 15;
                    dequant_row_iq4nl_to_bf16(tmp_ptr + i * ROW_BYTES,
                                              ple_emb_out + (size_t)b * 2048 + h * 128);
                });
            } else {
                for (size_t i = 0; i < nm; ++i) {
                    pread_exact(fd, tmp.data() + i * ROW_BYTES, ROW_BYTES,
                                data_off + (uint64_t)misses[i].row * ROW_BYTES);
                    int b = misses[i].idx >> 4;
                    int h = misses[i].idx & 15;
                    dequant_row_iq4nl_to_bf16(tmp.data() + i * ROW_BYTES,
                                              ple_emb_out + (size_t)b * 2048 + h * 128);
                }
            }
            for (size_t i = 0; i < nm; ++i) {
                cache[misses[i].slot].row_id = misses[i].row;
                std::memcpy(cache[misses[i].slot].raw, tmp.data() + i * ROW_BYTES, ROW_BYTES);
            }
        }
    }
};

// ============================================================================
// 2. Embed Tokens NVMe Store (0.95 GiB -> 16 MiB RAM cache + 4 KB pread!)
// ============================================================================
struct EmbedNvmeStore {
    static constexpr size_t ROW_BYTES = q4iq::HIDDEN_SIZE * 2; // 4096 bytes

    struct CacheSlot {
        int64_t tok_id = -1;
        uint16_t data[q4iq::HIDDEN_SIZE];
    };

    int fd = -1;
    uint64_t file_off = 0;
    bool ram_resident = false;
    std::vector<uint16_t> ram_table;
    std::vector<CacheSlot> cache;
    size_t cache_mask = 0;

    std::atomic<uint64_t> stat_ssd_bytes{0};

    void init(const std::string& model_path, uint64_t off, size_t nbytes, bool resident, size_t cache_slots = 4096) {
        file_off = off;
        ram_resident = resident;
        if (resident) {
            fd = ::open(model_path.c_str(), O_RDONLY);
            ram_table.resize(nbytes / 2);
            pread_exact(fd, ram_table.data(), nbytes, off);
            ::close(fd);
            fd = -1;
        } else {
            fd = open_nvme_nocache(model_path, true);
            size_t s = 1;
            while ((s << 1) <= cache_slots) s <<= 1;
            cache.resize(s);
            cache_mask = s - 1;
        }
    }

    ~EmbedNvmeStore() { if (fd >= 0) ::close(fd); }

    void lookup_batch(const int64_t* tok_ids, int B, uint16_t* dst_bf16) {
        if (ram_resident) {
            for (int b = 0; b < B; ++b) {
                std::memcpy(dst_bf16 + (size_t)b * q4iq::HIDDEN_SIZE,
                            ram_table.data() + (size_t)tok_ids[b] * q4iq::HIDDEN_SIZE, ROW_BYTES);
            }
            return;
        }
        for (int b = 0; b < B; ++b) {
            int64_t tok = tok_ids[b];
            size_t slot = ((uint64_t)tok * 0x9E3779B97F4A7C15ULL >> 20) & cache_mask;
            if (cache[slot].tok_id != tok) {
                pread_exact(fd, cache[slot].data, ROW_BYTES, file_off + (uint64_t)tok * ROW_BYTES);
                cache[slot].tok_id = tok;
                stat_ssd_bytes.fetch_add(ROW_BYTES, std::memory_order_relaxed);
            }
            std::memcpy(dst_bf16 + (size_t)b * q4iq::HIDDEN_SIZE, cache[slot].data, ROW_BYTES);
        }
    }
};

// ============================================================================
// 3. DFlash2 Codebooks (pred_cb + succ_cb = 242 MiB -> 8 MiB cache on 16 GB!)
// ============================================================================
struct DFlashCodebookStore {
    static constexpr int RANK = q4iq::DF_SEL_RANK; // 256
    static constexpr size_t ROW_BYTES = RANK * 2;  // 512 bytes

    struct RowSlot {
        int64_t id = -1;
        uint16_t v[RANK];
    };

    int fd = -1;
    uint64_t pred_off = 0, succ_off = 0;
    bool ram_resident = false;
    std::vector<uint16_t> pred_ram, succ_ram;
    std::vector<RowSlot> pred_cache, succ_cache;
    size_t mask = 0;
    std::atomic<uint64_t> stat_ssd_bytes{0};

    void init(const std::string& df_path, uint64_t p_off, uint64_t s_off, size_t nbytes, bool resident) {
        pred_off = p_off;
        succ_off = s_off;
        ram_resident = resident;
        if (resident) {
            int f = ::open(df_path.c_str(), O_RDONLY);
            pred_ram.resize(nbytes / 2);
            succ_ram.resize(nbytes / 2);
            pread_exact(f, pred_ram.data(), nbytes, p_off);
            pread_exact(f, succ_ram.data(), nbytes, s_off);
            ::close(f);
        } else {
            fd = open_nvme_nocache(df_path, true);
            size_t slots = 8192; // 4 MiB each -> 8 MiB total
            pred_cache.resize(slots);
            succ_cache.resize(slots);
            mask = slots - 1;
        }
    }

    ~DFlashCodebookStore() { if (fd >= 0) ::close(fd); }

    const uint16_t* get_pred(int64_t tok) {
        if (ram_resident) return pred_ram.data() + (size_t)tok * RANK;
        size_t s = ((uint64_t)tok * 0x9E3779B97F4A7C15ULL >> 20) & mask;
        if (pred_cache[s].id != tok) {
            pread_exact(fd, pred_cache[s].v, ROW_BYTES, pred_off + (uint64_t)tok * ROW_BYTES);
            pred_cache[s].id = tok;
            stat_ssd_bytes.fetch_add(ROW_BYTES, std::memory_order_relaxed);
        }
        return pred_cache[s].v;
    }

    const uint16_t* get_succ(int64_t tok) {
        if (ram_resident) return succ_ram.data() + (size_t)tok * RANK;
        size_t s = ((uint64_t)tok * 0x9E3779B97F4A7C15ULL >> 20) & mask;
        if (succ_cache[s].id != tok) {
            pread_exact(fd, succ_cache[s].v, ROW_BYTES, succ_off + (uint64_t)tok * ROW_BYTES);
            succ_cache[s].id = tok;
            stat_ssd_bytes.fetch_add(ROW_BYTES, std::memory_order_relaxed);
        }
        return succ_cache[s].v;
    }

    // Exact greedy walk mirroring k_df_selector_greedy_iq (runs in <0.05 ms on CPU!)
    float gaps[7], probability[7];
    void run_selector_greedy(
        int64_t anchor_tok,
        const int64_t* cand_ids,   // [7, 16]
        const float* unary_logits, // [7, 16]
        const uint16_t* h_proj,    // [7, 256] BF16
        int64_t* out_block         // [8]
    ) {
        out_block[0] = anchor_tok;
        int64_t cur = anchor_tok;
        float ph[RANK];
        for (int s = 0; s < 7; ++s) {
            const uint16_t* pr = get_pred(cur);
            const uint16_t* hp = h_proj + (size_t)s * RANK;
            for (int d = 0; d < RANK; ++d) ph[d] = bf16_to_f32(pr[d]) * bf16_to_f32(hp[d]);

            int best_c = 0;
            float best_sc = -1e30f, second=-1e30f, scores[16];
            for (int c = 0; c < 16; ++c) {
                int64_t cid = cand_ids[s * 16 + c];
                const uint16_t* sc = get_succ(cid);
                float dot = 0.0f;
                for (int d = 0; d < RANK; ++d) dot += ph[d] * bf16_to_f32(sc[d]);
                float score = unary_logits[s * 16 + c] + dot;
                scores[c]=score;
                if (score > best_sc) { second=best_sc; best_sc = score; best_c = c; }
                else if (score > second)second=score;
            }
            float denom=0;
            for(float x:scores)denom+=std::exp(x-best_sc);
            probability[s]=1.0f/denom;
            gaps[s]=best_sc-second;
            cur = cand_ids[s * 16 + best_c];
            out_block[1 + s] = cur;
        }
    }
};

// ============================================================================
// 4. Cold MoE Expert Dynamic LRU Cache in Shared MTLBuffer (16 GB Tier)
//    Slot count >= 256 so an entire layer's worst-case prefill batch fits at once!
// ============================================================================
struct ColdExpertCache {
    int fd = -1;
    uint8_t* stage_ptr = nullptr; // MTLBuffer.contents
    size_t slot_stride = 0;       // aligned max expert blob bytes
    int n_slots = 0;

    // File offsets & blob sizes for all 40 * 256 experts
    uint64_t file_off[q4iq::NUM_LAYERS][q4iq::NUM_EXPERTS]{};
    size_t   blob_bytes[q4iq::NUM_LAYERS]{};
    bool     is_static[q4iq::NUM_LAYERS][q4iq::NUM_EXPERTS]{};

    // LRU metadata
    int      slot_of[q4iq::NUM_LAYERS * q4iq::NUM_EXPERTS];
    std::vector<int>      slot_key;   // layer*256 + exp_id, or -1
    std::vector<uint64_t> slot_lru;   // last-used tick
    uint64_t tick = 1;

    uint64_t stat_static_hits = 0;
    uint64_t stat_lru_hits    = 0;
    uint64_t stat_ssd_misses  = 0;
    uint64_t stat_ssd_bytes   = 0;

    ColdExpertCache() {
        std::fill(std::begin(slot_of), std::end(slot_of), -1);
    }

    void init(const std::string& model_path, uint8_t* stage_base, size_t stride, int slots) {
        fd = open_nvme_nocache(model_path, true);
        stage_ptr = stage_base;
        slot_stride = stride;
        n_slots = slots;
        slot_key.assign(slots, -1);
        slot_lru.assign(slots, 0);
        std::fill(std::begin(slot_of), std::end(slot_of), -1);
    }

    ~ColdExpertCache() { if (fd >= 0) ::close(fd); }

    struct ExpLoc {
        uint64_t offset;
        uint32_t slab;
        uint32_t pad;
    };

    // Ensure all unique experts in `topk_ids[0..n_ids-1]` for `layer` are resident!
    // Static hot experts are untouched; cold experts are placed in `exp_stage` (slab=3)
    // and their ExpLoc entries in `layer_locs[256]` are updated in-place.
    void ensure_layer(int layer, const int* topk_ids, int n_ids, ExpLoc* layer_locs) {
        if (n_slots <= 0) return;
        uint8_t seen[q4iq::NUM_EXPERTS] = {};
        int cold_list[q4iq::NUM_EXPERTS];
        int n_cold = 0;

        for (int i = 0; i < n_ids; ++i) {
            int e = topk_ids[i];
            if (e < 0 || e >= q4iq::NUM_EXPERTS || seen[e]) continue;
            seen[e] = 1;
            if (is_static[layer][e]) {
                stat_static_hits++;
            } else {
                cold_list[n_cold++] = e;
            }
        }
        if (n_cold == 0) return;

        uint64_t pin_tick = ++tick;
        struct FetchJob { int exp_id; int slot; };
        FetchJob jobs[q4iq::NUM_EXPERTS];
        int n_jobs = 0;

        // Pass 1: hit existing LRU slots and pin them
        for (int i = 0; i < n_cold; ++i) {
            int e = cold_list[i];
            int key = layer * q4iq::NUM_EXPERTS + e;
            int s = slot_of[key];
            if (s >= 0) {
                slot_lru[s] = pin_tick;
                layer_locs[e].slab = 3;
                layer_locs[e].offset = (uint64_t)s * slot_stride;
                stat_lru_hits++;
            } else {
                jobs[n_jobs++] = {e, -1};
            }
        }
        if (n_jobs == 0) return;

        // Pass 2: assign free or LRU victim slots (never evicting pin_tick!)
        for (int j = 0; j < n_jobs; ++j) {
            int best_s = -1;
            uint64_t best_t = UINT64_MAX;
            for (int s = 0; s < n_slots; ++s) {
                if (slot_key[s] < 0) { best_s = s; break; }
                if (slot_lru[s] < pin_tick && slot_lru[s] < best_t) {
                    best_t = slot_lru[s];
                    best_s = s;
                }
            }
            if (best_s < 0) {
                std::fprintf(stderr, "[ColdExpertCache] Out of slots (n_slots=%d < n_cold=%d)\n", n_slots, n_cold);
                std::exit(1);
            }
            int old_key = slot_key[best_s];
            if (old_key >= 0) slot_of[old_key] = -1;
            int e = jobs[j].exp_id;
            int new_key = layer * q4iq::NUM_EXPERTS + e;
            slot_key[best_s] = new_key;
            slot_lru[best_s] = pin_tick;
            slot_of[new_key] = best_s;
            jobs[j].slot = best_s;
            layer_locs[e].slab = 3;
            layer_locs[e].offset = (uint64_t)best_s * slot_stride;
        }

        // Pass 3: parallel NVMe pread directly into MTLBuffer staging slots!
        size_t bsz = blob_bytes[layer];
        stat_ssd_misses += (uint64_t)n_jobs;
        stat_ssd_bytes  += (uint64_t)n_jobs * bsz;
        if (n_jobs >= 2) {
            const FetchJob* jobs_ptr = jobs;
            int fd_cap = fd;
            uint8_t* sp_cap = stage_ptr;
            size_t stride_cap = slot_stride;
            const uint64_t* foff_layer = file_off[layer];
            dispatch_apply((size_t)n_jobs, dispatch_get_global_queue(QOS_CLASS_USER_INTERACTIVE, 0), ^(size_t j) {
                int e = jobs_ptr[j].exp_id;
                int s = jobs_ptr[j].slot;
                pread_exact(fd_cap, sp_cap + (size_t)s * stride_cap, bsz, foff_layer[e]);
            });
        } else {
            int e = jobs[0].exp_id;
            int s = jobs[0].slot;
            pread_exact(fd, stage_ptr + (size_t)s * slot_stride, bsz, file_off[layer][e]);
        }
    }
};

} // namespace q4metal

#include "sam_lookup.hpp"
#include "greedy.hpp"

using namespace q4iq;
using namespace q4metal;

static inline size_t align256(size_t x) { return (x + 255ULL) & ~255ULL; }

static inline double now_sec() {
    using clk = std::chrono::steady_clock;
    return std::chrono::duration<double>(clk::now().time_since_epoch()).count();
}

static inline const char* gtype_suffix(uint32_t gtype) {
    switch (gtype) {
        case GGML_TYPE_Q8_0:    return "q8_0";
        case GGML_TYPE_Q4_0:    return "q4_0";
        case GGML_TYPE_IQ4_NL:  return "iq4_nl";
        case GGML_TYPE_IQ4_XS:  return "iq4_xs";
        case GGML_TYPE_Q4_K:    return "q4_k";
        case GGML_TYPE_Q5_K:    return "q5_k";
        case GGML_TYPE_Q6_K:    return "q6_k";
        case GGML_TYPE_IQ3_S:   return "iq3_s";
        case GGML_TYPE_IQ3_XXS: return "iq3_xxs";
        case GGML_TYPE_IQ2_S:   return "iq2_s";
        case GGML_TYPE_IQ2_XS:  return "iq2_xs";
        case GGML_TYPE_IQ2_XXS: return "iq2_xxs";
        case GGML_TYPE_IQ1_M:   return "iq1_m";
        case GGML_TYPE_BF16:    return "bf16";
        case GGML_TYPE_F32:     return "f32";
        default:                return nullptr;
    }
}

// ============================================================================
// .q4iq Flat Binary Reader (mirrors csrc/engine_iq.cu)
// ============================================================================


static void pack_plane(uint8_t *dst,const uint8_t *src,int kind,int rows,int K) {
    const int block=kind==17?74:kind==22?82:kind==18?98:kind==21?110:0;
    if(!block)std::abort();
    for(int r=0;r<rows;r++)for(int j=0;j<K/256;j++){
        auto p=src+(r*(K/256)+j)*block;
        auto t=dst+((r/32)*(K/256)+j)*32*block;
        int y=r%32;
        memcpy(t+2048+2*y,p,2);
        for(int s=0;s<8;s++){
            int i=32*s+y;
            if(kind==22){
                memcpy(t+i*8,p+2+4*s,4);
                memcpy(t+i*8+4,p+34+4*s,4);
            }else memcpy(t+i*8,p+2+8*s,8);
            if(kind==18)memcpy(t+2112+4*i,p+66+4*s,4);
            else {
                t[2112+i]=p[66+s];
                if(kind==22)t[2368+i]=p[74+s];
                if(kind==21){
                    memcpy(t+2368+4*i,p+74+4*s,4);
                    if(!(s&1))t[3392+i/64*32+y]=p[106+s/2];
                }
            }
        }
    }
}
struct Q4IQFile {
    std::string path;
    FILE* fp = nullptr;
    Q4IQHeader hdr{};
    std::unordered_map<std::string, Q4IQTensorEntry> map;

    void open(const std::string& p) {
        path = p;
        fp = std::fopen(p.c_str(), "rb");
        if (!fp) { std::fprintf(stderr, "Cannot open %s\n", p.c_str()); std::exit(1); }
        if (std::fread(&hdr, sizeof(hdr), 1, fp) != 1 || hdr.magic != Q4IQ_MAGIC) {
            std::fprintf(stderr, "Invalid .q4iq header in %s\n", p.c_str()); std::exit(1);
        }
        std::vector<Q4IQTensorEntry> ents(hdr.n_tensors);
        if (std::fread(ents.data(), sizeof(Q4IQTensorEntry), hdr.n_tensors, fp) != hdr.n_tensors) {
            std::fprintf(stderr, "Truncated .q4iq table in %s\n", p.c_str()); std::exit(1);
        }
        for (const auto& e : ents) map[std::string(e.name)] = e;
    }

    const Q4IQTensorEntry& entry(const std::string& name) const {
        auto it = map.find(name);
        if (it == map.end()) {
            std::fprintf(stderr, "Missing tensor '%s' in %s\n", name.c_str(), path.c_str());
            std::exit(1);
        }
        return it->second;
    }

    bool has(const std::string& name) const { return map.find(name) != map.end(); }

    void read_slice(uint64_t file_off, void* dst, size_t nbytes) {
        fseeko(fp, (off_t)file_off, SEEK_SET);
        size_t done = 0;
        uint8_t* p = reinterpret_cast<uint8_t*>(dst);
        while (done < nbytes) {
            size_t chunk = std::min<size_t>(nbytes - done, 64ULL << 20);
            size_t got = std::fread(p + done, 1, chunk, fp);
            if (got == 0) { std::fprintf(stderr, "Short read in %s\n", path.c_str()); std::exit(1); }
            done += got;
        }
    }

    void read_tensor_host(const std::string& name, void* dst) {
        const auto& e = entry(name);
        read_slice(e.offset, dst, e.nbytes);
    }

    void close() { if (fp) { std::fclose(fp); fp = nullptr; } }
};

// Metal buffer slice descriptor
struct MSlice {
    id<MTLBuffer> buf = nil;
    size_t offset     = 0;
    uint32_t gtype    = 0;
    int N             = 0;
    int K             = 0;
    size_t row_bytes  = 0;
    size_t nbytes     = 0;

    MSlice slice_rows(int row0, int new_N) const {
        MSlice m = *this;
        m.N = new_N;
        m.offset += (size_t)row0 * row_bytes;
        m.nbytes = (size_t)new_N * row_bytes;
        return m;
    }
};

struct LayerWeightsMetal {
    MSlice ahc_norm, mhc_norm;
    MSlice ahc_down_inj, ahc_up, mhc_down_inj, mhc_up;

    // GDN (l % 4 != 3)
    MSlice gdn_qkvz, gdn_ba, gdn_out;
    MSlice gdn_conv, gdn_neg_A, gdn_dt_bias, gdn_norm;

    // QSA (l % 4 == 3)
    MSlice attn_q, attn_k, attn_v, attn_o, attn_idx_qk;
    MSlice attn_q_norm, attn_k_norm, attn_idx_qn, attn_idx_kn;

    // MoE Router + Shared Expert
    MSlice moe_router, moe_sh_g, moe_sh_u, moe_sh_d, moe_sh_gate;

    // MoE Routed Experts
    uint32_t up_type = 0, gu_type = 0, dn_type = 0;
    uint32_t gu_row_bytes = 0, dn_row_bytes = 0, up_off = 0, dn_off = 0, blob_bytes = 0;
    bool all_static = false;
    id<MTLBuffer> exp_locs = nil; // [256] ColdExpertCache::ExpLoc (shared!)
};

struct DFlashLayerMetal {
    MSlice in_norm, post_norm, q_norm, k_norm;
    MSlice aconv_base, aconv_proj, mconv_base, mconv_proj;
    MSlice qkv, o, gu, dn;
};

// Shader parameter structs matching kernels_iq.metal layout byte-for-byte
struct MmvParams       { int N; int K; uint32_t row_bytes; int B; };
struct HcCombineParams { int is_moe; int has_cvec; float cvec_scale; int has_next_norm; };
struct PleConvParams   { int B; int commit_n; int write_hyper; };
struct GdnConvParams   { int B; int commit_n; int save_preconv; };
struct GdnRecParams    { int B; int write_state; int write_out; };
struct QsaStoreParams  { int base_pos; int kv_mode; int save_idx_raw; int cache_only; };
struct IdxTailParams   { int raw_stride; int raw_off; int base_pos; int commit_n; };
struct IdxScoreParams  { int base_pos; int scores_stride; int n_groups; };
struct QsaAttnParams   { int base_pos; int n_splits; int use_sparse; int kv_mode; };
struct MoeParams       { uint32_t gu_row_bytes; uint32_t dn_row_bytes; uint32_t up_off; uint32_t dn_off; };
struct LmHeadParams    { uint32_t row_bytes; int active_B; int vocab_limit; int n_parts; };

static constexpr int LM_PARTS       = 512;
static constexpr int DF_TOPK_BLOCKS = 512;

// ============================================================================
// Main Qwen4 Metal 3.1 Engine
// ============================================================================

struct LocalWords{
    std::unordered_map<int,std::string> word;
    std::unordered_map<std::string,int> id;
    std::unordered_map<uint64_t,std::pair<int,int>> pairs;
    static uint64_t key(int a,int b){return (uint64_t(a)<<32)|uint32_t(b);}
    static bool letter(char c){return (c>='a'&&c<='z')||(c>='A'&&c<='Z');}
    LocalWords(){
        const char* text=
#include "words.inc"
;
        std::istringstream input(text);
        std::string line;
        while(std::getline(input,line)&&line!="-"){
            auto pos=line.find(' ');
            int n=std::stoi(line.substr(0,pos));
            std::string value=line.substr(pos+1);
            word.emplace(n,value);
            id.emplace(value,n);
        }
        int a,b,r,n;
        while(input>>a>>b>>r>>n)pairs.emplace(key(a,b),std::make_pair(r,n));
    }
    std::vector<int64_t> encode(const std::string& value)const{
        auto hit=id.find(value);
        if(hit!=id.end())return {hit->second};
        std::vector<int64_t> result;
        for(char ch:value)result.push_back(id.at(std::string(1,ch)));
        for(;;){
            size_t pos=0;
            int rank=INT_MAX,next=0;
            for(size_t i=1;i<result.size();++i){
                auto m=pairs.find(key(result[i-1],result[i]));
                if(m!=pairs.end()&&m->second.first<rank){
                    rank=m->second.first; next=m->second.second; pos=i;
                }
            }
            if(!pos)return result;
            result[pos-1]=next;
            result.erase(result.begin()+pos);
        }
    }
    void expand(const std::vector<int64_t>& prompt,int64_t old,
                std::unordered_map<int64_t,std::vector<int64_t>>& rules)const{
        auto replacement=rules.at(old);
        if(replacement.empty()||!word.count(old)||!word.count(replacement.front()))return;
        auto src=word.at(old), dst=word.at(replacement.front());
        if(!letter(src.back())||!letter(dst.back()))return;
        int skip=!letter(src[0]);
        if(skip!=int(!letter(dst[0]))||(skip&&src[0]!=dst[0]))return;
        src.erase(0,skip);dst.erase(0,skip);
        if(src.size()<2||src==dst)return;
        for(auto t:prompt){
            if(rules.count(t)||!word.count(t))continue;
            const auto& text=word.at(t);
            const int leading=!letter(text[0]);
            if(text.substr(leading)!=src)continue;
            auto proposed=encode(text.substr(0,leading)+dst);
            proposed.insert(proposed.end(),replacement.begin()+1,replacement.end());
            rules.emplace(t,std::move(proposed));
        }
    }
};
static const LocalWords local_words;
#include "hermes.hpp"
struct Qwen4MetalEngine {
    Hermes adapter;

    void attention_projection(id<MTLComputeCommandEncoder> enc, int l, Hermes::Projection p,
                              const MSlice& w, id<MTLBuffer> x, id<MTLBuffer> y, int rows) {
        if (!adapter.base) {
            encode_matmul(enc, w, x, 0, y, 0, rows, false);
            return;
        }
        if (l < 3 || l > 39 || l % 4 != 3 || rows < 1 || rows > Hermes::maxRows)
            Hermes::fail("Bad attention dimensions");
        const auto &pair = adapter.weights[4*(l/4)+p];
        if (w.K != pair.in || w.N != pair.out) Hermes::fail("Unexpected base dimensions");
        encode_matmul(enc, w, x, 0, adapter.base, 0, rows, true);
        adapter.add(enc, l, p, rows, x, y);
    }
    id<MTLDevice> device = nil;
    id<MTLCommandQueue> queue = nil;
    id<MTLLibrary> library = nil;
    id<MTLBinaryArchive> bin_archive = nil;
    std::string bin_archive_path;
    bool bin_archive_dirty = false;
    std::unordered_map<std::string, id<MTLComputePipelineState>> psos;

    uint64_t hw_mem_bytes = 0;
    uint64_t rec_ws_bytes = 0;
    uint64_t max_buf_bytes = 0;
    uint64_t total_wired_bytes = 0;

    int max_seq = 16384;
    int max_groups = 4096;
    int kv_mode = 1; // 0=BF16, 1=INT8, 2=INT4
    int pf_chunk = 64;
    int max_verify_T = 16;
    std::vector<int64_t> proposal;
    int proposal_width = 0;
    bool diagnostic = false;
    int df_vocab_limit = VOCAB_SIZE;
    int cold_lru_slots_opt = 0; // 0 = auto
    bool has_dflash = false;
    bool has_cvec = false;
    bool need_cold_stream = false;
    static constexpr int staged_layers=24, disk_count=56;
    static_assert(staged_layers<=NUM_LAYERS);
    id<MTLBuffer> odd_stage=nil;
    id<MTLBuffer> stage_at(int l) const {
        return ((l&1) && odd_stage) ? odd_stage : exp_stage;
    }
    uint64_t layer_file[NUM_LAYERS]={};
    int bulk_calls=0;
    double read_seconds=0;
    double previous_gpu_end=0, gpu_overlap=0;
    void read_layer(int l){
        const size_t bytes=size_t(layers[l].blob_bytes)*disk_count;
        id<MTLBuffer> buf=stage_at(l);
        if(bytes>buf.length)std::abort();
        double t=now_sec();
        pread_exact(fileno(staging_file),reinterpret_cast<uint8_t*>(buf.contents),bytes,layer_file[l]);
        read_seconds+=now_sec()-t;
        ++bulk_calls;
        disk_reads+=disk_count;
        disk_bytes+=bytes;
    }
    FILE *staging_file=nullptr;
    uint64_t disk_off[NUM_LAYERS][NUM_EXPERTS]={};
    uint64_t disk_bytes=0, disk_reads=0;
    void fetch_experts(int l,const int* ids,int count){
        bool seen[NUM_EXPERTS]={};
        auto locs=reinterpret_cast<ColdExpertCache::ExpLoc*>(layers[l].exp_locs.contents);
        const size_t bytes=layers[l].blob_bytes;
        for(int i=0;i<count;++i){
            int e=ids[i];
            if(e<0 || e>=NUM_EXPERTS)std::abort();
            if(seen[e] || locs[e].slab!=3)continue;
            seen[e]=true;
            auto off=locs[e].offset;
            if(off+bytes>stage_at(l).length)std::abort();
            pread_exact(fileno(staging_file),reinterpret_cast<uint8_t*>(stage_at(l).contents)+off,bytes,disk_off[l][e]);
            disk_reads++;disk_bytes+=bytes;
        }
    }
    float cvec_scale_mult = 1.0f;

    // Weight slabs
    id<MTLBuffer> dense_slab = nil;
    id<MTLBuffer> df_slab = nil;
    id<MTLBuffer> exp_slabs[3] = {nil, nil, nil};
    id<MTLBuffer> exp_stage = nil; // dynamic LRU staging buffer for cold experts (16 GB tier)
    id<MTLBuffer> dummy_buf = nil; // 256-byte dummy buffer for unused bindings

    // NVMe Stores
    PleNvmeStore ple_store;
    EmbedNvmeStore embed_store;
    DFlashCodebookStore df_cb_store;
    ColdExpertCache cold_cache;

    // Global model slices
    MSlice w_lm_head, w_out_hc_down, w_out_hc_up, w_out_hc_norm;
    MSlice w_ple_key, w_ple_val, w_ple_nk, w_ple_nq, w_ple_nc, w_ple_conv;
    LayerWeightsMetal layers[NUM_LAYERS];

    // Control vector
    id<MTLBuffer> cvec_dirs = nil;
    float h_cvec_scales[NUM_LAYERS]{};

    // DFlash2 weights
    MSlice df_fc, df_hnorm, df_norm, df_sel_hproj;
    DFlashLayerMetal df_layers[DF_NUM_LAYERS];

    // RoPE precomputed FP64 tables
    id<MTLBuffer> rope_cos_qsa = nil;
    id<MTLBuffer> rope_sin_qsa = nil;
    id<MTLBuffer> rope_inv_df  = nil;

    // Persistent states
    id<MTLBuffer> b_ple_conv_state = nil;
    id<MTLBuffer> b_gdn_state[30]{};
    id<MTLBuffer> b_gdn_conv_state[30]{};
    id<MTLBuffer> b_gdn_preconv[30]{};
    id<MTLBuffer> b_gdn_ba_save[30]{};
    id<MTLBuffer> b_gdn_qkvz_save[30]{};

    id<MTLBuffer> b_k_cache[NUM_QSA_LAYERS]{};
    id<MTLBuffer> b_v_cache[NUM_QSA_LAYERS]{};
    id<MTLBuffer> b_k_scales[NUM_QSA_LAYERS]{};
    id<MTLBuffer> b_v_scales[NUM_QSA_LAYERS]{};
    id<MTLBuffer> b_idx_k_grp[NUM_QSA_LAYERS]{};
    id<MTLBuffer> b_idx_k_sc[NUM_QSA_LAYERS]{};
    id<MTLBuffer> b_idx_tail[NUM_QSA_LAYERS]{};
    id<MTLBuffer> b_idx_raw_save[NUM_QSA_LAYERS]{};

    id<MTLBuffer> b_df_k_cache[DF_NUM_LAYERS]{};
    id<MTLBuffer> b_df_v_cache[DF_NUM_LAYERS]{};

    // Scratch activations
    id<MTLBuffer> b_emb_in = nil, b_hyper = nil, b_normed = nil;
    id<MTLBuffer> b_hc_down_inj_f32 = nil, b_hc_down = nil, b_hc_up = nil, b_converted = nil, b_mixed = nil, b_inj_w = nil;
    id<MTLBuffer> b_ple_emb = nil, b_ple_k = nil, b_ple_kn = nil, b_ple_qn = nil;
    id<MTLBuffer> b_ple_v = nil, b_ple_gv = nil, b_ple_gvn = nil;
    id<MTLBuffer> b_gdn_qkvz = nil, b_gdn_ba_f32 = nil, b_gdn_core = nil, b_block_out = nil;

    id<MTLBuffer> b_q_raw = nil, b_k_raw = nil, b_v_raw = nil, b_idx_qk = nil;
    id<MTLBuffer> b_q_rot = nil, b_q_gate = nil, b_attn_out = nil;
    id<MTLBuffer> b_idx_q_s8 = nil, b_idx_q_sc = nil;
    id<MTLBuffer> b_qsa_scores = nil, b_qsa_topk = nil;
    id<MTLBuffer> b_part_O = nil, b_part_m = nil, b_part_l = nil;

    id<MTLBuffer> b_router_logits = nil, b_topk_ids = nil, b_topk_w = nil;
    id<MTLBuffer> b_exp_off = nil, b_act_exp = nil, b_n_act = nil;
    id<MTLBuffer> b_sorted_tok = nil, b_sorted_slot = nil;
    id<MTLBuffer> tile_buf = nil, b_moe_inter = nil, b_moe_part8 = nil;
    id<MTLBuffer> b_sh_g = nil, b_sh_u = nil, b_sh_act = nil, b_sh_out = nil, b_sh_gate_f32 = nil;

    id<MTLBuffer> b_lm_part_v = nil, b_lm_part_i = nil, b_out_ids = nil;
    id<MTLBuffer> b_exp_hist = nil;

    // DFlash2 scratch
    id<MTLBuffer> b_df_taps = nil, b_df_ctx_h = nil, b_df_ctx_kv = nil;
    id<MTLBuffer> b_df_x = nil, b_df_xn = nil, b_df_c1 = nil, b_df_coeffs = nil;
    id<MTLBuffer> b_df_qkv = nil, b_df_attn = nil, b_df_o = nil, b_df_gu = nil, b_df_act = nil, b_df_dn = nil;
    id<MTLBuffer> b_df_hproj = nil;
    id<MTLBuffer> b_df_part_v = nil, b_df_part_i = nil, b_df_top16_v = nil, b_df_top16_i = nil;

    int cur_pos = 0;
    int df_ctx_len = 0;
    int static_experts = 0;
    int total_experts = NUM_LAYERS * NUM_EXPERTS;
    double accum_gpu_sec = 0.0;
    uint64_t accum_gpu_cbs = 0;

    id<MTLBuffer> alloc_shared(size_t bytes) {
        size_t sz = std::max<size_t>(bytes, 256ULL);
        id<MTLBuffer> b = [device newBufferWithLength:sz options:MTLResourceStorageModeShared];
        if (!b) {
            std::fprintf(stderr, "[Metal] Failed to allocate %.2f MiB shared buffer!\n", sz / 1048576.0);
            std::exit(1);
        }
        total_wired_bytes += sz;
        return b;
    }

    id<MTLComputePipelineState> pso(const std::string& name) {
        auto it = psos.find(name);
        if (it != psos.end()) return it->second;
        NSString* ns = [NSString stringWithUTF8String:name.c_str()];
        id<MTLFunction> fn = [library newFunctionWithName:ns];
        if (!fn) {
            std::fprintf(stderr, "[Metal] Missing shader function '%s'\n", name.c_str());
            std::exit(1);
        }
        NSError* err = nil;
        MTLComputePipelineDescriptor* desc = [[MTLComputePipelineDescriptor alloc] init];
        desc.computeFunction = fn;
        id<MTLComputePipelineState> st = nil;
        if (bin_archive) {
            desc.binaryArchives = @[bin_archive];
            // Fast path: load directly from pre-compiled binary archive without recompiling!
            NSError* miss_err = nil;
            st = [device newComputePipelineStateWithDescriptor:desc
                                                       options:MTLPipelineOptionFailOnBinaryArchiveMiss
                                                    reflection:nil
                                                         error:&miss_err];
        }
        if (!st) {
            st = [device newComputePipelineStateWithDescriptor:desc
                                                       options:MTLPipelineOptionNone
                                                    reflection:nil
                                                         error:&err];
            if (!st) {
                std::fprintf(stderr, "[Metal] PSO error for '%s': %s\n", name.c_str(), err.localizedDescription.UTF8String);
                std::exit(1);
            }
            if (bin_archive) {
                NSError* aerr = nil;
                if ([bin_archive addComputePipelineFunctionsWithDescriptor:desc error:&aerr]) {
                    bin_archive_dirty = true;
                }
            }
        }
        psos[name] = st;
        return st;
    }

    void flush_binary_archive() {
        if (bin_archive && bin_archive_dirty && !bin_archive_path.empty()) {
            NSError* err = nil;
            NSURL* url = [NSURL fileURLWithPath:[NSString stringWithUTF8String:bin_archive_path.c_str()]];
            [bin_archive serializeToURL:url error:&err];
            bin_archive_dirty = false;
        }
    }

    id<MTLBuffer> spare_embed=nil, spare_ple=nil;
    const int64_t* upcoming=nullptr;
    int upcoming_n=0;
    bool prepared_input=false;
    void prepare_upcoming() {
        // Only the prefill loop sets upcoming. The CPU has already committed
        // the current tokens to the PLE history. Do not advance it here.
        if(upcoming){
            embed_store.lookup_batch(upcoming,upcoming_n,reinterpret_cast<uint16_t*>(spare_embed.contents));
            ple_store.lookup_batch(upcoming,upcoming_n,reinterpret_cast<uint16_t*>(spare_ple.contents));
            upcoming=nullptr;
        }
    }
    void finish_command(id<MTLCommandBuffer> cb) {
        [cb waitUntilCompleted];
        if (cb.status == MTLCommandBufferStatusError) {
            std::fprintf(stderr, "[Metal] CommandBuffer error: %s\n",
                         cb.error ? cb.error.localizedDescription.UTF8String : "unknown");
            std::exit(1);
        }
        double start_gpu=cb.GPUStartTime, end_gpu=cb.GPUEndTime;
        if(start_gpu>0 && end_gpu>start_gpu){
            if(previous_gpu_end>start_gpu)gpu_overlap+=std::min(end_gpu,previous_gpu_end)-start_gpu;
            previous_gpu_end=std::max(previous_gpu_end,end_gpu);
        }
        double dt=end_gpu-start_gpu;
        if (dt > 0.0 && dt < 60.0) accum_gpu_sec += dt;
        accum_gpu_cbs++;
    }
    void commit_and_wait(id<MTLCommandBuffer> cb) {
        [cb commit];
        prepare_upcoming();
        finish_command(cb);
    }

    // Universal Matrix Multiply Dispatcher (Wave 8: Wave 6 sgMMA + low-tgMem splitk for Dense/DFlash2!)
    // Guarantees 100% bit-exact 0-DIFF across B=1, B=8, B=16, B=32, B=64!

    void prepare_tiles(id<MTLComputeCommandEncoder> enc,id<MTLBuffer> src,size_t off,int k,int B) {
        [enc setComputePipelineState:pso("prepare_tiles")];
        [enc setBuffer:src offset:off atIndex:0];
        [enc setBuffer:tile_buf offset:0 atIndex:1];
        [enc setBytes:&k length:sizeof(k) atIndex:2];
        [enc setBytes:&B length:sizeof(B) atIndex:3];
        [enc dispatchThreadgroups:MTLSizeMake(k/128,B<=8?8:((B+31)/32)*32,1) threadsPerThreadgroup:MTLSizeMake(128,1,1)];
    }
    void encode_matmul(
        id<MTLComputeCommandEncoder> enc,
        const MSlice& W,
        id<MTLBuffer> X_buf, size_t X_off,
        id<MTLBuffer> Y_buf, size_t Y_off,
        int B, bool out_f32
    ) {
        if(B>256 && W.K==4096 && W.N==2048 && !out_f32 &&
           (W.gtype==13 || W.gtype==14 || W.gtype==23)){
            // Same row order and K splits. Keep the final partial tile above
            // eight rows so that every tile uses the original prefill kernel.
            int r=0;
            while(r<B){
                int n=std::min(B-r,256);
                if(B-r>256 && B-r<=264)n-=32;
                encode_matmul(enc,W,X_buf,X_off+size_t(r)*W.K*2,
                              Y_buf,Y_off+size_t(r)*W.N*2,n,false);
                r+=n;
            }
            return;
        }
        const char* suf = gtype_suffix(W.gtype);
        if (!suf) { std::fprintf(stderr, "Unsupported gtype %u\n", W.gtype); std::exit(1); }
        MmvParams p{W.N, W.K, (uint32_t)W.row_bytes, B};
        if(W.gtype==2 && W.buf==df_slab &&
           (W.K<=6144 || (W.K==10240 && W.N==2048 && W.offset==df_fc.offset))){
            if(W.K==10240){
                if(B<1 || B>pf_chunk || out_f32)std::abort();
                // Each row needs 20 KiB. Reuse the prefill tile buffer.
                constexpr int cap=128;
                if(tile_buf.length<size_t(cap)*W.K*2)std::abort();
                if(B>cap){
                    for(int t=0;t<B;t+=cap){
                        encode_matmul(enc,W,X_buf,X_off+size_t(t)*W.K*2,
                                      Y_buf,Y_off+size_t(t)*W.N*2,std::min(B-t,cap),false);
                    }
                    return;
                }
            }
            if(B<1 || B>pf_chunk || out_f32 || W.N%32 || W.K%256)std::abort();
            int rows=B<=8?8:16;
            int blocks=(B+rows-1)/rows;
            bool sk=W.N<=2048;
            [enc setComputePipelineState:pso("prepare_df4")];
            [enc setBuffer:X_buf offset:X_off atIndex:0];
            [enc setBuffer:tile_buf offset:0 atIndex:1];
            [enc setBytes:&W.K length:sizeof(int) atIndex:2];
            [enc setBytes:&B length:sizeof(B) atIndex:3];
            [enc dispatchThreadgroups:MTLSizeMake(W.K/128,blocks*rows,1) threadsPerThreadgroup:MTLSizeMake(128,1,1)];
            [enc setComputePipelineState:pso(sk?(B<=8?"dfsk8":"dfsk16"):(B<=8?"dfm8":"dfm16"))];
            [enc setBuffer:W.buf offset:W.offset atIndex:0];
            [enc setBuffer:tile_buf offset:0 atIndex:1];
            [enc setBuffer:Y_buf offset:Y_off atIndex:2];
            [enc setBytes:&p length:sizeof(p) atIndex:3];
            [enc dispatchThreadgroups:MTLSizeMake(W.N/(sk?8:32),blocks,1) threadsPerThreadgroup:MTLSizeMake(128,1,1)];
            return;
        }

        if(B>0 && B<=pf_chunk && (W.gtype==13||W.gtype==14||W.gtype==23) && !out_f32 && W.N%32==0 && W.K%256==0 && W.K<=8192) {
            int rows=B<=8?8:32, blocks=(B+rows-1)/rows;
            bool sk=W.N<=2048 && W.K>=1024;
            if(W.gtype==13)prepare_tiles(enc,X_buf,X_off,W.K,B);
            else{
                [enc setComputePipelineState:pso("prepare_df4")];
                [enc setBuffer:X_buf offset:X_off atIndex:0];
                [enc setBuffer:tile_buf offset:0 atIndex:1];
                [enc setBytes:&W.K length:sizeof(int) atIndex:2];
                [enc setBytes:&B length:sizeof(B) atIndex:3];
                [enc dispatchThreadgroups:MTLSizeMake(W.K/128,blocks*rows,1) threadsPerThreadgroup:MTLSizeMake(128,1,1)];
            }
            if(B>=64 && W.gtype==13 && !sk && W.N%128==0){
                [enc setComputePipelineState:pso("ora_wide5_Q5_K")];
                [enc setBuffer:W.buf offset:W.offset atIndex:0];
                [enc setBuffer:tile_buf offset:0 atIndex:1];
                [enc setBuffer:Y_buf offset:Y_off atIndex:2];
                [enc setBytes:&p length:sizeof(p) atIndex:3];
                [enc dispatchThreadgroups:MTLSizeMake(W.N/128,(B+31)/32,1) threadsPerThreadgroup:MTLSizeMake(128,1,1)];
                return;
            }
            auto kernel=std::string("ora")+std::to_string(W.gtype)+(B>8?"pf":"")+(sk?"sk":"");
            bool reuse_rows=B>=64 && !sk && W.gtype==23 && W.N%128==0;
            [enc setComputePipelineState:pso(reuse_rows?std::string("ora23reuse"):kernel)];
            [enc setBuffer:W.buf offset:W.offset atIndex:0];
            [enc setBuffer:tile_buf offset:0 atIndex:1];
            [enc setBuffer:Y_buf offset:Y_off atIndex:2];
            [enc setBytes:&p length:sizeof(p) atIndex:3];
            [enc dispatchThreadgroups:MTLSizeMake(W.N/(reuse_rows?128:(sk?8:32)),blocks,1) threadsPerThreadgroup:MTLSizeMake(128,1,1)];
            return;
        }
        if(B>8 && B<=pf_chunk && ((W.gtype==13 && W.N==12288 && W.K==2048) || (W.gtype==8 && W.N%32==0 && W.K%256==0 && W.K<=8192)) && !out_f32){
            prepare_tiles(enc,X_buf,X_off,W.K,B);
            [enc setComputePipelineState:pso((W.gtype==13 ? "reuse5" : (W.N<=2048 && W.K>=1024 ? "reuse8sk" : "reuse8")))];
            [enc setBuffer:W.buf offset:W.offset atIndex:0];
            [enc setBuffer:tile_buf offset:0 atIndex:1];
            [enc setBuffer:Y_buf offset:Y_off atIndex:2];
            [enc setBytes:&p length:sizeof(p) atIndex:3];
            [enc dispatchThreadgroups:MTLSizeMake((W.N<=2048 && W.K>=1024 ? W.N/8 : W.N/32),(B+31)/32,1) threadsPerThreadgroup:MTLSizeMake(128,1,1)];
        } else if(B>8 && B<=pf_chunk && W.gtype==8 && W.K==8192 && W.N==260 && out_f32){
            prepare_tiles(enc,X_buf,X_off,W.K,B);
            if(B>=64 && W.K==8192 && W.N==260){
                [enc setComputePipelineState:pso("ora_widestream_Q8_0")];
                [enc setBuffer:W.buf offset:W.offset atIndex:0];
                [enc setBuffer:tile_buf offset:0 atIndex:1];
                [enc setBuffer:Y_buf offset:Y_off atIndex:2];
                [enc setBytes:&p length:sizeof(p) atIndex:3];
                [enc dispatchThreadgroups:MTLSizeMake(9,(B+31)/32,1) threadsPerThreadgroup:MTLSizeMake(128,1,1)];
                return;
            }
            [enc setComputePipelineState:pso("reuse8stream")];
            [enc setBuffer:W.buf offset:W.offset atIndex:0];
            [enc setBuffer:tile_buf offset:0 atIndex:1];
            [enc setBuffer:Y_buf offset:Y_off atIndex:2];
            [enc setBytes:&p length:sizeof(p) atIndex:3];
            [enc dispatchThreadgroups:MTLSizeMake(33,(B+31)/32,1) threadsPerThreadgroup:MTLSizeMake(128,1,1)];
        } else if(B<=8 && ((W.gtype==13 && W.N==12288 && W.K==2048) || (W.gtype==8 && W.N%32==0 && W.K%256==0 && W.K<=8192)) && !out_f32){
            prepare_tiles(enc,X_buf,X_off,W.K,B);
            [enc setComputePipelineState:pso((W.gtype==13 ? "k_q5wide" : (W.N<=2048 && W.K>=1024 ? "k_q8wide_sk" : "k_q8wide")))];
            [enc setBuffer:W.buf offset:W.offset atIndex:0];
            [enc setBuffer:tile_buf offset:0 atIndex:1];
            [enc setBuffer:Y_buf offset:Y_off atIndex:2];
            [enc setBytes:&p length:sizeof(p) atIndex:3];
            [enc dispatchThreadgroups:MTLSizeMake((W.N<=2048 && W.K>=1024 ? W.N/8 : W.N/32),1,1) threadsPerThreadgroup:MTLSizeMake(128,1,1)];
        } else if(B<=8 && W.gtype==8 && W.K==8192 && W.N==260 && out_f32){
            prepare_tiles(enc,X_buf,X_off,W.K,B);
            [enc setComputePipelineState:pso("k_q8split")];
            [enc setBuffer:W.buf offset:W.offset atIndex:0];
            [enc setBuffer:tile_buf offset:0 atIndex:1];
            [enc setBuffer:b_hc_down offset:0 atIndex:2];
            [enc setBuffer:b_inj_w offset:0 atIndex:4];
            [enc setBytes:&p length:sizeof(p) atIndex:3];
            [enc dispatchThreadgroups:MTLSizeMake(33,1,1) threadsPerThreadgroup:MTLSizeMake(128,1,1)];
        } else if (W.N <= 2048 && W.K >= 1024) {
            if (B > 8) {
                std::string kname = std::string("sgmma_sk_pf32_") + suf + (out_f32 ? "_f32" : "_bf16");
                [enc setComputePipelineState:pso(kname)];
                [enc setBuffer:W.buf offset:W.offset atIndex:0];
                [enc setBuffer:X_buf offset:X_off atIndex:1];
                [enc setBuffer:Y_buf offset:Y_off atIndex:2];
                [enc setBytes:&p length:sizeof(p) atIndex:3];
                NSUInteger gx = (NSUInteger)((W.N + 7) / 8);
                NSUInteger gy = (NSUInteger)((B + 15) / 16);
                [enc dispatchThreadgroups:MTLSizeMake(gx, gy, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            } else {
                std::string kname = std::string("sgmma_sk_") + suf + (out_f32 ? "_f32" : "_bf16");
                [enc setComputePipelineState:pso(kname)];
                [enc setBuffer:W.buf offset:W.offset atIndex:0];
                [enc setBuffer:X_buf offset:X_off atIndex:1];
                [enc setBuffer:Y_buf offset:Y_off atIndex:2];
                [enc setBytes:&p length:sizeof(p) atIndex:3];
                NSUInteger gx = (NSUInteger)((W.N + 7) / 8);
                NSUInteger gy = (NSUInteger)((B + 7) / 8);
                [enc dispatchThreadgroups:MTLSizeMake(gx, gy, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            }
        } else if (B > 8) {
            std::string kname = std::string("sgmma_pf32_") + suf + (out_f32 ? "_f32" : "_bf16");
            [enc setComputePipelineState:pso(kname)];
            [enc setBuffer:W.buf offset:W.offset atIndex:0];
            [enc setBuffer:X_buf offset:X_off atIndex:1];
            [enc setBuffer:Y_buf offset:Y_off atIndex:2];
            [enc setBytes:&p length:sizeof(p) atIndex:3];
            NSUInteger gx = (NSUInteger)((W.N + 63) / 64);
            NSUInteger gy = (NSUInteger)((B + 15) / 16);
            [enc dispatchThreadgroups:MTLSizeMake(gx, gy, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        } else {
            std::string kname = std::string("sgmma_") + suf + "_b8_" + (out_f32 ? "f32" : "bf16");
            [enc setComputePipelineState:pso(kname)];
            [enc setBuffer:W.buf offset:W.offset atIndex:0];
            [enc setBuffer:X_buf offset:X_off atIndex:1];
            [enc setBuffer:Y_buf offset:Y_off atIndex:2];
            [enc setBytes:&p length:sizeof(p) atIndex:3];
            NSUInteger gx = (NSUInteger)((W.N + 63) / 64);
            NSUInteger gy = (NSUInteger)((B + 7) / 8);
            [enc dispatchThreadgroups:MTLSizeMake(gx, gy, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        }
    }

    void encode_copy_u32(
        id<MTLComputeCommandEncoder> enc,
        id<MTLBuffer> src, size_t src_off,
        id<MTLBuffer> dst, size_t dst_off,
        size_t nbytes
    ) {
        uint32_t cnt = (uint32_t)(nbytes / 4);
        [enc setComputePipelineState:pso("k_copy_u32")];
        [enc setBuffer:src offset:src_off atIndex:0];
        [enc setBuffer:dst offset:dst_off atIndex:1];
        [enc setBytes:&cnt length:sizeof(cnt) atIndex:2];
        [enc dispatchThreadgroups:MTLSizeMake((cnt + 255) / 256, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    }

    // ========================================================================
    // Init: Detect Apple Silicon RAM Tier, Compile Metal 3.1 Shaders, Load Weights
    // ========================================================================
    void init(
        const std::string& model_path,
        const std::string& ple_gguf_path,
        const std::string& dflash_path,
        const std::string& cvec_path,
        const std::string& exp_prof_path,
        int req_max_seq,
        int req_kv_mode,
        int reserve_mb,
        int force_budget_mb,
        float cvec_scale
    ) {
        @autoreleasepool {
            cvec_scale_mult = cvec_scale;

            size_t len = sizeof(hw_mem_bytes);
            sysctlbyname("hw.memsize", &hw_mem_bytes, &len, nullptr, 0);
            device = MTLCreateSystemDefaultDevice();
            if (!device) { std::fprintf(stderr, "No Metal GPU device found!\n"); std::exit(1); }
            queue = [device newCommandQueue];
            rec_ws_bytes  = (uint64_t)device.recommendedMaxWorkingSetSize;
            max_buf_bytes = (uint64_t)device.maxBufferLength;

            std::printf("[Metal] Device: %s | hw.memsize=%.2f GiB | recommendedMaxWorkingSetSize=%.2f GiB | maxBufferLength=%.2f GiB\n",
                        device.name.UTF8String,
                        hw_mem_bytes / 1073741824.0,
                        rec_ws_bytes / 1073741824.0,
                        max_buf_bytes / 1073741824.0);

            // Compile embedded Metal 3.1 shader library
            double ts0 = now_sec();
            NSError* err = nil;
            MTLCompileOptions* opts = [[MTLCompileOptions alloc] init];
            opts.languageVersion = MTLLanguageVersion3_1;
            NSString* src = [NSString stringWithUTF8String:QWEN4_METAL_SHADER_SRC];
            library = [device newLibraryWithSource:src options:opts error:&err];
            if (!library) {
                std::fprintf(stderr, "[Metal] Shader compile error:\n%s\n",
                             err ? err.localizedDescription.UTF8String : "unknown");
                std::exit(1);
            }
            // Load/create disk-cached MTLBinaryArchive keyed by shader hash for instant cold start!
            {
                uint64_t h = 14695981039346656037ULL;
                for (const char* p = QWEN4_METAL_SHADER_SRC; *p; ++p) {
                    h ^= (uint8_t)(*p);
                    h *= 1099511628211ULL;
                }
                const char* home = std::getenv("HOME");
                std::string cache_dir = std::string(home ? home : "/tmp") + "/.cache/qwen4_fast_metal";
                ::mkdir((std::string(home ? home : "/tmp") + "/.cache").c_str(), 0755);
                ::mkdir(cache_dir.c_str(), 0755);
                char fname[64];
                std::snprintf(fname, sizeof(fname), "/pso_%016llx.metallib_bin", (unsigned long long)h);
                bin_archive_path = cache_dir + fname;
                MTLBinaryArchiveDescriptor* adesc = [[MTLBinaryArchiveDescriptor alloc] init];
                struct stat st{};
                if (::stat(bin_archive_path.c_str(), &st) == 0 && st.st_size > 0) {
                    adesc.url = [NSURL fileURLWithPath:[NSString stringWithUTF8String:bin_archive_path.c_str()]];
                }
                NSError* aerr = nil;
                bin_archive = [device newBinaryArchiveWithDescriptor:adesc error:&aerr];
                if (!bin_archive) {
                    adesc.url = nil;
                    bin_archive = [device newBinaryArchiveWithDescriptor:adesc error:&aerr];
                }
            }
            std::printf("[Metal] Compiled Metal 3.1 shader library in %.2fs\n", now_sec() - ts0);

            dummy_buf = alloc_shared(256);
            std::memset(dummy_buf.contents, 0, 256);

            // Auto-configure RAM tier
            uint64_t eff_mem = (force_budget_mb > 0) ? ((uint64_t)force_budget_mb << 20) : hw_mem_bytes;
            bool ple_resident   = (eff_mem >= (48ULL << 30));
            bool embed_resident = (eff_mem >= (24ULL << 30));
            bool df_cb_resident = (eff_mem >= (24ULL << 30));
            size_t ple_cache_mb = (eff_mem < (20ULL << 30)) ? 48 : ((eff_mem < (30ULL << 30)) ? 256 : 1024);

            max_seq = req_max_seq;
            max_groups = (max_seq + 3) / 4;
            if (req_kv_mode >= 0) {
                kv_mode = req_kv_mode;
            } else {
                kv_mode = (eff_mem >= (30ULL << 30) && max_seq <= 65536) ? 0 : 1;
            }
            if (eff_mem >= (30ULL << 30))      { max_verify_T = 64; pf_chunk = 128; }
            else if (eff_mem >= (20ULL << 30)) { max_verify_T = 64; pf_chunk = 128; }
            else                               { max_verify_T = 64; pf_chunk = 64;  }

            max_verify_T = 128; pf_chunk = max_seq<=132096 || max_seq>200000 ? 2048 : 256;
            embed_resident = false; df_cb_resident = true;
            if(max_seq>131072){
                max_verify_T=16;
                df_cb_resident=false;
                ple_cache_mb=8;
            }
            // 1. Open main .q4iq file & load dense weights into single shared MTLBuffer
            Q4IQFile mf;
            mf.open(model_path);

            double t0 = now_sec();
            size_t dense_bytes = 0;
            std::vector<std::string> dense_names;
            for (const auto& kv : mf.map) {
                const std::string& name = kv.first;
                if (name.find(".moe.blobs") != std::string::npos) continue;
                if (name.find(".moe.meta")  != std::string::npos) continue;
                if (name == "embed_tokens") continue; // handled by EmbedNvmeStore
                dense_names.push_back(name);
                dense_bytes += align256(kv.second.ggml_type==23 ? kv.second.nbytes/136*144 : kv.second.ggml_type==8 ? ((kv.second.shape[0]+7)/8)*8*(kv.second.shape[1]/32)*34 : kv.second.ggml_type==13 ? (((kv.second.shape[0]+7)/8)*8*(kv.second.shape[1]/256)*192) : kv.second.ggml_type==14 ? kv.second.nbytes/210*224 : kv.second.nbytes);
            }
            std::sort(dense_names.begin(), dense_names.end());

            dense_slab = alloc_shared(dense_bytes);
            uint8_t* dense_ptr = reinterpret_cast<uint8_t*>(dense_slab.contents);
            std::unordered_map<std::string, size_t> dense_offs;
            {
                size_t cur = 0;
                for (const auto& name : dense_names) {
                    const auto& e = mf.entry(name);
                    
                    
                    if(e.ggml_type==23){
                        int n=e.shape[0], k=e.shape[1];
                        if(k%256 || n%8 || e.nbytes!=size_t(n)*k/256*136) std::abort();
                        std::vector<uint8_t> in(e.nbytes);
                        mf.read_tensor_host(name,in.data());
                        for(int r=0;r<n;r++) for(int b=0;b<k/256;b++) {
                            auto dst=dense_ptr+cur+(r/8*(k/256)+b)*1152;
                            auto p=in.data()+(r*(k/256)+b)*136;
                            __fp16 scale;
                            memcpy(&scale,p,2);
                            int high=p[2]+256*p[3];
                            for(int j=0;j<8;j++){
                                auto tile=dst+144*j;
                                int s=((p[4+j/2]>>((j&1)*4))&15)|(((high>>(2*j))&3)<<4);
                                __fp16 d=float(scale)*float(s-32);
                                memcpy(tile+128+2*(r%8),&d,2);
                                memcpy(tile+16*(r%8),p+8+j*16,16);
                            }
                        }
                    } else if(e.ggml_type==8){
                        int n=e.shape[0], k=e.shape[1];
                        if(k%256 || e.nbytes!=size_t(n)*k/32*34) std::abort();
                        std::vector<uint8_t> in(e.nbytes);
                        mf.read_tensor_host(name,in.data());
                        if(n%8) memset(dense_ptr+cur+(n/8)*(k/256)*2176,0,(k/256)*2176);
                        for(int r=0;r<n;r++) for(int b=0;b<k/256;b++) {
                            auto tile=dense_ptr+cur+(r/8*(k/256)+b)*2176;
                            for(int j=0;j<8;j++){
                                auto src=in.data()+((r*(k/256)+b)*8+j)*34;
                                int pos=j*8+r%8;
                                memcpy(tile+pos*32,src+2,32);
                                memcpy(tile+2048+pos*2,src,2);
                            }
                        }
                    } else if(e.ggml_type==14){
                        if(e.shape[0]%8 || e.shape[1]%256 || e.nbytes!=e.shape[0]*e.shape[1]/256*210) std::abort();
                        std::vector<uint8_t> in(e.nbytes);
                        mf.read_tensor_host(name,in.data());
                        for(int row=0; row<e.shape[0]; row++) for(int k=0;k<e.shape[1]/256;k++){
                            auto p=in.data()+(row*(e.shape[1]/256)+k)*210;
                            __fp16 d;
                            memcpy(&d,p+208,2);
                            for(int sub=0;sub<8;sub++){
                                auto tile=dense_ptr+cur+((row/8*(e.shape[1]/256)+k)*8+sub)*224;
                                int off=4*(row%8);
                                for(int j=0;j<2;j++){
                                    __fp16 scale=float(d)*float(int8_t(p[192+2*sub+j]));
                                    memcpy(tile+192+4*(row%8)+2*j,&scale,2);
                                }
                                for(int c=0;c<4;c++){
                                    uint8_t high[4];
                                    for(int u=0;u<4;u++){
                                        auto lo=p+64*(sub/4)+32*(sub%2)+4*c+u;
                                        auto hi=p+128+32*(sub/4)+4*c+u;
                                        int sh=(sub&2)*2;
                                        tile[4*(off+c)+u]=((lo[0]>>sh)&15)|(((lo[16]>>sh)&15)<<4);
                                        int z=(sub&3)*2;
                                        high[u]=((hi[0]>>z)&3)|(((hi[16]>>z)&3)<<2);
                                    }
                                    tile[128+2*(off+c)]=high[0]|(high[2]<<4);
                                    tile[129+2*(off+c)]=high[1]|(high[3]<<4);
                                }
                            }
                        }
                    } else if(e.ggml_type==13){
                if(e.shape[1]%256 || e.nbytes!=e.shape[0]*e.shape[1]/256*176)std::abort();
                std::vector<uint8_t> in(e.nbytes);
                mf.read_tensor_host(name,in.data());
                for(int r=0;r<e.shape[0];r++)for(int k=0;k<e.shape[1]/256;k++){
                    auto p=in.data()+(r*(e.shape[1]/256)+k)*176;
                    auto q=p+4;
                    __fp16 scale,bias;
                    memcpy(&scale,p,2);memcpy(&bias,p+2,2);
                    for(int j=0;j<8;j++){
                        auto t=dense_ptr+cur+((r/8*(e.shape[1]/256)+k)*8+j)*192;
                        int d=j<4?q[j]&63:(q[j+4]&15)|((q[j-4]>>6)<<4);
                        int m=j<4?q[j+4]&63:(q[j+4]>>4)|((q[j]>>6)<<4);
                        __fp16 a=float(scale)*d,b=-float(bias)*m;
                        memcpy(t+160+(r%8)*4,&a,2); memcpy(t+162+(r%8)*4,&b,2);
                        for(int c=0;c<4;c++){
                            int i=(r%8)*4+c;
                            uint8_t high=0;
                            for(int l=0;l<4;l++){
                                auto low=p+48+(j/2)*32+8*c+l;
                                t[4*i+l]=((low[0]>>((j%2)*4))&15)|((low[4]>>((j%2)*4))<<4);
                                high |= ((p[16+8*c+l]>>j)&1)<<l;
                                high |= ((p[20+8*c+l]>>j)&1)<<(l+4);
                            }
                            t[128+i]=high;
                        }
                    }
                }
            } else mf.read_tensor_host(name, dense_ptr + cur);
                    dense_offs[name] = cur;
                    cur += align256(e.ggml_type==23 ? e.nbytes/136*144 : e.ggml_type==8 ? ((e.shape[0]+7)/8)*8*(e.shape[1]/32)*34 : e.ggml_type==13 ? (((e.shape[0]+7)/8)*8*(e.shape[1]/256)*192) : e.ggml_type==14 ? e.nbytes/210*224 : e.nbytes);
                }
            }
            // Init embed_tokens store (NVMe + 16 MiB cache on 16 GB, RAM-resident on >=24 GB)
            {
                const auto& ee = mf.entry("embed_tokens");
                embed_store.init(model_path, ee.offset, ee.nbytes, embed_resident, 4096);
            }

            auto get_mslice = [&](const std::string& name) -> MSlice {
                const auto& e = mf.entry(name);
                MSlice m;
                m.buf = dense_slab;
                m.offset = dense_offs.at(name);
                m.gtype = e.ggml_type;
                m.N = (int)e.shape[0];
                m.K = (e.ndim >= 2) ? (int)e.shape[1] : 1;
                m.nbytes = e.ggml_type==23 ? e.nbytes/136*144 : e.ggml_type==13 ? (((e.shape[0]+7)/8)*8*(e.shape[1]/256)*192) : e.ggml_type==14 ? e.nbytes/210*224 : e.nbytes;
                m.row_bytes = e.ggml_type==13 ? m.K/256*192 : (m.N > 0) ? (m.nbytes / (size_t)m.N) : 0;
                return m;
            };

            w_lm_head     = get_mslice("lm_head");
            w_out_hc_norm = get_mslice("output_hc.norm");
            w_out_hc_down = get_mslice("output_hc.down");
            w_out_hc_up   = get_mslice("output_hc.up");
            w_ple_key     = get_mslice("ple.key_proj");
            w_ple_val     = get_mslice("ple.value_proj");
            w_ple_nk      = get_mslice("ple.norm_key");
            w_ple_nq      = get_mslice("ple.norm_query");
            w_ple_nc      = get_mslice("ple.norm_conv");
            w_ple_conv    = get_mslice("ple.conv1d");

            const int64_t* ple_mult_h = reinterpret_cast<const int64_t*>(dense_ptr + dense_offs.at("ple.multipliers"));
            const int64_t* ple_offs_h = reinterpret_cast<const int64_t*>(dense_ptr + dense_offs.at("ple.offsets"));
            const int64_t* ple_vsz_h  = reinterpret_cast<const int64_t*>(dense_ptr + dense_offs.at("ple.vocab_sizes"));
            ple_store.init(ple_gguf_path, ple_mult_h, ple_offs_h, ple_vsz_h, ple_resident, ple_cache_mb);

            size_t total_exp_bytes = 0, max_blob_bytes = 0;
            for (int l = 0; l < NUM_LAYERS; ++l) {
                auto& lw = layers[l];
                std::string lp = "L" + std::to_string(l) + ".";
                lw.ahc_norm     = get_mslice(lp + "ahc.norm");
                lw.ahc_down_inj = get_mslice(lp + "ahc.down_inj");
                if(lw.ahc_down_inj.gtype!=8 || lw.ahc_down_inj.N!=260 || lw.ahc_down_inj.K!=8192)std::abort();
                lw.ahc_up       = get_mslice(lp + "ahc.up");
                lw.mhc_norm     = get_mslice(lp + "mhc.norm");
                lw.mhc_down_inj = get_mslice(lp + "mhc.down_inj");
                if(lw.mhc_down_inj.gtype!=8 || lw.mhc_down_inj.N!=260 || lw.mhc_down_inj.K!=8192)std::abort();
                lw.mhc_up       = get_mslice(lp + "mhc.up");
                if (l % 4 != 3) {
                    lw.gdn_qkvz    = get_mslice(lp + "gdn.qkvz");
                    lw.gdn_ba      = get_mslice(lp + "gdn.ba");
                    lw.gdn_conv    = get_mslice(lp + "gdn.conv");
                    lw.gdn_neg_A   = get_mslice(lp + "gdn.neg_A");
                    lw.gdn_dt_bias = get_mslice(lp + "gdn.dt_bias");
                    lw.gdn_norm    = get_mslice(lp + "gdn.norm");
                    lw.gdn_out     = get_mslice(lp + "gdn.out");
                } else {
                    lw.attn_q      = get_mslice(lp + "attn.q");
                    lw.attn_k      = get_mslice(lp + "attn.k");
                    lw.attn_v      = get_mslice(lp + "attn.v");
                    lw.attn_q_norm = get_mslice(lp + "attn.q_norm");
                    lw.attn_k_norm = get_mslice(lp + "attn.k_norm");
                    lw.attn_o      = get_mslice(lp + "attn.o");
                    lw.attn_idx_qk = get_mslice(lp + "attn.idx_qk");
                    lw.attn_idx_qn = get_mslice(lp + "attn.idx_qn");
                    lw.attn_idx_kn = get_mslice(lp + "attn.idx_kn");
                }
                lw.moe_router  = get_mslice(lp + "moe.router");
                lw.moe_sh_gate = get_mslice(lp + "moe.sh_gate");
                lw.moe_sh_g    = get_mslice(lp + "moe.sh_g");
                lw.moe_sh_u    = get_mslice(lp + "moe.sh_u");
                lw.moe_sh_d    = get_mslice(lp + "moe.sh_d");

                int64_t meta[8]; if(mf.entry(lp+"moe.meta").nbytes!=sizeof(meta))std::abort();
                mf.read_tensor_host(lp + "moe.meta", meta);
                lw.up_type=meta[7]; lw.gu_type      = (uint32_t)meta[0];
                lw.dn_type      = (uint32_t)meta[1];
                lw.gu_row_bytes = (uint32_t)meta[2];
                lw.dn_row_bytes = (uint32_t)meta[3];
                lw.up_off       = (uint32_t)meta[4];
                lw.dn_off       = (uint32_t)meta[5];
                lw.blob_bytes=meta[6];
                total_exp_bytes += align256(lw.blob_bytes) * NUM_EXPERTS;
                if (lw.blob_bytes > max_blob_bytes) max_blob_bytes = lw.blob_bytes;

                const auto& be = mf.entry(lp + "moe.blobs");
                cold_cache.blob_bytes[l] = lw.blob_bytes;
                for (int e = 0; e < NUM_EXPERTS; ++e) {
                    cold_cache.file_off[l][e] = be.offset + (uint64_t)e * lw.blob_bytes;
                }
            }
            std::printf("[Metal] Loaded dense weights (%.2f GiB) in %.2fs | PLE=%s | embed=%s\n",
                        dense_bytes / 1073741824.0, now_sec() - t0,
                        ple_resident ? "RAM mmap" : "NVMe pread+LRU",
                        embed_resident ? "RAM" : "NVMe pread+16MiB cache");

            // 2. Load DFlash2 drafter
            size_t df_bytes = 0;
            if (!dflash_path.empty()) {
                Q4IQFile df;
                df.open(dflash_path);
                std::vector<std::string> df_names;
                for (const auto& kv : df.map) {
                    if (kv.first == "sel.pred_cb" || kv.first == "sel.succ_cb") continue;
                    df_names.push_back(kv.first);
                    df_bytes += align256(kv.second.nbytes);
                }
                std::sort(df_names.begin(), df_names.end());
                df_slab = alloc_shared(df_bytes);
                uint8_t* df_ptr = reinterpret_cast<uint8_t*>(df_slab.contents);
                std::unordered_map<std::string, size_t> df_offs;
                size_t cur = 0;
                for (const auto& name : df_names) {
                    const auto& e = df.entry(name);

                    if(e.ggml_type==2 && (e.shape[1]<=6144 || (name=="fc" && e.shape[0]==2048 && e.shape[1]==10240))){
                        const int n=e.shape[0], k=e.shape[1];
                        if(n%32 || k%256 || e.nbytes!=size_t(n)*(k/32)*18)std::abort();
                        std::vector<uint8_t> in(e.nbytes);
                        df.read_tensor_host(name,in.data());
                        for(int row=0;row<n;row++)for(int j=0;j<k/32;j++){
                            const auto src=in.data()+(row*(k/32)+j)*18;
                            auto tile=df_ptr+cur+(row/8*(k/32)+j)*144;
                            memcpy(tile+16*(row%8),src+2,16);
                            memcpy(tile+128+2*(row%8),src,2);
                        }
                    } else df.read_tensor_host(name, df_ptr + cur);
                    df_offs[name] = cur;
                    cur += align256(e.ggml_type==13 ? (((e.shape[0]+7)/8)*8*(e.shape[1]/256)*192) : e.ggml_type==14 ? e.nbytes/210*224 : e.nbytes);
                }
                const auto& ep = df.entry("sel.pred_cb");
                const auto& es = df.entry("sel.succ_cb");
                df_cb_store.init(dflash_path, ep.offset, es.offset, ep.nbytes, df_cb_resident);

                auto get_df = [&](const std::string& name) -> MSlice {
                    const auto& e = df.entry(name);
                    MSlice m;
                    m.buf = df_slab; m.offset = df_offs.at(name);
                    m.gtype = e.ggml_type; m.N = (int)e.shape[0];
                    m.K = (e.ndim >= 2) ? (int)e.shape[1] : 1;
                    m.nbytes = e.ggml_type==13 ? (((e.shape[0]+7)/8)*8*(e.shape[1]/256)*192) : e.ggml_type==14 ? e.nbytes/210*224 : e.nbytes; m.row_bytes = e.ggml_type==13 ? m.K/256*192 : (m.N > 0) ? (m.nbytes / (size_t)m.N) : 0;
                    return m;
                };
                df_fc        = get_df("fc");
                df_hnorm     = get_df("hidden_norm");
                df_norm      = get_df("norm");
                df_sel_hproj = get_df("sel.hproj");
                for (int l = 0; l < DF_NUM_LAYERS; ++l) {
                    std::string dp = "D" + std::to_string(l) + ".";
                    auto& dl = df_layers[l];
                    dl.in_norm    = get_df(dp + "in_norm");
                    dl.post_norm  = get_df(dp + "post_norm");
                    dl.q_norm     = get_df(dp + "q_norm");
                    dl.k_norm     = get_df(dp + "k_norm");
                    dl.qkv        = get_df(dp + "qkv");
                    dl.o          = get_df(dp + "o");
                    dl.gu         = get_df(dp + "gu");
                    dl.dn         = get_df(dp + "dn");
                    dl.aconv_base = get_df(dp + "aconv.base");
                    dl.aconv_proj = get_df(dp + "aconv.proj");
                    dl.mconv_base = get_df(dp + "mconv.base");
                    dl.mconv_proj = get_df(dp + "mconv.proj");
                }
                df.close();
                has_dflash = true;
                std::printf("[Metal] Loaded DFlash2 drafter (%.1f MiB wired + %s codebooks)\n",
                            df_bytes / 1048576.0, df_cb_resident ? "RAM" : "NVMe+8MiB cache");
            }

            // 3. Optional Control Vector
            if (!cvec_path.empty()) {
                Q4IQFile cf;
                cf.open(cvec_path);
                cvec_dirs = alloc_shared(NUM_LAYERS * HIDDEN_SIZE * sizeof(float));
                cf.read_tensor_host("cvec.dirs", cvec_dirs.contents);
                cf.read_tensor_host("cvec.scales", h_cvec_scales);
                cf.close();
                has_cvec = true;
            }

            // 4. Allocate states, KV cache, RoPE tables, and scratch buffers
            allocate_states_and_scratch();

            // 5. Auto-Budget MoE Expert Placement (Profile-Guided Hot Wired + Dynamic LRU Stage on 16 GB!)
            // Query live macOS VM stats so we NEVER push our Metal slabs into swap when other apps hold RAM!
            uint64_t sys_wired = 0, sys_comp = 0, sys_active = 0, sys_free_inact = 0;
            {
                vm_size_t psz = 16384;
                host_page_size(mach_host_self(), &psz);
                vm_statistics64_data_t vms{};
                mach_msg_type_number_t cnt = HOST_VM_INFO64_COUNT;
                if (host_statistics64(mach_host_self(), HOST_VM_INFO64, (host_info64_t)&vms, &cnt) == KERN_SUCCESS) {
                    sys_wired      = (uint64_t)vms.wire_count * psz;
                    sys_comp       = (uint64_t)vms.compressor_page_count * psz;
                    sys_active     = (uint64_t)vms.active_count * psz;
                    sys_free_inact = (uint64_t)(vms.free_count + vms.inactive_count + vms.speculative_count + vms.purgeable_count) * psz;
                }
            }
            uint64_t target_budget = 0;
            if (force_budget_mb > 0) {
                target_budget = (uint64_t)force_budget_mb << 20;
            } else {
                uint64_t res_b = (uint64_t)std::max(reserve_mb, 768) << 20;
                uint64_t ws_cap = (rec_ws_bytes > res_b) ? (rec_ws_bytes - res_b) : (rec_ws_bytes * 8 / 10);
                uint64_t ram_cap = (hw_mem_bytes <= (18ULL << 30))
                                 ? (uint64_t)(hw_mem_bytes * 0.61) // ~9.76 GiB safe ceiling on 16 GB Mac
                                 : (uint64_t)(hw_mem_bytes * 0.78);
                // Live headroom: physical RAM minus already-wired and active non-reclaimable compressed pages
                uint64_t comp_eff = std::min<uint64_t>(sys_comp / 2, 1536ULL << 20);
                uint64_t busy_b = sys_wired + comp_eff + (2048ULL << 20);
                uint64_t live_cap = (hw_mem_bytes > busy_b) ? (hw_mem_bytes - busy_b) : (4608ULL << 20);
                live_cap = std::max<uint64_t>(live_cap, 4608ULL << 20);
                target_budget = std::min({ws_cap, ram_cap, live_cap});
            }
            std::printf("[Metal] SysVM: wired=%.2f GiB | comp=%.2f GiB | active=%.2f GiB | avail=%.2f GiB -> target_budget=%.2f GiB\n",
                        sys_wired / 1073741824.0, sys_comp / 1073741824.0,
                        sys_active / 1073741824.0, sys_free_inact / 1073741824.0,
                        target_budget / 1073741824.0);
            size_t avail_for_exp = (target_budget > total_wired_bytes) ? (size_t)(target_budget - total_wired_bytes) : 0;

            // Load hot-expert profile order
            std::vector<std::pair<int, int>> order;
            order.reserve(NUM_LAYERS * NUM_EXPERTS);
            bool loaded_prof = false;
            if (!exp_prof_path.empty()) {
                FILE* ef = std::fopen(exp_prof_path.c_str(), "rb");
                if (ef) {
                    uint32_t magic = 0;
                    if (std::fread(&magic, 4, 1, ef) == 1 && magic == 0x50453451u) {
                        std::vector<uint32_t> cnts(NUM_LAYERS * NUM_EXPERTS);
                        if (std::fread(cnts.data(), 4, cnts.size(), ef) == cnts.size()) {
                            std::vector<std::pair<uint32_t, int>> ranked;
                            ranked.reserve(cnts.size());
                            for (int idx = 0; idx < NUM_LAYERS * NUM_EXPERTS; ++idx) ranked.push_back({cnts[idx], idx});
                            std::stable_sort(ranked.begin(), ranked.end(),
                                             [](const auto& a, const auto& b) { return a.first > b.first; });
                            for (const auto& r : ranked) order.push_back({r.second / NUM_EXPERTS, r.second % NUM_EXPERTS});
                            loaded_prof = true;
                        }
                    }
                    std::fclose(ef);
                }
            }
            if (!loaded_prof) {
                for (int e = 0; e < NUM_EXPERTS; ++e)
                    for (int l = 0; l < NUM_LAYERS; ++l)
                        order.push_back({l, e});
            }

            // Allow up to 16 GiB per static slab (3 slabs = 48 GiB max -> fits IQ4_XS/Q4_K_M/Q6_K/Q8_0 on 32-512 GB Macs!)
            size_t max_slab_bytes = std::min<size_t>((size_t)(max_buf_bytes * 7 / 8), 16ULL << 30);
            size_t max_static_cap = 3ULL * max_slab_bytes;

            size_t stage_stride = align256(max_blob_bytes);
            int stage_slots = 0;
            size_t stage_bytes = 0;
            if (avail_for_exp >= total_exp_bytes && total_exp_bytes <= max_static_cap) {
                need_cold_stream = false;
                exp_stage = dummy_buf;
            } else {
                need_cold_stream = true;
                // Dynamic cold-expert LRU cache (pre-warmed with Q4EP hot ranks so it adapts to active prompt domain!)
                int max_safe_slots = (int)std::min<size_t>(
                    (avail_for_exp * 8 / 10) / stage_stride,
                    ((size_t)(max_buf_bytes * 7 / 8)) / stage_stride
                );
                int req_slots = (cold_lru_slots_opt > 0) ? cold_lru_slots_opt : 1536;
                stage_slots = std::max(256, std::min(req_slots, max_safe_slots));
                stage_bytes = (size_t)stage_slots * stage_stride;
                exp_stage = alloc_shared(stage_bytes);
                cold_cache.init(model_path, reinterpret_cast<uint8_t*>(exp_stage.contents), stage_stride, stage_slots);
                avail_for_exp = (avail_for_exp > stage_bytes) ? (avail_for_exp - stage_bytes) : 0;
            }

            if (need_cold_stream) std::abort();
            // Assign static hot experts across <= 3 slabs (respecting maxBufferLength!)
            size_t slab_sizes[3] = {0, 0, 0};
            std::vector<int> exp_slab_id(NUM_LAYERS * NUM_EXPERTS, -1);
            std::vector<uint64_t> exp_slab_off(NUM_LAYERS * NUM_EXPERTS, 0);
            std::vector<int> exp_lru_slot(NUM_LAYERS * NUM_EXPERTS, -1);

            int by_layer[NUM_LAYERS]={};
            bool staged=max_seq>200000;
            if(staged){
                staging_file=std::tmpfile();
                if(!staging_file){perror("expert staging");std::abort();}
                exp_stage=alloc_shared(stage_stride*disk_count);
                odd_stage=alloc_shared(stage_stride*disk_count);
            }
            int cur_slab = 0;
            size_t static_exp_bytes = 0;
            static_experts = 0;
            int prewarm_lru = 0;
            for (const auto& le : order) {
                int key = le.first * NUM_EXPERTS + le.second;
                size_t bsz = align256(layers[le.first].blob_bytes);
                if(staged && le.first<staged_layers && by_layer[le.first]++>=NUM_EXPERTS-disk_count){
                    exp_slab_id[key]=3;
                    exp_slab_off[key]=(by_layer[le.first]-1-(NUM_EXPERTS-disk_count))*stage_stride;
                    continue;
                }
                if (static_exp_bytes + bsz <= avail_for_exp) {
                    if (slab_sizes[cur_slab] + bsz > max_slab_bytes) {
                        if (cur_slab + 1 < 3) cur_slab++;
                        else goto try_prewarm;
                    }
                    exp_slab_id[key] = cur_slab;
                    exp_slab_off[key] = slab_sizes[cur_slab];
                    slab_sizes[cur_slab] += bsz;
                    static_exp_bytes += bsz;
                    cold_cache.is_static[le.first][le.second] = true;
                    static_experts++;
                    continue;
                }
                try_prewarm:
                if (need_cold_stream && prewarm_lru < stage_slots) {
                    exp_lru_slot[key] = prewarm_lru;
                    cold_cache.slot_key[prewarm_lru] = key;
                    cold_cache.slot_lru[prewarm_lru] = 1;
                    cold_cache.slot_of[key] = prewarm_lru;
                    prewarm_lru++;
                }
            }
            if (!need_cold_stream && static_experts + (staged?staged_layers*disk_count:0) != total_experts) {
                std::fprintf(stderr,
                    "[Metal] FATAL: static expert slab overflow (%d/%d placed, max_slab=%.2f GiB). Enable cold stream or lower quant.\n",
                    static_experts, total_experts, max_slab_bytes / 1073741824.0);
                std::exit(1);
            }
            if (prewarm_lru > 0) cold_cache.tick = 2;

            double te = now_sec();
            for (int s = 0; s < 3; ++s) {
                exp_slabs[s] = (slab_sizes[s] > 0) ? alloc_shared(slab_sizes[s]) : dummy_buf;
            }

            // Stream static hot experts + pre-warmed LRU experts from disk into wired Metal slabs layer by layer!
            std::vector<uint8_t> layer_buf;
            for (int l = 0; l < NUM_LAYERS; ++l) {
                layers[l].exp_locs = alloc_shared(NUM_EXPERTS * sizeof(ColdExpertCache::ExpLoc));
                auto* locs = reinterpret_cast<ColdExpertCache::ExpLoc*>(layers[l].exp_locs.contents);
                std::memset(locs, 0, NUM_EXPERTS * sizeof(ColdExpertCache::ExpLoc));

                // Check if any / all experts in layer l are static (or pre-warmed in LRU)
                bool any_load = false, all_st = true;
                for (int e = 0; e < NUM_EXPERTS; ++e) {
                    int key = l * NUM_EXPERTS + e;
                    if (exp_slab_id[key] >= 0) any_load = true;
                    else {
                        all_st = false;
                        if (exp_lru_slot[key] >= 0) any_load = true;
                    }
                }
                layers[l].all_static = all_st;
                if (any_load) {
                    std::string bname = "L" + std::to_string(l) + ".moe.blobs";
                    const auto& e_ent = mf.entry(bname);
                    size_t bsz=layers[l].blob_bytes;
                    size_t stride=e_ent.nbytes/NUM_EXPERTS;
                    if(stride!=bsz || stride*NUM_EXPERTS!=e_ent.nbytes)std::abort();
                    layer_buf.resize(stride*4);
                    if(staged && l<staged_layers){
                        auto pos=ftello(staging_file);
                        if(pos<0 || bsz%256 || by_layer[l]!=NUM_EXPERTS)std::abort();
                        layer_file[l]=uint64_t(pos);
                    }
                    for (int e = 0; e < NUM_EXPERTS; ++e) {
                        if(e%4==0)mf.read_slice(e_ent.offset+e*stride,layer_buf.data(),stride*4);
                        int key = l * NUM_EXPERTS + e;
                        int sid = exp_slab_id[key];
                        if (sid >= 0) {
                            uint64_t off = exp_slab_off[key];
                            const auto &lw=layers[l];
                            auto *dst=reinterpret_cast<uint8_t*>((sid==3?exp_stage:exp_slabs[sid]).contents)+off;
                            auto *src=layer_buf.data()+(size_t)(e%4)*(e_ent.nbytes/NUM_EXPERTS);
                            int pitch=lw.up_off;
                            pack_plane(dst,src,lw.gu_type,512,2048);
                            pack_plane(dst+lw.up_off,src+pitch,lw.up_type,512,2048);
                            pack_plane(dst+lw.dn_off,src+lw.dn_off,lw.dn_type,2048,512);
                            if(sid==3){
                                auto pos=ftello(staging_file);
                                if(pos<0 || std::fwrite(dst,1,bsz,staging_file)!=bsz)std::abort();
                                disk_off[l][e]=uint64_t(pos);
                                off=uint64_t(pos)-layer_file[l];
                                if(off+bsz>disk_count*bsz)std::abort();
                            }
                            locs[e].slab = (uint32_t)sid;
                            locs[e].offset = off;
                        } else if (exp_lru_slot[key] >= 0) {
                            int slot = exp_lru_slot[key];
                            uint64_t off = (uint64_t)slot * stage_stride;
                            std::memcpy(reinterpret_cast<uint8_t*>(exp_stage.contents) + off,
                                        layer_buf.data() + (size_t)(e%4) * bsz, bsz);
                            locs[e].slab = 3;
                            locs[e].offset = off;
                        }
                    }
                }
            }
            mf.close();

            if(staged){
                if(std::fflush(staging_file))std::abort();
                std::fprintf(stderr,"Staged %lld bytes in temporary storage; %zu bytes in shared buffer\n",(long long)ftello(staging_file),size_t(exp_stage.length+odd_stage.length));
            }
            const char* kv_str = (kv_mode == 0) ? "BF16" : (kv_mode == 1 ? "INT8" : "INT4");
            std::printf("[Metal] Experts wired: %d/%d (%.1f%% = %.2f GiB, profile=%s) + cold_lru=%d slots (%.2f GiB) in %.2fs\n",
                        static_experts, total_experts, 100.0 * static_experts / total_experts,
                        static_exp_bytes / 1073741824.0, loaded_prof ? "Q4EP" : "round-robin",
                        stage_slots, stage_bytes / 1073741824.0, now_sec() - te);
            std::printf("[Metal] Ready! max_seq=%d (%s KV) | Total wired Metal=%.2f / %.2f GiB recWS (%.2f GiB RAM)\n",
                        max_seq, kv_str, total_wired_bytes / 1073741824.0,
                        rec_ws_bytes / 1073741824.0, hw_mem_bytes / 1073741824.0);

            reset_state();
        }
    }

    void allocate_states_and_scratch() {
        // Precompute exact FP64 RoPE tables on CPU (zero transcendental ops on GPU + bit-exact CUDA parity!)
        int rope_len = max_seq + 128;
        rope_cos_qsa = alloc_shared((size_t)rope_len * 32 * sizeof(float));
        rope_sin_qsa = alloc_shared((size_t)rope_len * 32 * sizeof(float));
        float* rcos = reinterpret_cast<float*>(rope_cos_qsa.contents);
        float* rsin = reinterpret_cast<float*>(rope_sin_qsa.contents);
        double inv_qsa[32];
        for (int pair = 0; pair < 32; ++pair) {
            inv_qsa[pair] = 1.0 / std::pow((double)ROPE_THETA, (2.0 * pair) / (double)ATTN_ROPE_DIM);
        }
        for (int pos = 0; pos < rope_len; ++pos) {
            for (int pair = 0; pair < 32; ++pair) {
                double ang = (double)pos * inv_qsa[pair];
                rcos[(size_t)pos * 32 + pair] = (float)std::cos(ang);
                rsin[(size_t)pos * 32 + pair] = (float)std::sin(ang);
            }
        }
        rope_inv_df = alloc_shared(64 * sizeof(float));
        float* rinv_df = reinterpret_cast<float*>(rope_inv_df.contents);
        for (int pair = 0; pair < 64; ++pair) {
            rinv_df[pair] = (float)(1.0 / std::pow((double)ROPE_THETA, (2.0 * pair) / 128.0));
        }

        // Persistent States
        b_ple_conv_state = alloc_shared(9 * HC_DIM * 2);
        for (int i = 0; i < 30; ++i) {
            b_gdn_state[i]      = alloc_shared(32 * 128 * 128 * sizeof(float));
            b_gdn_conv_state[i] = alloc_shared(3 * GDN_QKV_DIM * sizeof(float));
            b_gdn_preconv[i]    = alloc_shared((size_t)max_verify_T * GDN_QKV_DIM * sizeof(float));
            b_gdn_ba_save[i]    = alloc_shared((size_t)pf_chunk * 64 * sizeof(float));
            b_gdn_qkvz_save[i]  = alloc_shared((size_t)max_verify_T * 12288 * 2);
        }

        for (int q = 0; q < NUM_QSA_LAYERS; ++q) {
            if (kv_mode == 0) {
                size_t kb = (size_t)max_seq * 2 * 256 * 2;
                b_k_cache[q]  = alloc_shared(kb);
                b_v_cache[q]  = alloc_shared(kb);
                b_k_scales[q] = dummy_buf;
                b_v_scales[q] = dummy_buf;
            } else if (kv_mode == 1) {
                size_t kb = (size_t)max_seq * 2 * 256;
                size_t sb = (size_t)max_seq * 2 * 8 * 2;
                b_k_cache[q]  = alloc_shared(kb);
                b_v_cache[q]  = alloc_shared(kb);
                b_k_scales[q] = alloc_shared(sb);
                b_v_scales[q] = alloc_shared(sb);
            } else {
                size_t kb = (size_t)max_seq * 2 * 128;
                size_t sb = (size_t)max_seq * 2 * 8 * 2;
                b_k_cache[q]  = alloc_shared(kb);
                b_v_cache[q]  = alloc_shared(kb);
                b_k_scales[q] = alloc_shared(sb);
                b_v_scales[q] = alloc_shared(sb);
            }
            b_idx_k_grp[q]    = alloc_shared((size_t)max_groups * 128);
            b_idx_k_sc[q]     = alloc_shared((size_t)max_groups * sizeof(float));
            b_idx_tail[q]     = alloc_shared(3 * 128 * 2);
            b_idx_raw_save[q] = alloc_shared((size_t)max_verify_T * 128 * 2);
        }

        if (has_dflash) {
            for (int l = 0; l < DF_NUM_LAYERS; ++l) {
                b_df_k_cache[l] = alloc_shared((size_t)DF_SLIDING_WIN * 2 * 128 * 2);
                b_df_v_cache[l] = alloc_shared((size_t)DF_SLIDING_WIN * 2 * 128 * 2);
            }
        }

        // Scratch activations
        int C = pf_chunk;
        b_emb_in          = alloc_shared((size_t)C * HIDDEN_SIZE * 2);
        b_hyper           = alloc_shared((size_t)C * HC_DIM * 2);
        b_normed          = alloc_shared((size_t)C * HC_DIM * 2);
        b_hc_down_inj_f32 = alloc_shared((size_t)C * 264 * sizeof(float));
        b_hc_down         = alloc_shared((size_t)C * 256 * 2);
        b_hc_up           = alloc_shared((size_t)C * HC_DIM * 2);
        b_converted = alloc_shared((size_t)C * HIDDEN_SIZE * 2);
        b_mixed           = alloc_shared((size_t)C * HIDDEN_SIZE * 2);
        b_inj_w           = alloc_shared((size_t)C * 4 * sizeof(float));

        b_ple_emb         = alloc_shared((size_t)C * PLE_IN_DIM * 2);
        b_ple_k           = alloc_shared((size_t)C * HC_DIM * 2);
        b_ple_kn          = alloc_shared((size_t)C * HC_DIM * 2);
        b_ple_qn          = alloc_shared((size_t)C * HC_DIM * 2);
        b_ple_v           = alloc_shared((size_t)C * HIDDEN_SIZE * 2);
        b_ple_gv          = alloc_shared((size_t)C * HC_DIM * 2);
        b_ple_gvn         = alloc_shared((size_t)C * HC_DIM * 2);

        b_gdn_qkvz        = alloc_shared((size_t)C * 12288 * 2);
        b_gdn_ba_f32      = alloc_shared((size_t)C * 64 * sizeof(float));
        b_gdn_core        = alloc_shared((size_t)C * 4096 * 2);
        b_block_out       = alloc_shared((size_t)C * HIDDEN_SIZE * 2);

        b_q_raw           = alloc_shared((size_t)C * 8192 * 2);
        b_k_raw           = alloc_shared((size_t)C * 512 * 2);
        b_v_raw           = alloc_shared((size_t)C * 512 * 2);
        b_idx_qk          = alloc_shared((size_t)C * 640 * 2);
        b_q_rot           = alloc_shared((size_t)C * 4096 * 2);
        b_q_gate          = alloc_shared((size_t)C * 4096 * 2);
        b_attn_out        = alloc_shared((size_t)C * 4096 * 2);
        b_idx_q_s8        = alloc_shared((size_t)C * 4 * 128);
        b_idx_q_sc        = alloc_shared((size_t)C * 4 * sizeof(float));
        b_qsa_scores      = alloc_shared(std::min<size_t>(C,512) * max_groups * sizeof(float));
        b_qsa_topk        = alloc_shared((size_t)C * 512 * sizeof(int));

        size_t max_part_slots = std::max<size_t>((size_t)max_verify_T * 16 * 8, (size_t)C * 16 * 1);
        b_part_O          = alloc_shared(max_part_slots * 256 * sizeof(float));
        b_part_m          = alloc_shared(max_part_slots * sizeof(float));
        b_part_l          = alloc_shared(max_part_slots * sizeof(float));

        b_router_logits   = alloc_shared((size_t)C * 256 * sizeof(float));
        b_topk_ids        = alloc_shared((size_t)C * 8 * sizeof(int));
        b_topk_w          = alloc_shared((size_t)C * 8 * sizeof(float));
        b_exp_off         = alloc_shared(257 * sizeof(int));
        b_act_exp         = alloc_shared((256+C/4) * sizeof(int));
        b_n_act           = alloc_shared(sizeof(int));
        b_sorted_tok      = alloc_shared((size_t)C * 8 * sizeof(int));
        b_sorted_slot     = alloc_shared((size_t)C * 8 * sizeof(int));
        tile_buf=alloc_shared(8192*C*2);
        b_moe_inter       = alloc_shared(((size_t)C*8 + 256*7)*MOE_INTER*2);
        size_t moe_bytes=size_t(C)*8*HIDDEN_SIZE*sizeof(float);
        if(max_seq>200000 && b_qsa_scores.length>=moe_bytes){
            b_moe_part8=b_qsa_scores;
            std::fprintf(stderr,"Shared score and expert buffer %zu bytes, prompt rows %d\n",
                         size_t(b_moe_part8.length),C);
        }else b_moe_part8=alloc_shared(moe_bytes);

        b_sh_g            = alloc_shared((size_t)C * 512 * 2);
        b_sh_u            = alloc_shared((size_t)C * 512 * 2);
        b_sh_act          = alloc_shared((size_t)C * 512 * 2);
        b_sh_out          = alloc_shared((size_t)C * HIDDEN_SIZE * 2);
        b_sh_gate_f32     = alloc_shared((size_t)C * sizeof(float));

        b_lm_part_v       = alloc_shared((size_t)max_verify_T * LM_PARTS * sizeof(float));
        b_lm_part_i       = alloc_shared((size_t)max_verify_T * LM_PARTS * sizeof(int));
        b_out_ids         = alloc_shared((size_t)max_verify_T * sizeof(int64_t));

        if (has_dflash) {
            b_df_taps    = alloc_shared((size_t)C * 10240 * 2);
            b_df_ctx_h   = alloc_shared((size_t)C * 2048 * 2);
            b_df_ctx_kv  = alloc_shared((size_t)C * 512 * 2);
            b_df_x       = alloc_shared(8 * 2048 * 2);
            b_df_xn      = alloc_shared(8 * 2048 * 2);
            b_df_c1      = alloc_shared(8 * 2048 * 2);
            b_df_coeffs  = alloc_shared(8 * 512 * 2);
            b_df_qkv     = alloc_shared(8 * 2560 * 2);
            b_df_attn    = alloc_shared(8 * 2048 * 2);
            b_df_o       = alloc_shared(8 * 2048 * 2);
            b_df_gu      = alloc_shared(8 * 12288 * 2);
            b_df_act     = alloc_shared(8 * 6144 * 2);
            b_df_dn      = alloc_shared(8 * 2048 * 2);
            b_df_hproj   = alloc_shared(8 * 256 * 2);
            b_df_part_v  = alloc_shared(7 * DF_TOPK_BLOCKS * 16 * sizeof(float));
            b_df_part_i  = alloc_shared(7 * DF_TOPK_BLOCKS * 16 * sizeof(int));
            b_df_top16_v = alloc_shared(7 * 16 * sizeof(float));
            b_df_top16_i = alloc_shared(7 * 16 * sizeof(int64_t));
        }
    }

    void reset_state() {
        cur_pos = 0;
        df_ctx_len = 0;
        ple_store.reset();
        std::memset(b_ple_conv_state.contents, 0, b_ple_conv_state.length);
        for (int i = 0; i < 30; ++i) {
            std::memset(b_gdn_state[i].contents, 0, b_gdn_state[i].length);
            std::memset(b_gdn_conv_state[i].contents, 0, b_gdn_conv_state[i].length);
        }
        for (int q = 0; q < NUM_QSA_LAYERS; ++q) {
            std::memset(b_idx_tail[q].contents, 0, b_idx_tail[q].length);
        }
    }

    void enable_expert_profiler() {
        if (!b_exp_hist) {
            b_exp_hist = alloc_shared(NUM_LAYERS * NUM_EXPERTS * sizeof(uint32_t));
            std::memset(b_exp_hist.contents, 0, b_exp_hist.length);
        }
    }

    void dump_expert_profile(const std::string& path) {
        if (!b_exp_hist) return;
        FILE* f = std::fopen(path.c_str(), "wb");
        if (!f) { std::fprintf(stderr, "Cannot write %s\n", path.c_str()); return; }
        uint32_t magic = 0x50453451u;
        std::fwrite(&magic, 4, 1, f);
        std::fwrite(b_exp_hist.contents, 4, NUM_LAYERS * NUM_EXPERTS, f);
        std::fclose(f);
        std::printf("Dumped measured expert profile (%s)\n", path.c_str());
    }

    // ========================================================================
    // Core Target Forward Pass (B=1, B=8..64 verify, or B<=pf_chunk prefill!)
    //   - On 24GB+ Macs (need_cold_stream=false): ONE single MTLCommandBuffer
    //     + ONE MTLComputeCommandEncoder for the ENTIRE 40-layer forward pass!
    //   - On 16GB Macs (need_cold_stream=true): syncs right after router(l)
    //     to fetch any cold LRU-miss expert via parallel NVMe pread() while
    //     keeping all other ops per layer fused in one encoder!
    // ========================================================================
    void forward_target(const int64_t* tok_ids, int B, bool is_verify, bool use_sparse, int base_pos, bool run_lm_head) {
        @autoreleasepool {
            // 1. CPU zero-copy NVMe lookups for embed_tokens & PLE (written directly into shared MTLBuffers!)
            if(!prepared_input){
            embed_store.lookup_batch(tok_ids, B, reinterpret_cast<uint16_t*>(b_emb_in.contents));
            ple_store.lookup_batch(tok_ids, B, reinterpret_cast<uint16_t*>(b_ple_emb.contents));
            }
            prepared_input=false;
            if (!is_verify) ple_store.commit_tokens(tok_ids, B);

            id<MTLCommandBuffer> prior = nil;
            id<MTLCommandBuffer> cb = [queue commandBuffer];
            id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];

            // Widen embed [B, 2048] -> hyper [B, 8192]
            [enc setComputePipelineState:pso("k_embed_widen")];
            [enc setBuffer:b_emb_in offset:0 atIndex:0];
            [enc setBuffer:b_hyper  offset:0 atIndex:1];
            [enc dispatchThreadgroups:MTLSizeMake(8, B, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

            // Layer 0 initial grouped RMSNorm
            [enc setComputePipelineState:pso("k_grouped_rmsnorm_2048")];
            [enc setBuffer:b_hyper offset:0 atIndex:0];
            [enc setBuffer:layers[0].ahc_norm.buf offset:layers[0].ahc_norm.offset atIndex:1];
            [enc setBuffer:b_normed offset:0 atIndex:2];
            [enc dispatchThreadgroups:MTLSizeMake(B, 4, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

            int gdn_idx = 0, qsa_idx = 0, tap_idx = 0;

            for (int l = 0; l < NUM_LAYERS; ++l) {
                const auto& lw = layers[l]; constexpr size_t route_offset=0;

                // Layer 1 PLE (BEFORE Layer 1 attn_hyper_connection!)
                if (l == 1) {
                    encode_matmul(enc, w_ple_key, b_ple_emb, 0, b_ple_k, 0, B, false);
                    encode_matmul(enc, w_ple_val, b_ple_emb, 0, b_ple_v, 0, B, false);

                    [enc setComputePipelineState:pso("k_grouped_rmsnorm_2048")];
                    [enc setBuffer:b_ple_k offset:0 atIndex:0];
                    [enc setBuffer:w_ple_nk.buf offset:w_ple_nk.offset atIndex:1];
                    [enc setBuffer:b_ple_kn offset:0 atIndex:2];
                    [enc dispatchThreadgroups:MTLSizeMake(B, 4, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

                    [enc setBuffer:b_hyper offset:0 atIndex:0];
                    [enc setBuffer:w_ple_nq.buf offset:w_ple_nq.offset atIndex:1];
                    [enc setBuffer:b_ple_qn offset:0 atIndex:2];
                    [enc dispatchThreadgroups:MTLSizeMake(B, 4, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

                    [enc setComputePipelineState:pso("k_ple_gate_streams")];
                    [enc setBuffer:b_ple_kn offset:0 atIndex:0];
                    [enc setBuffer:b_ple_qn offset:0 atIndex:1];
                    [enc setBuffer:b_ple_v  offset:0 atIndex:2];
                    [enc setBuffer:w_ple_nc.buf offset:w_ple_nc.offset atIndex:3];
                    [enc setBuffer:b_ple_gv  offset:0 atIndex:4];
                    [enc setBuffer:b_ple_gvn offset:0 atIndex:5];
                    [enc dispatchThreadgroups:MTLSizeMake(B, 4, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

                    [enc setComputePipelineState:pso("k_ple_dilated_conv_add")];
                    [enc setBuffer:b_hyper offset:0 atIndex:0];
                    [enc setBuffer:b_ple_gv offset:0 atIndex:1];
                    [enc setBuffer:b_ple_gvn offset:0 atIndex:2];
                    [enc setBuffer:w_ple_conv.buf offset:w_ple_conv.offset atIndex:3];
                    [enc setBuffer:b_ple_conv_state offset:0 atIndex:4];
                    PleConvParams pcp{B, is_verify ? 0 : B, 1};
                    [enc setBytes:&pcp length:sizeof(pcp) atIndex:5];
                    [enc dispatchThreadgroups:MTLSizeMake(32, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

                    // Re-norm hyper after PLE residual add
                    [enc setComputePipelineState:pso("k_grouped_rmsnorm_2048")];
                    [enc setBuffer:b_hyper offset:0 atIndex:0];
                    [enc setBuffer:lw.ahc_norm.buf offset:lw.ahc_norm.offset atIndex:1];
                    [enc setBuffer:b_normed offset:0 atIndex:2];
                    [enc dispatchThreadgroups:MTLSizeMake(B, 4, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                }

                // Attention Hyper-Connection Input Mix
                encode_matmul(enc, lw.ahc_down_inj, b_normed, 0, b_hc_down_inj_f32, 0, B, true);
                if(B>8){
                    int in_stride = lw.ahc_down_inj.N;
                    [enc setComputePipelineState:pso("k_hc_down_silu_inj")];
                    [enc setBuffer:b_hc_down_inj_f32 offset:0 atIndex:0];
                    [enc setBuffer:b_hc_down offset:0 atIndex:1];
                    [enc setBuffer:b_inj_w offset:0 atIndex:2];
                    [enc setBytes:&in_stride length:sizeof(in_stride) atIndex:3];
                    [enc dispatchThreadgroups:MTLSizeMake(B, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                }
                if(!is_verify && B>=64 && lw.ahc_up.gtype==8 &&
                   lw.ahc_up.N==8192 && lw.ahc_up.K==256){
                    const auto& W=lw.ahc_up;
                    MmvParams up{W.N,W.K,(uint32_t)W.row_bytes,B};
                    int experts=0;
                    prepare_tiles(enc,b_hc_down,0,256,B);
                    [enc setComputePipelineState:pso("ora_project_mix")];
                    [enc setBuffer:W.buf offset:W.offset atIndex:0];
                    [enc setBuffer:tile_buf offset:0 atIndex:1];
                    [enc setBuffer:b_mixed offset:0 atIndex:2];
                    [enc setBytes:&up length:sizeof(up) atIndex:3];
                    [enc setBuffer:b_normed offset:0 atIndex:4];
                    [enc setBuffer:b_converted offset:0 atIndex:5];
                    [enc setBytes:&experts length:sizeof(experts) atIndex:6];
                    [enc dispatchThreadgroups:MTLSizeMake(64,(B+31)/32,1) threadsPerThreadgroup:MTLSizeMake(128,1,1)];
                }else{
                encode_matmul(enc, lw.ahc_up, b_hc_down, 0, b_hc_up, 0, B, false);
                [enc setComputePipelineState:pso("k_hc_mix_finalize")];
                [enc setBuffer:b_normed offset:0 atIndex:0];
                [enc setBuffer:b_hc_up  offset:0 atIndex:1];
                [enc setBuffer:b_mixed  offset:0 atIndex:2];
                [enc dispatchThreadgroups:MTLSizeMake(B, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                }

                // Capture DFlash2 target taps at layers {20, 24, 28, 32, 36}
                if (has_dflash && tap_idx < DF_NUM_TAPS && l == DF_TAP_LAYERS[tap_idx]) {
                    [enc setComputePipelineState:pso("k_df_capture_tap")];
                    [enc setBuffer:b_mixed offset:0 atIndex:0];
                    [enc setBuffer:b_df_taps offset:0 atIndex:1];
                    [enc setBytes:&tap_idx length:sizeof(tap_idx) atIndex:2];
                    [enc dispatchThreadgroups:MTLSizeMake(8, B, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                    tap_idx++;
                }

                // Attention / GDN Sub-Block
                if (l % 4 != 3) {
                    int gi = gdn_idx++;
                    encode_matmul(enc, lw.gdn_qkvz, b_mixed, 0, b_gdn_qkvz, 0, B, false);
                    encode_matmul(enc, lw.gdn_ba,   b_mixed, 0, b_gdn_ba_f32, 0, B, true);

                    [enc setComputePipelineState:pso("k_gdn_conv1d_silu")];
                    [enc setBuffer:b_gdn_qkvz offset:0 atIndex:0];
                    [enc setBuffer:lw.gdn_conv.buf offset:lw.gdn_conv.offset atIndex:1];
                    [enc setBuffer:b_gdn_conv_state[gi] offset:0 atIndex:2];
                    [enc setBuffer:b_gdn_preconv[gi] offset:0 atIndex:3];
                    GdnConvParams gcp{B, is_verify ? 0 : B, is_verify ? 1 : 0};
                    [enc setBytes:&gcp length:sizeof(gcp) atIndex:4];
                    [enc dispatchThreadgroups:MTLSizeMake(32, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

                    {
                        if(B>pf_chunk || tile_buf.length<size_t(B)*2048*sizeof(float))std::abort();
                        [enc setComputePipelineState:pso("k_gdn_shared")];
                        [enc setBuffer:b_gdn_qkvz offset:0 atIndex:0];
                        [enc setBuffer:b_gdn_ba_f32 offset:0 atIndex:1];
                        [enc setBuffer:lw.gdn_neg_A.buf offset:lw.gdn_neg_A.offset atIndex:2];
                        [enc setBuffer:lw.gdn_dt_bias.buf offset:lw.gdn_dt_bias.offset atIndex:3];
                        [enc setBuffer:b_gdn_qkvz_save[gi] offset:0 atIndex:4];
                        [enc setBuffer:b_gdn_ba_save[gi] offset:0 atIndex:5];
                        [enc setBuffer:tile_buf offset:0 atIndex:6];
                        [enc setBytes:&B length:sizeof(B) atIndex:7];
                        [enc dispatchThreadgroups:MTLSizeMake(16,B,1) threadsPerThreadgroup:MTLSizeMake(128,1,1)];
                    }
                    bool dual=!is_verify && B>=64;
                    [enc setComputePipelineState:pso(dual?"k_gdn_two":"k_gdn_record")];
                     {
                        [enc setBuffer:b_gdn_qkvz_save[gi] offset:0 atIndex:7];
                        [enc setBuffer:b_gdn_ba_save[gi] offset:0 atIndex:8];
                        [enc setBuffer:tile_buf offset:0 atIndex:9];
                    }
                    [enc setBuffer:b_gdn_qkvz offset:0 atIndex:0];
                    [enc setBuffer:b_gdn_ba_f32 offset:0 atIndex:1];
                    [enc setBuffer:lw.gdn_neg_A.buf offset:lw.gdn_neg_A.offset atIndex:2];
                    [enc setBuffer:lw.gdn_dt_bias.buf offset:lw.gdn_dt_bias.offset atIndex:3];
                    [enc setBuffer:b_gdn_state[gi] offset:0 atIndex:4];
                    [enc setBuffer:b_gdn_core offset:0 atIndex:5];
                    GdnRecParams grp{B, is_verify ? 0 : 1, 1};
                    [enc setBytes:&grp length:sizeof(grp) atIndex:6];
                    [enc dispatchThreadgroups:MTLSizeMake(32, dual?8:16, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

                    [enc setComputePipelineState:pso("k_gdn_norm_gate")];
                    [enc setBuffer:b_gdn_core offset:0 atIndex:0];
                    [enc setBuffer:b_gdn_qkvz offset:0 atIndex:1];
                    [enc setBuffer:lw.gdn_norm.buf offset:lw.gdn_norm.offset atIndex:2];
                    [enc dispatchThreadgroups:MTLSizeMake(B, 32, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

                    encode_matmul(enc, lw.gdn_out, b_gdn_core, 0, b_block_out, 0, B, false);
                } else {
                    int qi = qsa_idx++;
                    static_assert(NUM_LAYERS==40 && DF_TAP_LAYERS[DF_NUM_TAPS-1]<NUM_LAYERS-1);
                    const bool cache_only=!is_verify && !run_lm_head && l==NUM_LAYERS-1;
                    if(!cache_only) attention_projection(enc, l, Hermes::Q, lw.attn_q, b_mixed, b_q_raw, B);
                    attention_projection(enc, l, Hermes::K, lw.attn_k, b_mixed, b_k_raw, B);
                    attention_projection(enc, l, Hermes::V, lw.attn_v, b_mixed, b_v_raw, B);
                    encode_matmul(enc, lw.attn_idx_qk, b_mixed, 0, b_idx_qk, 0, B, false);

                    [enc setComputePipelineState:pso("k_qsa_qkv_rope_store_kv")];
                    [enc setBuffer:b_q_raw offset:0 atIndex:0];
                    [enc setBuffer:b_k_raw offset:0 atIndex:1];
                    [enc setBuffer:b_v_raw offset:0 atIndex:2];
                    [enc setBuffer:b_idx_qk offset:0 atIndex:3];
                    [enc setBuffer:lw.attn_q_norm.buf offset:lw.attn_q_norm.offset atIndex:4];
                    [enc setBuffer:lw.attn_k_norm.buf offset:lw.attn_k_norm.offset atIndex:5];
                    [enc setBuffer:lw.attn_idx_qn.buf offset:lw.attn_idx_qn.offset atIndex:6];
                    [enc setBuffer:lw.attn_idx_kn.buf offset:lw.attn_idx_kn.offset atIndex:7];
                    [enc setBuffer:b_idx_tail[qi] offset:0 atIndex:8];
                    [enc setBuffer:rope_cos_qsa offset:0 atIndex:9];
                    [enc setBuffer:rope_sin_qsa offset:0 atIndex:10];
                    [enc setBuffer:b_q_rot offset:0 atIndex:11];
                    [enc setBuffer:b_q_gate offset:0 atIndex:12];
                    [enc setBuffer:b_idx_q_s8 offset:0 atIndex:13];
                    [enc setBuffer:b_idx_q_sc offset:0 atIndex:14];
                    [enc setBuffer:b_k_cache[qi] offset:0 atIndex:15];
                    [enc setBuffer:b_v_cache[qi] offset:0 atIndex:16];
                    [enc setBuffer:b_k_scales[qi] offset:0 atIndex:17];
                    [enc setBuffer:b_v_scales[qi] offset:0 atIndex:18];
                    [enc setBuffer:b_idx_k_grp[qi] offset:0 atIndex:19];
                    [enc setBuffer:b_idx_k_sc[qi] offset:0 atIndex:20];
                    [enc setBuffer:b_idx_raw_save[qi] offset:0 atIndex:21];
                    QsaStoreParams qsp{base_pos, kv_mode, is_verify ? 1 : 0, int(cache_only)};
                    [enc setBytes:&qsp length:sizeof(qsp) atIndex:22];
                    [enc dispatchThreadgroups:MTLSizeMake(B, cache_only?5:25, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

                    if (!is_verify) {
                        [enc setComputePipelineState:pso("k_qsa_idx_tail_commit")];
                        [enc setBuffer:b_idx_tail[qi] offset:0 atIndex:0];
                        [enc setBuffer:b_idx_qk offset:0 atIndex:1];
                        IdxTailParams itp{640, 512, base_pos, B};
                        [enc setBytes:&itp length:sizeof(itp) atIndex:2];
                        [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                    }

                    if(cache_only)break;
                    if (use_sparse) {
                        for(int begin=0;begin<B;begin+=512){
                        int batch=std::min(B-begin,512);
                        int n_groups = (base_pos + begin + batch) >> 2;
                        IdxScoreParams isp{base_pos+begin, max_groups, n_groups};
                        if (n_groups > 0) {
                            bool use_tile=!is_verify && B%4==0;
                            [enc setComputePipelineState:pso(use_tile?"k_qsa_idx_tile":"k_qsa_idx_score")];
                            [enc setBuffer:b_idx_q_s8 offset:size_t(begin)*512 atIndex:0];
                            [enc setBuffer:b_idx_q_sc offset:size_t(begin)*16 atIndex:1];
                            [enc setBuffer:b_idx_k_grp[qi] offset:0 atIndex:2];
                            [enc setBuffer:b_idx_k_sc[qi] offset:0 atIndex:3];
                            [enc setBuffer:b_qsa_scores offset:0 atIndex:4];
                            [enc setBytes:&isp length:sizeof(isp) atIndex:5];
                            [enc dispatchThreadgroups:MTLSizeMake(use_tile?(n_groups+63)/64:(n_groups+3)/4,use_tile?batch/4:batch,1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                        }
                        [enc setComputePipelineState:pso(!is_verify && B>=64 && n_groups<=65792?"ora_mask_select":"k_qsa_topk_512grp")];
                        [enc setBuffer:b_qsa_scores offset:0 atIndex:0];
                        [enc setBuffer:b_qsa_topk offset:size_t(begin)*2048 atIndex:1];
                        [enc setBytes:&isp length:sizeof(isp) atIndex:2];
                        [enc dispatchThreadgroups:MTLSizeMake(batch, 1, 1) threadsPerThreadgroup:MTLSizeMake(512, 1, 1)];
                        }
                    }

                    // Keep n_splits=8 across ALL decode/verify sizes (B=1, 8, 16, 32, 64) for 100% 0-diff parity!
                    int n_splits = (is_verify || B == 1) ? 8 : 1;
                    bool four=!is_verify && B>=64;
                    [enc setComputePipelineState:pso(four && kv_mode==1 && n_splits==1?(!is_verify && B==2048?"ora_attention8":"ora_full_tiles"):four?"k_qsa_four":"k_qsa_splitkv_gqa8")];
                    [enc setBuffer:b_q_rot offset:0 atIndex:0];
                    [enc setBuffer:b_k_cache[qi] offset:0 atIndex:1];
                    [enc setBuffer:b_v_cache[qi] offset:0 atIndex:2];
                    [enc setBuffer:b_k_scales[qi] offset:0 atIndex:3];
                    [enc setBuffer:b_v_scales[qi] offset:0 atIndex:4];
                    [enc setBuffer:b_qsa_topk offset:0 atIndex:5];
                    [enc setBuffer:b_part_O offset:0 atIndex:6];
                    [enc setBuffer:b_part_m offset:0 atIndex:7];
                    [enc setBuffer:b_part_l offset:0 atIndex:8];
                    QsaAttnParams qap{base_pos, n_splits, use_sparse ? 1 : 0, kv_mode};
                    [enc setBytes:&qap length:sizeof(qap) atIndex:9];
                    [enc dispatchThreadgroups:MTLSizeMake(B, four?2:2, n_splits) threadsPerThreadgroup:MTLSizeMake(four?128:256, 1, 1)];

                    [enc setComputePipelineState:pso("k_qsa_splitkv_stage2_gate")];
                    [enc setBuffer:b_part_O offset:0 atIndex:0];
                    [enc setBuffer:b_part_m offset:0 atIndex:1];
                    [enc setBuffer:b_part_l offset:0 atIndex:2];
                    [enc setBuffer:b_q_gate offset:0 atIndex:3];
                    [enc setBuffer:b_attn_out offset:0 atIndex:4];
                    [enc setBytes:&n_splits length:sizeof(n_splits) atIndex:5];
                    [enc dispatchThreadgroups:MTLSizeMake(B, 16, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

                    attention_projection(enc, l, Hermes::O, lw.attn_o, b_attn_out, b_block_out, B);
                }

                // Attn HC Combine + FFN HC Norm
                {
                    [enc setComputePipelineState:pso("k_hc_combine_cvec_norm")];
                    [enc setBuffer:b_hyper offset:0 atIndex:0];
                    [enc setBuffer:b_block_out offset:0 atIndex:1];
                    [enc setBuffer:dummy_buf offset:0 atIndex:2];
                    [enc setBuffer:dummy_buf offset:0 atIndex:3];
                    [enc setBuffer:dummy_buf offset:0 atIndex:4];
                    [enc setBuffer:b_inj_w offset:0 atIndex:5];
                    [enc setBuffer:dummy_buf offset:0 atIndex:6];
                    [enc setBuffer:lw.mhc_norm.buf offset:lw.mhc_norm.offset atIndex:7];
                    [enc setBuffer:b_normed offset:0 atIndex:8];
                    HcCombineParams hcp{0, 0, 0.0f, 1};
                    [enc setBytes:&hcp length:sizeof(hcp) atIndex:9];
                    [enc dispatchThreadgroups:MTLSizeMake(B, 4, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                }

                // FFN Hyper-Connection Input Mix
                encode_matmul(enc, lw.mhc_down_inj, b_normed, 0, b_hc_down_inj_f32, 0, B, true);
                if(B>8){
                    int in_stride = lw.mhc_down_inj.N;
                    [enc setComputePipelineState:pso("k_hc_down_silu_inj")];
                    [enc setBuffer:b_hc_down_inj_f32 offset:0 atIndex:0];
                    [enc setBuffer:b_hc_down offset:0 atIndex:1];
                    [enc setBuffer:b_inj_w offset:0 atIndex:2];
                    [enc setBytes:&in_stride length:sizeof(in_stride) atIndex:3];
                    [enc dispatchThreadgroups:MTLSizeMake(B, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                }
                if(!is_verify && B>=64 && lw.mhc_up.gtype==8 &&
                   lw.mhc_up.N==8192 && lw.mhc_up.K==256){
                    const auto& W=lw.mhc_up;
                    MmvParams up{W.N,W.K,(uint32_t)W.row_bytes,B};
                    int experts=1;
                    prepare_tiles(enc,b_hc_down,0,256,B);
                    [enc setComputePipelineState:pso("ora_project_mix")];
                    [enc setBuffer:W.buf offset:W.offset atIndex:0];
                    [enc setBuffer:tile_buf offset:0 atIndex:1];
                    [enc setBuffer:b_mixed offset:0 atIndex:2];
                    [enc setBytes:&up length:sizeof(up) atIndex:3];
                    [enc setBuffer:b_normed offset:0 atIndex:4];
                    [enc setBuffer:b_converted offset:0 atIndex:5];
                    [enc setBytes:&experts length:sizeof(experts) atIndex:6];
                    [enc dispatchThreadgroups:MTLSizeMake(64,(B+31)/32,1) threadsPerThreadgroup:MTLSizeMake(128,1,1)];
                }else{
                encode_matmul(enc, lw.mhc_up, b_hc_down, 0, b_hc_up, 0, B, false);
                [enc setComputePipelineState:pso(!is_verify && B>=64?"ora_mix_pairs":"k_mix_experts")];
                [enc setBuffer:b_normed offset:0 atIndex:0];
                [enc setBuffer:b_hc_up  offset:0 atIndex:1];
                [enc setBuffer:b_mixed  offset:0 atIndex:2];
                [enc setBuffer:b_converted offset:0 atIndex:3];
                [enc dispatchThreadgroups:MTLSizeMake(B, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                }

                // MoE Router -> Top-8 Softmax!
                encode_matmul(enc, lw.moe_router, b_mixed, 0, b_router_logits, 0, B, true);
                [enc setComputePipelineState:pso("k_router_topk8")];
                [enc setBuffer:b_router_logits offset:0 atIndex:0];
                [enc setBuffer:b_topk_ids offset:0 atIndex:1];
                [enc setBuffer:b_topk_w offset:0 atIndex:2];
                [enc dispatchThreadgroups:MTLSizeMake(B, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

                if (b_exp_hist != nil && diagnostic && is_verify) {
                    uint32_t cnt = (uint32_t)(B * TOP_K);
                    [enc setComputePipelineState:pso("k_acc_exp_hist")];
                    [enc setBuffer:b_topk_ids offset:0 atIndex:0];
                    [enc setBuffer:b_exp_hist offset:(size_t)l * NUM_EXPERTS * sizeof(uint32_t) atIndex:1];
                    [enc setBytes:&cnt length:sizeof(cnt) atIndex:2];
                    [enc dispatchThreadgroups:MTLSizeMake((cnt + 255) / 256, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                }

                // Shared Expert (runs inside the same CB before sync, so ZERO extra CB split!)
                [enc setComputePipelineState:pso("k_sh_gate_dot_f32")];
                [enc setBuffer:lw.moe_sh_gate.buf offset:lw.moe_sh_gate.offset atIndex:0];
                [enc setBuffer:b_mixed offset:0 atIndex:1];
                [enc setBuffer:b_sh_gate_f32 offset:0 atIndex:2];
                [enc dispatchThreadgroups:MTLSizeMake(B, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                encode_matmul(enc, lw.moe_sh_g, b_mixed, 0, b_sh_g, 0, B, false);
                encode_matmul(enc, lw.moe_sh_u, b_mixed, 0, b_sh_u, 0, B, false);
                [enc setComputePipelineState:pso("k_swiglu_512")];
                [enc setBuffer:b_sh_g offset:0 atIndex:0];
                [enc setBuffer:b_sh_u offset:0 atIndex:1];
                [enc setBuffer:b_sh_act offset:0 atIndex:2];
                [enc dispatchThreadgroups:MTLSizeMake(2, B, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                encode_matmul(enc, lw.moe_sh_d, b_sh_act, 0, b_sh_out, 0, B, false);

                // Sync ONLY for ColdExpertCache::ensure_layer() on 16GB tier (1 CB per layer instead of 2!)
                if(staging_file && l<staged_layers){
                    [enc endEncoding];
                    const bool bulk=!is_verify && B>=256;
                    if(bulk){
                        // Command l reads the slot for l-1. Command l-1 is
                        // the last possible user of the slot for l-2.
                        [cb commit];
                        if(prior)finish_command(prior);
                        read_layer(l);
                        prior=cb;
                    }else{
                        commit_and_wait(cb);
                        fetch_experts(l,reinterpret_cast<const int*>(b_topk_ids.contents),B*TOP_K);
                    }
                    cb=[queue commandBuffer];
                    enc=[cb computeCommandEncoder];
                }
                if (need_cold_stream && !lw.all_static) {
                    [enc endEncoding];
                    commit_and_wait(cb);
                    auto* locs = reinterpret_cast<ColdExpertCache::ExpLoc*>(lw.exp_locs.contents);
                    cold_cache.ensure_layer(l, reinterpret_cast<const int*>(b_topk_ids.contents), B * TOP_K, locs);
                    cb = [queue commandBuffer];
                    enc = [cb computeCommandEncoder];
                }

                // MoE Routed Experts (Unified 7.5 KB tgMem sgMMA for ALL B >= 1 -> 100% 0-DIFF B=1..64!)
                MoeParams mp{lw.gu_row_bytes, lw.dn_row_bytes, lw.up_off, lw.dn_off};
                const char* gu_suf = gtype_suffix(lw.gu_type);
                const char* dn_suf = gtype_suffix(lw.dn_type);
                int is_t1 = (B == 1) ? 1 : 0;
                int max_exp_grid = (B == 1) ? TOP_K : std::min(256+B/4, B * TOP_K);
                if (B > 1) {
                    [enc setComputePipelineState:pso("k_moe_group_tokens")];
                    [enc setBuffer:b_topk_ids    offset:0 atIndex:0];
                    [enc setBuffer:b_exp_off     offset:0 atIndex:1];
                    [enc setBuffer:b_act_exp     offset:0 atIndex:2];
                    [enc setBuffer:b_n_act       offset:0 atIndex:3];
                    [enc setBuffer:b_sorted_tok  offset:0 atIndex:4];
                    [enc setBuffer:b_sorted_slot offset:0 atIndex:5];
                    [enc setBytes:&B length:sizeof(B) atIndex:6];
                    [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                }
                [enc setComputePipelineState:pso(std::string("moe_gu_sgmma_") + (!is_verify && B>=64 ? "rows_" : "") + gu_suf + (lw.gu_type==lw.up_type?"":std::string("_")+gtype_suffix(lw.up_type)))];
                [enc setBuffer:lw.exp_locs  offset:0 atIndex:0];
                [enc setBuffer:exp_slabs[0] offset:0 atIndex:1];
                [enc setBuffer:exp_slabs[1] offset:0 atIndex:2];
                [enc setBuffer:exp_slabs[2] offset:0 atIndex:3];
                [enc setBuffer:stage_at(l)    offset:0 atIndex:4];
                [enc setBuffer:(B == 1 ? b_topk_ids : b_act_exp) offset:(B==1 ? route_offset : 0) atIndex:5];
                [enc setBuffer:b_n_act      offset:0 atIndex:6];
                [enc setBuffer:b_exp_off    offset:0 atIndex:7];
                [enc setBuffer:b_sorted_tok offset:0 atIndex:8];
                [enc setBuffer:b_converted  offset:0 atIndex:9];
                [enc setBuffer:b_moe_inter  offset:0 atIndex:10];
                [enc setBytes:&mp length:sizeof(mp) atIndex:11];
                [enc setBytes:&is_t1 length:sizeof(is_t1) atIndex:12];
                [enc dispatchThreadgroups:MTLSizeMake(16, max_exp_grid, 1) threadsPerThreadgroup:MTLSizeMake(!is_verify && B>=64?64:128, 1, 1)];

                [enc setComputePipelineState:pso(std::string("moe_dn_sgmma_") + (!is_verify && B>=64 ? "rows_" : "") + dn_suf)];
                [enc setBuffer:lw.exp_locs   offset:0 atIndex:0];
                [enc setBuffer:exp_slabs[0]  offset:0 atIndex:1];
                [enc setBuffer:exp_slabs[1]  offset:0 atIndex:2];
                [enc setBuffer:exp_slabs[2]  offset:0 atIndex:3];
                [enc setBuffer:stage_at(l)     offset:0 atIndex:4];
                [enc setBuffer:(B == 1 ? b_topk_ids : b_act_exp) offset:(B==1 ? route_offset : 0) atIndex:5];
                [enc setBuffer:b_n_act       offset:0 atIndex:6];
                [enc setBuffer:b_exp_off     offset:0 atIndex:7];
                [enc setBuffer:b_sorted_tok  offset:0 atIndex:8];
                [enc setBuffer:b_sorted_slot offset:0 atIndex:9];
                [enc setBuffer:b_topk_w      offset:0 atIndex:10];
                [enc setBuffer:b_moe_inter   offset:0 atIndex:11];
                [enc setBuffer:b_moe_part8   offset:0 atIndex:12];
                [enc setBytes:&mp length:sizeof(mp) atIndex:13];
                [enc setBytes:&is_t1 length:sizeof(is_t1) atIndex:14];
                [enc dispatchThreadgroups:MTLSizeMake(32, max_exp_grid, 1) threadsPerThreadgroup:MTLSizeMake(!is_verify && B>=64?64:128, 1, 1)];

                // FFN HC Combine (+ optional cvec) + Next Layer Attn HC Norm!
                {
                    const MSlice& next_nw = (l + 1 < NUM_LAYERS) ? layers[l + 1].ahc_norm : w_out_hc_norm;
                    int use_cv = (has_cvec && h_cvec_scales[l] != 0.0f) ? 1 : 0;
                    float cv_s = use_cv ? (h_cvec_scales[l] * cvec_scale_mult) : 0.0f;
                    [enc setComputePipelineState:pso("k_hc_combine_cvec_norm")];
                    [enc setBuffer:b_hyper offset:0 atIndex:0];
                    [enc setBuffer:dummy_buf offset:0 atIndex:1];
                    [enc setBuffer:b_moe_part8 offset:0 atIndex:2];
                    [enc setBuffer:b_sh_out offset:0 atIndex:3];
                    [enc setBuffer:b_sh_gate_f32 offset:0 atIndex:4];
                    [enc setBuffer:b_inj_w offset:0 atIndex:5];
                    [enc setBuffer:(use_cv ? cvec_dirs : dummy_buf) offset:(use_cv ? (size_t)l * HIDDEN_SIZE * sizeof(float) : 0) atIndex:6];
                    [enc setBuffer:next_nw.buf offset:next_nw.offset atIndex:7];
                    [enc setBuffer:b_normed offset:0 atIndex:8];
                    HcCombineParams hcp{1, use_cv, cv_s, 1};
                    [enc setBytes:&hcp length:sizeof(hcp) atIndex:9];
                    [enc dispatchThreadgroups:MTLSizeMake(B, 4, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                }
            }

            // Final Output HC Collapse + Fused Zero-Logit-Buffer LM-Head Argmax
            if (run_lm_head) {
                int lm_B = is_verify ? B : 1;
                size_t norm_off = (size_t)(B - lm_B) * HC_DIM * 2;
                encode_matmul(enc, w_out_hc_down, b_normed, norm_off, b_hc_down_inj_f32, 0, lm_B, true);
                [enc setComputePipelineState:pso("k_out_hc_silu_256")];
                [enc setBuffer:b_hc_down_inj_f32 offset:0 atIndex:0];
                [enc setBuffer:b_hc_down offset:0 atIndex:1];
                [enc dispatchThreadgroups:MTLSizeMake(lm_B, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                encode_matmul(enc, w_out_hc_up, b_hc_down, 0, b_hc_up, 0, lm_B, false);
                [enc setComputePipelineState:pso("k_hc_mix_finalize")];
                [enc setBuffer:b_normed offset:norm_off atIndex:0];
                [enc setBuffer:b_hc_up  offset:0 atIndex:1];
                [enc setBuffer:b_mixed  offset:0 atIndex:2];
                [enc dispatchThreadgroups:MTLSizeMake(lm_B, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

                const char* lm_suf = gtype_suffix(w_lm_head.gtype);
                bool both=lm_B>8 && lm_B<=128 && w_lm_head.gtype==14;
                if(both){
                    [enc setComputePipelineState:pso("prepare_head16")];
                    [enc setBuffer:b_mixed offset:0 atIndex:0];
                    [enc setBuffer:tile_buf offset:0 atIndex:1];
                    [enc setBytes:&lm_B length:sizeof(lm_B) atIndex:2];
                    [enc dispatchThreadgroups:MTLSizeMake(16,((lm_B+31)/32)*32,1) threadsPerThreadgroup:MTLSizeMake(128,1,1)];
                }
                [enc setComputePipelineState:pso(both?"k_head16":std::string("lm_sgmma_") + lm_suf)];
                [enc setBuffer:w_lm_head.buf offset:w_lm_head.offset atIndex:0];
                [enc setBuffer:(both?tile_buf:b_mixed) offset:0 atIndex:1];
                [enc setBuffer:b_lm_part_v offset:0 atIndex:2];
                [enc setBuffer:b_lm_part_i offset:0 atIndex:3];
                LmHeadParams lmp{(uint32_t)w_lm_head.row_bytes, lm_B, VOCAB_SIZE, LM_PARTS};
                [enc setBytes:&lmp length:sizeof(lmp) atIndex:4];
                [enc dispatchThreadgroups:MTLSizeMake(LM_PARTS, both?((lm_B+31)/32):(NSUInteger)((lm_B + 7) / 8), 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                int nparts = LM_PARTS;
                [enc setComputePipelineState:pso("k_lm_head_argmax_stage2")];
                [enc setBuffer:b_lm_part_v offset:0 atIndex:0];
                [enc setBuffer:b_lm_part_i offset:0 atIndex:1];
                [enc setBuffer:b_out_ids   offset:0 atIndex:2];
                [enc setBytes:&nparts length:sizeof(nparts) atIndex:3];
                [enc dispatchThreadgroups:MTLSizeMake(lm_B, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            }

            [enc endEncoding];
            if(prior){
                [cb commit];
                prepare_upcoming();
                finish_command(prior);
                finish_command(cb);
            }else{
                commit_and_wait(cb);
            }
        }
    }

    // ========================================================================
    // DFlash2 Context Commit & Draft Block (1 single CommandBuffer!)
    // ========================================================================
    void encode_dflash2_commit_ctx(id<MTLComputeCommandEncoder> enc, int n_tok, size_t taps_off_tok, int base_pos) {
        if (!has_dflash || n_tok <= 0) return;
        encode_matmul(enc, df_fc, b_df_taps, taps_off_tok * 10240 * 2, b_df_ctx_h, 0, n_tok, false);
        [enc setComputePipelineState:pso("k_df_plain_rmsnorm")];
        [enc setBuffer:b_df_ctx_h offset:0 atIndex:0];
        [enc setBuffer:df_hnorm.buf offset:df_hnorm.offset atIndex:1];
        [enc setBuffer:b_df_ctx_h offset:0 atIndex:2];
        [enc dispatchThreadgroups:MTLSizeMake(n_tok, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

        for (int l = 0; l < DF_NUM_LAYERS; ++l) {
            MSlice kv_m = df_layers[l].qkv.slice_rows(2048, 512);
            encode_matmul(enc, kv_m, b_df_ctx_h, 0, b_df_ctx_kv, 0, n_tok, false);
            [enc setComputePipelineState:pso("k_df_store_ctx_kv")];
            [enc setBuffer:b_df_ctx_kv offset:0 atIndex:0];
            [enc setBuffer:df_layers[l].k_norm.buf offset:df_layers[l].k_norm.offset atIndex:1];
            [enc setBuffer:rope_inv_df offset:0 atIndex:2];
            [enc setBuffer:b_df_k_cache[l] offset:0 atIndex:3];
            [enc setBuffer:b_df_v_cache[l] offset:0 atIndex:4];
            [enc setBytes:&base_pos length:sizeof(base_pos) atIndex:5];
            [enc dispatchThreadgroups:MTLSizeMake(n_tok, 2, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        }
    }

    void dflash2_draft(int64_t anchor_tok, int ctx_len, int64_t out_block[8]) {
        @autoreleasepool {
            int64_t blk_in[8];
            blk_in[0] = anchor_tok;
            for (int i = 1; i < 8; ++i) blk_in[i] = DF_MASK_TOKEN_ID;
            embed_store.lookup_batch(blk_in, 8, reinterpret_cast<uint16_t*>(b_df_x.contents));

            id<MTLCommandBuffer> cb = [queue commandBuffer];
            id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];

            [enc setComputePipelineState:pso("k_df_plain_rmsnorm")];
            [enc setBuffer:b_df_x offset:0 atIndex:0];
            [enc setBuffer:df_layers[0].in_norm.buf offset:df_layers[0].in_norm.offset atIndex:1];
            [enc setBuffer:b_df_xn offset:0 atIndex:2];
            [enc dispatchThreadgroups:MTLSizeMake(8, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

            for (int l = 0; l < DF_NUM_LAYERS; ++l) {
                const auto& dl = df_layers[l];
                encode_matmul(enc, dl.aconv_proj, b_df_xn, 0, b_df_coeffs, 0, 8, false);
                int side0 = 0, side1 = 1;
                [enc setComputePipelineState:pso("k_df_grouped_conv")];
                [enc setBuffer:b_df_xn offset:0 atIndex:0];
                [enc setBuffer:b_df_coeffs offset:0 atIndex:1];
                [enc setBuffer:dl.aconv_base.buf offset:dl.aconv_base.offset atIndex:2];
                [enc setBuffer:b_df_c1 offset:0 atIndex:3];
                [enc setBytes:&side0 length:sizeof(side0) atIndex:4];
                [enc dispatchThreadgroups:MTLSizeMake(8, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

                encode_matmul(enc, dl.qkv, b_df_c1, 0, b_df_qkv, 0, 8, false);
                [enc setComputePipelineState:pso("k_df_attn")];
                [enc setBuffer:b_df_qkv offset:0 atIndex:0];
                [enc setBuffer:dl.q_norm.buf offset:dl.q_norm.offset atIndex:1];
                [enc setBuffer:dl.k_norm.buf offset:dl.k_norm.offset atIndex:2];
                [enc setBuffer:rope_inv_df offset:0 atIndex:3];
                [enc setBuffer:b_df_k_cache[l] offset:0 atIndex:4];
                [enc setBuffer:b_df_v_cache[l] offset:0 atIndex:5];
                [enc setBuffer:b_df_attn offset:0 atIndex:6];
                [enc setBytes:&ctx_len length:sizeof(ctx_len) atIndex:7];
                [enc dispatchThreadgroups:MTLSizeMake(8, 16, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

                encode_matmul(enc, dl.o, b_df_attn, 0, b_df_o, 0, 8, false);

                [enc setComputePipelineState:pso("k_df_grouped_conv")];
                [enc setBuffer:b_df_o offset:0 atIndex:0];
                [enc setBuffer:b_df_coeffs offset:0 atIndex:1];
                [enc setBuffer:dl.aconv_base.buf offset:dl.aconv_base.offset atIndex:2];
                [enc setBuffer:b_df_c1 offset:0 atIndex:3];
                [enc setBytes:&side1 length:sizeof(side1) atIndex:4];
                [enc dispatchThreadgroups:MTLSizeMake(8, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

                [enc setComputePipelineState:pso("k_df_add_rmsnorm")];
                [enc setBuffer:b_df_c1 offset:0 atIndex:0];
                [enc setBuffer:b_df_x  offset:0 atIndex:1];
                [enc setBuffer:dl.post_norm.buf offset:dl.post_norm.offset atIndex:2];
                [enc setBuffer:b_df_xn offset:0 atIndex:3];
                [enc dispatchThreadgroups:MTLSizeMake(8, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

                encode_matmul(enc, dl.mconv_proj, b_df_xn, 0, b_df_coeffs, 0, 8, false);
                [enc setComputePipelineState:pso("k_df_grouped_conv")];
                [enc setBuffer:b_df_xn offset:0 atIndex:0];
                [enc setBuffer:b_df_coeffs offset:0 atIndex:1];
                [enc setBuffer:dl.mconv_base.buf offset:dl.mconv_base.offset atIndex:2];
                [enc setBuffer:b_df_c1 offset:0 atIndex:3];
                [enc setBytes:&side0 length:sizeof(side0) atIndex:4];
                [enc dispatchThreadgroups:MTLSizeMake(8, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

                encode_matmul(enc, dl.gu, b_df_c1, 0, b_df_gu, 0, 8, false);
                [enc setComputePipelineState:pso("k_df_swiglu_6144")];
                [enc setBuffer:b_df_gu  offset:0 atIndex:0];
                [enc setBuffer:b_df_act offset:0 atIndex:1];
                [enc dispatchThreadgroups:MTLSizeMake(24, 8, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                encode_matmul(enc, dl.dn, b_df_act, 0, b_df_dn, 0, 8, false);

                [enc setComputePipelineState:pso("k_df_grouped_conv")];
                [enc setBuffer:b_df_dn offset:0 atIndex:0];
                [enc setBuffer:b_df_coeffs offset:0 atIndex:1];
                [enc setBuffer:dl.mconv_base.buf offset:dl.mconv_base.offset atIndex:2];
                [enc setBuffer:b_df_c1 offset:0 atIndex:3];
                [enc setBytes:&side1 length:sizeof(side1) atIndex:4];
                [enc dispatchThreadgroups:MTLSizeMake(8, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

                const MSlice& next_n = (l + 1 < DF_NUM_LAYERS) ? df_layers[l + 1].in_norm : df_norm;
                [enc setComputePipelineState:pso("k_df_add_rmsnorm")];
                [enc setBuffer:b_df_c1 offset:0 atIndex:0];
                [enc setBuffer:b_df_x  offset:0 atIndex:1];
                [enc setBuffer:next_n.buf offset:next_n.offset atIndex:2];
                [enc setBuffer:b_df_xn offset:0 atIndex:3];
                [enc dispatchThreadgroups:MTLSizeMake(8, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            }

            // Top-16 LM-Head on slots 1..7 + h_proj!
            const char* lm_suf = gtype_suffix(w_lm_head.gtype);
            [enc setComputePipelineState:pso(std::string("df_lm_sgmma_") + lm_suf)];
            [enc setBuffer:w_lm_head.buf offset:w_lm_head.offset atIndex:0];
            [enc setBuffer:b_df_xn offset:(size_t)HIDDEN_SIZE * 2 atIndex:1];
            [enc setBuffer:b_df_part_v offset:0 atIndex:2];
            [enc setBuffer:b_df_part_i offset:0 atIndex:3];
            LmHeadParams lmp{(uint32_t)w_lm_head.row_bytes, 7, df_vocab_limit, DF_TOPK_BLOCKS};
            [enc setBytes:&lmp length:sizeof(lmp) atIndex:4];
            [enc dispatchThreadgroups:MTLSizeMake(DF_TOPK_BLOCKS, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

            [enc setComputePipelineState:pso("k_df_lmhead_topk16_stage2")];
            [enc setBuffer:b_df_part_v offset:0 atIndex:0];
            [enc setBuffer:b_df_part_i offset:0 atIndex:1];
            [enc setBuffer:b_df_top16_v offset:0 atIndex:2];
            [enc setBuffer:b_df_top16_i offset:0 atIndex:3];
            [enc dispatchThreadgroups:MTLSizeMake(7, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

            encode_matmul(enc, df_sel_hproj, b_df_xn, (size_t)HIDDEN_SIZE * 2, b_df_hproj, 0, 7, false);

            [enc endEncoding];
            commit_and_wait(cb);

            // Greedy candidate selector walk on CPU (<0.05 ms, saves 242 MiB wired RAM on 16 GB Macs!)
            df_cb_store.run_selector_greedy(
                anchor_tok,
                reinterpret_cast<const int64_t*>(b_df_top16_i.contents),
                reinterpret_cast<const float*>(b_df_top16_v.contents),
                reinterpret_cast<const uint16_t*>(b_df_hproj.contents),
                out_block
            );
        }
    }

    // Commit exactly n_acc verified tokens in ONE single CommandBuffer!
    void commit_verify_state(const int64_t* draft_blk, int n_acc, int base_pos) {
        @autoreleasepool {
            ple_store.commit_tokens(draft_blk, n_acc);

            id<MTLCommandBuffer> cb = [queue commandBuffer];
            id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];

            for (int gi = 0; gi < 30; ++gi) {
                [enc setComputePipelineState:pso("k_commit_delta")];
                [enc setBuffer:b_gdn_state[gi] offset:0 atIndex:0];
                [enc setBuffer:b_gdn_qkvz_save[gi] offset:0 atIndex:1];
                [enc setBuffer:b_gdn_ba_save[gi] offset:0 atIndex:2];
                [enc setBytes:&n_acc length:sizeof(n_acc) atIndex:3];
                [enc dispatchThreadgroups:MTLSizeMake(1024, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

                [enc setComputePipelineState:pso("k_gdn_conv_commit_one")];
                [enc setBuffer:b_gdn_conv_state[gi] offset:0 atIndex:0];
                [enc setBuffer:b_gdn_preconv[gi] offset:0 atIndex:1];
                [enc setBytes:&n_acc length:sizeof(n_acc) atIndex:2];
                [enc dispatchThreadgroups:MTLSizeMake(32, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            }

            [enc setComputePipelineState:pso("k_ple_dilated_conv_add")];
            [enc setBuffer:b_hyper offset:0 atIndex:0];
            [enc setBuffer:b_ple_gv offset:0 atIndex:1];
            [enc setBuffer:b_ple_gvn offset:0 atIndex:2];
            [enc setBuffer:w_ple_conv.buf offset:w_ple_conv.offset atIndex:3];
            [enc setBuffer:b_ple_conv_state offset:0 atIndex:4];
            PleConvParams pcp{n_acc, n_acc, 0};
            [enc setBytes:&pcp length:sizeof(pcp) atIndex:5];
            [enc dispatchThreadgroups:MTLSizeMake(32, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

            for (int qi = 0; qi < NUM_QSA_LAYERS; ++qi) {
                [enc setComputePipelineState:pso("k_qsa_idx_tail_commit")];
                [enc setBuffer:b_idx_tail[qi] offset:0 atIndex:0];
                [enc setBuffer:b_idx_raw_save[qi] offset:0 atIndex:1];
                IdxTailParams itp{128, 0, base_pos, n_acc};
                [enc setBytes:&itp length:sizeof(itp) atIndex:2];
                [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            }

            if (has_dflash) {
                encode_dflash2_commit_ctx(enc, n_acc, 0, base_pos);
            }

            [enc endEncoding];
            commit_and_wait(cb);
        }
    }

    // ========================================================================
    // High-Level Prefill & Generation Loops (nospec, dflash2, hybrid!)
    // ========================================================================
    int64_t prefill(const std::vector<int64_t>& ids) {
        reset_state();
        int N = (int)ids.size();
        int df_win_start = std::max(0, N - DF_SLIDING_WIN);
        if(N>pf_chunk && !spare_embed){
            spare_embed=alloc_shared((size_t)pf_chunk*HIDDEN_SIZE*2);
            spare_ple=alloc_shared((size_t)pf_chunk*PLE_IN_DIM*2);
        }
        for (int p = 0; p < N; p += pf_chunk) {
            int B = std::min(pf_chunk, N - p);
            bool is_last = (p + B == N);
            bool sparse  = (p + B > 2051);
            if(!is_last){
                upcoming=ids.data()+p+B;
                upcoming_n=std::min(pf_chunk,N-p-B);
            }
            forward_target(ids.data() + p, B, false, sparse, p, is_last);
            if(!is_last){
                if(upcoming)std::abort();
                // forward_target has now waited for all reads of the old pair.
                id<MTLBuffer> old=b_emb_in;
                b_emb_in=spare_embed;
                spare_embed=old;
                old=b_ple_emb;
                b_ple_emb=spare_ple;
                spare_ple=old;
                prepared_input=true;
            }
            if (has_dflash && p + B > df_win_start) {
                @autoreleasepool {
                    int skip = std::max(0, df_win_start - p);
                    id<MTLCommandBuffer> cb = [queue commandBuffer];
                    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
                    encode_dflash2_commit_ctx(enc, B - skip, (size_t)skip, p + skip);
                    [enc endEncoding];
                    commit_and_wait(cb);
                    df_ctx_len = p + B;
                }
            }
            cur_pos = p + B;
            if(cur_pos%8192==0 || cur_pos==N) {
                std::fprintf(stderr,"Processed %d/%d at %.3f s; GPU %.3f s\n",cur_pos,N,now_sec(),accum_gpu_sec);
                std::fflush(stderr);
            }
        }
        if(staging_file)std::fprintf(stderr,"Command overlap %.9f s\n",gpu_overlap);
        if(staging_file)std::fprintf(stderr,"Bulk layer reads %d in %.6f seconds\n",bulk_calls,read_seconds);
        if(staging_file)std::fprintf(stderr,"Prefill expert reads %llu bytes %llu\n",(unsigned long long)disk_reads,(unsigned long long)disk_bytes);
        return reinterpret_cast<const int64_t*>(b_out_ids.contents)[0];
    }

    std::vector<int64_t> generate_nospec(
        const std::vector<int64_t>& prompt_ids, int max_new,
        const std::vector<int64_t>& stop_ids, double& pf_sec, double& dec_sec,
        bool stream_tokens = false
    ) {
        double t0 = now_sec();
        int64_t tok = prefill(prompt_ids);
        pf_sec = now_sec() - t0;

        std::vector<int64_t> out;
        out.reserve(max_new);
        auto is_stop = [&](int64_t t) { return std::find(stop_ids.begin(), stop_ids.end(), t) != stop_ids.end(); };
        out.push_back(tok);
        if (stream_tokens) { std::printf("T %lld\n", (long long)tok); std::fflush(stdout); }
        if (is_stop(tok) || max_new <= 1) { dec_sec = 1e-9; return out; }

        double td0 = now_sec();
        while ((int)out.size() < max_new && cur_pos + 1 < max_seq) {
            bool sparse = (cur_pos + 1 > 2051);
            forward_target(&tok, 1, false, sparse, cur_pos, true);
            tok = reinterpret_cast<const int64_t*>(b_out_ids.contents)[0];
            cur_pos += 1;
            out.push_back(tok);
            if (stream_tokens) { std::printf("T %lld\n", (long long)tok); std::fflush(stdout); }
            if (is_stop(tok)) break;
        }
        dec_sec = now_sec() - td0;
        return out;
    }

    std::vector<int64_t> generate_spec(
        const std::vector<int64_t>& prompt_ids, int max_new,
        const std::vector<int64_t>& stop_ids, bool use_prompt_lookup,
        double& pf_sec, double& dec_sec, double& avg_accept,
        bool stream_tokens = false
    ) {
        double t0 = now_sec();
        int64_t anchor = prefill(prompt_ids);
        pf_sec = now_sec() - t0;

        std::vector<int64_t> hist = prompt_ids;
        std::vector<int64_t> out;
        out.reserve(max_new);
        auto is_stop = [&](int64_t t) { return std::find(stop_ids.begin(), stop_ids.end(), t) != stop_ids.end(); };
        out.push_back(anchor);
        hist.push_back(anchor);
        if (stream_tokens) { std::printf("T %lld\n", (long long)anchor); std::fflush(stdout); }
        if (is_stop(anchor) || max_new <= 1) { dec_sec = 1e-9; avg_accept = 1.0; return out; }

        SamLookup sam;
        if (use_prompt_lookup) {
            for (int64_t t : hist) sam.extend(t);
        }

        double td0 = now_sec();
        int steps = 0, total_acc = 0;
        std::unordered_map<int64_t,std::vector<int64_t>> substitutions;
        int alignment=0;
        int resume_at=-1;
        std::vector<int64_t> tail, pending, carried;
        int pl_win = 16;
        int64_t draft_blk[128], verify_ids[128];

        while ((int)out.size() < max_new && cur_pos + 8 < max_seq) {
            int T = 8;
            bool got_lookup = false;

            // Align the target's latest suffix with a proposed source transform.
            // Permit differences such as a Markdown fence before the file.
            int pos = -1;
            if (diagnostic) {
                pos = (int)out.size();
            } else if (proposal_width && !proposal.empty()) {
                for (int n=std::min(16,(int)out.size()); n>=3 && pos<0; --n) {
                    int best=INT_MAX;
                    for (int j=n; j<(int)proposal.size(); ++j) {
                        if (std::abs(j-(int)out.size())>=best) continue;
                        if (std::equal(out.end()-n,out.end(),proposal.begin()+j-n)) {
                            best=std::abs(j-(int)out.size());
                            pos=j;
                        }
                    }
                }
            }
            if (pos>=0 && pos<(int)proposal.size() &&
                cur_pos+proposal_width < max_seq) {
                T=std::min(max_verify_T,proposal_width);
                while (T>8 && max_new-(int)out.size()<T/2) T/=2;
                draft_blk[0]=anchor;
                for (int j=1; j<T; ++j) {
                    int i=pos+j-1;
                    draft_blk[j]=i<(int)proposal.size()?proposal[i]:anchor;
                }
                got_lookup=true;
            }

            int copy_start=-1;
            if(!carried.empty()){
                if(!got_lookup && carried.front()==anchor){
                    int width=std::min({(int)carried.size(),max_verify_T,max_new-int(out.size()),max_seq-cur_pos-1});
                    if(width>8){
                        std::copy_n(carried.begin(),width,draft_blk);
                        T=width;got_lookup=true;
                    }
                }
                carried.clear();
            }
            if(resume_at>=0 && !got_lookup){
                int width=1;
                int cap=std::min({128,max_verify_T,max_new-int(out.size()),max_seq-cur_pos-1});
                draft_blk[0]=anchor;
                pending.clear();
                pending.push_back(anchor);
                for(auto token:tail)pending.push_back(token);
                for(int j=resume_at;j<int(prompt_ids.size()) && int(pending.size())<2*cap;j++){
                    auto it=substitutions.find(prompt_ids[j]);
                    if(it==substitutions.end())pending.push_back(prompt_ids[j]);
                    else pending.insert(pending.end(),it->second.begin(),it->second.end());
                }
                width=std::min(cap,int(pending.size()));
                if(width>8){
                    std::copy_n(pending.begin(),width,draft_blk);
                    T=width;got_lookup=true;
                }else pending.clear();
                resume_at=-1;
                tail.clear();
            }
            if(!got_lookup && use_prompt_lookup && !proposal_width && out.size()>=5){
                int n=int(out.size()), m=int(prompt_ids.size()), longest=4, end=-1;
                // Prefer a long suffix. Break ties in favor of a continuation
                // close to the previous prompt position.
                for(int j=5;j<m;j++){
                    int k=0;
                    while(k<j && k<n && k<256 && prompt_ids[j-1-k]==out[n-1-k])++k;
                    if(k>longest || (k==longest && end>=0 &&
                          std::abs(j-n-alignment)<std::abs(end-n-alignment))){
                        longest=k; end=j;
                    }
                }
                if(end>=0){
                    const bool jumped=std::abs(end-n-alignment)>128;
                    alignment=end-n;
                    int src=end-longest-1, dst=n-longest;
                    // Accept a single-token substitution only between two
                    // matching runs. New text may occupy several token IDs.
                    if(src>=5){
                        for(int len=1;len<=6 && dst>=len+5;len++){
                            if(!std::equal(prompt_ids.begin()+src-5,prompt_ids.begin()+src,
                                           out.begin()+dst-len-5))continue;
                            substitutions[prompt_ids[src]]=std::vector<int64_t>(out.begin()+dst-len,out.begin()+dst);
                            local_words.expand(prompt_ids,prompt_ids[src],substitutions);
                            break;
                        }
                    }
                    int cap=std::min({((substitutions.empty() && longest<32)?32:128),max_verify_T,max_new-n,max_seq-cur_pos-1});
                    int width=1;
                    draft_blk[0]=anchor;
                    for(int j=end;j<m && width<cap;j++){
                        auto it=substitutions.find(prompt_ids[j]);
                        if(it==substitutions.end())draft_blk[width++]=prompt_ids[j];
                        else for(auto token:it->second)if(width<cap)draft_blk[width++]=token;
                    }
                    if(width>8){
                        T=(jumped && longest<16 && substitutions.empty())?8:width; got_lookup=true;
                        if(substitutions.empty())copy_start=end;
                    }
                }
            }
            if (!got_lookup) {
                if (!has_dflash) break;
                T = 8;
                dflash2_draft(anchor, df_ctx_len, draft_blk);
                float joint=1.0f;
                for(int i=0;i<7;i++){
                    joint*=df_cb_store.probability[i];
                    if(joint<(0.28f+i*0.04f)){ T=i+1; break; }
                }
            }

            if(!got_lookup)T=std::min(T,max_new-int(out.size()));
            bool sparse = (cur_pos + T > 2051);

            if (diagnostic) {
                enable_expert_profiler();
                std::memset(b_exp_hist.contents,0,b_exp_hist.length);
            }
            forward_target(draft_blk, T, true, sparse, cur_pos, true);
            if (diagnostic) {
                auto* bins=static_cast<uint32_t*>(b_exp_hist.contents);
                uint64_t bytes=0, routes=0;
                for (int l=0;l<NUM_LAYERS;l++) for(int e=0;e<NUM_EXPERTS;e++) {
                    int count=bins[l*NUM_EXPERTS+e];
                    if (count) bytes+=layers[l].blob_bytes;
                    routes+=count;
                }
                std::printf("PROFILE %d %llu %llu\n",T,(unsigned long long)routes,(unsigned long long)bytes);
            }
            std::memcpy(verify_ids, b_out_ids.contents, (size_t)T * sizeof(int64_t));

            int n_acc = 1;
            for (int k = 0; k < T - 1; ++k) {
                if (verify_ids[k] == draft_blk[k + 1]) n_acc++;
                else break;
            }
            if(!pending.empty()){
                if(n_acc==T && int(pending.size())>T && pending[T]==verify_ids[T-1]){
                    carried.assign(pending.begin()+T,pending.end());
                }
                pending.clear();
            }
            if(copy_start>=0 && n_acc>=16 && n_acc<T){
                auto old=draft_blk[n_acc], now=verify_ids[n_acc-1];
                auto &dict=local_words.word;
                if(dict.count(old) && dict.count(now) && LocalWords::letter(dict.at(old).back())
                    && LocalWords::letter(dict.at(now).back())){
                    int count=0,start=-1;
                    for(int i=0;i<copy_start;i++)if(prompt_ids[i]==now){count++;start=i;}
                    if(count==1){
                        std::vector<int64_t> rule{now};
                        for(int i=start+1;i<copy_start && rule.size()<6;i++){
                            auto pos=dict.find(prompt_ids[i]);
                            if(pos==dict.end())break;
                            auto &v=pos->second;
                            if(!std::all_of(v.begin(),v.end(),[](char c){return LocalWords::letter(c)||c=='_'||(c>='0'&&c<='9');}))break;
                            rule.push_back(prompt_ids[i]);
                        }
                        substitutions[old]=rule;
                        local_words.expand(prompt_ids,old,substitutions);
                        resume_at=copy_start+n_acc;
                        tail.assign(rule.begin()+1,rule.end());
                    }
                }
            }
            if (got_lookup) {
                if (n_acc == T)         pl_win = std::min(max_verify_T, pl_win * 2);
                else if (n_acc * 2 < T) pl_win = std::max(8, pl_win / 2);
            } else {
                pl_win = 16;
            }

            commit_verify_state(draft_blk, n_acc, cur_pos);
            cur_pos += n_acc;
            if (has_dflash) df_ctx_len = cur_pos;
            steps++;
            total_acc += n_acc;

            bool stopped = false;
            size_t prev_sz = out.size();
            for (int k = 0; k < n_acc && (int)out.size() < max_new; ++k) {
                int64_t tok = verify_ids[k];
                out.push_back(tok);
                hist.push_back(tok);
                if (use_prompt_lookup) sam.extend(tok);
                if (is_stop(tok)) { stopped = true; break; }
            }
            if (stream_tokens && out.size() > prev_sz) {
                std::printf("T ");
                for (size_t k = prev_sz; k < out.size(); ++k)
                    std::printf("%s%lld", (k > prev_sz) ? "," : "", (long long)out[k]);
                std::printf("\n");
                std::fflush(stdout);
            }
            if (stopped) break;
            anchor = verify_ids[n_acc - 1];
        }
        dec_sec = now_sec() - td0;
        avg_accept = (steps > 0) ? ((double)total_acc / steps) : 1.0;
        return out;
    }

    void profile_step_latency() {
        int64_t dummy[16];
        for (int i = 0; i < 16; ++i) dummy[i] = 100 + i;
        auto bench = [&](const char* name, auto fn, int iters) {
            for (int i = 0; i < 2; ++i) fn();
            accum_gpu_sec = 0.0; accum_gpu_cbs = 0;
            double t0 = now_sec();
            for (int i = 0; i < iters; ++i) fn();
            double wall_ms = (now_sec() - t0) * 1000.0 / iters;
            double gpu_ms  = (accum_gpu_sec * 1000.0) / iters;
            std::printf("  [PROFILE] %-22s: wall=%.2f ms | gpu=%.2f ms (%.1f tok/s eq)\n",
                        name, wall_ms, gpu_ms, 1000.0 / wall_ms);
        };
        bench("T=1 dense",      [&]() { forward_target(dummy, 1, false, false, 64, true); }, 10);
        bench("T=8 verify",     [&]() { forward_target(dummy, 8, true,  false, 64, true); }, 6);
        if (has_dflash) {
            int64_t outb[8];
            bench("DFlash2 draft",  [&]() { dflash2_draft(100, 64, outb); }, 10);
            bench("commit(acc=5)",  [&]() { commit_verify_state(dummy, 5, 64); }, 10);
        }
        // Micro-kernel roofline breakdown (ms + effective GB/s!)
        auto bench_gpu = [&](const char* name, double bytes_mb, auto encode_fn, int iters) {
            @autoreleasepool {
                for (int w = 0; w < 2; ++w) {
                    id<MTLCommandBuffer> cb = [queue commandBuffer];
                    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
                    for (int k = 0; k < 4; ++k) encode_fn(enc);
                    [enc endEncoding];
                    commit_and_wait(cb);
                }
                accum_gpu_sec = 0.0;
                id<MTLCommandBuffer> cb = [queue commandBuffer];
                id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
                for (int i = 0; i < iters; ++i) encode_fn(enc);
                [enc endEncoding];
                commit_and_wait(cb);
                double ms = (accum_gpu_sec * 1000.0) / iters;
                double gbps = (bytes_mb > 0 && ms > 0) ? (bytes_mb / ms) : 0.0;
                std::printf("  [MICRO]   %-24s: gpu=%.3f ms (%.1f GB/s)\n", name, ms, gbps);
            }
        };
        const char* pso_chk[] = {
            "lm_sgmma_q6_k", "df_lm_sgmma_q6_k", "sgmma_q4_0_b8_bf16",
            "sgmma_q4_k_b8_bf16", "sgmma_sk_q6_k_bf16", "sgmma_sk_q8_0_f32",
            "moe_gu_sgmma_iq2_xxs", "moe_gu_sgmma_iq3_s", "moe_dn_sgmma_iq3_s"
        };
        for (const char* pn : pso_chk) {
            id<MTLComputePipelineState> st = pso(pn);
            std::printf("  [PSO]     %-24s: maxT=%4lu tgMem=%5lu B simd=%lu\n",
                        pn, (unsigned long)st.maxTotalThreadsPerThreadgroup,
                        (unsigned long)st.staticThreadgroupMemoryLength,
                        (unsigned long)st.threadExecutionWidth);
        }
        bench_gpu("lm_head B=1 (sgMMA)", w_lm_head.nbytes / 1e6, [&](id<MTLComputeCommandEncoder> enc) {
            [enc setComputePipelineState:pso(std::string("lm_sgmma_") + gtype_suffix(w_lm_head.gtype))];
            [enc setBuffer:w_lm_head.buf offset:w_lm_head.offset atIndex:0];
            [enc setBuffer:b_mixed offset:0 atIndex:1];
            [enc setBuffer:b_lm_part_v offset:0 atIndex:2];
            [enc setBuffer:b_lm_part_i offset:0 atIndex:3];
            LmHeadParams lmp{(uint32_t)w_lm_head.row_bytes, 1, VOCAB_SIZE, LM_PARTS};
            [enc setBytes:&lmp length:sizeof(lmp) atIndex:4];
            [enc dispatchThreadgroups:MTLSizeMake(LM_PARTS, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        }, 10);
        bench_gpu("lm_head B=8 (sgMMA)", w_lm_head.nbytes / 1e6, [&](id<MTLComputeCommandEncoder> enc) {
            [enc setComputePipelineState:pso(std::string("lm_sgmma_") + gtype_suffix(w_lm_head.gtype))];
            [enc setBuffer:w_lm_head.buf offset:w_lm_head.offset atIndex:0];
            [enc setBuffer:b_mixed offset:0 atIndex:1];
            [enc setBuffer:b_lm_part_v offset:0 atIndex:2];
            [enc setBuffer:b_lm_part_i offset:0 atIndex:3];
            LmHeadParams lmp{(uint32_t)w_lm_head.row_bytes, 8, VOCAB_SIZE, LM_PARTS};
            [enc setBytes:&lmp length:sizeof(lmp) atIndex:4];
            [enc dispatchThreadgroups:MTLSizeMake(LM_PARTS, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        }, 10);
        if (has_dflash) {
            bench_gpu("df_lm1 B=7 (sgMMA)", w_lm_head.nbytes / 1e6, [&](id<MTLComputeCommandEncoder> enc) {
                [enc setComputePipelineState:pso(std::string("df_lm_sgmma_") + gtype_suffix(w_lm_head.gtype))];
                [enc setBuffer:w_lm_head.buf offset:w_lm_head.offset atIndex:0];
                [enc setBuffer:b_df_xn offset:(size_t)HIDDEN_SIZE * 2 atIndex:1];
                [enc setBuffer:b_df_part_v offset:0 atIndex:2];
                [enc setBuffer:b_df_part_i offset:0 atIndex:3];
                LmHeadParams lmp{(uint32_t)w_lm_head.row_bytes, 7, df_vocab_limit, DF_TOPK_BLOCKS};
                [enc setBytes:&lmp length:sizeof(lmp) atIndex:4];
                [enc dispatchThreadgroups:MTLSizeMake(DF_TOPK_BLOCKS, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            }, 10);
            bench_gpu("df_gu B=8 (sgMMA)", df_layers[0].gu.nbytes / 1e6, [&](id<MTLComputeCommandEncoder> enc) {
                encode_matmul(enc, df_layers[0].gu, b_df_c1, 0, b_df_gu, 0, 8, false);
            }, 20);
        }
        // Also measure L0 MoE routed T=1 (8 experts via 7.5 KB sgMMA!)
        bench_gpu("L0 moe_gu T=1 (sgMMA)", (8.0 * layers[0].dn_off) / 1e6, [&](id<MTLComputeCommandEncoder> enc) {
            MoeParams mp{layers[0].gu_row_bytes, layers[0].dn_row_bytes, layers[0].up_off, layers[0].dn_off};
            int is_t1 = 1;
            [enc setComputePipelineState:pso(std::string("moe_gu_sgmma_") + gtype_suffix(layers[0].gu_type))];
            [enc setBuffer:layers[0].exp_locs offset:0 atIndex:0];
            [enc setBuffer:exp_slabs[0] offset:0 atIndex:1];
            [enc setBuffer:exp_slabs[1] offset:0 atIndex:2];
            [enc setBuffer:exp_slabs[2] offset:0 atIndex:3];
            [enc setBuffer:exp_stage    offset:0 atIndex:4];
            [enc setBuffer:b_topk_ids   offset:0 atIndex:5];
            [enc setBuffer:b_n_act      offset:0 atIndex:6];
            [enc setBuffer:b_exp_off    offset:0 atIndex:7];
            [enc setBuffer:b_sorted_tok offset:0 atIndex:8];
            [enc setBuffer:b_converted  offset:0 atIndex:9];
            [enc setBuffer:b_moe_inter  offset:0 atIndex:10];
            [enc setBytes:&mp length:sizeof(mp) atIndex:11];
            [enc setBytes:&is_t1 length:sizeof(is_t1) atIndex:12];
            [enc dispatchThreadgroups:MTLSizeMake(8, 16, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        }, 20);
        bench_gpu("L0 moe_dn T=1 (sgMMA)", (8.0 * (layers[0].blob_bytes - layers[0].dn_off)) / 1e6, [&](id<MTLComputeCommandEncoder> enc) {
            MoeParams mp{layers[0].gu_row_bytes, layers[0].dn_row_bytes, layers[0].up_off, layers[0].dn_off};
            int is_t1 = 1;
            [enc setComputePipelineState:pso(std::string("moe_dn_sgmma_") + gtype_suffix(layers[0].dn_type))];
            [enc setBuffer:layers[0].exp_locs offset:0 atIndex:0];
            [enc setBuffer:exp_slabs[0] offset:0 atIndex:1];
            [enc setBuffer:exp_slabs[1] offset:0 atIndex:2];
            [enc setBuffer:exp_slabs[2] offset:0 atIndex:3];
            [enc setBuffer:exp_stage    offset:0 atIndex:4];
            [enc setBuffer:b_topk_ids   offset:0 atIndex:5];
            [enc setBuffer:b_n_act      offset:0 atIndex:6];
            [enc setBuffer:b_exp_off    offset:0 atIndex:7];
            [enc setBuffer:b_sorted_tok offset:0 atIndex:8];
            [enc setBuffer:b_sorted_slot offset:0 atIndex:9];
            [enc setBuffer:b_topk_w     offset:0 atIndex:10];
            [enc setBuffer:b_moe_inter  offset:0 atIndex:11];
            [enc setBuffer:b_moe_part8  offset:0 atIndex:12];
            [enc setBytes:&mp length:sizeof(mp) atIndex:13];
            [enc setBytes:&is_t1 length:sizeof(is_t1) atIndex:14];
            [enc dispatchThreadgroups:MTLSizeMake(8, 32, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        }, 20);
        bench_gpu("L0 gdn_qkvz B=1", layers[0].gdn_qkvz.nbytes / 1e6, [&](id<MTLComputeCommandEncoder> enc) {
            encode_matmul(enc, layers[0].gdn_qkvz, b_mixed, 0, b_gdn_qkvz, 0, 1, false);
        }, 20);
        bench_gpu("L0 gdn_qkvz B=8", layers[0].gdn_qkvz.nbytes / 1e6, [&](id<MTLComputeCommandEncoder> enc) {
            encode_matmul(enc, layers[0].gdn_qkvz, b_mixed, 0, b_gdn_qkvz, 0, 8, false);
        }, 20);
        bench_gpu("L0 gdn_out B=1", layers[0].gdn_out.nbytes / 1e6, [&](id<MTLComputeCommandEncoder> enc) {
            encode_matmul(enc, layers[0].gdn_out, b_gdn_core, 0, b_block_out, 0, 1, false);
        }, 20);
        bench_gpu("L0 gdn_out B=8", layers[0].gdn_out.nbytes / 1e6, [&](id<MTLComputeCommandEncoder> enc) {
            encode_matmul(enc, layers[0].gdn_out, b_gdn_core, 0, b_block_out, 0, 8, false);
        }, 20);
        bench_gpu("L0 ahc_down B=1 (Q8_0)", layers[0].ahc_down_inj.nbytes / 1e6, [&](id<MTLComputeCommandEncoder> enc) {
            encode_matmul(enc, layers[0].ahc_down_inj, b_normed, 0, b_hc_down_inj_f32, 0, 1, true);
        }, 20);
        bench_gpu("L0 ahc_up B=1 (Q8_0)", layers[0].ahc_up.nbytes / 1e6, [&](id<MTLComputeCommandEncoder> enc) {
            encode_matmul(enc, layers[0].ahc_up, b_hc_down, 0, b_hc_up, 0, 1, false);
        }, 20);
        bench_gpu("L20 moe_gu T=1 (IQ3_S)", (8.0 * layers[20].dn_off) / 1e6, [&](id<MTLComputeCommandEncoder> enc) {
            MoeParams mp{layers[20].gu_row_bytes, layers[20].dn_row_bytes, layers[20].up_off, layers[20].dn_off};
            int is_t1 = 1;
            [enc setComputePipelineState:pso(std::string("moe_gu_sgmma_") + gtype_suffix(layers[20].gu_type))];
            [enc setBuffer:layers[20].exp_locs offset:0 atIndex:0];
            [enc setBuffer:exp_slabs[0] offset:0 atIndex:1];
            [enc setBuffer:exp_slabs[1] offset:0 atIndex:2];
            [enc setBuffer:exp_slabs[2] offset:0 atIndex:3];
            [enc setBuffer:exp_stage    offset:0 atIndex:4];
            [enc setBuffer:b_topk_ids   offset:0 atIndex:5];
            [enc setBuffer:b_n_act      offset:0 atIndex:6];
            [enc setBuffer:b_exp_off    offset:0 atIndex:7];
            [enc setBuffer:b_sorted_tok offset:0 atIndex:8];
            [enc setBuffer:b_converted  offset:0 atIndex:9];
            [enc setBuffer:b_moe_inter  offset:0 atIndex:10];
            [enc setBytes:&mp length:sizeof(mp) atIndex:11];
            [enc setBytes:&is_t1 length:sizeof(is_t1) atIndex:12];
            [enc dispatchThreadgroups:MTLSizeMake(8, 16, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        }, 20);
        bench_gpu("L0 gdn_rec B=8", 16.0, [&](id<MTLComputeCommandEncoder> enc) {
            [enc setComputePipelineState:pso("k_gdn_recurrence")];
            [enc setBuffer:b_gdn_qkvz offset:0 atIndex:0];
            [enc setBuffer:b_gdn_ba_f32 offset:0 atIndex:1];
            [enc setBuffer:layers[0].gdn_neg_A.buf offset:layers[0].gdn_neg_A.offset atIndex:2];
            [enc setBuffer:layers[0].gdn_dt_bias.buf offset:layers[0].gdn_dt_bias.offset atIndex:3];
            [enc setBuffer:b_gdn_state[0] offset:0 atIndex:4];
            [enc setBuffer:b_gdn_core offset:0 atIndex:5];
            GdnRecParams grp{8, 0, 1};
            [enc setBytes:&grp length:sizeof(grp) atIndex:6];
            [enc dispatchThreadgroups:MTLSizeMake(32, 16, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        }, 20);
        bench_gpu("L0 gdn_rec B=64", 16.0, [&](id<MTLComputeCommandEncoder> enc) {
            [enc setComputePipelineState:pso("k_gdn_recurrence")];
            [enc setBuffer:b_gdn_qkvz offset:0 atIndex:0];
            [enc setBuffer:b_gdn_ba_f32 offset:0 atIndex:1];
            [enc setBuffer:layers[0].gdn_neg_A.buf offset:layers[0].gdn_neg_A.offset atIndex:2];
            [enc setBuffer:layers[0].gdn_dt_bias.buf offset:layers[0].gdn_dt_bias.offset atIndex:3];
            [enc setBuffer:b_gdn_state[0] offset:0 atIndex:4];
            [enc setBuffer:b_gdn_core offset:0 atIndex:5];
            GdnRecParams grp{64, 0, 1};
            [enc setBytes:&grp length:sizeof(grp) atIndex:6];
            [enc dispatchThreadgroups:MTLSizeMake(32, 16, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        }, 10);
        bench_gpu("L0 gdn_qkvz B=64", layers[0].gdn_qkvz.nbytes / 1e6, [&](id<MTLComputeCommandEncoder> enc) {
            encode_matmul(enc, layers[0].gdn_qkvz, b_mixed, 0, b_gdn_qkvz, 0, 64, false);
        }, 10);
        bench_gpu("L0 gdn_out B=64", layers[0].gdn_out.nbytes / 1e6, [&](id<MTLComputeCommandEncoder> enc) {
            encode_matmul(enc, layers[0].gdn_out, b_gdn_core, 0, b_block_out, 0, 64, false);
        }, 10);
        reset_state();
        std::fflush(stdout);
    }

    void print_nvme_stats(double total_sec) {
        uint64_t ple_b = ple_store.stat_ssd_bytes.load();
        uint64_t emb_b = embed_store.stat_ssd_bytes.load();
        uint64_t cb_b  = df_cb_store.stat_ssd_bytes.load();
        uint64_t exp_b = cold_cache.stat_ssd_bytes;
        uint64_t tot_b = ple_b + emb_b + cb_b + exp_b;
        uint64_t ple_tot = ple_store.stat_hits.load() + ple_store.stat_misses.load();
        uint64_t exp_tot = cold_cache.stat_static_hits + cold_cache.stat_lru_hits + cold_cache.stat_ssd_misses;
        double phys_gib = 0.0;
        {
            task_vm_info_data_t tvi{};
            mach_msg_type_number_t cnt = TASK_VM_INFO_COUNT;
            if (task_info(mach_task_self(), TASK_VM_INFO, (task_info_t)&tvi, &cnt) == KERN_SUCCESS) {
                phys_gib = tvi.phys_footprint / 1073741824.0;
            }
        }
        std::printf("[NVMe] SSD read total=%.1f MiB (%.1f MB/s) | PLE=%.1f MiB (hit=%.1f%%) | embed=%.1f MiB | df_cb=%.1f MiB | cold_exp=%.1f MiB (static=%llu, lru=%llu, ssd=%llu, ram_hit=%.2f%%) | phys_footprint=%.2f GiB\n",
                    tot_b / 1048576.0, (total_sec > 0.0) ? (tot_b / 1e6 / total_sec) : 0.0,
                    ple_b / 1048576.0, ple_tot ? (100.0 * ple_store.stat_hits.load() / ple_tot) : 100.0,
                    emb_b / 1048576.0, cb_b / 1048576.0, exp_b / 1048576.0,
                    (unsigned long long)cold_cache.stat_static_hits,
                    (unsigned long long)cold_cache.stat_lru_hits,
                    (unsigned long long)cold_cache.stat_ssd_misses,
                    exp_tot ? (100.0 * (cold_cache.stat_static_hits + cold_cache.stat_lru_hits) / exp_tot) : 100.0,
                    phys_gib);
    }
};

static std::vector<int64_t> parse_i64_csv(const std::string& s) {
    std::vector<int64_t> v;
    std::stringstream ss(s);
    std::string item;
    while (std::getline(ss, item, ',')) {
        if (!item.empty()) v.push_back(std::stoll(item));
    }
    return v;
}

int main(int argc, char** argv) {
    std::string lora_dir;
    std::string model_path   = "./models_hf/iq3_xxs/qwen4_iq.q4iq";
    std::string ple_path     = "./models_hf/iq3_xxs/Qwen4-35B-A3B-ngram-IQ4_NL.gguf";
    std::string dflash_path  = "";
    std::string cvec_path    = "";
    std::string exp_prof     = "./profiles/expert_profile_q4ep.bin";
    std::string dump_prof    = "";
    std::string mode         = "both";
    std::string ids_str      = "151644,872,198,9707,151645,198,151644,77091,198";
    std::string ids_list_str = "";
    std::string ids_file     = "";
    std::string stop_str     = "248046,248044";
    int max_seq = 16384, max_new = 128, kv_mode = -1, reserve_mb = 1024, force_vram = 0, df_vocab = 98304, cold_lru_slots = 0;
    float cvec_scale = 1.0f;
    bool profile_step = false;
    bool serve_stdin = false;

    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        auto next = [&]() -> std::string { return (i + 1 < argc) ? argv[++i] : ""; };
        if      (a == "--model")           model_path   = next();
        else if (a == "--ple-gguf")        ple_path     = next();
        else if (a == "--dflash")          dflash_path  = next();
        else if (a == "--df-vocab")        df_vocab     = std::stoi(next());
        else if (a == "--cvec")            cvec_path    = next();
        else if (a == "--cvec-scale")      cvec_scale   = std::stof(next());
        else if (a == "--expert-profile")  exp_prof     = next();
        else if (a == "--dump-expert-profile") dump_prof = next();
        else if (a == "--profile-step")    profile_step = true;
        else if (a == "--no-wy")           { /* accepted for CLI parity */ }
        else if (a == "--lora") {
            if (!lora_dir.empty()) Hermes::fail("Only one adapter is supported");
            lora_dir = next();
            if (lora_dir.empty()) Hermes::fail("Expected --lora DIR");
        }
        else if (a == "--serve-stdin")     serve_stdin  = true;
        else if (a == "--mode")            mode         = next();
        else if (a == "--ids")             ids_str      = next();
        else if (a == "--ids-list")        ids_list_str = next();
        else if (a == "--ids-file" || a == "--prompts-file") ids_file = next();
        else if (a == "--quiet")           { /* accepted for eval_accuracy.py */ }
        else if (a == "--stop-ids")        stop_str     = next();
        else if (a == "--max-seq")         max_seq      = std::stoi(next());
        else if (a == "--max-new")         max_new      = std::stoi(next());
        else if (a == "--vram-reserve-mb") reserve_mb   = std::stoi(next());
        else if (a == "--force-vram-mb")   force_vram   = std::stoi(next());
        else if (a == "--cold-lru-slots")  cold_lru_slots = std::stoi(next());
        else if (a == "--kv") {
            std::string km = next();
            if      (km == "bf16") kv_mode = 0;
            else if (km == "int8") kv_mode = 1;
            else if (km == "int4") kv_mode = 2;
            else                   kv_mode = -1;
        }
    }

    Qwen4MetalEngine eng;
    eng.df_vocab_limit = df_vocab;
    eng.cold_lru_slots_opt = cold_lru_slots;
    eng.init(model_path, ple_path, dflash_path, cvec_path, exp_prof, max_seq, kv_mode, reserve_mb, force_vram, cvec_scale);
    if (!lora_dir.empty()) eng.adapter.load(eng.device, lora_dir);
    if (!dump_prof.empty()) eng.enable_expert_profiler();
    if (profile_step) eng.profile_step_latency();

    auto stop_ids = parse_i64_csv(stop_str);

    if (serve_stdin) {
        std::vector<int64_t> w_ids = {9707, 1879};
        double wp = 0.0, wd = 0.0, wa = 1.0;
        eng.generate_nospec(w_ids, 4, stop_ids, wp, wd, false);
        if (eng.has_dflash) eng.generate_spec(w_ids, 8, stop_ids, true, wp, wd, wa, false);
        std::printf("READY\n");
        std::fflush(stdout);
        std::string line;
        while (std::getline(std::cin, line)) {
            if (!line.empty() && line.back() == '\r') line.pop_back();
            if (line.empty()) continue;
            if (line == "QUIT") break;
            std::istringstream iss(line);
            std::string cmd, req_mode, req_stops_str, req_ids_str;
            int req_max_new = 512;
            if (!(iss >> cmd >> req_mode >> req_max_new >> req_stops_str >> req_ids_str) || cmd != "GEN") {
                std::printf("ERR bad_request\n");
                std::fflush(stdout);
                continue;
            }
            auto req_prompt = parse_i64_csv(req_ids_str);
            if (req_prompt.empty()) {
                std::printf("ERR empty_prompt\n");
                std::fflush(stdout);
                continue;
            }
            int avail = eng.max_seq - (int)req_prompt.size() - 16;
            if (avail < 1) {
                std::printf("ERR prompt_too_long %zu %d\n", req_prompt.size(), eng.max_seq);
                std::fflush(stdout);
                continue;
            }
            if (req_max_new < 1) req_max_new = 1;
            if (req_max_new > avail) req_max_new = avail;
            auto req_stops = (req_stops_str == "-") ? stop_ids : parse_i64_csv(req_stops_str);

            eng.proposal.clear();
            eng.proposal_width = 0;
            eng.diagnostic = req_mode == "diagnostic";
            if (req_mode == "transform" || eng.diagnostic) {
                std::string extra;
                if (!(iss >> eng.proposal_width >> extra) ||
                    (eng.proposal_width != 8 && eng.proposal_width != 16 &&
                     eng.proposal_width != 32 && eng.proposal_width != 64 && eng.proposal_width != 128)) {
                    std::printf("ERR invalid_width_or_ids\n"); std::fflush(stdout); continue;
                }
                eng.proposal = parse_i64_csv(extra);
                if (std::any_of(eng.proposal.begin(),eng.proposal.end(),
                    [](int64_t x){return x < 0 || x >= VOCAB_SIZE;})) {
                    std::printf("ERR invalid_id\n"); std::fflush(stdout); continue;
                }
            }
            double pf_s = 1e-9, dec_s = 1e-9, avg_acc = 1.0;
            std::vector<int64_t> out;
            if (req_mode == "nospec" || !eng.has_dflash) {
                out = eng.generate_nospec(req_prompt, req_max_new, req_stops, pf_s, dec_s, true);
            } else {
                bool use_pl = (req_mode == "hybrid" || req_mode == "transform");
                out = eng.generate_spec(req_prompt, req_max_new, req_stops, use_pl, pf_s, dec_s, avg_acc, true);
            }
            double pf_tps = (pf_s > 0.0) ? ((double)req_prompt.size() / pf_s) : 0.0;
            double dec_tps = (out.size() > 1 && dec_s > 0.0) ? ((double)(out.size() - 1) / dec_s) : 0.0;
            if(eng.staging_file)std::fprintf(stderr,"Total expert reads %llu bytes %llu\n",(unsigned long long)eng.disk_reads,(unsigned long long)eng.disk_bytes);
            std::printf("DONE %zu %.1f %.1f %.3f\n", out.size(), pf_tps, dec_tps, avg_acc);
            std::fflush(stdout);
        }
        eng.flush_binary_archive();
        return 0;
    }

    std::vector<std::vector<int64_t>> prompts;
    if (!ids_file.empty()) {
        std::ifstream ifs(ids_file);
        if (!ifs) { std::fprintf(stderr, "Cannot open ids-file %s\n", ids_file.c_str()); return 1; }
        std::string line;
        while (std::getline(ifs, line)) {
            if (!line.empty()) prompts.push_back(parse_i64_csv(line));
        }
    } else if (!ids_list_str.empty()) {
        std::stringstream ss(ids_list_str);
        std::string item;
        while (std::getline(ss, item, ';')) {
            if (!item.empty()) prompts.push_back(parse_i64_csv(item));
        }
    } else {
        prompts.push_back(parse_i64_csv(ids_str));
    }

    double run_t0 = now_sec();
    for (size_t pi = 0; pi < prompts.size(); ++pi) {
        const auto& pr = prompts[pi];
        std::printf("=== PROMPT_IDX %zu (%zu tokens) ===\n", pi, pr.size());
        std::vector<int64_t> ns_out, df_out;
        if (mode == "nospec" || mode == "both" || mode == "hybrid-both") {
            double pf_s = 0, dec_s = 0;
            ns_out = eng.generate_nospec(pr, max_new, stop_ids, pf_s, dec_s);
            double dec_tps = (ns_out.size() > 1) ? ((ns_out.size() - 1) / dec_s) : 0.0;
            std::printf("[NOSPEC]  %zu tokens | %.1f tok/s | prefill=%.1f tok/s (ttft=%.3fs) | first 16 ids:",
                        ns_out.size(), dec_tps, pr.size() / pf_s, pf_s);
            for (size_t k = 0; k < std::min<size_t>(16, ns_out.size()); ++k) std::printf(" %lld", (long long)ns_out[k]);
            std::printf("\nALL_NOSPEC_IDS:");
            for (size_t k = 0; k < ns_out.size(); ++k) std::printf("%s%lld", k ? "," : "", (long long)ns_out[k]);
            std::printf("\n");
        }
        if ((mode == "dflash2" || mode == "hybrid" || mode == "both" || mode == "hybrid-both") && eng.has_dflash) {
            double pf_s = 0, dec_s = 0, avg_acc = 1.0;
            bool use_pl = (mode == "hybrid" || mode == "hybrid-both");
            df_out = eng.generate_spec(pr, max_new, stop_ids, use_pl, pf_s, dec_s, avg_acc);
            double dec_tps = (df_out.size() > 1) ? ((df_out.size() - 1) / dec_s) : 0.0;
            std::printf("[%s] %zu tokens | %.1f tok/s | avg_accept=%.3f | prefill=%.1f tok/s (ttft=%.3fs) | first 16 ids:",
                        use_pl ? "HYBRID" : "DFLASH2", df_out.size(), dec_tps, avg_acc, pr.size() / pf_s, pf_s);
            for (size_t k = 0; k < std::min<size_t>(16, df_out.size()); ++k) std::printf(" %lld", (long long)df_out[k]);
            std::printf("\nALL_DFLASH2_IDS:");
            for (size_t k = 0; k < df_out.size(); ++k) std::printf("%s%lld", k ? "," : "", (long long)df_out[k]);
            std::printf("\n");
        }
        if ((mode == "both" || mode == "hybrid-both") && !ns_out.empty() && !df_out.empty()) {
            size_t n = std::min(ns_out.size(), df_out.size());
            size_t match = 0;
            while (match < n && ns_out[match] == df_out[match]) match++;
            std::printf("[PARITY]  %zu/%zu exact match (%s)\n", match, n,
                        (match == n && ns_out.size() == df_out.size()) ? "0-DIFF PASS" : "DIFF");
        }
        std::fflush(stdout);
    }
    eng.flush_binary_archive();
    eng.print_nvme_stats(now_sec() - run_t0);
    if (!dump_prof.empty()) eng.dump_expert_profile(dump_prof);
    return 0;
}
