// SPDX-FileCopyrightText: Copyright 2024-2026 shadPS4 Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

#include <cstdlib>
#include <cstring>
#include <mutex>
#include <string>
#include <unordered_set>
#include <vector>
#include <boost/container/small_vector.hpp>
#include "common/alignment.h"
#include "common/assert.h"
#include "common/scope_exit.h"
#include "core/kernel/dynlib.h"
#include "core/libraries/kernel/memory.h"
#include "core/libraries/kernel/threads/pthread.h"
#include "core/libraries/libs.h"
#include "core/tls.h"

namespace Libraries::Kernel {

extern thread_local Pthread* g_curthread;

static constexpr size_t TlsTcbSize = 0x40;
static constexpr size_t TlsTcbAlign = 0x20;

static std::shared_mutex RtldLock;
static std::atomic<u32> g_tls_generation{1};

// TLS blocks made with the host's malloc (before the game's heap was known, or when it returned
// null): they go back to the host's free, not the game's.
static std::mutex g_host_tls_mutex;
static std::unordered_set<void*> g_host_tls_blocks;

static void* AllocateHostTls(size_t size) {
    void* block = std::malloc(size);
    if (block) {
        std::scoped_lock lk{g_host_tls_mutex};
        g_host_tls_blocks.insert(block);
    }
    return block;
}

void IncrementTlsGeneration() {
    ++g_tls_generation;
}

// The generation at which each TLS module index was last unloaded. Indices are reused, so a
// thread whose DTV is older than this still holds the old module's block at that index, whichever
// module has it now. Guarded by sx_bind.
static std::vector<u32> g_tls_unload_generation;

void NoteTlsModuleUnloaded(u32 modid) {
    if (g_tls_unload_generation.size() <= modid) {
        g_tls_unload_generation.resize(modid + 1);
    }
    g_tls_unload_generation[modid] = ++g_tls_generation;
}

static void* AllocateTls(Core::DynlibsInfo& dl, bool is_primary) {
    static constexpr size_t TcbSize = 0x40;
    static constexpr size_t TlsAllocAlign = 0x20;
    const size_t total_tls_size = Common::AlignUp(dl.tls_static_size, TlsAllocAlign) + TcbSize;

    static constexpr VAddr KernelAllocBase = 0x881000000ULL;

    void* addr_out{reinterpret_cast<void*>(KernelAllocBase)};
    if (is_primary) {
        const size_t tls_aligned = Common::AlignUp(total_tls_size, 16_KB);
        const int ret = sceKernelMapNamedFlexibleMemory(
            reinterpret_cast<VAddr*>(&addr_out), tls_aligned, 3, 0, "SceKernelPrimaryTcbTls");
        ASSERT_MSG(ret == 0, "Unable to allocate TLS+TCB for the primary thread");
    } else if (dl.heap_api && dl.heap_api->heap_malloc) {
        addr_out = dl.heap_api->heap_malloc(total_tls_size);
    } else {
        addr_out = AllocateHostTls(total_tls_size);
    }
    return addr_out;
}

static void FreeTls(Core::DynlibsInfo& dl, void* pointer) {
    {
        std::scoped_lock lk{g_host_tls_mutex};
        if (g_host_tls_blocks.erase(pointer)) {
            std::free(pointer);
            return;
        }
    }
    if (dl.heap_api && dl.heap_api->heap_free) {
        dl.heap_api->heap_free(pointer);
    } else {
        std::free(pointer);
    }
}

static void AllocateDtv(Core::DynlibsInfo& dl, Core::Tcb& tcb) {
    std::scoped_lock lk{dl.sx_bind};
    auto* dtv = new Core::DtvEntry[dl.tls_max + 2]{};
    dtv[0].counter = g_tls_generation.load();
    dtv[1].counter = dl.tls_max;
    auto* tls_end = reinterpret_cast<u8*>(&tcb);
    for (const auto& entry : dl.list_main) {
        const auto& tls = entry.obj->tls;
        if (tls.offset != 0) {
            auto* dest = tls_end - tls.offset;
            std::memcpy(dest, reinterpret_cast<const void*>(tls.image_virtual_addr),
                        tls.init_image_size);
            dtv[tls.modid + 1].pointer = dest;
        }
    }
    tcb.tcb_dtv = dtv;
}

Core::Tcb* TcbCtor(Pthread* thread, int initial) {
    std::scoped_lock lk{RtldLock};

    auto& dl = Core::CurProc().p_dynlib;
    auto* addr_out = AllocateTls(dl, initial);
    ASSERT_MSG(addr_out, "Unable to allocate guest TCB");

    const auto static_tls_size = dl.tls_static_size;
    auto* tcb = reinterpret_cast<Core::Tcb*>(static_cast<u8*>(addr_out) + static_tls_size);
    memset(addr_out, 0, static_tls_size);
    memset(tcb, 0, sizeof(Core::Tcb));
    tcb->tcb_self = tcb;
    tcb->tcb_canary = 0xDEADBEEF54321ABC;
    AllocateDtv(dl, *tcb);

    if (tcb) {
        tcb->tcb_thread = thread;
        tcb->tcb_fiber = nullptr;
    }
    return tcb;
}

void InitializePrimaryThreadTls() {
    g_tls_generation = 1;
    auto* thread = g_curthread;
    ASSERT_MSG(thread && !thread->tcb, "Primary thread TLS is already initialized");
    thread->tcb = TcbCtor(thread, 1 /* primary thread TLS */);
    ASSERT_MSG(thread->tcb, "Unable to initialize primary thread TLS");
    Core::InitializeTLS();
}

void TcbDtor(Core::Tcb* oldtls) {
    if (!oldtls) {
        return;
    }
    std::scoped_lock lk{RtldLock};
    auto* dtv_table = oldtls->tcb_dtv;

    auto& dl = Core::CurProc().p_dynlib;
    const u32 num_dtvs = dtv_table[1].counter;

    const u32 static_tls_size = dl.tls_static_size;
    u8* tls_base = (u8*)oldtls - static_tls_size;

    // Module indices run from 1 to num_dtvs; entry i + 1 holds module i's block.
    for (u32 i = 1; i <= num_dtvs; i++) {
        u8* dtv_ptr = dtv_table[i + 1].pointer;
        if (dtv_ptr && (dtv_ptr < tls_base || (const u8*)oldtls < dtv_ptr)) {
            FreeTls(dl, dtv_ptr);
        }
    }
    delete[] dtv_table;

    FreeTls(dl, tls_base);
}

struct TlsIndex {
    u64 ti_module;
    u64 ti_offset;
};

void* PS4_SYSV_ABI TlsGetAddr(TlsIndex* index) {
    auto& dl = Core::CurProc().p_dynlib;
    const auto module_index = index->ti_module;
    const auto offset = index->ti_offset;
    // Blocks of unloaded modules, freed once sx_bind is released (SCOPE_EXIT runs after lk's
    // destructor): heap_free is guest code too, see below.
    boost::container::small_vector<u8*, 4> stale_blocks;
    SCOPE_EXIT {
        for (u8* block : stale_blocks) {
            FreeTls(dl, block);
        }
    };
    std::unique_lock lk{dl.sx_bind};

    if (module_index == 0 || module_index > dl.tls_max) {
        return nullptr;
    }

    const Core::LibraryInfo* module = nullptr;
    for (const auto& obj : dl.objects) {
        if (obj.tls.modid == module_index) {
            module = &obj;
            break;
        }
    }
    if (!module) {
        return nullptr;
    }

    auto* tcb = Core::GetTcbBase();
    auto* dtv_table = tcb->tcb_dtv;
    const u32 tls_generation = g_tls_generation.load();
    if (dtv_table[0].counter != tls_generation) {
        // Generation counter changed, a dynamic module was either loaded or unloaded.
        const u32 old_num_dtvs = dtv_table[1].counter;
        const u32 dtv_generation = dtv_table[0].counter;
        for (u32 i = 1; i <= old_num_dtvs; ++i) {
            u8* ptr = dtv_table[i + 1].pointer;
            if (!ptr) {
                continue;
            }
            const bool still_loaded = std::ranges::any_of(
                dl.objects, [i](const Core::LibraryInfo& obj) { return obj.tls.modid == i; });
            const bool unloaded_since =
                i < g_tls_unload_generation.size() && g_tls_unload_generation[i] > dtv_generation;
            if (!still_loaded || unloaded_since) {
                stale_blocks.push_back(ptr);
                dtv_table[i + 1].pointer = nullptr;
            }
        }
        if (dl.tls_max != old_num_dtvs) {
            auto* new_dtv_table = new Core::DtvEntry[dl.tls_max + 2]{};
            const u32 copy_count = std::min(old_num_dtvs, dl.tls_max);
            std::memcpy(new_dtv_table + 2, dtv_table + 2, copy_count * sizeof(Core::DtvEntry));
            new_dtv_table[0].counter = tls_generation;
            new_dtv_table[1].counter = dl.tls_max;
            delete[] dtv_table;

            // Update TCB pointer.
            tcb->tcb_dtv = new_dtv_table;
            dtv_table = new_dtv_table;
        } else {
            dtv_table[0].counter = tls_generation;
        }
    }

    if (u8* addr = dtv_table[module_index + 1].pointer) {
        return addr + offset;
    }
    // LibraryInfo was just loaded by above code. Allocate TLS block for it.
    const u32 image_size = module->tls.image_size;
    const std::string module_name = module->name;
    const auto malloc_fn = dl.heap_api ? dl.heap_api->heap_malloc : nullptr;
    // The game's heap is guest code, which may wait for locks of its own: called with sx_bind
    // held, a thread holding one of those and waiting for sx_bind would never let it go.
    lk.unlock();
    u8* dest{};
    if (malloc_fn) {
        dest = reinterpret_cast<u8*>(malloc_fn(image_size));
        if (!dest) {
            // Seen with libc.prx's own block (Bloodborne, ThinLTO builds): the game's heap
            // returned null for 1184 bytes. The block works the same anywhere in memory.
            LOG_WARNING(Core_Linker,
                        "The game's heap returned null for the TLS block of {} (index {}, {} "
                        "bytes); allocating it on the host",
                        module_name, module_index, image_size);
        }
    }
    if (!dest) {
        dest = reinterpret_cast<u8*>(AllocateHostTls(image_size));
        ASSERT_MSG(dest, "Allocating the TLS block of {} (index {}, {} bytes) failed", module_name,
                   module_index, image_size);
    }
    lk.lock();
    // The game's heap may have loaded or unloaded modules meanwhile, which can replace this
    // thread's DTV, and if it used this module's TLS itself, a nested call already made the
    // block and the heap may have kept state in it: that one stays, and this one goes back.
    dtv_table = Core::GetTcbBase()->tcb_dtv;
    module = nullptr;
    for (const auto& obj : dl.objects) {
        if (obj.tls.modid == module_index) {
            module = &obj;
            break;
        }
    }
    u8* made = module_index <= dtv_table[1].counter ? dtv_table[module_index + 1].pointer : nullptr;
    if (made || !module || module->tls.image_size != image_size) {
        lk.unlock();
        FreeTls(dl, dest);
        return made ? made + offset : nullptr;
    }
    const u32 init_image_size = module->tls.init_image_size;
    const u8* src = reinterpret_cast<const u8*>(module->tls.image_virtual_addr);
    std::memcpy(dest, src, init_image_size);
    std::memset(dest + init_image_size, 0, image_size - init_image_size);
    dtv_table[module_index + 1].pointer = dest;
    return dest + offset;
}

void RegisterRtld(HleModuleDefinition& module) {
    auto& lib = module.AddLibrary("libkernel", 1, "libkernel");
    lib.Export<&TlsGetAddr>("vNe1w4diLCs");
}

} // namespace Libraries::Kernel
