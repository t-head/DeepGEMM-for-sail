#pragma once

#include <cstdint>
#include <cstring>
#include <hggc.h>
#include <hggc_runtime_api.h>
#include <c10/util/Exception.h>
#include "exception.hpp"

namespace deep_gemm {

// Private HGGC copy-stream ABI, verified on SDK 2.2.0-663c22. The UUID,
// slot order and calling convention form a single contract. Size alone
// cannot establish compatibility. Revalidate before adding another ABI.
class HggcCopyEngine {
    // HGeitPccl is append-only for HG_EIT_ID_PCCL. Use the HG driver
    // calling convention for both slots, even with a runtime stream handle.
    enum Channel : int { Copy = 1, Peer = 2 };
    struct CopyEngineApi {
        uint32_t size;
        void* reserved_before_create[5];
        HGresult (HGGCAPI *create)(HGstream*, unsigned int);
        void* reserved_before_hint[4];
        HGresult (HGGCAPI *hint)(HGstream, Channel, uint32_t);
    };

    static const CopyEngineApi* copy_engine_api() {
        static const auto* api = []() -> const CopyEngineApi* {
            int version = 0;
            // SDK 2.2.0 reports 13030 natively and 13000 through its compatibility runtime.
            if (hggcRuntimeGetVersion(&version) != hggcSuccess || version != HGGCRT_VERSION ||
                (version != 13030 && version != 13000))
                return nullptr;
            constexpr unsigned char bytes[] = {
                0xc1, 0xad, 0x39, 0x08, 0xed, 0x14, 0x4e, 0x3d,
                0xb6, 0x58, 0x78, 0x3c, 0xa4, 0xbc, 0x01, 0xae};
            hggcUUID_t uuid{};
            static_assert(sizeof(uuid) == sizeof(bytes));
            std::memcpy(&uuid, bytes, sizeof(uuid));
            const void* address = nullptr;
            if (hggcGetExportTable(&address, &uuid) != hggcSuccess)
                return nullptr;
            const auto* table = static_cast<const CopyEngineApi*>(address);
            if (!table || table->size < sizeof(CopyEngineApi) || !table->create || !table->hint)
                return nullptr;
            return table;
        }();
        return api;
    }

  public:
    static bool available() { return copy_engine_api() != nullptr; }

    static void create(hggcStream_t* stream, int channel) {
        constexpr unsigned int copy_stream = 1u << 16;
        const auto* api = copy_engine_api();
        TORCH_CHECK(api, "HGGC copy-engine extension unavailable or unsupported ABI");
        HGstream handle = nullptr;
        DG_HGGC_DRIVER_CHECK(api->create(&handle, HG_STREAM_NON_BLOCKING | copy_stream));
        *stream = reinterpret_cast<hggcStream_t>(handle);  // Caller owns it even if a hint fails.
        DG_HGGC_DRIVER_CHECK(api->hint(handle, Copy, channel));
        DG_HGGC_DRIVER_CHECK(api->hint(handle, Peer, channel));
    }
};

} // namespace deep_gemm
