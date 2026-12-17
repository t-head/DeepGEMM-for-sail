#include <deep_gemm/impls/activation_quant.cuh>
#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>

namespace {
constexpr int Columns = 2048;
constexpr int Rows = 33;
constexpr int Capacity = 40;  // Seven inactive warps in the last batch.
constexpr int8_t Unwritten = -99;
constexpr float Values[] = {127, -3.5f, -2.5f, -1.5f, -0.5f, 0.5f, 1.5f, 2.5f, 3.5f,
                            2.484375f, 2.515625f, -2.484375f, -2.515625f};
// Independent of both the device conversion and the PyTorch reference.
constexpr int8_t Codes[] = {127, -4, -2, -2, 0, 0, 2, 2, 4, 2, 3, -2, -3};
constexpr int Width = sizeof(Codes) / sizeof(Codes[0]);
static_assert(Width == sizeof(Values) / sizeof(Values[0]));

struct Batch {
    alignas(16) __ppu_bfloat16 input[Capacity * Columns];
    alignas(8) int8_t output[Capacity * Columns];
    float scales[Capacity];
    uint32_t rows;
};

template <bool WarpRows>
__global__ __launch_bounds__(256) void quantize(Batch* batch) {
    deep_gemm::int8_quant_activated<Columns, 256, WarpRows>(
        batch->input, batch->output, batch->scales, &batch->rows);
}

void check(hggcError_t status) {
    if (status != hggcSuccess) {
        std::fprintf(stderr, "A2 device error: %s\n", hggcGetErrorString(status));
        std::exit(1);
    }
}
}  // namespace

int main(int argc, char** argv) {
    if (argc != 3 || (std::strcmp(argv[2], "cta") && std::strcmp(argv[2], "warp")))
        return 2;
    check(hggcSetDevice(std::atoi(argv[1])));
    Batch host{};
    host.rows = Rows;
    std::fill_n(host.input, Capacity * Columns, __float2bfloat16(0.0f));
    std::fill_n(host.output, Capacity * Columns, Unwritten);
    std::fill_n(host.scales, Capacity, -1.0f);
    int8_t expected[Capacity * Columns]{};
    std::fill_n(expected + Rows * Columns, (Capacity - Rows) * Columns, Unwritten);
    float scales[Capacity];
    for (int row = 0; row < Capacity; ++row) {
        const bool zero = row % 3 == 1;
        scales[row] = row >= Rows ? -1.0f : (zero ? 1.0e-10f * (1.0f / 127.0f) : 1.0f);
        if (zero || row >= Rows)
            continue;
        // 9 * (1/127) and 9 / 127 differ by one FP32 ULP.
        if (row % 3 == 2) {
            scales[row] = 9.0f * (1.0f / 127.0f);
            const int start = row * Columns;
            host.input[start] = __float2bfloat16(9.0f);
            host.input[start + 1] = __float2bfloat16(4.5f);
            host.input[start + 2] = __float2bfloat16(-4.5f);
            expected[start] = 127;
            expected[start + 1] = 64;
            expected[start + 2] = -64;
            continue;
        }
        // Alternate the peak between the head and tail to exercise the amax reduction.
        const int start = row * Columns + (row % 2 ? 0 : Columns - Width);
        for (int i = 0; i < Width; ++i)
            host.input[start + i] = __float2bfloat16(Values[i]);
        std::copy_n(Codes, Width, expected + start);
    }

    Batch* device;
    check(hggcMalloc(reinterpret_cast<void**>(&device), sizeof(host)));
    check(hggcMemcpy(device, &host, sizeof(host), hggcMemcpyHostToDevice));
    // One block forces grid-stride reuse in both specializations.
    if (std::strcmp(argv[2], "warp") == 0)
        quantize<true><<<1, 256>>>(device);
    else
        quantize<false><<<1, 256>>>(device);
    check(hggcGetLastError());
    check(hggcMemcpy(&host, device, sizeof(host), hggcMemcpyDeviceToHost));
    check(hggcFree(device));

    for (int row = 0; row < Capacity; ++row) {
        if (host.scales[row] != scales[row]) {
            std::fprintf(stderr, "%s row %d scale: got %.9g, expected %.9g\n",
                         argv[2], row, host.scales[row], scales[row]);
            return 1;
        }
        for (int col = 0; col < Columns; ++col) {
            const int i = row * Columns + col;
            if (host.output[i] != expected[i]) {
                std::fprintf(stderr, "%s row %d col %d: got %d, expected %d\n",
                             argv[2], row, col, host.output[i], expected[i]);
                return 1;
            }
        }
    }
    return 0;
}
