import pytest

from utils import read_cycle_from_nculog


@pytest.mark.parametrize("name, launches", [
    ("ppu0010_bf16_grouped_deep_gemm_contiguous", 1),
    ("ppu0015_m_grouped_bf16_nt_indirect", 1),
    ("ppu0015_m_grouped_bf16_nn_nopad", 1),
    ("ppu0015_k_grouped_bf16_nopad_wgrad", 1),
    ("ppu0015_k_grouped_bf16_nopad_wgrad", 2),
])
def test_grouped_acu_metrics(tmp_path, name, launches):
    log = tmp_path / "acu.log"
    log.write_text("".join(
        f"{name} Device 0\nce__cycles_elapsed.max {cycles}\n"
        f"cu__we_pipe_tensor_cycles_active.avg.pct_of_peak_sustained_elapsed 45\n"
        f"dram__bytes_read.sum.pct_of_peak_sustained_elapsed 20\nppu__time_duration.sum ns {ns}\n"
        for cycles, ns in [(100, 1200), (25, 300)][:launches]
    ))
    cycles, _, detail, _, duration = read_cycle_from_nculog(log)
    assert cycles == sum(detail.values()) == (100 if launches == 1 else 125)
    assert duration == pytest.approx(1.2 if launches == 1 else 1.5)
