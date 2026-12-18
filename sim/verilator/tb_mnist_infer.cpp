// =============================================================================
// tb_mnist_infer.cpp - Real-task Graph Mode demo: MNIST digit classification
//
// Loads compiled Graph Mode artifacts (program/tdesc/ddr_image/io_meta),
// injects real INT8 input samples from eval_samples.bin at the compiler's
// input DDR address, runs the NPU for every sample, and:
//   - checks bit-exact logits against Python INT8 reference (int8_ref_logits.bin)
//   - writes npu_logits.bin / npu_predictions.bin for accuracy reporting
//   - records per-sample performance counters (perf.csv)
//   - records an instruction-level trace for sample 0 (trace.csv)
// =============================================================================
#include <cstdio>
#include <cstdlib>
#include <cstdint>
#include <cstring>
#include <vector>
#include <string>
#include <fstream>
#include <sstream>
#include <algorithm>

#include "Vonnx_sim_top.h"
#include "verilated.h"
#include "verilated_vcd_c.h"

#include "../../include/graph_isa.h"
#include "../../include/ddr_graph.h"

// =============================================================================
// DDR Memory Model
// =============================================================================
static constexpr size_t DDR_SIZE = 16 * 1024 * 1024;
static uint8_t ddr_mem[DDR_SIZE];

// =============================================================================
// Simulation state
// =============================================================================
static vluint64_t sim_time = 0;
static uint64_t   g_cycles = 0;
static Vonnx_sim_top* dut = nullptr;
static VerilatedVcdC* tfp = nullptr;
static std::string g_datadir = "build/graph_mnist";
static std::ofstream g_trace_file;
static bool g_trace_active = false;
static int  g_trace_sample = 0;
static uint64_t g_trace_cycle_base = 0;

static void tick() {
    dut->clk = 0;
    dut->eval();
    if (tfp) tfp->dump(sim_time++);
    dut->clk = 1;
    dut->eval();
    if (tfp) tfp->dump(sim_time++);
    g_cycles++;
}

// =============================================================================
// File helpers
// =============================================================================
static bool read_file_bytes(const std::string& path, std::vector<uint8_t>& out) {
    FILE* f = fopen(path.c_str(), "rb");
    if (!f) return false;
    fseek(f, 0, SEEK_END);
    long sz = ftell(f);
    fseek(f, 0, SEEK_SET);
    if (sz < 0) { fclose(f); return false; }
    out.resize((size_t)sz);
    size_t rd = fread(out.data(), 1, out.size(), f);
    fclose(f);
    return rd == out.size();
}

static bool load_file_to_ddr(const std::string& path, uint32_t ddr_offset) {
    FILE* f = fopen(path.c_str(), "rb");
    if (!f) return false;
    fseek(f, 0, SEEK_END);
    long sz = ftell(f);
    fseek(f, 0, SEEK_SET);
    if (sz < 0 || (size_t)sz > DDR_SIZE - ddr_offset) { fclose(f); return false; }
    size_t rd = fread(ddr_mem + ddr_offset, 1, (size_t)sz, f);
    fclose(f);
    return rd == (size_t)sz;
}

// =============================================================================
// SRAM helpers
// =============================================================================
static void sram0_write(uint16_t addr, uint8_t data) {
    dut->tb_sram0_wr_en = 1;
    dut->tb_sram0_wr_addr = addr;
    dut->tb_sram0_wr_data = data;
    tick();
    dut->tb_sram0_wr_en = 0;
}

static uint8_t sram0_read(uint16_t addr) {
    dut->tb_sram0_rd_en = 1;
    dut->tb_sram0_rd_addr = addr;
    tick();
    dut->tb_sram0_rd_en = 0;
    tick();
    return dut->tb_sram0_rd_data;
}

static void reset_dut(int cycles = 10) {
    dut->rst_n = 0;
    for (int i = 0; i < cycles; i++) tick();
    dut->rst_n = 1;
    for (int i = 0; i < 5; i++) tick();
}

// =============================================================================
// Program / descriptor / meta
// =============================================================================
static std::vector<uint8_t> g_program;
static std::vector<uint8_t> g_tdesc;
static int g_num_instrs = 0;
static int g_num_descs = 0;

static void load_program_into_dut() {
    for (int i = 0; i < g_num_instrs; i++) {
        uint32_t w0, w1, w2, w3;
        memcpy(&w0, g_program.data() + i * 16 + 0, 4);
        memcpy(&w1, g_program.data() + i * 16 + 4, 4);
        memcpy(&w2, g_program.data() + i * 16 + 8, 4);
        memcpy(&w3, g_program.data() + i * 16 + 12, 4);
        dut->prog_wr_en   = 1;
        dut->prog_wr_addr = i;
        dut->prog_wr_data[0] = w0;
        dut->prog_wr_data[1] = w1;
        dut->prog_wr_data[2] = w2;
        dut->prog_wr_data[3] = w3;
        tick();
    }
    dut->prog_wr_en = 0;
}

static void load_tdesc_into_dut() {
    for (int i = 0; i < g_num_descs; i++) {
        dut->tdesc_wr_en   = 1;
        dut->tdesc_wr_addr = i;
        for (int w = 0; w < 8; w++) {
            uint32_t val;
            memcpy(&val, g_tdesc.data() + i * 32 + w * 4, 4);
            dut->tdesc_wr_data[w] = val;
        }
        tick();
    }
    dut->tdesc_wr_en = 0;
}

struct IoMeta {
    uint32_t input_ddr_addr = 0;
    int input_size = 0;
    uint32_t output_ddr_addr = DDR_GRAPH_IO_BASE;
    int output_size = 0;
    bool runtime_replaceable = false;
};

static bool load_io_meta(const std::string& path, IoMeta& io) {
    std::ifstream f(path);
    if (!f.is_open()) return false;
    std::string line;
    while (std::getline(f, line)) {
        if (!line.empty() && line.back() == '\r') line.pop_back();
        size_t pos = line.find('=');
        if (pos == std::string::npos) continue;
        std::string key = line.substr(0, pos);
        std::string val = line.substr(pos + 1);
        if (key == "input_ddr_addr") io.input_ddr_addr = (uint32_t)std::stoul(val);
        else if (key == "input_size") io.input_size = std::stoi(val);
        else if (key == "output_ddr_addr") io.output_ddr_addr = (uint32_t)std::stoul(val);
        else if (key == "output_size") io.output_size = std::stoi(val);
        else if (key == "input_runtime_replaceable") io.runtime_replaceable = (val == "1");
    }
    return io.input_size > 0 && io.output_size > 0;
}

// =============================================================================
// Trace helper
// =============================================================================
static void trace_log(uint64_t cycle, int pc, int opcode, const char* event) {
    if (!g_trace_active) return;
    g_trace_file << cycle << "," << pc << "," << opcode << "," << event << "\n";
}

// =============================================================================
// DMA shim handler
// =============================================================================
static void handle_dma(int sample_idx) {
    if (!dut->dma_cmd_captured) return;

    uint32_t ddr_addr  = dut->dma_ddr_addr;
    uint16_t sram_addr = dut->dma_sram_addr;
    uint16_t length    = dut->dma_length;
    bool     store     = dut->dma_direction; // 1=SRAM->DDR
    bool     strided   = dut->dma_strided;

    if (g_trace_active) {
        trace_log(g_cycles - g_trace_cycle_base, dut->graph_pc, dut->graph_last_op,
                  store ? "dma_store" : "dma_load");
    }
    if (sample_idx == 0) {
        printf("  DMA %s: ddr=0x%08x sram=0x%04x len=%u%s\n",
               store ? "STORE" : "LOAD", ddr_addr, sram_addr, length,
               strided ? " (strided)" : "");
    }

    if (strided) {
        uint32_t stride  = dut->dma_stride;
        uint16_t count   = dut->dma_count;
        uint16_t blk_len = dut->dma_block_len;
        uint32_t ddr_off = ddr_addr;
        uint16_t sram_off = sram_addr;
        for (int b = 0; b < count; b++) {
            for (int j = 0; j < blk_len; j++) {
                if (store) ddr_mem[ddr_off + j] = sram0_read(sram_off + j);
                else       sram0_write(sram_off + j, ddr_mem[ddr_off + j]);
            }
            ddr_off += stride;
            sram_off += blk_len;
        }
    } else {
        for (int i = 0; i < length; i++) {
            if (store) ddr_mem[ddr_addr + i] = sram0_read(sram_addr + i);
            else       sram0_write(sram_addr + i, ddr_mem[ddr_addr + i]);
        }
    }

    dut->dma_done_pulse = 1;
    tick();
    dut->dma_done_pulse = 0;
}

// =============================================================================
// Main
// =============================================================================
int main(int argc, char** argv) {
    Verilated::commandArgs(argc, argv);

    int limit = -1;
    int trace_sample = 0;
    bool trace_enabled = true;
    for (int i = 1; i < argc; i++) {
        std::string arg = argv[i];
        if (arg == "--datadir" && i + 1 < argc) {
            g_datadir = argv[++i];
        } else if (arg == "--limit" && i + 1 < argc) {
            limit = std::atoi(argv[++i]);
        } else if (arg == "--trace-sample" && i + 1 < argc) {
            trace_sample = std::atoi(argv[++i]);
        } else if (arg == "--no-trace") {
            trace_enabled = false;
        }
    }
    g_trace_sample = trace_sample;

    printf("=== MNIST Real-Task Inference (Graph Mode) ===\n");
    printf("Data directory: %s\n", g_datadir.c_str());

    // ---- Load host-side artifacts ----
    if (!load_file_to_ddr(g_datadir + "/ddr_image.bin", 0)) {
        printf("FAIL: cannot load ddr_image.bin\n");
        return 1;
    }
    if (!read_file_bytes(g_datadir + "/program.bin", g_program) || g_program.empty() ||
        g_program.size() % 16 != 0 || g_program.size() / 16 > 1024 ||
        g_program[g_program.size() - 16] != OP_G_END) {
        printf("FAIL: cannot load program.bin\n");
        return 1;
    }
    if (!read_file_bytes(g_datadir + "/tdesc.bin", g_tdesc) || g_tdesc.size() % 32 != 0 ||
        g_tdesc.size() / 32 > 256) {
        printf("FAIL: cannot load tdesc.bin\n");
        return 1;
    }
    g_num_instrs = (int)(g_program.size() / 16);
    g_num_descs = (int)(g_tdesc.size() / 32);

    IoMeta io;
    try {
        if (!load_io_meta(g_datadir + "/io_meta.txt", io)) {
            printf("FAIL: cannot load io_meta.txt\n");
            return 1;
        }
    } catch (const std::exception&) {
        printf("FAIL: cannot load io_meta.txt\n");
        return 1;
    }
    if (!io.runtime_replaceable) {
        printf("FAIL: graph does not advertise runtime input replacement; regenerate its artifacts\n");
        return 1;
    }
    if (io.input_ddr_addr >= DDR_SIZE || (size_t)io.input_size > DDR_SIZE - io.input_ddr_addr ||
        io.output_ddr_addr >= DDR_SIZE || (size_t)io.output_size > DDR_SIZE - io.output_ddr_addr) {
        printf("FAIL: input/output range is outside DDR\n");
        return 1;
    }
    printf("  Program: %d instrs, descriptors: %d\n", g_num_instrs, g_num_descs);
    printf("  IO: input ddr=0x%08x (%d B), output ddr=0x%08x (%d B)\n",
           io.input_ddr_addr, io.input_size, io.output_ddr_addr, io.output_size);

    std::vector<uint8_t> samples;
    if (!read_file_bytes(g_datadir + "/eval_samples.bin", samples) || samples.empty() ||
        samples.size() % io.input_size != 0) {
        printf("FAIL: cannot load eval_samples.bin\n");
        return 1;
    }
    const int available_samples = (int)(samples.size() / io.input_size);
    int num_samples = available_samples;
    if (limit > 0 && limit < num_samples) num_samples = limit;
    printf("  Eval samples: %d (input dim=%d)\n", num_samples, io.input_size);

    std::vector<uint8_t> labels;
    bool have_labels = read_file_bytes(g_datadir + "/eval_labels.bin", labels) &&
                       (int)labels.size() >= num_samples;
    std::vector<uint8_t> ref_logits;
    if (!read_file_bytes(g_datadir + "/int8_ref_logits.bin", ref_logits) ||
        ref_logits.size() != (size_t)available_samples * io.output_size) {
        printf("FAIL: missing or invalid int8_ref_logits.bin\n");
        return 1;
    }
    if (have_labels) printf("  Labels: %zu bytes\n", labels.size());
    printf("  Reference logits: %zu bytes\n", ref_logits.size());

    // Trace output
    g_trace_file.open(g_datadir + "/trace.csv", std::ios::trunc);
    if (!g_trace_file) {
        printf("FAIL: cannot write trace.csv\n");
        return 1;
    }
    if (trace_enabled && trace_sample >= 0 && trace_sample < num_samples) {
        g_trace_file << "cycle,pc,opcode,event\n";
    } else {
        g_trace_file.close();
    }
    std::ofstream perf_file(g_datadir + "/perf.csv");
    perf_file << "sample,total_cycles,gemm_cycles,softmax_cycles,dma_cycles,"
                 "ew_cycles,overlap_cycles,stall_cycles\n";

    // ---- Setup DUT ----
    dut = new Vonnx_sim_top;
    bool dump_vcd = (getenv("NPU_DUMP") != nullptr);
    if (dump_vcd) {
        Verilated::traceEverOn(true);
        tfp = new VerilatedVcdC;
        dut->trace(tfp, 99);
        tfp->open("mnist_infer.vcd");
    } else {
        tfp = nullptr;
    }

    dut->clk = 0;
    dut->rst_n = 0;
    dut->start_pulse = 0;
    dut->prog_len = 0;
    dut->scheduler_mode = 0;
    dut->prog_wr_en = 0;
    dut->tdesc_wr_en = 0;
    dut->tb_sram0_wr_en = 0;
    dut->tb_sram0_rd_en = 0;
    dut->dma_done_pulse = 0;
    memset(dut->prog_wr_data, 0, sizeof(dut->prog_wr_data));
    memset(dut->tdesc_wr_data, 0, sizeof(dut->tdesc_wr_data));

    std::vector<int8_t> npu_logits((size_t)num_samples * io.output_size, 0);
    std::vector<uint8_t> npu_preds(num_samples, 0);

    int total_correct = 0;
    int total_samples_with_label = 0;
    int ref_elem_mismatch = 0;
    int ref_sample_mismatch = 0;
    uint64_t sum_total_cycles = 0;
    uint64_t sum_gemm_cycles = 0;
    uint64_t sum_dma_cycles = 0;
    uint64_t sum_ew_cycles = 0;
    const int TIMEOUT_CYCLES = 2000000;

    for (int s = 0; s < num_samples; s++) {
        // Reset DUT and reload program/descriptors
        reset_dut();
        load_program_into_dut();
        load_tdesc_into_dut();

        // Inject real sample at compiler's input DDR address
        memcpy(ddr_mem + io.input_ddr_addr,
               samples.data() + (size_t)s * io.input_size, io.input_size);
        memset(ddr_mem + io.output_ddr_addr, 0, io.output_size);

        // Trace for selected sample
        if (trace_enabled && s == g_trace_sample) {
            g_trace_active = true;
            trace_log(0, 0, 0, "start");
        } else {
            g_trace_active = false;
        }

        uint64_t cycle_base = g_cycles;
        g_trace_cycle_base = cycle_base;
        dut->scheduler_mode = 0; // SERIAL for deterministic trace
        dut->prog_len = g_num_instrs;
        dut->start_pulse = 1;
        tick();
        dut->start_pulse = 0;

        bool done = false;
        int timeout = TIMEOUT_CYCLES;
        while (timeout-- > 0) {
            tick();

            if (g_trace_active && dut->graph_instr_valid)
                trace_log(g_cycles - cycle_base, dut->graph_pc, dut->graph_last_op, "instr");
            handle_dma(s);

            if (dut->graph_done) {
                done = true;
                break;
            }
            if (dut->graph_status & 0x4) {
                printf("  Sample %d: graph error status=0x%08x pc=%d last_op=0x%02x\n",
                       s, dut->graph_status, dut->graph_pc, dut->graph_last_op);
                break;
            }
        }

        uint64_t cyc_total = g_cycles - cycle_base;
        if (g_trace_active) {
            // Fetch signals completion on END without waiting for dispatch.
            int terminal_pc = done ? g_num_instrs - 1 : dut->graph_pc;
            int terminal_op = done ? g_program[(size_t)terminal_pc * 16] : dut->graph_last_op;
            trace_log(cyc_total, terminal_pc, terminal_op, done ? "done" : "error");
            g_trace_active = false;
        }
        if (!done) {
            printf("FAIL: timeout/error on sample %d\n", s);
            return 1;
        }

        // Performance counters
        uint32_t p_total = dut->perf_total_cycles;
        uint32_t p_gemm  = dut->perf_gemm_cycles;
        uint32_t p_sm    = dut->perf_softmax_cycles;
        uint32_t p_dma   = dut->perf_dma_cycles;
        uint32_t p_ew    = dut->perf_ew_cycles;
        uint32_t p_ovl   = dut->perf_overlap_cycles;
        uint32_t p_stall = dut->perf_stall_cycles;
        perf_file << s << "," << p_total << "," << p_gemm << "," << p_sm << ","
                  << p_dma << "," << p_ew << "," << p_ovl << "," << p_stall << "\n";
        sum_total_cycles += p_total;
        sum_gemm_cycles  += p_gemm;
        sum_dma_cycles   += p_dma;
        sum_ew_cycles    += p_ew;

        // Read output logits from DDR
        int best = 0;
        int8_t best_val = (int8_t)ddr_mem[io.output_ddr_addr];
        for (int j = 0; j < io.output_size; j++) {
            int8_t v = (int8_t)ddr_mem[io.output_ddr_addr + j];
            npu_logits[(size_t)s * io.output_size + j] = v;
            if (v > best_val) { best_val = v; best = j; }
        }
        npu_preds[s] = (uint8_t)best;

        if (have_labels) {
            if (best == labels[s]) total_correct++;
            total_samples_with_label++;
        }

        {
            bool sample_bad = false;
            for (int j = 0; j < io.output_size; j++) {
                int8_t expected = (int8_t)ref_logits[(size_t)s * io.output_size + j];
                int8_t actual = npu_logits[(size_t)s * io.output_size + j];
                if (actual != expected) {
                    ref_elem_mismatch++;
                    sample_bad = true;
                }
            }
            if (sample_bad) ref_sample_mismatch++;
        }

        if (s < 10 || s == g_trace_sample) {
            printf("  Sample %3d: pred=%d", s, best);
            if (have_labels) printf(" label=%d %s", (int)labels[s],
                                    best == labels[s] ? "OK" : "MISS");
            printf("  cycles=%u (total_hw=%u)\n", p_total, (unsigned)cyc_total);
        }
    }

    perf_file.close();
    if (g_trace_file.is_open()) g_trace_file.close();

    // ---- Write NPU outputs ----
    {
        std::ofstream f(g_datadir + "/npu_logits.bin", std::ios::binary);
        f.write(reinterpret_cast<const char*>(npu_logits.data()),
                (std::streamsize)npu_logits.size());
    }
    {
        std::ofstream f(g_datadir + "/npu_predictions.bin", std::ios::binary);
        f.write(reinterpret_cast<const char*>(npu_preds.data()),
                (std::streamsize)npu_preds.size());
    }

    printf("\n=== SUMMARY ===\n");
    printf("  Samples: %d\n", num_samples);
    printf("  Bit-exact check vs Python INT8 reference: %s "
           "(%d element mismatches, %d/%d samples with mismatch)\n",
           (ref_elem_mismatch == 0 ? "PASS" : "FAIL"),
           ref_elem_mismatch, ref_sample_mismatch, num_samples);
    if (have_labels && total_samples_with_label > 0) {
        printf("  NPU accuracy on %d samples: %d/%d = %.2f%%\n",
               total_samples_with_label, total_correct, total_samples_with_label,
               100.0 * total_correct / total_samples_with_label);
    }
    printf("  Avg cycles/sample: total=%.1f  gemm=%.1f  dma=%.1f  ew=%.1f\n",
           (double)sum_total_cycles / num_samples,
           (double)sum_gemm_cycles / num_samples,
           (double)sum_dma_cycles / num_samples,
           (double)sum_ew_cycles / num_samples);

    bool pass = (ref_elem_mismatch == 0);
    printf("  MNIST INFER: %s\n", pass ? "PASS" : "FAIL");

    if (tfp) {
        tfp->close();
        delete tfp;
    }
    delete dut;
    return pass ? 0 : 1;
}
