// =============================================================================
// tb_onnx_smoke.cpp - MLP smoke test for Graph Mode
// Loads program/tdesc/ddr_image from files, runs graph pipeline,
// handles DMA transfers in C++, compares output against golden.
// =============================================================================
#include <cstdio>
#include <cstdlib>
#include <cstdint>
#include <cstring>
#include <vector>
#include <string>
#include <algorithm>

#include "Vonnx_sim_top.h"
#include "verilated.h"
#include "verilated_vcd_c.h"

#include "../../include/graph_isa.h"
#include "../../include/ddr_graph.h"

// =============================================================================
// DDR Memory Model (byte-addressable)
// =============================================================================
static constexpr size_t DDR_SIZE = 16 * 1024 * 1024; // 16 MB
static uint8_t ddr_mem[DDR_SIZE];

// =============================================================================
// Helpers
// =============================================================================
static std::string g_datadir = "build/graph";
static size_t output_bytes = 0;

static bool load_file(const std::string& path, uint8_t* dst, size_t max_size, size_t& actual_size) {
    FILE* f = fopen(path.c_str(), "rb");
    if (!f) {
        fprintf(stderr, "ERROR: Cannot open %s\n", path.c_str());
        return false;
    }
    fseek(f, 0, SEEK_END);
    actual_size = ftell(f);
    fseek(f, 0, SEEK_SET);
    if (actual_size > max_size) {
        fprintf(stderr, "ERROR: File %s too large (%zu > %zu)\n", path.c_str(), actual_size, max_size);
        fclose(f);
        return false;
    }
    size_t rd = fread(dst, 1, actual_size, f);
    fclose(f);
    return rd == actual_size;
}

static bool load_file_to_ddr(const std::string& path, uint32_t ddr_offset, size_t& actual_size) {
    return load_file(path, ddr_mem + ddr_offset, DDR_SIZE - ddr_offset, actual_size);
}

// =============================================================================
// Clock and tick
// =============================================================================
static vluint64_t sim_time = 0;
static Vonnx_sim_top* dut = nullptr;
static VerilatedVcdC* tfp = nullptr;

static void tick() {
    dut->clk = 0;
    dut->eval();
    if (tfp) tfp->dump(sim_time);
    ++sim_time;
    dut->clk = 1;
    dut->eval();
    if (tfp) tfp->dump(sim_time);
    ++sim_time;
}

// =============================================================================
// SRAM0 access via TB ports (only when engines are idle)
// =============================================================================
static void sram0_write(uint16_t addr, uint8_t data) {
    dut->tb_sram0_wr_en   = 1;
    dut->tb_sram0_wr_addr = addr;
    dut->tb_sram0_wr_data = data;
    tick();
    dut->tb_sram0_wr_en = 0;
}

static uint8_t sram0_read(uint16_t addr) {
    dut->tb_sram0_rd_en   = 1;
    dut->tb_sram0_rd_addr = addr;
    tick(); // issue read
    dut->tb_sram0_rd_en = 0;
    tick(); // get data
    return dut->tb_sram0_rd_data;
}

// =============================================================================
// Load program into program SRAM
// =============================================================================
static int load_program(const std::string& path) {
    size_t sz;
    std::vector<uint8_t> buf(1024 * 16); // onnx_sim_top program SRAM
    if (!load_file(path, buf.data(), buf.size(), sz) || sz == 0 || sz % 16 != 0) return -1;
    if (buf[sz - 16] != OP_G_END) {
        fprintf(stderr, "FAIL: %s must end with OP_G_END\n", path.c_str());
        return -1;
    }

    int num_instrs = sz / 16;
    printf("  Loading %d instructions from %s\n", num_instrs, path.c_str());

    for (int i = 0; i < num_instrs; i++) {
        uint32_t w0, w1, w2, w3;
        memcpy(&w0, buf.data() + i * 16 + 0, 4);
        memcpy(&w1, buf.data() + i * 16 + 4, 4);
        memcpy(&w2, buf.data() + i * 16 + 8, 4);
        memcpy(&w3, buf.data() + i * 16 + 12, 4);

        // Pack as 128-bit: word3 in [127:96], word0 in [31:0]
        dut->prog_wr_en   = 1;
        dut->prog_wr_addr = i;
        // Verilator represents 128-bit as array of uint32_t [4]
        dut->prog_wr_data[0] = w0;
        dut->prog_wr_data[1] = w1;
        dut->prog_wr_data[2] = w2;
        dut->prog_wr_data[3] = w3;
        tick();
    }
    dut->prog_wr_en = 0;
    return num_instrs;
}

// =============================================================================
// Load tensor descriptors into tensor table
// =============================================================================
static int load_tdesc(const std::string& path) {
    size_t sz;
    std::vector<uint8_t> buf(256 * 32); // max 256 entries x 32 bytes
    if (!load_file(path, buf.data(), buf.size(), sz) || sz == 0 || sz % 32 != 0) return -1;

    int num_descs = sz / 32;
    printf("  Loading %d tensor descriptors from %s\n", num_descs, path.c_str());

    for (int i = 0; i < num_descs; i++) {
        dut->tdesc_wr_en   = 1;
        dut->tdesc_wr_addr = i;
        // 256-bit = 8 x uint32_t
        for (int w = 0; w < 8; w++) {
            uint32_t val;
            memcpy(&val, buf.data() + i * 32 + w * 4, 4);
            dut->tdesc_wr_data[w] = val;
        }
        tick();
    }
    dut->tdesc_wr_en = 0;
    return num_descs;
}

// =============================================================================
// DMA handler: called each cycle when DMA command is captured
// =============================================================================
static void handle_dma() {
    if (!dut->dma_cmd_captured) return;

    uint32_t ddr_addr  = dut->dma_ddr_addr;
    uint16_t sram_addr = dut->dma_sram_addr;
    uint16_t length    = dut->dma_length;
    bool     store     = dut->dma_direction; // 1=SRAM→DDR
    bool     strided   = dut->dma_strided;
    if (store && !strided && ddr_addr == DDR_GRAPH_IO_BASE)
        output_bytes = length;

    if (strided) {
        // Strided DMA: multiple blocks
        uint32_t stride    = dut->dma_stride;
        uint16_t count     = dut->dma_count;
        uint16_t block_len = dut->dma_block_len;

        printf("  DMA STRIDED: ddr=0x%08x sram=0x%04x dir=%s stride=%u count=%u block=%u\n",
               ddr_addr, sram_addr, store ? "STORE" : "LOAD", stride, count, block_len);

        uint32_t ddr_off = ddr_addr;
        uint16_t sram_off = sram_addr;
        for (int b = 0; b < count; b++) {
            for (int j = 0; j < block_len; j++) {
                if (store) {
                    ddr_mem[ddr_off + j] = sram0_read(sram_off + j);
                } else {
                    sram0_write(sram_off + j, ddr_mem[ddr_off + j]);
                }
            }
            ddr_off  += stride;
            sram_off += block_len;
        }
    } else {
        // Simple DMA
        printf("  DMA %s: ddr=0x%08x sram=0x%04x len=%u\n",
               store ? "STORE" : "LOAD", ddr_addr, sram_addr, length);

        for (int i = 0; i < length; i++) {
            if (store) {
                ddr_mem[ddr_addr + i] = sram0_read(sram_addr + i);
            } else {
                sram0_write(sram_addr + i, ddr_mem[ddr_addr + i]);
            }
        }
    }

    // Signal DMA complete
    dut->dma_done_pulse = 1;
    tick();
    dut->dma_done_pulse = 0;
}

// =============================================================================
// Main
// =============================================================================
int main(int argc, char** argv) {
    Verilated::commandArgs(argc, argv);
    bool structural_only = false;
    bool dump_vcd = true;
    std::string output_path;
    int pages = 1;

    // Parse --datadir argument
    for (int i = 1; i < argc; i++) {
        if (std::string(argv[i]) == "--datadir" && i + 1 < argc) {
            g_datadir = argv[i + 1];
            i++;
        } else if (std::string(argv[i]) == "--structural-only") {
            structural_only = true;
        } else if (std::string(argv[i]) == "--no-vcd") {
            dump_vcd = false;
        } else if (std::string(argv[i]) == "--output-bin" && i + 1 < argc) {
            output_path = argv[++i];
        } else if (std::string(argv[i]) == "--program-pages") {
            if (++i == argc) return 1;
            char* end = nullptr;
            const long count = std::strtol(argv[i], &end, 10);
            if (*end || count < 1 || count > 1024) return 1;
            pages = static_cast<int>(count);
        }
    }

    printf("=== ONNX Graph Mode Smoke Test ===\n");
    printf("Data directory: %s\n", g_datadir.c_str());
    int exit_code = 1;
    bool local_tables = false;

    dut = new Vonnx_sim_top;

    // VCD trace
    if (dump_vcd) {
        Verilated::traceEverOn(true);
        tfp = new VerilatedVcdC;
        dut->trace(tfp, 99);
        tfp->open("onnx_smoke.vcd");
    }

    // Reset
    dut->rst_n = 0;
    dut->clk = 0;
    dut->start_pulse = 0;
    dut->prog_len = 0;
    dut->scheduler_mode = 0; // serial execution, including across program pages
    dut->prog_wr_en = 0;
    dut->tdesc_wr_en = 0;
    dut->tb_sram0_wr_en = 0;
    dut->tb_sram0_rd_en = 0;
    dut->dma_done_pulse = 0;
    for (int i = 0; i < 10; i++) tick();
    dut->rst_n = 1;
    for (int i = 0; i < 5; i++) tick();

    // ---- Load artifacts ----
    // Load DDR image (weights, inputs, etc.)
    size_t ddr_img_sz;
    std::string ddr_img_path = g_datadir + "/ddr_image.bin";
    FILE* f = fopen(ddr_img_path.c_str(), "rb");
    if (f) {
        fseek(f, 0, SEEK_END);
        ddr_img_sz = ftell(f);
        fseek(f, 0, SEEK_SET);
        size_t got = fread(ddr_mem, 1, std::min(ddr_img_sz, DDR_SIZE), f);
        fclose(f);
        if (got != ddr_img_sz) {
            printf("FAIL: incomplete DDR image\n");
            goto cleanup;
        }
        printf("  Loaded DDR image: %zu bytes\n", ddr_img_sz);
    } else {
        printf("  No DDR image found (OK for END-only test)\n");
    }

    // Load and run each page without resetting the device or reinitializing
    // data SRAM.  Paged programs may also carry a page-local tensor table.
    for (int page = 0; page < pages && pages > 1; ++page) {
        const std::string path = g_datadir + "/tdesc." + std::to_string(page) + ".bin";
        if (FILE* table = fopen(path.c_str(), "rb")) {
            fclose(table);
            local_tables = true;
            break;
        }
    }
    for (int page = 0; page < pages; ++page) {
        if (local_tables) {
            const std::string path = g_datadir + "/tdesc." + std::to_string(page) + ".bin";
            if (load_tdesc(path) < 0) goto cleanup;
        } else if (page == 0) {
            const std::string tdesc_path = g_datadir + "/tdesc.bin";
            FILE* tf = fopen(tdesc_path.c_str(), "rb");
            if (tf) {
                fclose(tf);
                if (load_tdesc(tdesc_path) < 0) {
                    printf("FAIL: Could not load tensor descriptors for page %d\n", page);
                    goto cleanup;
                }
            } else if (pages == 1) {
                printf("  No tensor descriptors (OK for END-only test)\n");
            } else {
                fprintf(stderr, "FAIL: missing shared tensor table %s\n", tdesc_path.c_str());
                goto cleanup;
            }
        }
        const std::string path = g_datadir + (page == 0 ? "/program.bin" : "/program." + std::to_string(page) + ".bin");
        const int num_instrs = load_program(path);
        if (num_instrs < 0) {
            printf("FAIL: Could not load program page %d\n", page);
            goto cleanup;
        }
        printf("  Starting graph execution (%d instructions)...\n", num_instrs);
        dut->prog_len = num_instrs;
        dut->start_pulse = 1;
        tick();
        dut->start_pulse = 0;

        // Longer programs may run multiple dependent token positions in one start.
        int timeout = std::max(500000, num_instrs * 4096);
        bool done = false;
        while (timeout-- > 0 && !done) {
            tick();

            // Handle DMA requests
            handle_dma();

            // Check done
            if (dut->graph_done && !dut->graph_busy) {
                done = true;
                printf("  Graph execution DONE at cycle %lu\n", (unsigned long)(sim_time / 2));
                printf("  Status: 0x%08x  PC: %d  LastOp: 0x%02x\n",
                       dut->graph_status, dut->graph_pc, dut->graph_last_op);
            }

            // Check error
            if (dut->graph_status & 0x4) {
                printf("  ERROR detected! Status: 0x%08x  PC: %d  LastOp: 0x%02x\n",
                       dut->graph_status, dut->graph_pc, dut->graph_last_op);
                goto cleanup;
            }
        }

        if (!done) {
            printf("FAIL: Timeout waiting for graph_done (PC: %d, LastOp: 0x%02x)\n",
                   dut->graph_pc, dut->graph_last_op);
            goto cleanup;
        }
        tick(); // allow dispatch and fetch to return to idle before reloading
    }

    // ---- Debug: dump key SRAM locations ----
    {
        printf("  DEBUG: SRAM dump after graph execution:\n");
        // gemm1_out / relu1_out at 0x0220, 16 bytes
        printf("    gemm1/relu1 @0x0220:");
        for (int i = 0; i < 16; i++) printf(" %02x(%d)", sram0_read(0x0220 + i), (int8_t)sram0_read(0x0220 + i));
        printf("\n");
        // b1_bcast at 0x0240, 16 bytes
        printf("    b1_bcast @0x0240:");
        for (int i = 0; i < 16; i++) printf(" %02x(%d)", sram0_read(0x0240 + i), (int8_t)sram0_read(0x0240 + i));
        printf("\n");
        // b1 at 0x0230, 16 bytes
        printf("    b1 @0x0230:");
        for (int i = 0; i < 16; i++) printf(" %02x(%d)", sram0_read(0x0230 + i), (int8_t)sram0_read(0x0230 + i));
        printf("\n");
        // output at 0x02D0, 8 bytes
        printf("    output @0x02D0:");
        for (int i = 0; i < 8; i++) printf(" %02x(%d)", sram0_read(0x02D0 + i), (int8_t)sram0_read(0x02D0 + i));
        printf("\n");
        // b2_bcast at 0x02F0, 8 bytes
        printf("    b2_bcast @0x02F0:");
        for (int i = 0; i < 8; i++) printf(" %02x(%d)", sram0_read(0x02F0 + i), (int8_t)sram0_read(0x02F0 + i));
        printf("\n");
        // DDR output at IO_BASE
        printf("    DDR output @IO_BASE:");
        for (int i = 0; i < 8; i++) printf(" %02x(%d)", ddr_mem[DDR_GRAPH_IO_BASE + i], (int8_t)ddr_mem[DDR_GRAPH_IO_BASE + i]);
        printf("\n");
    }

    // ---- Compare golden ----
    {
        std::string golden_path = g_datadir + "/golden.bin";
        size_t golden_sz;
        std::vector<uint8_t> golden(65536);
        FILE* gf = fopen(golden_path.c_str(), "rb");
        if (structural_only) {
            if (gf) fclose(gf);
            printf("PASS: Graph execution completed (structural check only)\n");
            exit_code = 0;
        } else if (gf) {
            fseek(gf, 0, SEEK_END);
            golden_sz = ftell(gf);
            fseek(gf, 0, SEEK_SET);
            if (!output_bytes || golden_sz != output_bytes || golden_sz > golden.size() ||
                fread(golden.data(), 1, golden_sz, gf) != golden_sz) {
                fclose(gf);
                printf("FAIL: invalid golden.bin\n");
                goto cleanup;
            }
            fclose(gf);

            // Read manifest to find output location
            // For simplicity, assume output was DMA_STOREd to DDR_GRAPH_IO_BASE
            // and golden is the expected DDR content at that location
            printf("  Comparing %zu bytes of output against golden...\n", golden_sz);

            int mismatches = 0;
            for (size_t i = 0; i < golden_sz; i++) {
                uint8_t actual = ddr_mem[DDR_GRAPH_IO_BASE + i];
                uint8_t expected = golden[i];
                if (actual != expected) {
                    if (mismatches < 20) {
                        printf("    MISMATCH at [%zu]: got 0x%02x (%d), expected 0x%02x (%d)\n",
                               i, actual, (int8_t)actual, expected, (int8_t)expected);
                    }
                    mismatches++;
                }
            }

            if (mismatches == 0) {
                printf("PASS: All %zu bytes match golden!\n", golden_sz);
                exit_code = 0;
            } else {
                printf("FAIL: %d mismatches out of %zu bytes\n", mismatches, golden_sz);
            }
        } else {
            printf("FAIL: missing golden.bin (use --structural-only to skip comparison)\n");
        }
    }

cleanup:
    if (exit_code == 0 && !output_path.empty()) {
        FILE* output = output_bytes ? fopen(output_path.c_str(), "wb") : nullptr;
        if (!output) {
            fprintf(stderr, "FAIL: no graph output or cannot open %s\n", output_path.c_str());
            exit_code = 1;
        } else {
            size_t written = fwrite(ddr_mem + DDR_GRAPH_IO_BASE, 1, output_bytes, output);
            if (fclose(output) != 0 || written != output_bytes) {
                fprintf(stderr, "FAIL: incomplete graph output write\n");
                exit_code = 1;
            }
        }
    }
    // Run a few more cycles for waveform
    for (int i = 0; i < 20; i++) tick();

    if (tfp) {
        tfp->close();
        delete tfp;
    }
    delete dut;
    return exit_code;
}
