// Host-driven Qwen3.5 slice inference on the original Graph Mode simulator.
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <sstream>
#include <string>
#include <vector>

#include "Vonnx_sim_top.h"
#include "verilated.h"
#include "../../include/graph_isa.h"

static constexpr size_t DDR_SIZE = 16 * 1024 * 1024;
static uint8_t ddr_mem[DDR_SIZE];
static Vonnx_sim_top* dut = nullptr;

static void tick() {
    dut->clk = 0;
    dut->eval();
    dut->clk = 1;
    dut->eval();
}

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

static bool read_file(const std::string& path, std::vector<uint8_t>& out) {
    FILE* f = fopen(path.c_str(), "rb");
    if (!f) return false;
    fseek(f, 0, SEEK_END);
    long size = ftell(f);
    if (size < 0) {
        fclose(f);
        return false;
    }
    fseek(f, 0, SEEK_SET);
    out.resize(static_cast<size_t>(size));
    bool ok = out.empty() || fread(out.data(), 1, out.size(), f) == out.size();
    fclose(f);
    return ok;
}

static int load_program(const std::string& path) {
    std::vector<uint8_t> buf;
    if (!read_file(path, buf) || buf.empty() || buf.size() % 16 != 0 || buf.size() > 1024 * 16) return -1;
    if (buf[buf.size() - 16] != OP_G_END) {
        fprintf(stderr, "FAIL: %s must end with OP_G_END\n", path.c_str());
        return -1;
    }
    int count = static_cast<int>(buf.size() / 16);
    for (int i = 0; i < count; ++i) {
        uint32_t w[4];
        memcpy(w, buf.data() + i * 16, 16);
        dut->prog_wr_en = 1;
        dut->prog_wr_addr = i;
        for (int j = 0; j < 4; ++j) dut->prog_wr_data[j] = w[j];
        tick();
    }
    dut->prog_wr_en = 0;
    return count;
}

static int load_tdesc(const std::string& path) {
    std::vector<uint8_t> buf;
    if (!read_file(path, buf) || buf.empty() || buf.size() % 32 != 0 || buf.size() > 256 * 32) return -1;
    int count = static_cast<int>(buf.size() / 32);
    for (int i = 0; i < count; ++i) {
        dut->tdesc_wr_en = 1;
        dut->tdesc_wr_addr = i;
        for (int w = 0; w < 8; ++w) {
            uint32_t value;
            memcpy(&value, buf.data() + i * 32 + w * 4, 4);
            dut->tdesc_wr_data[w] = value;
        }
        tick();
    }
    dut->tdesc_wr_en = 0;
    return count;
}

static void handle_dma() {
    if (!dut->dma_cmd_captured) return;
    uint32_t ddr_addr = dut->dma_ddr_addr;
    uint16_t sram_addr = dut->dma_sram_addr;
    uint16_t length = dut->dma_length;
    bool store = dut->dma_direction;
    if (dut->dma_strided) {
        uint32_t stride = dut->dma_stride;
        uint16_t count = dut->dma_count;
        uint16_t block_len = dut->dma_block_len;
        uint32_t ddr_off = ddr_addr;
        uint16_t sram_off = sram_addr;
        for (int b = 0; b < count; ++b) {
            for (int j = 0; j < block_len; ++j) {
                if (store) ddr_mem[ddr_off + j] = sram0_read(sram_off + j);
                else sram0_write(sram_off + j, ddr_mem[ddr_off + j]);
            }
            ddr_off += stride;
            sram_off += block_len;
        }
    } else {
        for (int i = 0; i < length; ++i) {
            if (store) ddr_mem[ddr_addr + i] = sram0_read(sram_addr + i);
            else sram0_write(sram_addr + i, ddr_mem[ddr_addr + i]);
        }
    }
    dut->dma_done_pulse = 1;
    tick();
    dut->dma_done_pulse = 0;
}

static float fp16_to_float(uint16_t h) {
    uint32_t sign = (h >> 15) & 1;
    uint32_t exponent = (h >> 10) & 0x1F;
    uint32_t mantissa = h & 0x3FF;
    if (exponent == 0) {
        if (mantissa == 0) return sign ? -0.0f : 0.0f;
        while ((mantissa & 0x400) == 0) {
            mantissa <<= 1;
            exponent--;
        }
        exponent++;
        mantissa &= 0x3FF;
    } else if (exponent == 0x1F) {
        if (mantissa) return NAN;
        return sign ? -INFINITY : INFINITY;
    }
    uint32_t bits = (sign << 31) | ((exponent + 127 - 15) << 23) | (mantissa << 13);
    float result;
    memcpy(&result, &bits, 4);
    return result;
}

static bool parse_tokens(const std::string& text, std::vector<int>& tokens) {
    tokens.clear();
    std::stringstream stream(text);
    std::string item;
    while (stream >> item) {
        size_t start = 0;
        while (start < item.size()) {
            size_t end = item.find(',', start);
            if (end == std::string::npos) end = item.size();
            try {
                tokens.push_back(std::stoi(item.substr(start, end - start)));
            } catch (...) {
                return false;
            }
            start = end + 1;
        }
    }
    return !tokens.empty();
}

static bool read_meta(const std::string& path, uint16_t& x_addr, uint16_t& logits_addr,
                      std::vector<std::pair<uint16_t, uint16_t>>& states) {
    std::ifstream stream(path);
    std::string line;
    bool have_x = false, have_logits = false;
    while (std::getline(stream, line)) {
        size_t eq = line.find('=');
        if (eq == std::string::npos) continue;
        std::string key = line.substr(0, eq);
        std::string value = line.substr(eq + 1);
        if (key == "x_addr") {
            x_addr = static_cast<uint16_t>(std::stoul(value));
            have_x = true;
        } else if (key == "logits_addr") {
            logits_addr = static_cast<uint16_t>(std::stoul(value));
            have_logits = true;
        } else if (key == "state") {
            size_t colon = value.find(':');
            if (colon != std::string::npos) {
                states.emplace_back(static_cast<uint16_t>(std::stoul(value.substr(0, colon))),
                                    static_cast<uint16_t>(std::stoul(value.substr(colon + 1))));
            }
        }
    }
    return have_x && have_logits;
}

static bool run_page(const std::string& dir, int page, int pages) {
    std::string tdesc = dir + (pages == 1 ? "/tdesc.bin" : "/tdesc." + std::to_string(page) + ".bin");
    if (load_tdesc(tdesc) < 0) {
        printf("FAIL: cannot load descriptors for page %d\n", page);
        return false;
    }
    std::string program = dir + (page == 0 ? "/program.bin" : "/program." + std::to_string(page) + ".bin");
    int num_instrs = load_program(program);
    if (num_instrs < 0) {
        printf("FAIL: cannot load program for page %d\n", page);
        return false;
    }
    dut->prog_len = num_instrs;
    dut->start_pulse = 1;
    tick();
    dut->start_pulse = 0;
    int timeout = std::max(500000, num_instrs * 4096);
    bool done = false;
    while (timeout-- > 0) {
        tick();
        handle_dma();
        if (dut->graph_done && !dut->graph_busy) {
            done = true;
            break;
        }
        if (dut->graph_status & 0x4) {
            printf("FAIL: graph error status=0x%08x pc=%d last_op=0x%02x\n",
                   dut->graph_status, dut->graph_pc, dut->graph_last_op);
            return false;
        }
    }
    if (!done) {
        printf("FAIL: timeout waiting for graph_done (status=0x%08x pc=%d last=0x%02x busy=%d)\n",
               dut->graph_status, dut->graph_pc, dut->graph_last_op, dut->graph_busy);
        return false;
    }
    tick();
    return true;
}

int main(int argc, char** argv) {
    Verilated::commandArgs(argc, argv);
    std::string datadir = ".";
    int max_new_tokens = 4;
    for (int i = 1; i < argc; ++i) {
        if (std::string(argv[i]) == "--datadir" && i + 1 < argc) {
            datadir = argv[++i];
        } else if (std::string(argv[i]) == "--max-new-tokens" && i + 1 < argc) {
            max_new_tokens = std::atoi(argv[++i]);
        }
    }
    std::vector<int> prompt;
    {
        std::ifstream f(datadir + "/prompt.txt");
        std::stringstream ss;
        ss << f.rdbuf();
        if (!parse_tokens(ss.str(), prompt)) {
            printf("FAIL: cannot read prompt.txt\n");
            return 1;
        }
    }
    for (int token : prompt) {
        if (token < 0 || token >= 256) {
            printf("FAIL: prompt token outside the 256-token slice\n");
            return 1;
        }
    }
    int steps = static_cast<int>(prompt.size()) + max_new_tokens - 1;
    if (max_new_tokens < 1 || steps < 1 || steps > 32) {
        printf("FAIL: invalid prompt/generation length\n");
        return 1;
    }
    uint16_t x_addr = 0, logits_addr = 0;
    std::vector<std::pair<uint16_t, uint16_t>> states;
    if (!read_meta(datadir + "/meta.txt", x_addr, logits_addr, states)) {
        printf("FAIL: cannot read meta.txt\n");
        return 1;
    }
    std::vector<uint8_t> embedding;
    if (!read_file(datadir + "/embed.bin", embedding) || embedding.size() < 256 * 128) {
        printf("FAIL: cannot read embed.bin\n");
        return 1;
    }

    dut = new Vonnx_sim_top;
    dut->rst_n = 0;
    dut->clk = 0;
    dut->start_pulse = 0;
    dut->prog_len = 0;
    dut->scheduler_mode = 0;
    dut->prog_wr_en = 0;
    dut->tdesc_wr_en = 0;
    dut->tb_sram0_wr_en = 0;
    dut->tb_sram0_rd_en = 0;
    dut->dma_done_pulse = 0;
    for (int i = 0; i < 10; ++i) tick();
    dut->rst_n = 1;
    for (int i = 0; i < 5; ++i) tick();

    for (auto [addr, length] : states) {
        for (int i = 0; i < length; ++i) sram0_write(static_cast<uint16_t>(addr + i), 0);
    }

    std::vector<int> generated;
    std::vector<uint16_t> all_logits;
    std::ofstream input_tokens(datadir + "/input_tokens.txt");
    if (!input_tokens) return 1;
    const int prompt_size = static_cast<int>(prompt.size());
    for (int step = 0; step < steps; ++step) {
        const int token = step < prompt_size ? prompt[step] : generated.back();
        input_tokens << token << '\n';
        for (int i = 0; i < 128; ++i)
            sram0_write(static_cast<uint16_t>(x_addr + i), embedding[static_cast<size_t>(token) * 128 + i]);

        std::string dir = datadir + "/step_" + std::to_string(step);
        std::vector<uint8_t> ddr;
        if (!read_file(dir + "/ddr_image.bin", ddr) || ddr.size() > DDR_SIZE) {
            printf("FAIL: cannot load DDR image for step %d\n", step);
            return 1;
        }
        memset(ddr_mem, 0, DDR_SIZE);
        memcpy(ddr_mem, ddr.data(), ddr.size());
        int pages = 1;
        {
            std::ifstream pf(dir + "/pages.txt");
            if (pf) pf >> pages;
        }
        for (int page = 0; page < pages; ++page) {
            if (!run_page(dir, page, pages)) return 1;
        }

        uint16_t words[256];
        for (int i = 0; i < 256; ++i) {
            uint8_t lo = sram0_read(static_cast<uint16_t>(logits_addr + 2 * i));
            uint8_t hi = sram0_read(static_cast<uint16_t>(logits_addr + 2 * i + 1));
            words[i] = static_cast<uint16_t>(lo) | (static_cast<uint16_t>(hi) << 8);
            all_logits.push_back(words[i]);
        }
        int best = 0;
        float best_value = fp16_to_float(words[0]);
        for (int i = 1; i < 256; ++i) {
            float value = fp16_to_float(words[i]);
            if (value > best_value) {
                best = i;
                best_value = value;
            }
        }
        if (step >= prompt_size - 1) generated.push_back(best);
        printf("  step %d token %d -> next %d\n", step, token, best);
    }

    input_tokens.close();
    if (!input_tokens) return 1;
    {
        FILE* f = fopen((datadir + "/tokens.txt").c_str(), "w");
        if (!f) return 1;
        for (size_t i = 0; i < generated.size(); ++i)
            fprintf(f, "%d%c", generated[i], i + 1 == generated.size() ? '\n' : ' ');
        fclose(f);
    }
    {
        FILE* f = fopen((datadir + "/logits.bin").c_str(), "wb");
        if (!f) return 1;
        fwrite(all_logits.data(), 2, all_logits.size(), f);
        fclose(f);
    }
    printf("Generated tokens:");
    for (int token : generated) printf(" %d", token);
    printf("\n");
    delete dut;
    return 0;
}
