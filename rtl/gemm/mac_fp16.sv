// =============================================================================
// FP16 Multiply-Accumulate Unit (2-stage pipeline)
//   Stage 1: FP16 x FP16 -> FP32 product
//   Stage 2: FP32 accumulate (product + acc_reg)
// Matches mac_int8 latency (2 pipeline stages).
// =============================================================================
`default_nettype none

module mac_fp16 #(
    parameter int DATA_W = 16,  // FP16 = 16 bits
    parameter int ACC_W  = 32   // FP32 accumulator
)(
    input  wire                    clk,
    input  wire                    rst_n,
    input  wire                    clear_acc,
    input  wire                    en,
    input  wire  [DATA_W-1:0]     a_in,    // FP16 input
    input  wire  [DATA_W-1:0]     b_in,    // FP16 input
    output logic [ACC_W-1:0]      acc_out  // FP32 accumulator
);

    // =========================================================================
    // FP16 field extraction helpers
    // =========================================================================
    // FP16: sign[15], exponent[14:10] (5-bit, bias=15), mantissa[9:0]

    logic        a_sign, b_sign;
    logic [4:0]  a_exp,  b_exp;
    logic [9:0]  a_mant, b_mant;
    logic        a_is_zero, b_is_zero;
    logic        a_is_inf,  b_is_inf;
    logic        a_is_nan,  b_is_nan;

    always_comb begin
        a_sign    = a_in[15];
        a_exp     = a_in[14:10];
        a_mant    = a_in[9:0];
        b_sign    = b_in[15];
        b_exp     = b_in[14:10];
        b_mant    = b_in[9:0];

        a_is_zero = (a_exp == 5'h00) && (a_mant == 10'h000);
        b_is_zero = (b_exp == 5'h00) && (b_mant == 10'h000);
        a_is_inf  = (a_exp == 5'h1F) && (a_mant == 10'h000);
        b_is_inf  = (b_exp == 5'h1F) && (b_mant == 10'h000);
        a_is_nan  = (a_exp == 5'h1F) && (a_mant != 10'h000);
        b_is_nan  = (b_exp == 5'h1F) && (b_mant != 10'h000);
    end

    // =========================================================================
    // Stage 1: FP16 multiply -> FP32 product (registered)
    // =========================================================================
    logic [ACC_W-1:0] product_fp32;
    logic             en_d1;
    logic             clear_d1;

    always_ff @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            product_fp32 <= 32'h0000_0000;
            en_d1        <= 1'b0;
            clear_d1     <= 1'b0;
        end else begin
            en_d1    <= en;
            clear_d1 <= clear_acc;
            if (en) begin
                product_fp32 <= fp16_mul(a_sign, a_exp, a_mant,
                                         b_sign, b_exp, b_mant,
                                         a_is_zero, b_is_zero,
                                         a_is_inf,  b_is_inf,
                                         a_is_nan,  b_is_nan);
            end else begin
                product_fp32 <= 32'h0000_0000;
            end
        end
    end

    // =========================================================================
    // Stage 2: FP32 accumulate (product_fp32 + acc_reg)
    // =========================================================================
    logic [ACC_W-1:0] acc_reg;

    always_ff @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            acc_reg <= 32'h0000_0000;
        end else if (clear_d1) begin
            acc_reg <= 32'h0000_0000;
        end else if (en_d1) begin
            acc_reg <= fp16_utils_pkg::fp32_add(product_fp32, acc_reg);
        end
    end

    assign acc_out = acc_reg;

    // =========================================================================
    // Function: FP16 multiply -> FP32 result
    // =========================================================================
    function automatic logic [31:0] fp16_mul(
        input logic        sa,
        input logic [4:0]  ea,
        input logic [9:0]  ma,
        input logic        sb,
        input logic [4:0]  eb,
        input logic [9:0]  mb,
        input logic        a_zero,
        input logic        b_zero,
        input logic        a_inf,
        input logic        b_inf,
        input logic        a_nan,
        input logic        b_nan
    );
        logic        res_sign;
        logic [21:0] mant_prod;   // 11-bit x 11-bit = 22-bit product
        logic [10:0] full_ma, full_mb;

        // Result sign
        res_sign = sa ^ sb;

        // ------------------------------------------------------------------
        // Special cases
        // ------------------------------------------------------------------
        if (a_nan || b_nan) begin
            // NaN propagation -> quiet NaN
            fp16_mul = {1'b0, 8'hFF, 23'h40_0000};  // canonical qNaN
            return fp16_mul;
        end
        if ((a_inf && b_zero) || (b_inf && a_zero)) begin
            // inf * 0 = NaN
            fp16_mul = {1'b0, 8'hFF, 23'h40_0000};
            return fp16_mul;
        end
        if (a_inf || b_inf) begin
            // inf * finite = inf
            fp16_mul = {res_sign, 8'hFF, 23'h000000};
            return fp16_mul;
        end
        if (a_zero || b_zero) begin
            // +/- zero
            fp16_mul = {res_sign, 31'h0000_0000};
            return fp16_mul;
        end

        // ------------------------------------------------------------------
        // Normal / subnormal multiply
        // ------------------------------------------------------------------
        // Implicit leading 1 for normals, 0 for subnormals
        full_ma = (ea != 5'h00) ? {1'b1, ma} : {1'b0, ma};
        full_mb = (eb != 5'h00) ? {1'b1, mb} : {1'b0, mb};

        mant_prod = full_ma * full_mb;  // 22-bit result

        return fp16_utils_pkg::fp16_product_bits(res_sign, ea, eb, mant_prod);
    endfunction

endmodule

`default_nettype wire
