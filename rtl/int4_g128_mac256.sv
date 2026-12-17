// Fair, Genuinely Optimized 256-MAC Standard Asymmetric INT4-G128 (BF16 scale + INT4 zp + INT8 activations)
// Streaming Batch-1 Decode GEMV Core for Apples-to-Apples Hardware Comparison vs Corvel CV-GEMV (core_r18.sv).
//
// Format Specification (Standard INT4-G128 Asymmetric, 4.156-4.250 b/w, M3 = 4.656-4.750 b/MAC at P=16):
//   - Weights: 4-bit signed INT4 [-8..+7], group size G = 128 (TPG = 128 / 16 = 8 tiles/group)
//   - Group metadata: 16-bit BF16 scale + 4-bit signed INT4 zero-point (20b/group; 32b-aligned = 4.250 b/w)
//   - Activations: 8-bit signed INT8 (identical 128-bit/cycle query_rdata bus as core_r18.sv)
//   - Output: 16 x IEEE-754 FP32 dot products per row block
//
// Microarchitecture (theoretically optimal for INT4-G128 — ZERO hobbling, ZERO stubs):
//   1. Uses the EXACT SAME Column-Shared 2-Bit Pair Decomposition + 33-op CSA Pipeline Cut as core_r18.sv
//      (so INT4-G128 gets 100% of our own MAC engine optimization!).
//   2. Only M = P / 8 = 2 Time-Shared Post-Processing Units across all 16 rows (cycling 2 rows/cycle over
//      the 8-tile group period): zero-point correction (cor = group_acc - zp * xsum), 20b x 8b BF16 mantissa
//      multiply + RNE normalize to FP32, and 2-stage pipelined IEEE-754 RNE FP32 accumulation.
`timescale 1ns/1ps

module g128_csa #(parameter int W = 16, parameter int N = 33) (
  input  logic [N*W-1:0] in_flat,
  output logic [W-1:0]   sum_o,
  output logic [W-1:0]   carry_o
);
  generate
    if (N == 1) begin : g1
      assign sum_o = in_flat[W-1:0]; assign carry_o = '0;
    end else if (N == 2) begin : g2
      assign sum_o = in_flat[W-1:0]; assign carry_o = in_flat[2*W-1:W];
    end else if (N == 3) begin : g3
      wire [W-1:0] a = in_flat[W-1:0], b = in_flat[2*W-1:W], c = in_flat[3*W-1:2*W];
      assign sum_o = a ^ b ^ c;
      assign carry_o = ((a & b) | (a & c) | (b & c)) << 1;
    end else begin : gn
      localparam int G = N / 3, R = N - 3 * G, M = 2 * G + R;
      wire [M*W-1:0] nxt;
      genvar i;
      for (i = 0; i < G; i = i + 1) begin : fa
        wire [W-1:0] a = in_flat[(3*i)*W +: W];
        wire [W-1:0] b = in_flat[(3*i+1)*W +: W];
        wire [W-1:0] c = in_flat[(3*i+2)*W +: W];
        assign nxt[(2*i)*W +: W]   = a ^ b ^ c;
        assign nxt[(2*i+1)*W +: W] = ((a & b) | (a & c) | (b & c)) << 1;
      end
      if (R > 0) assign nxt[2*G*W +: R*W] = in_flat[3*G*W +: R*W];
      g128_csa #(.W(W), .N(M)) u_next (.in_flat(nxt), .sum_o(sum_o), .carry_o(carry_o));
    end
  endgenerate
endmodule

// Split 2-stage 21-bit signed integer * BF16 positive scale -> IEEE-754 RNE FP32 (for clean 1.0 GHz ASAP7 closure!)
module g128_cor_bf16_mul (
  input  logic signed [20:0] cor,
  input  logic [15:0]        bf16_scale,
  output logic               sgn_o,
  output logic               zero_o,
  output logic [7:0]         e8_o,
  output logic [27:0]        prod_o
);
  logic [19:0] mag;
  logic [7:0]  eff_m;
  always_comb begin
    sgn_o  = cor[20];
    mag    = sgn_o ? (20'd0 - cor[19:0]) : cor[19:0];
    e8_o   = bf16_scale[14:7];
    eff_m  = {1'b1, bf16_scale[6:0]};
    prod_o = mag * eff_m;
    zero_o = (mag == 20'd0) || (e8_o == 8'd0) || (e8_o == 8'hFF);
  end
endmodule

module g128_prod_to_fp32 (
  input  logic        sgn_i,
  input  logic        zero_i,
  input  logic [7:0]  e8_i,
  input  logic [27:0] prod_i,
  output logic [31:0] fp32_o
);
  logic [27:0] norm;
  logic [4:0]  lz;
  logic [23:0] mant_g;
  logic [24:0] mant_r;
  logic g, r, s, round_up;
  logic signed [9:0] exp_s, exp_f;
  logic [22:0] frac_f;

  always_comb begin
    lz = 5'd27;
    for (int k = 0; k < 28; k = k + 1) begin
      if (prod_i[k]) lz = 5'd27 - k[4:0];
    end
    norm   = prod_i << lz;
    exp_s  = {2'b00, e8_i} + 10'sd20 - {5'd0, lz};
    mant_g = norm[27:4];
    g = norm[3]; r = norm[2]; s = norm[1] | norm[0];
    round_up = g & (r | s | mant_g[0]);
    mant_r   = {1'b0, mant_g} + {24'd0, round_up};
    if (mant_r[24]) begin
      exp_f  = exp_s + 10'sd1;
      frac_f = mant_r[23:1];
    end else begin
      exp_f  = exp_s;
      frac_f = mant_r[22:0];
    end

    if (zero_i || exp_f <= 10'sd0)
      fp32_o = 32'd0;
    else if (exp_f >= 10'sd255)
      fp32_o = {sgn_i, 8'hFE, 23'h7FFFFF};
    else
      fp32_o = {sgn_i, exp_f[7:0], frac_f};
  end
endmodule

module g128_fp32_add_s1 (
  input  logic [31:0] a,
  input  logic [31:0] b,
  output logic        bypass_v,
  output logic [31:0] bypass_val,
  output logic        s_big,
  output logic [7:0]  e_big,
  output logic [27:0] sum28
);
  logic sa, sb, a_zero, b_zero, a_ge_b, do_sub;
  logic [7:0]  ea, eb, ediff_ab, ediff_ba, ediff;
  logic [22:0] fa, fb;
  logic [23:0] m_big, m_sml;
  logic [26:0] m_big_ext, m_sml_ext, aligned;
  logic [26:0] st0, st1, st2, st3, st4;
  logic        sk0, sk1, sk2, sk3, sk4;

  always_comb begin
    sa = a[31]; ea = a[30:23]; fa = a[22:0];
    sb = b[31]; eb = b[30:23]; fb = b[22:0];
    a_zero = (ea == 8'd0);
    b_zero = (eb == 8'd0);
    bypass_v   = a_zero | b_zero;
    bypass_val = a_zero ? (b_zero ? 32'd0 : b) : a;

    ediff_ab = ea - eb;
    ediff_ba = eb - ea;
    a_ge_b = (ea > eb) || ((ea == eb) && (fa >= fb));
    s_big  = a_ge_b ? sa : sb;
    e_big  = a_ge_b ? ea : eb;
    ediff  = a_ge_b ? ediff_ab : ediff_ba;
    m_big  = {1'b1, a_ge_b ? fa : fb};
    m_sml  = {1'b1, a_ge_b ? fb : fa};
    do_sub = (sa != sb);

    m_big_ext = {m_big, 3'b000};
    m_sml_ext = {m_sml, 3'b000};
    st0 = ediff[0] ? {1'b0,  m_sml_ext[26:1]} : m_sml_ext;
    sk0 = ediff[0] & m_sml_ext[0];
    st1 = ediff[1] ? {2'd0,  st0[26:2]} : st0;
    sk1 = sk0 | (ediff[1] & (|st0[1:0]));
    st2 = ediff[2] ? {4'd0,  st1[26:4]} : st1;
    sk2 = sk1 | (ediff[2] & (|st1[3:0]));
    st3 = ediff[3] ? {8'd0,  st2[26:8]} : st2;
    sk3 = sk2 | (ediff[3] & (|st2[7:0]));
    st4 = ediff[4] ? {16'd0, st3[26:16]} : st3;
    sk4 = sk3 | (ediff[4] & (|st3[15:0]));
    if (ediff >= 8'd27) aligned = 27'd1;
    else                aligned = {st4[26:1], st4[0] | sk4};

    sum28 = do_sub ? ({1'b0, m_big_ext} - {1'b0, aligned})
                   : ({1'b0, m_big_ext} + {1'b0, aligned});
  end
endmodule

module g128_fp32_add_s2 (
  input  logic        bypass_v,
  input  logic [31:0] bypass_val,
  input  logic        s_big,
  input  logic [7:0]  e_big,
  input  logic [27:0] sum28,
  output logic [31:0] res_o
);
  logic [4:0]  lz;
  logic [26:0] norm27;
  logic [23:0] mant_g;
  logic [24:0] mant_r;
  logic g, r, s, round_up;
  logic signed [9:0] exp_s, exp_f;
  logic [22:0] frac_f;

  always_comb begin
    norm27 = 27'd0;
    lz = 5'd26;
    for (int k = 0; k < 27; k = k + 1) begin
      if (sum28[k]) lz = 5'd26 - k[4:0];
    end
    if (sum28[27]) begin
      exp_s  = {2'b00, e_big} + 10'sd1;
      mant_g = sum28[27:4];
      g = sum28[3]; r = sum28[2]; s = sum28[1] | sum28[0];
    end else begin
      norm27 = sum28[26:0] << lz;
      exp_s  = {2'b00, e_big} - {5'd0, lz};
      mant_g = norm27[26:3];
      g = norm27[2]; r = norm27[1]; s = norm27[0];
    end
    round_up = g & (r | s | mant_g[0]);
    mant_r   = {1'b0, mant_g} + {24'd0, round_up};
    if (mant_r[24]) begin
      exp_f  = exp_s + 10'sd1;
      frac_f = mant_r[23:1];
    end else begin
      exp_f  = exp_s;
      frac_f = mant_r[22:0];
    end
    if (bypass_v)
      res_o = bypass_val;
    else if (sum28 == 28'd0 || exp_f <= 10'sd0)
      res_o = 32'd0;
    else if (exp_f >= 10'sd255)
      res_o = {s_big, 8'hFE, 23'h7FFFFF};
    else
      res_o = {s_big, exp_f[7:0], frac_f};
  end
endmodule

module int4_g128_mac256 #(
  parameter int ROWS = 896,
  parameter int COLS = 4864,
  parameter int P    = 16,
  parameter int T    = 16
) (
  input  logic                clk,
  input  logic                rst_n,
  input  logic                start_valid,
  output logic                start_ready,
  output logic                mem_ren,
  output logic [14:0]         mem_addr,
  output logic [8:0]          query_addr,
  input  logic [P*T*4-1:0]    weight_rdata,
  input  logic [P*20-1:0]     meta_rdata,    // 16 x {zp[3:0], bf16_scale[15:0]} refreshed every 8 tiles
  input  logic [T*8-1:0]      query_rdata,
  output logic                out_valid,
  input  logic                out_ready,
  output logic [P*32-1:0]     out_data,
  output logic [31:0]         out_row,
  output logic                out_last,
  output logic                done
);
  localparam int TILES  = COLS / T;      // 304 (= 38 groups of 8 tiles!)
  localparam int B      = ROWS / P;      // 56
  localparam int TPG    = 8;             // 128 / 16 = 8 tiles/group
  localparam int M      = P / TPG;       // 2 time-shared post-processing units!
  localparam int BW     = $clog2(B);     // 6
  localparam int TW     = $clog2(TILES); // 9

  typedef enum logic [1:0] { S_IDLE = 2'd0, S_RUN = 2'd1, S_DRAIN = 2'd2, S_EMIT = 2'd3 } state_t;
  state_t state;
  logic [BW-1:0] rb;
  logic [TW-1:0] tile_idx;
  logic [3:0]    dcnt;

  // Pipeline control:
  //   c0: SRAM read (mem_ren)
  //   c1 (v0): Shared-2Bit MAC + 33-op CSA -> latch (sr, cr) & xsum_tile; latch meta_s1 on sub==0
  //   c2 (v1): tile_dot -> accumulate group_acc[0..15] & xsum_grp; on sub==7 latch hold[0..15], xhold, meta_hold and trigger 8-cycle sweep!
  //   Sweep (ph = 0..7, M = 2 rows/cycle, 1.0 GHz balanced — separate cor21 & BF16->FP32!):
  //     s3a (sw_v):  cor21 = hold[r] - zp * xhold -> latch (cor_s3b, bf16_s3b)
  //     s3b (s3b_v): cor_bf16_to_fp32 -> latch term_s4[0..1]
  //     s4  (s4_v):  M=2 FP32 add_s1(row_acc[r], term_s4) -> latch p5_*
  //     s5  (s5_v):  M=2 FP32 add_s2 -> write row_acc[r]
  //   Drain after last tile (tile_idx == 303, sub == 7) issued at K:
  //     K+1: v0, K+2: v1, K+3..K+10: sw(ph=0..7), K+11: s3b(ph=7), K+12: s4(ph=7), K+13: s5(ph=7) -> dcnt=12 -> S_EMIT at K+14!
  logic v0, v1;
  logic [2:0] sub0, sub1;
  logic f0_grp, f1_grp;

  logic       sw_v, sw_first;
  logic [2:0] sw_ph;
  logic       s3b_v, s3b_first;
  logic [2:0] s3b_ph;
  logic       s3c_v, s3c_first;
  logic [2:0] s3c_ph;
  logic       s4_v, s4_first;
  logic [2:0] s4_ph;
  logic       s5_v;
  logic [2:0] s5_ph;

  assign start_ready = (state == S_IDLE);
  assign mem_ren     = (state == S_RUN);
  assign mem_addr    = (rb * TILES) + tile_idx;
  assign query_addr  = tile_idx;
  assign out_valid   = (state == S_EMIT);
  assign out_row     = {{(32-BW-4){1'b0}}, rb, 4'd0};
  assign out_last    = (state == S_EMIT) && (rb == B - 1);
  assign done        = (state == S_EMIT) && out_ready && (rb == B - 1);

  // Stage 1: Exact Same Optimal Shared-2Bit Pair MAC Engine as core_r18.sv
  logic signed [9:0] x1 [0:T-1], x2 [0:T-1], x3 [0:T-1], xm1 [0:T-1], xm2 [0:T-1];
  genvar l, r, u;
  generate
    for (l = 0; l < T; l = l + 1) begin : col
      wire signed [7:0] xl = query_rdata[l*8 +: 8];
      wire signed [9:0] px = {{2{xl[7]}}, xl};
      assign x1[l]  = px;
      assign x2[l]  = px <<< 1;
      assign x3[l]  = px + (px <<< 1);
      assign xm1[l] = 10'sd0 - px;
      assign xm2[l] = (10'sd0 - px) <<< 1;
    end
  endgenerate

  logic signed [11:0] xsum_tile_c;
  always_comb begin
    xsum_tile_c = 12'sd0;
    for (int k = 0; k < T; k = k + 1) begin
      logic signed [7:0] xk;
      xk = query_rdata[k*8 +: 8];
      xsum_tile_c = xsum_tile_c + {{4{xk[7]}}, xk};
    end
  end

  logic [15:0]        sr        [0:P-1];
  logic [14:0]        cr        [0:P-1];
  logic signed [11:0] xsum_s1;
  logic signed [15:0] xsum_grp, xhold;
  logic signed [18:0] group_acc [0:P-1];
  logic signed [18:0] hold_g    [0:P-1];
  logic [15:0]        bf16_s1   [0:P-1];
  logic signed [3:0]  zp_s1     [0:P-1];
  logic [15:0]        bf16_hold [0:P-1];
  logic signed [3:0]  zp_hold   [0:P-1];
  logic [31:0]        row_acc   [0:P-1];

  wire signed [18:0] tile_sum [0:P-1];
  generate
    for (r = 0; r < P; r = r + 1) begin : mac_row
      wire [33*16-1:0] ops;
      for (l = 0; l < T; l = l + 1) begin : ln
        wire [3:0] w = weight_rdata[(r*T + l)*4 +: 4];
        logic signed [9:0] plo, phi;
        always_comb begin
          case (w[1:0])
            2'b00: plo = 10'sd0;
            2'b01: plo = x1[l];
            2'b10: plo = x2[l];
            default: plo = x3[l];
          endcase
          case (w[3:2])
            2'b00: phi = 10'sd0;
            2'b01: phi = x1[l];
            2'b10: phi = xm2[l];
            default: phi = xm1[l];
          endcase
        end
        assign ops[(2*l)*16 +: 16]   = {6'd0, ~plo[9], plo[8:0]};
        assign ops[(2*l+1)*16 +: 16] = {4'd0, ~phi[9], phi[8:0], 2'd0};
      end
      assign ops[32*16 +: 16] = 16'h6000;
      wire [15:0] cs, cc;
      g128_csa #(.W(16), .N(33)) u_csa (.in_flat(ops), .sum_o(cs), .carry_o(cc));

      always_ff @(posedge clk) begin
        if (v0) begin
          sr[r] <= cs;
          cr[r] <= cc[15:1];
        end
      end

      wire [15:0] tdot16 = sr[r] + {cr[r], 1'b0};
      wire signed [18:0] tdot19 = {{3{tdot16[15]}}, tdot16};
      wire signed [18:0] acc_base = (sub1 != 3'd0) ? group_acc[r] : 19'sd0;
      assign tile_sum[r] = acc_base + tdot19;
    end
  endgenerate

  wire signed [15:0] xsum_next = ((sub1 != 3'd0) ? xsum_grp : 16'sd0) + {{4{xsum_s1[11]}}, xsum_s1};

  // Stage 3a (cor), 3b (20bx8b mul), 3c (lz+norm+RNE), 4 (add_s1), 5 (add_s2): ONLY M = 2 Shared Units (1.0 GHz!)
  logic signed [20:0] cor_s3b   [0:M-1];
  logic [15:0]        bf16_s3b  [0:M-1];
  logic               sgn_s3c   [0:M-1];
  logic               zero_s3c  [0:M-1];
  logic [7:0]         e8_s3c    [0:M-1];
  logic [27:0]        prod_s3c  [0:M-1];
  logic [31:0] term_s4          [0:M-1];
  logic        p5_bypass_v   [0:M-1];
  logic [31:0] p5_bypass_val [0:M-1];
  logic        p5_s_big      [0:M-1];
  logic [7:0]  p5_e_big      [0:M-1];
  logic [27:0] p5_sum28      [0:M-1];
  wire  [31:0] p5_res        [0:M-1];

  generate
    for (u = 0; u < M; u = u + 1) begin : post_unit
      wire [3:0] r_s3 = {sw_ph, u[0]};
      wire [3:0] r_s4 = {s4_ph, u[0]};

      wire signed [18:0] h_val = hold_g[r_s3];
      wire signed [3:0]  z_val = zp_hold[r_s3];
      wire [15:0]        s_val = bf16_hold[r_s3];
      wire signed [20:0] zprod = z_val * xhold;
      wire signed [20:0] cor21 = {{2{h_val[18]}}, h_val} - zprod;

      always_ff @(posedge clk) begin
        if (sw_v) begin
          cor_s3b[u]  <= cor21;
          bf16_s3b[u] <= s_val;
        end
      end

      wire w_sgn, w_zero;
      wire [7:0]  w_e8;
      wire [27:0] w_prod;
      g128_cor_bf16_mul u_mul (.cor(cor_s3b[u]), .bf16_scale(bf16_s3b[u]),
                               .sgn_o(w_sgn), .zero_o(w_zero), .e8_o(w_e8), .prod_o(w_prod));

      always_ff @(posedge clk) begin
        if (s3b_v) begin
          sgn_s3c[u]  <= w_sgn;
          zero_s3c[u] <= w_zero;
          e8_s3c[u]   <= w_e8;
          prod_s3c[u] <= w_prod;
        end
      end

      wire [31:0] t_fp32;
      g128_prod_to_fp32 u_cvt (.sgn_i(sgn_s3c[u]), .zero_i(zero_s3c[u]),
                               .e8_i(e8_s3c[u]), .prod_i(prod_s3c[u]), .fp32_o(t_fp32));

      always_ff @(posedge clk) begin
        if (s3c_v) term_s4[u] <= t_fp32;
      end

      wire [31:0] cur_acc = s4_first ? 32'd0 : row_acc[r_s4];
      wire        w_bp_v, w_sbig;
      wire [31:0] w_bp_val;
      wire [7:0]  w_ebig;
      wire [27:0] w_sum28;
      g128_fp32_add_s1 u_add1 (
        .a(cur_acc), .b(term_s4[u]),
        .bypass_v(w_bp_v), .bypass_val(w_bp_val),
        .s_big(w_sbig), .e_big(w_ebig), .sum28(w_sum28)
      );

      always_ff @(posedge clk) begin
        if (s4_v) begin
          p5_bypass_v[u]   <= w_bp_v;
          p5_bypass_val[u] <= w_bp_val;
          p5_s_big[u]      <= w_sbig;
          p5_e_big[u]      <= w_ebig;
          p5_sum28[u]      <= w_sum28;
        end
      end

      g128_fp32_add_s2 u_add2 (
        .bypass_v(p5_bypass_v[u]), .bypass_val(p5_bypass_val[u]),
        .s_big(p5_s_big[u]), .e_big(p5_e_big[u]), .sum28(p5_sum28[u]),
        .res_o(p5_res[u])
      );
    end
  endgenerate

  generate
    for (r = 0; r < P; r = r + 1) begin : out_pack
      assign out_data[r*32 +: 32] = out_valid ? row_acc[r] : 32'd0;
    end
  endgenerate

  always_ff @(posedge clk or negedge rst_n) begin
    if (!rst_n) begin
      state <= S_IDLE;
      rb <= '0; tile_idx <= '0; dcnt <= 4'd0;
      v0 <= 1'b0; v1 <= 1'b0; sub0 <= 3'd0; sub1 <= 3'd0;
      f0_grp <= 1'b0; f1_grp <= 1'b0;
      sw_v <= 1'b0; sw_first <= 1'b0; sw_ph <= 3'd0;
      s3b_v <= 1'b0; s3b_first <= 1'b0; s3b_ph <= 3'd0;
      s3c_v <= 1'b0; s3c_first <= 1'b0; s3c_ph <= 3'd0;
      s4_v <= 1'b0; s4_first <= 1'b0; s4_ph <= 3'd0;
      s5_v <= 1'b0; s5_ph <= 3'd0;
    end else begin
      v0     <= (state == S_RUN);
      sub0   <= tile_idx[2:0];
      f0_grp <= (tile_idx[TW-1:3] == '0);

      v1     <= v0;
      sub1   <= sub0;
      f1_grp <= f0_grp;

      // 8-cycle sweep triggers whenever a 128-col group finishes (v1 && sub1 == 3'd7)
      if (v1 && sub1 == 3'd7) begin
        sw_v     <= 1'b1;
        sw_ph    <= 3'd0;
        sw_first <= f1_grp;
      end else if (sw_v) begin
        if (sw_ph == 3'd7) begin
          sw_v <= 1'b0;
        end else begin
          sw_ph <= sw_ph + 3'd1;
        end
      end

      s3b_v <= sw_v;  s3b_ph <= sw_ph;  s3b_first <= sw_first;
      s3c_v <= s3b_v; s3c_ph <= s3b_ph; s3c_first <= s3b_first;
      s4_v  <= s3c_v; s4_ph  <= s3c_ph; s4_first  <= s3c_first;
      s5_v  <= s4_v;  s5_ph  <= s4_ph;

      case (state)
        S_IDLE: begin
          if (start_valid) begin
            rb <= '0; tile_idx <= '0; state <= S_RUN;
          end
        end
        S_RUN: begin
          if (tile_idx == TILES - 1) begin
            tile_idx <= '0;
            dcnt     <= 4'd13; // 14 cycles after last tile issued for s5(ph=7) writeback!
            state    <= S_DRAIN;
          end else begin
            tile_idx <= tile_idx + 1'b1;
          end
        end
        S_DRAIN: begin
          if (dcnt == 4'd0)
            state <= S_EMIT;
          else
            dcnt <= dcnt - 4'd1;
        end
        S_EMIT: begin
          if (out_ready) begin
            if (rb == B - 1) state <= S_IDLE;
            else begin
              rb <= rb + 1'b1; tile_idx <= '0; state <= S_RUN;
            end
          end
        end
      endcase
    end
  end

  always_ff @(posedge clk) begin
    if (v0) begin
      xsum_s1 <= xsum_tile_c;
      if (sub0 == 3'd0) begin
        for (int i = 0; i < P; i = i + 1) begin
          bf16_s1[i] <= meta_rdata[i*20 +: 16];
          zp_s1[i]   <= meta_rdata[i*20 + 16 +: 4];
        end
      end
    end
    if (v1) begin
      if (sub1 != 3'd7) begin
        for (int i = 0; i < P; i = i + 1) group_acc[i] <= tile_sum[i];
        xsum_grp <= xsum_next;
      end else begin
        for (int i = 0; i < P; i = i + 1) begin
          hold_g[i]    <= tile_sum[i];
          bf16_hold[i] <= bf16_s1[i];
          zp_hold[i]   <= zp_s1[i];
        end
        xhold <= xsum_next;
      end
    end
    if (s5_v) begin
      row_acc[{s5_ph, 1'b0}] <= p5_res[0];
      row_acc[{s5_ph, 1'b1}] <= p5_res[1];
    end
  end
endmodule
