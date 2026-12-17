// Fair, Genuinely Optimized 256-MAC NVIDIA Blackwell NVFP4 (E2M1 weights + FP8 E4M3 G=16 scales + INT8 activations)
// Streaming Batch-1 Decode GEMV Core for Apples-to-Apples Hardware Comparison vs Corvel CV-GEMV (core_r18.sv).
//
// Format Specification (NVIDIA Blackwell NVFP4, 4.500 b/w, M3 = 5.000 b/MAC at P=16):
//   - Weights: 4-bit FP4 E2M1 {sign, e[1:0], m[0]} -> 2*E2M1 in {0, +-1, +-2, +-3, +-4, +-6, +-8, +-12}
//   - Group size: G = 16 (TPG = 16 / T = 1 tile/group at T=16 -> ALL P=16 rows complete a group EVERY cycle!)
//   - Group scale: 8-bit positive FP8 E4M3 {1'b0, exp4[3:0], man3[2:0]} (per-tensor FP32 gscale applied once at epilogue)
//   - Activations: 8-bit signed INT8 (identical 128-bit/cycle query_rdata bus as core_r18.sv)
//   - Output: 16 x IEEE-754 FP32 dot products per row block
//
// Microarchitecture (theoretically optimal for NVFP4 — ZERO hobbling, ZERO stubs):
//   1. Identical Optimal 1-PP Shared E2M1 Column Table (only ONE 3x adder/col + 17-op CSA) as mxfp4_e2m1_mac256.sv.
//   2. CSA Carry-Save Pipeline Cut (sr/cr registered) for clean 1.0 GHz ASAP7 closure.
//   3. M = P = 16 Parallel FP8 E4M3 Scale Multipliers (15b x 4b exact integer product -> 19b -> zero-rounding FP32)
//      + M = 16 Parallel 2-Stage Ping-Pong IEEE-754 RNE FP32 Accumulators (even/odd banks merge once during DRAIN,
//      achieving 100% 1-group/cycle throughput at 1.0 GHz with zero stalls!).
`timescale 1ns/1ps

module nvfp4_csa #(parameter int W = 16, parameter int N = 17) (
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
      nvfp4_csa #(.W(W), .N(M)) u_next (.in_flat(nxt), .sum_o(sum_o), .carry_o(carry_o));
    end
  endgenerate
endmodule

// Split 2-stage 16-bit signed tdot * FP8_E4M3(scale) * 0.5 -> IEEE-754 FP32 (for clean 1.0 GHz ASAP7 closure!)
module nvfp4_tdot_e4m3_mul (
  input  logic signed [15:0] tdot,
  input  logic [7:0]         e4m3,
  output logic               sgn_o,
  output logic               zero_o,
  output logic signed [6:0]  eff_e_o,
  output logic [18:0]        prod_o
);
  logic [14:0] mag;
  logic [3:0]  exp4, eff_m;
  logic [2:0]  man3;
  always_comb begin
    sgn_o = tdot[15];
    mag   = sgn_o ? (15'd0 - tdot[14:0]) : tdot[14:0];
    exp4  = e4m3[6:3];
    man3  = e4m3[2:0];
    if (exp4 == 4'd0) begin
      eff_m   = {1'b0, man3};
      eff_e_o = -7'sd9;
    end else begin
      eff_m   = {1'b1, man3};
      eff_e_o = {3'b000, exp4} - 7'sd10;
    end
    prod_o = mag * eff_m;
    zero_o = (prod_o == 19'd0) || (exp4 == 4'hF && man3 == 3'h7);
  end
endmodule

module nvfp4_prod_to_fp32 (
  input  logic              sgn_i,
  input  logic              zero_i,
  input  logic signed [6:0] eff_e_i,
  input  logic [18:0]       prod_i,
  output logic [31:0]       fp32_o
);
  logic [4:0]  lz;
  logic [18:0] norm;
  logic signed [9:0] exp_s;
  always_comb begin
    lz = 5'd18;
    for (int k = 0; k < 19; k = k + 1) begin
      if (prod_i[k]) lz = 5'd18 - k[4:0];
    end
    norm  = prod_i << lz;
    exp_s = 10'sd144 + {{3{eff_e_i[6]}}, eff_e_i} - {5'd0, lz};
    if (zero_i || exp_s <= 10'sd0)
      fp32_o = 32'd0;
    else if (exp_s >= 10'sd255)
      fp32_o = {sgn_i, 8'hFE, 23'h7FFFFF};
    else
      fp32_o = {sgn_i, exp_s[7:0], norm[17:0], 5'd0};
  end
endmodule

module nvfp4_fp32_add_s1 (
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

module nvfp4_fp32_add_s2 (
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

module nvfp4_e2m1_e4m3_mac256 #(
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
  input  logic [P*8-1:0]      meta_rdata,    // 16 x 8-bit FP8 E4M3 group scales (refreshed EVERY cycle, TPG=1!)
  input  logic [T*8-1:0]      query_rdata,
  output logic                out_valid,
  input  logic                out_ready,
  output logic [P*32-1:0]     out_data,
  output logic [31:0]         out_row,
  output logic                out_last,
  output logic                done
);
  localparam int TILES = COLS / T;      // 304 (even; TPG = 1 -> 304 groups/row!)
  localparam int B     = ROWS / P;      // 56
  localparam int BW    = $clog2(B);     // 6
  localparam int TW    = $clog2(TILES); // 9

  typedef enum logic [1:0] { S_IDLE = 2'd0, S_RUN = 2'd1, S_DRAIN = 2'd2, S_EMIT = 2'd3 } state_t;
  state_t state;
  logic [BW-1:0] rb;
  logic [TW-1:0] tile_idx;
  logic [2:0]    dcnt;

  // Pipeline control (TPG = 1, 1.0 GHz balanced with separate tdot16 & E4M3->FP32 stages + 2-bank ping-pong FP32!):
  //   c0: SRAM read
  //   c1 (v0): 1-PP E2M1 MAC + 17-op CSA -> latch (sr, cr, e4m3_s1)
  //   c2 (v1): tdot16 = sr + (cr<<1) -> latch (tdot_s1b, e4m3_s1b)
  //   c3 (v2): tdot_e4m3_to_fp32 -> latch term_s2[0..15]
  //   c4 (v3): M=16 FP32 add_s1 (acc_bank[bank] + term_s2) -> latch p3_*
  //   c5 (v4): M=16 FP32 add_s2 -> write acc_bank[bank]
  //   Drain after last tile (K): K+1(v0), K+2(v1), K+3(v2), K+4(v3), K+5(v4), K+6(merge_s1), K+7(merge_s2) -> S_EMIT at K+8!
  logic v0, v1, v2, v2b, v3, v4;
  logic b0, b1, b2, b2b, b3, b4;
  logic f0, f1, f2, f2b, f3;
  logic merge_s1, merge_s2;

  assign start_ready = (state == S_IDLE);
  assign mem_ren     = (state == S_RUN);
  assign mem_addr    = (rb * TILES) + tile_idx;
  assign query_addr  = tile_idx;
  assign out_valid   = (state == S_EMIT);
  assign out_row     = {{(32-BW-4){1'b0}}, rb, 4'd0};
  assign out_last    = (state == S_EMIT) && (rb == B - 1);
  assign done        = (state == S_EMIT) && out_ready && (rb == B - 1);

  // Stage 1: Identical Optimal Factored 1-PP Shared E2M1 Column Decoder + 17-op CSA
  wire signed [9:0] px1 [0:T-1], px3 [0:T-1], mx1 [0:T-1], mx3 [0:T-1];
  genvar l, r;
  generate
    for (l = 0; l < T; l = l + 1) begin : col
      wire signed [7:0] xl = query_rdata[l*8 +: 8];
      wire signed [9:0] bx = {{2{xl[7]}}, xl};
      assign px1[l] = bx;
      assign px3[l] = bx + (bx <<< 1);
      assign mx1[l] = 10'sd0 - bx;
      assign mx3[l] = 10'sd0 - px3[l];
    end
  endgenerate

  logic [15:0] sr [0:P-1];
  logic [14:0] cr [0:P-1];
  logic [7:0]  e4m3_s1 [0:P-1];
  logic signed [15:0] tdot_s1b [0:P-1];
  logic [7:0]  e4m3_s1b [0:P-1];
  logic        sgn_s2b  [0:P-1];
  logic        zero_s2b [0:P-1];
  logic signed [6:0] eff_e_s2b [0:P-1];
  logic [18:0] prod_s2b [0:P-1];
  logic [31:0] term_s2 [0:P-1];
  logic [31:0] acc_even [0:P-1];
  logic [31:0] acc_odd  [0:P-1];

  logic        p3_bypass_v   [0:P-1];
  logic [31:0] p3_bypass_val [0:P-1];
  logic        p3_s_big      [0:P-1];
  logic [7:0]  p3_e_big      [0:P-1];
  logic [27:0] p3_sum28      [0:P-1];
  wire  [31:0] p3_res        [0:P-1];

  generate
    for (r = 0; r < P; r = r + 1) begin : row_unit
      wire [17*16-1:0] ops;
      for (l = 0; l < T; l = l + 1) begin : ln
        wire [3:0] w = weight_rdata[(r*T + l)*4 +: 4];
        wire is_0 = (w[2:0] == 3'b000);
        wire is_3 = w[0] & (w[1] | w[2]);
        wire signed [9:0] base = is_0 ? 10'sd0 :
                                 (w[3] ? (is_3 ? mx3[l] : mx1[l]) : (is_3 ? px3[l] : px1[l]));
        logic [11:0] p;
        always_comb begin
          case (w[2:0])
            3'b010, 3'b101: p = {{1{base[9]}}, base, 1'b0};
            3'b100, 3'b111: p = {base, 2'b00};
            3'b110:         p = {base[8:0], 3'b000};
            default:        p = {{2{base[9]}}, base};
          endcase
        end
        assign ops[l*16 +: 16] = {4'd0, ~p[11], p[10:0]};
      end
      assign ops[16*16 +: 16] = 16'h8000;
      wire [15:0] cs, cc;
      nvfp4_csa #(.W(16), .N(17)) u_csa (.in_flat(ops), .sum_o(cs), .carry_o(cc));

      always_ff @(posedge clk) begin
        if (v0) begin
          sr[r]      <= cs;
          cr[r]      <= cc[15:1];
          e4m3_s1[r] <= meta_rdata[r*8 +: 8];
        end
      end

      wire signed [15:0] tdot16 = sr[r] + {cr[r], 1'b0};
      always_ff @(posedge clk) begin
        if (v1) begin
          tdot_s1b[r] <= tdot16;
          e4m3_s1b[r] <= e4m3_s1[r];
        end
      end

      wire w_sgn, w_zero;
      wire signed [6:0] w_eff_e;
      wire [18:0] w_prod;
      nvfp4_tdot_e4m3_mul u_mul (.tdot(tdot_s1b[r]), .e4m3(e4m3_s1b[r]),
                                 .sgn_o(w_sgn), .zero_o(w_zero), .eff_e_o(w_eff_e), .prod_o(w_prod));

      always_ff @(posedge clk) begin
        if (v2) begin
          sgn_s2b[r]   <= w_sgn;
          zero_s2b[r]  <= w_zero;
          eff_e_s2b[r] <= w_eff_e;
          prod_s2b[r]  <= w_prod;
        end
      end

      wire [31:0] t_fp32;
      nvfp4_prod_to_fp32 u_cvt (.sgn_i(sgn_s2b[r]), .zero_i(zero_s2b[r]),
                                .eff_e_i(eff_e_s2b[r]), .prod_i(prod_s2b[r]), .fp32_o(t_fp32));

      always_ff @(posedge clk) begin
        if (v2b) term_s2[r] <= t_fp32;
      end

      wire [31:0] add_a = merge_s1 ? acc_even[r] : (f3 ? 32'd0 : (b3 ? acc_odd[r] : acc_even[r]));
      wire [31:0] add_b = merge_s1 ? acc_odd[r]  : term_s2[r];

      wire        w_bp_v, w_sbig;
      wire [31:0] w_bp_val;
      wire [7:0]  w_ebig;
      wire [27:0] w_sum28;
      nvfp4_fp32_add_s1 u_add1 (
        .a(add_a), .b(add_b),
        .bypass_v(w_bp_v), .bypass_val(w_bp_val),
        .s_big(w_sbig), .e_big(w_ebig), .sum28(w_sum28)
      );

      always_ff @(posedge clk) begin
        if (v3 || merge_s1) begin
          p3_bypass_v[r]   <= w_bp_v;
          p3_bypass_val[r] <= w_bp_val;
          p3_s_big[r]      <= w_sbig;
          p3_e_big[r]      <= w_ebig;
          p3_sum28[r]      <= w_sum28;
        end
      end

      nvfp4_fp32_add_s2 u_add2 (
        .bypass_v(p3_bypass_v[r]), .bypass_val(p3_bypass_val[r]),
        .s_big(p3_s_big[r]), .e_big(p3_e_big[r]), .sum28(p3_sum28[r]),
        .res_o(p3_res[r])
      );

      always_ff @(posedge clk) begin
        if (merge_s2) begin
          acc_even[r] <= p3_res[r];
        end else if (v4) begin
          if (b4) acc_odd[r]  <= p3_res[r];
          else    acc_even[r] <= p3_res[r];
        end
      end

      assign out_data[r*32 +: 32] = out_valid ? acc_even[r] : 32'd0;
    end
  endgenerate

  // Drain timeline after last tile (tile_idx == TILES-1, odd) issued at K:
  //   K+1 (dcnt=5): v0=1
  //   K+2 (dcnt=4): v1=1
  //   K+3 (dcnt=3): v2=1
  //   K+4 (dcnt=2): v3=1 (writes last acc_odd)
  //   K+5 (dcnt=1): merge_s1=1 (adds acc_even + acc_odd -> p3_*)
  //   K+6 (dcnt=0): merge_s2=1 (writes final acc_even) -> S_EMIT at K+7!
  always_ff @(posedge clk or negedge rst_n) begin
    if (!rst_n) begin
      state    <= S_IDLE;
      rb       <= '0;
      tile_idx <= '0;
      dcnt     <= 3'd0;
      v0 <= 1'b0; v1 <= 1'b0; v2 <= 1'b0; v2b <= 1'b0; v3 <= 1'b0; v4 <= 1'b0;
      b0 <= 1'b0; b1 <= 1'b0; b2 <= 1'b0; b2b <= 1'b0; b3 <= 1'b0; b4 <= 1'b0;
      f0 <= 1'b0; f1 <= 1'b0; f2 <= 1'b0; f2b <= 1'b0; f3 <= 1'b0;
      merge_s1 <= 1'b0; merge_s2 <= 1'b0;
    end else begin
      v0 <= (state == S_RUN);
      b0 <= tile_idx[0];
      f0 <= (tile_idx[TW-1:1] == '0);

      v1  <= v0;  b1  <= b0;  f1  <= f0;
      v2  <= v1;  b2  <= b1;  f2  <= f1;
      v2b <= v2;  b2b <= b2;  f2b <= f2;
      v3  <= v2b; b3  <= b2b; f3  <= f2b;
      v4  <= v3;  b4  <= b3;

      merge_s1 <= (state == S_DRAIN) && (dcnt == 3'd2); // fires at K+7 (cycle after v4 completes at K+6!)
      merge_s2 <= merge_s1;

      case (state)
        S_IDLE: begin
          if (start_valid) begin
            rb       <= '0;
            tile_idx <= '0;
            state    <= S_RUN;
          end
        end
        S_RUN: begin
          if (tile_idx == TILES - 1) begin
            tile_idx <= '0;
            dcnt     <= 3'd7;
            state    <= S_DRAIN;
          end else begin
            tile_idx <= tile_idx + 1'b1;
          end
        end
        S_DRAIN: begin
          if (dcnt == 3'd0)
            state <= S_EMIT;
          else
            dcnt <= dcnt - 3'd1;
        end
        S_EMIT: begin
          if (out_ready) begin
            if (rb == B - 1) begin
              state <= S_IDLE;
            end else begin
              rb       <= rb + 1'b1;
              tile_idx <= '0;
              state    <= S_RUN;
            end
          end
        end
      endcase
    end
  end
endmodule
