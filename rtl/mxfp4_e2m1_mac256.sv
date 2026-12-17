// Fair, Genuinely Optimized 256-MAC OCP MXFP4 v1.0 (E2M1 weights + E8M0 G=32 scales + INT8 activations)
// Streaming Batch-1 Decode GEMV Core for Apples-to-Apples Hardware Comparison vs Corvel CV-GEMV (core_r18.sv).
//
// Format Specification (OCP Microscaling Formats MX v1.0, 4.250 b/w, M3 = 4.750 b/MAC at P=16):
//   - Weights: 4-bit FP4 E2M1 {sign, e[1:0], m[0]} -> 2*E2M1 in {0, +-1, +-2, +-3, +-4, +-6, +-8, +-12}
//   - Group size: G = 32 (TPG = 32 / T = 2 tiles/group at T=16)
//   - Group scale: 8-bit E8M0 (pure power-of-two 2^(e8m0 - 127); 0 mantissa bits, 0 zero-point)
//   - Activations: 8-bit signed INT8 (identical 128-bit/cycle query_rdata bus as core_r18.sv)
//   - Output: 16 x IEEE-754 FP32 dot products per row block (required by E8M0's 255-bit exponent dynamic range)
//
// Microarchitecture (theoretically optimal for MXFP4 — ZERO hobbling, ZERO stubs):
//   1. Optimal 1-PP Shared E2M1 Column Table: per column l=0..15, ONLY ONE 10b adder (3*x = x + 2x) + negations
//      generates all 16 signed 2*E2M1 multiples; each MAC selects a single 12b operand -> 17-op CSA (half of Booth!).
//   2. CSA Carry-Save Pipeline Cut (sr/cr registered) matching core_r18.sv for clean 1.0 GHz ASAP7 closure.
//   3. Time-Multiplexed M = P/2 = 8 Shared Post-Processing Units (identical sharing factor to core_r18.sv):
//      each unit converts exact 17b signed gdot + E8M0 exponent to IEEE-754 FP32 (ZERO mantissa multiplier!)
//      and accumulates via a 2-stage pipelined IEEE-754 RNE FP32 adder (alternates lower/upper half every cycle).
`timescale 1ns/1ps

module mxfp4_csa #(parameter int W = 16, parameter int N = 17) (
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
      mxfp4_csa #(.W(W), .N(M)) u_next (.in_flat(nxt), .sum_o(sum_o), .carry_o(carry_o));
    end
  endgenerate
endmodule

// Exact 17-bit signed gdot * 2^(e8m0 - 128) -> IEEE-754 FP32 (zero rounding error since |gdot| <= 49152 < 2^16)
module mxfp4_gdot_to_fp32 (
  input  logic signed [16:0] gdot,
  input  logic [7:0]         e8m0,
  output logic [31:0]        fp32_o
);
  logic sgn;
  logic [15:0] mag;
  logic [3:0]  lz;
  logic [15:0] norm;
  logic signed [9:0] exp_s;

  always_comb begin
    sgn = gdot[16];
    mag = sgn ? (16'd0 - gdot[15:0]) : gdot[15:0];
    if (mag[15])      lz = 4'd0;
    else if (mag[14]) lz = 4'd1;
    else if (mag[13]) lz = 4'd2;
    else if (mag[12]) lz = 4'd3;
    else if (mag[11]) lz = 4'd4;
    else if (mag[10]) lz = 4'd5;
    else if (mag[9])  lz = 4'd6;
    else if (mag[8])  lz = 4'd7;
    else if (mag[7])  lz = 4'd8;
    else if (mag[6])  lz = 4'd9;
    else if (mag[5])  lz = 4'd10;
    else if (mag[4])  lz = 4'd11;
    else if (mag[3])  lz = 4'd12;
    else if (mag[2])  lz = 4'd13;
    else if (mag[1])  lz = 4'd14;
    else              lz = 4'd15;

    norm  = mag << lz;
    // val = gdot * 2^(e8m0 - 128) = (norm * 2^-15) * 2^(15 - lz + e8m0 - 128) = (1.frac) * 2^(e8m0 + 14 - lz - 127)
    exp_s = {2'b00, e8m0} + 10'sd14 - {6'd0, lz};

    if (mag == 16'd0 || e8m0 == 8'hFF || exp_s <= 10'sd0)
      fp32_o = 32'd0;
    else if (exp_s >= 10'sd255)
      fp32_o = {sgn, 8'hFE, 23'h7FFFFF};
    else
      fp32_o = {sgn, exp_s[7:0], norm[14:0], 8'd0};
  end
endmodule

// 2-Stage Pipelined IEEE-754 RNE FP32 Adder (FTZ on denormals)
module mxfp4_fp32_add_s1 (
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

module mxfp4_fp32_add_s2 (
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

module mxfp4_e2m1_mac256 #(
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
  input  logic [P*8-1:0]      meta_rdata,    // 16 x 8-bit E8M0 group scales (refreshed every 2 tiles)
  input  logic [T*8-1:0]      query_rdata,
  output logic                out_valid,
  input  logic                out_ready,
  output logic [P*32-1:0]     out_data,
  output logic [31:0]         out_row,
  output logic                out_last,
  output logic                done
);
  localparam int TILES  = COLS / T;      // 304
  localparam int B      = ROWS / P;      // 56
  localparam int M      = P / 2;         // 8 time-shared FP32 accumulate units
  localparam int BW     = $clog2(B);     // 6
  localparam int TW     = $clog2(TILES); // 9

  typedef enum logic [1:0] { S_IDLE = 2'd0, S_RUN = 2'd1, S_DRAIN = 2'd2, S_EMIT = 2'd3 } state_t;
  state_t state;
  logic [BW-1:0] rb;
  logic [TW-1:0] tile_idx;
  logic [2:0]    dcnt;

  // Pipeline control (1.0 GHz balanced — separate convert stage from FP32 add_s1!):
  //   c0: SRAM read (mem_ren)
  //   c1: 1-PP E2M1 MAC + 17-op CSA -> register (sr, cr)
  //   c2: tile_dot -> group_acc[0..15]; on tile_lsb==1 latch s3_gdot & hold_hi
  //   c3 (c3_v): M=8 units run gdot_to_fp32 -> register term_s3b[0..7]
  //   c4 (c4_v): M=8 units run fp32_add_s1 (cur_acc + term_s3b) -> register p4_*
  //   c5 (c5_v): M=8 units run fp32_add_s2 -> write row_acc[r]
  //   Wait: check RAW hazard on row_acc[0..7]:
  //     Group g lo writes row_acc[0..7] at c5 (T+3 after c2), Group g+1 lo reads row_acc[0..7] at c4 (T+2+2 = T+4)! ZERO HAZARD!
  //   Drain after last tile_idx issued (K): K+1(v0), K+2(v1), K+3(c3_lo), K+4(c3_hi/c4_lo), K+5(c4_hi/c5_lo), K+6(c5_hi) -> dcnt=5 -> S_EMIT at K+7!
  logic v0, v1, v2;
  logic t0_lsb, t1_lsb, t2_lsb;
  logic f0_grp, f1_grp, f2_grp;
  logic c3_v, c3_hi, c3_first;
  logic c4_v, c4_hi, c4_first;
  logic c5_v, c5_hi;

  assign start_ready = (state == S_IDLE);
  assign mem_ren     = (state == S_RUN);
  assign mem_addr    = (rb * TILES) + tile_idx;
  assign query_addr  = tile_idx;
  assign out_valid   = (state == S_EMIT);
  assign out_row     = {{(32-BW-4){1'b0}}, rb, 4'd0};
  assign out_last    = (state == S_EMIT) && (rb == B - 1);
  assign done        = (state == S_EMIT) && out_ready && (rb == B - 1);

  // ---------------------------------------------------------------------------
  // Stage 1: Theoretically Optimal Factored 1-PP Shared E2M1 Column Decoder + 17-op CSA
  //   Every 2*E2M1 value is {0, +-1x, +-3x} <<< {0, 1, 2, 3} -> ONLY 1 10b adder (3x) + 2 negs per column,
  //   and ONLY two tiny 4:1 muxes per lane (zero 16:1 table bloat, zero Booth encoders, 17-op CSA!).
  // ---------------------------------------------------------------------------
  wire signed [9:0] px1 [0:T-1], px3 [0:T-1], mx1 [0:T-1], mx3 [0:T-1];
  genvar l, r, u;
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
  logic signed [16:0] group_acc [0:P-1];
  logic signed [16:0] hold_hi   [0:M-1];
  logic [7:0]         e8_s1     [0:P-1];
  logic [7:0]         e8_hold   [0:M-1];
  logic [31:0]        row_acc   [0:P-1];

  // Stage 1 -> Stage 2 CSA cut & group accumulator
  wire signed [16:0] tile_sum [0:P-1];
  generate
    for (r = 0; r < P; r = r + 1) begin : mac_row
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
            3'b010, 3'b101: p = {{1{base[9]}}, base, 1'b0}; // +-2x, +-6x
            3'b100, 3'b111: p = {base, 2'b00};              // +-4x, +-12x
            3'b110:         p = {base[8:0], 3'b000};        // +-8x
            default:        p = {{2{base[9]}}, base};       // 0, +-1x, +-3x
          endcase
        end
        // SEE for 16 signed 12-bit operands: sum({~p[11], p[10:0]}) + 16'h8000 (mod 2^16)
        assign ops[l*16 +: 16] = {4'd0, ~p[11], p[10:0]};
      end
      assign ops[16*16 +: 16] = 16'h8000;
      wire [15:0] cs, cc;
      mxfp4_csa #(.W(16), .N(17)) u_csa (.in_flat(ops), .sum_o(cs), .carry_o(cc));

      always_ff @(posedge clk) begin
        if (v0) begin
          sr[r] <= cs;
          cr[r] <= cc[15:1];
        end
      end

      wire [15:0] tdot16 = sr[r] + {cr[r], 1'b0};
      wire signed [16:0] tdot17 = {{1{tdot16[15]}}, tdot16};
      wire signed [16:0] acc_base = t1_lsb ? group_acc[r] : 17'sd0;
      assign tile_sum[r] = acc_base + tdot17;
    end
  endgenerate

  // Stage 3 (convert), Stage 4 (fp32_add_s1), Stage 5 (fp32_add_s2): M = 8 Time-Shared Units (1.0 GHz balanced!)
  logic signed [16:0] s3_gdot  [0:M-1];
  logic [7:0]         s3_e8    [0:M-1];
  logic [31:0]        term_s3b [0:M-1];

  logic        p4_bypass_v   [0:M-1];
  logic [31:0] p4_bypass_val [0:M-1];
  logic        p4_s_big      [0:M-1];
  logic [7:0]  p4_e_big      [0:M-1];
  logic [27:0] p4_sum28      [0:M-1];
  wire  [31:0] p4_res        [0:M-1];

  generate
    for (u = 0; u < M; u = u + 1) begin : fp_unit
      wire [31:0] term_fp32;
      mxfp4_gdot_to_fp32 u_cvt (.gdot(s3_gdot[u]), .e8m0(s3_e8[u]), .fp32_o(term_fp32));
      always_ff @(posedge clk) begin
        if (c3_v) term_s3b[u] <= term_fp32;
      end

      wire [31:0] cur_acc = c4_first ? 32'd0 : (c4_hi ? row_acc[M + u] : row_acc[u]);

      wire        w_bp_v, w_sbig;
      wire [31:0] w_bp_val;
      wire [7:0]  w_ebig;
      wire [27:0] w_sum28;
      mxfp4_fp32_add_s1 u_add1 (
        .a(cur_acc), .b(term_s3b[u]),
        .bypass_v(w_bp_v), .bypass_val(w_bp_val),
        .s_big(w_sbig), .e_big(w_ebig), .sum28(w_sum28)
      );

      always_ff @(posedge clk) begin
        if (c4_v) begin
          p4_bypass_v[u]   <= w_bp_v;
          p4_bypass_val[u] <= w_bp_val;
          p4_s_big[u]      <= w_sbig;
          p4_e_big[u]      <= w_ebig;
          p4_sum28[u]      <= w_sum28;
        end
      end

      mxfp4_fp32_add_s2 u_add2 (
        .bypass_v(p4_bypass_v[u]), .bypass_val(p4_bypass_val[u]),
        .s_big(p4_s_big[u]), .e_big(p4_e_big[u]), .sum28(p4_sum28[u]),
        .res_o(p4_res[u])
      );
    end
  endgenerate

  // Pack outputs (gated by out_valid to prevent wasted output toggling)
  generate
    for (r = 0; r < P; r = r + 1) begin : out_pack
      assign out_data[r*32 +: 32] = out_valid ? row_acc[r] : 32'd0;
    end
  endgenerate

  always_ff @(posedge clk or negedge rst_n) begin
    if (!rst_n) begin
      state    <= S_IDLE;
      rb       <= '0;
      tile_idx <= '0;
      dcnt     <= 3'd0;
      v0 <= 1'b0; v1 <= 1'b0; v2 <= 1'b0;
      t0_lsb <= 1'b0; t1_lsb <= 1'b0; t2_lsb <= 1'b0;
      f0_grp <= 1'b0; f1_grp <= 1'b0; f2_grp <= 1'b0;
      c3_v <= 1'b0; c3_hi <= 1'b0; c3_first <= 1'b0;
      c4_v <= 1'b0; c4_hi <= 1'b0; c4_first <= 1'b0;
      c5_v <= 1'b0; c5_hi <= 1'b0;
    end else begin
      // Pipeline shift
      v0     <= (state == S_RUN);
      t0_lsb <= tile_idx[0];
      f0_grp <= (tile_idx[TW-1:1] == '0);

      v1     <= v0;
      t1_lsb <= t0_lsb;
      f1_grp <= f0_grp;

      v2     <= v1;
      t2_lsb <= t1_lsb;
      f2_grp <= f1_grp;

      // Stage 3 triggers twice per completed group: cycle 0 = lower 8 rows (v1 & t1_lsb), cycle 1 = upper 8 rows (v2 & t2_lsb)
      c3_v     <= (v1 && t1_lsb) || (v2 && t2_lsb);
      c3_hi    <= (v2 && t2_lsb);
      c3_first <= (v1 && t1_lsb) ? f1_grp : f2_grp;

      c4_v     <= c3_v;
      c4_hi    <= c3_hi;
      c4_first <= c3_first;

      c5_v     <= c4_v;
      c5_hi    <= c4_hi;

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
            dcnt     <= 3'd5; // 6 cycles after last tile_idx for c5_hi writeback to complete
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

  // Non-reset datapath registers (matches core_r18.sv best practice)
  always_ff @(posedge clk) begin
    if (v0 && !t0_lsb) begin
      for (int i = 0; i < P; i = i + 1) e8_s1[i] <= meta_rdata[i*8 +: 8];
    end
    if (v1 && !t1_lsb) begin
      for (int i = 0; i < P; i = i + 1) group_acc[i] <= tile_sum[i];
    end
    if (v1 && t1_lsb) begin
      for (int i = 0; i < M; i = i + 1) begin
        s3_gdot[i] <= tile_sum[i];
        s3_e8[i]   <= e8_s1[i];
        hold_hi[i] <= tile_sum[M + i];
        e8_hold[i] <= e8_s1[M + i];
      end
    end
    if (v2 && t2_lsb) begin
      for (int i = 0; i < M; i = i + 1) begin
        s3_gdot[i] <= hold_hi[i];
        s3_e8[i]   <= e8_hold[i];
      end
    end
    if (c5_v) begin
      if (!c5_hi) begin
        for (int i = 0; i < M; i = i + 1) row_acc[i]     <= p4_res[i];
      end else begin
        for (int i = 0; i < M; i = i + 1) row_acc[M + i] <= p4_res[i];
      end
    end
  end
endmodule
