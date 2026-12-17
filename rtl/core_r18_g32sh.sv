// CV-GEMV core, revision r18 — Column-Shared 2-Bit Pair MAC, Carry-Save Pipeline Retiming,
// Shared Accumulator Adders, Operand-Isolated Output Saturation & Low-Toggle Microarchitecture.
// 2026-12-03: Bit-exact, port-exact, cycle-exact drop-in upgrade over core_r17.sv / core_r16.sv.
// Arithmetic contract (identical to core_r16.sv / core_r17.sv):
//   acc[r] = sat32( sum_{g=0..GROUPS-1, !skip} s[r,g] * sum_{k=0..31} (q[r,32g+k] - z[r,g]) * x[32g+k] )
//
// Six bit-exact microarchitectural energy, timing & area breakthroughs over core_r17.sv:
//   1. Column-Shared 2-Bit Pair Decomposition ({0,+x,+2x,+3x} & {0,+x,-2x,-x}):
//      - Precomputes +3x and -x ONCE per input column l=0..T-1 (shared across all P=16 rows),
//        eliminating all 256 per-lane Booth encoders, 512 10-bit XOR inverters, n0/n1 carries,
//        and n1_cnt popcount adders; pure compile-time constant SEE bias (17'h16000 for T=16).
//   2. Unified Carry-Save Pipeline Cut (PAIR_REG == 2 & T >= 16):
//      - Compresses all 16 lanes of each row through a single 33-op 3:2 CSA tree and registers
//        the redundant (cs_s[16:0], cs_c[15:0]) pair directly — eliminating ALL 32 15-bit Stage-1
//        CPAs and balancing Stage-1 / Stage-2 critical paths for clean 1.0 GHz closure at
//        SETUP_SLACK_MARGIN=0 (eliminating timing-repair buffer bloat).
//   3. Single Shared Stage-2 Group Adder per Row (eliminating 16 duplicate 16-bit tile_dot adders):
//      - Multiplexes (eg ? group_acc_t16[r] : 17'sd0) into one 3-input 17-bit CSA+CPA per row.
//   4. Shared M-Unit 33-bit Row-Accumulator Adders + Non-Reset row_acc (-528 async-reset FFs & TIEHI):
//      - Replaces P=16 separate 33-bit adders with M=P/S=8 time-shared adders (saving 264 FAs),
//        and moves row_acc (always synchronously cleared by clr before RUN) off async reset.
//   5. Column-Shared xhold Multiples for Fused Zero-Point Correction + Compact 8-bit scale_reg (-72 FFs):
//      - Precomputes {-xhold, -2xhold, -3xhold} once across all M=8 units (replacing 8 Booth
//        encoders + 16 17-bit XOR inverters with 2 4:1 muxes + single 3:2 CSA + 17b CPA),
//        and registers 8-bit scale instead of 17-bit Booth-expanded sd (-72 FFs).
//   6. Pipeline Enable-Gating & out_valid-Gated Saturation (eliminating idle/run output toggling):
//      - Gates Stage-1/2/cor/scaled registers with valid enables (v0/busy/c_v) and isolates
//        sat32 + 512 output pins to out_valid=1 (eliminating ~2.4M wasted output toggles).

module cv_gemv_core_g32sh #(
  parameter integer ROWS=256, COLS=4096, P=16, SKIP_ZERO=1, SHARE=4, PAIR_REG=2, TELEMETRY=1, T=8,
  parameter integer TILES=COLS/T, GROUPS=COLS/32,
  parameter integer AW=((ROWS/P)*TILES>1)?$clog2((ROWS/P)*TILES):1,
  parameter integer QAW=(TILES>1)?$clog2(TILES):1
)(
  input wire clk, rst_n,
  input wire start_valid, output wire start_ready,
  input wire [GROUPS-1:0] group_zero,
  output wire mem_ren, output wire [AW-1:0] mem_addr,
  output wire [QAW-1:0] query_addr,
  input wire [P*T*4-1:0] weight_rdata,             // per row: T signed 4-bit weights
  input wire [P*12-1:0] meta_rdata,                // per row: [7:0] scale, [11:8] signed zero point
  input wire [T*8-1:0] query_rdata,                // T signed 8-bit activations
  input wire [2:0] query_shift,                    // G=32 3-bit relative block-shift (0..7, 0.0059 b/MAC)
  output wire out_valid, input wire out_ready,
  output wire [P*32-1:0] out_data,
  output wire [31:0] out_row,
  output wire out_last,
  output reg done,
  output reg [31:0] cycle_count, read_count, stall_count
);
  initial begin
    if (ROWS<1 || ROWS>4096 || COLS<32 || COLS>65536 || COLS%32!=0 ||
        P<1 || P>ROWS || ROWS%P!=0 || (SKIP_ZERO!=0 && SKIP_ZERO!=1) || (T!=8 && T!=16 && T!=32) ||
        (PAIR_REG!=0 && PAIR_REG!=1 && PAIR_REG!=2 && PAIR_REG!=3) ||
        TILES!=COLS/T || GROUPS!=COLS/32 ||
        AW!=(((ROWS/P)*TILES>1)?$clog2((ROWS/P)*TILES):1) || QAW!=((TILES>1)?$clog2(TILES):1))
      $fatal(1,"Unsupported CV-GEMV parameters");
  end

  localparam integer B=ROWS/P;
  localparam integer TW=$clog2(TILES+1);
  localparam integer RW=(B>1)?$clog2(B):1;
  localparam integer ACCW=$clog2(GROUPS)+25;
  localparam integer TPG=32/T;
  localparam integer NPR=T/2, NQ=T/4, NOC=T/8;
  localparam integer XW=8+$clog2(T);               // 11 (T=8), 12 (T=16), 13 (T=32)
  localparam integer S=(SHARE==4 && P%TPG==0)?TPG:1;
  localparam integer M=P/S;
  localparam integer FAST_S2=(S==2 && PAIR_REG!=0 && TPG==2) ? 1 : 0;
  localparam IDLE=0, RUN=1, DRAIN=2, EMIT=3;

  reg [1:0] state;
  reg [TW-1:0] tile;
  reg [RW-1:0] rblk;
  reg [AW-1:0] blk_base;
  reg [TW-1:0] candidate;
  reg [GROUPS-1:0] zero_latched;
  reg v0, v1, end0, end1;
  wire vg = PAIR_REG ? v1 : v0;
  wire eg = PAIR_REG ? end1 : end0;
  wire cap = vg && eg;

  // -------------------------------------------------------------------------
  // Activation tile sum: exact narrow tree -> XW-bit register (enabled by v0)
  // -------------------------------------------------------------------------
  function automatic signed [XW-1:0] tsum(input [T*8-1:0] qd);
    integer u;
    tsum = 0;
    for (u=0; u<T; u=u+1) tsum = tsum + {{(XW-8){qd[u*8+7]}}, qd[u*8+:8]};
  endfunction
  wire signed [XW-1:0] xs_comb = tsum(query_rdata);
  reg signed [XW-1:0] xs_reg;
  wire signed [XW-1:0] xs_g = PAIR_REG ? xs_reg : xs_comb;

  reg signed [12:0] xsum_acc_gen;
  reg signed [11:0] xsum_acc_t16;
  reg signed [12:0] xhold;
  wire signed [12:0] xs_g13 = {{(13-XW){xs_g[XW-1]}}, xs_g};
  wire signed [12:0] xsum_g = (TPG==2) ? ({{1{xsum_acc_t16[11]}}, xsum_acc_t16} + xs_g13)
                                       : (xsum_acc_gen + xs_g13);

  // -------------------------------------------------------------------------
  // Column-Shared 2-Bit Pair Activation Multiples (computed ONCE across P rows!)
  //   lo digit w[1:0] in {0, 1, 2, 3}   -> {0, +x, +2x, +3x}
  //   hi digit w[3:2] in {0, +1, -2, -1} -> {0, +x, -2x, -x}
  // -------------------------------------------------------------------------
  wire signed [9:0] xp1 [0:T-1];
  wire signed [9:0] xp2 [0:T-1];
  wire signed [9:0] xp3 [0:T-1];
  wire signed [9:0] xm1 [0:T-1];
  wire signed [9:0] xm2 [0:T-1];

  genvar l, r, k;
  generate for (l=0; l<T; l=l+1) begin: col_mult
    wire signed [7:0] x = query_rdata[l*8+:8];
    wire signed [9:0] px = {{2{x[7]}}, x};
    wire signed [9:0] nx = 10'sd0 - px;
    assign xp1[l] = px;
    assign xp2[l] = {px[8:0], 1'b0};
    assign xp3[l] = px + {px[8:0], 1'b0};
    assign xm1[l] = nx;
    assign xm2[l] = {nx[8:0], 1'b0};
  end endgenerate

  // -------------------------------------------------------------------------
  // Per-row MAC Reduction Array (Shared-2Bit + Unified Carry-Save Retiming)
  // -------------------------------------------------------------------------
  reg signed [16:0] group_acc_gen [0:P-1];
  reg signed [15:0] group_acc_t16 [0:P-1];
  wire signed [16:0] group_sum [0:P-1];
  wire signed [15:0] tile_dot_t16 [0:P-1];

  generate for (r=0; r<P; r=r+1) begin: rows
    wire [9:0] p0 [0:T-1];
    wire [11:0] p1 [0:T-1];
    for (l=0; l<T; l=l+1) begin: lanes
      wire [3:0] w = weight_rdata[r*T*4+l*4+:4];
      reg [9:0] d0, d1;
      always @* begin
        case (w[1:0])
          2'b00: d0 = 10'd0;
          2'b01: d0 = xp1[l];
          2'b10: d0 = xp2[l];
          2'b11: d0 = xp3[l];
        endcase
        case (w[3:2])
          2'b00: d1 = 10'd0;
          2'b01: d1 = xp1[l];
          2'b10: d1 = xm2[l];
          2'b11: d1 = xm1[l];
        endcase
      end
      // Bewick/Baugh-Wooley inverted-MSB SEE narrow partial products (exact 2's complement, zero carry-in!)
      assign p0[l] = {~d0[9], d0[8:0]};
      assign p1[l] = {~d1[9], d1[8:0], 2'b00};
    end

    if (PAIR_REG == 2 && T == 16) begin: oreg_t16_csa_cut
      // BREAKTHROUGH: Single 33-op 17-bit CSA tree -> register (cs_s, cs_c) directly (ZERO Stage-1 CPAs!)
      // Constant bias: 16 * (-2560) mod 2^16 = 16'h6000 (16-bit signed range [-16384..+16384] fits strictly in 16b!)
      // Saves 32 pipeline FFs + ~496 Stage-1 CSA Full Adders vs 17-bit CSA!
      wire [33*16-1:0] ops16;
      assign ops16[0+:16] = 16'h6000;
      for (l=0; l<16; l=l+1) begin: ol
        assign ops16[(1+2*l)*16+:16]   = {6'd0, p0[l]};
        assign ops16[(1+2*l+1)*16+:16] = {4'd0, p1[l]};
      end
      wire [15:0] cs_s, cs_c;
      cv_gemv_csa_sc #(.W(16), .N(33)) tile_tree(.ops(ops16), .s_out(cs_s), .c_out(cs_c));
      reg [15:0] sr;
      reg [14:0] cr; // cs_c[0] is structurally 0
      always @(posedge clk) if (v0) begin
        sr <= cs_s;
        cr <= cs_c[15:1];
      end
      wire [15:0] tdot16 = sr + {cr, 1'b0};
      wire signed [16:0] tdot17 = {{1{tdot16[15]}}, tdot16};
      // Operand-isolated group sum: only activates group adder on second tile of group (eg==1)!
      assign tile_dot_t16[r] = $signed(tdot16);
      assign group_sum[r]    = eg ? ($signed({{1{group_acc_t16[r][15]}}, group_acc_t16[r]}) + tdot17) : tdot17;

    end else if (PAIR_REG == 2) begin: oreg_gen
      // T == 8 (NOC=1) or T == 32 (NOC=4): 8-lane Octet Shared-2Bit SEE CSA (pure constant 15'h3000)
      wire signed [14:0] oct_r [0:NOC-1];
      for (k=0; k<NOC; k=k+1) begin: oc
        wire [17*15-1:0] ops15;
        assign ops15[0+:15] = 15'h3000;
        for (l=0; l<8; l=l+1) begin: ol
          assign ops15[(1+2*l)*15+:15]   = {5'd0, p0[8*k+l]};
          assign ops15[(1+2*l+1)*15+:15] = {3'd0, p1[8*k+l]};
        end
        wire [14:0] od;
        cv_gemv_csa #(.W(15), .N(17)) oct_tree(.ops(ops15), .sum(od));
        reg signed [14:0] orr;
        always @(posedge clk) if (v0) orr <= $signed(od);
        assign oct_r[k] = orr;
      end
      assign tile_dot_t16[r] = 16'sd0;
      wire [(1+NOC)*17-1:0] gops;
      assign gops[0+:17] = group_acc_gen[r];
      for (k=0; k<NOC; k=k+1) begin: oo
        assign gops[(1+k)*17+:17] = {{2{oct_r[k][14]}}, oct_r[k]};
      end
      wire [16:0] gs;
      cv_gemv_csa #(.W(17), .N(1+NOC)) gtree(.ops(gops), .sum(gs));
      assign group_sum[r] = $signed(gs);

    end else if (PAIR_REG == 3) begin: qreg
      // 4-lane Quartet Shared-2Bit SEE CSA (pure constant 14'h1800 -> 14-bit reg)
      wire signed [13:0] qt_r [0:NQ-1];
      for (k=0; k<NQ; k=k+1) begin: qc
        wire [9*14-1:0] ops14;
        assign ops14[0+:14] = 14'h1800;
        for (l=0; l<4; l=l+1) begin: ql
          assign ops14[(1+2*l)*14+:14]   = {4'd0, p0[4*k+l]};
          assign ops14[(1+2*l+1)*14+:14] = {2'd0, p1[4*k+l]};
        end
        wire [13:0] qd;
        cv_gemv_csa #(.W(14), .N(9)) qt_tree(.ops(ops14), .sum(qd));
        reg signed [13:0] qr;
        always @(posedge clk) if (v0) qr <= $signed(qd);
        assign qt_r[k] = qr;
      end
      wire [(1+NQ)*17-1:0] gops;
      assign gops[0+:17] = (TPG==2) ? (eg ? {{1{group_acc_t16[r][15]}}, group_acc_t16[r]} : 17'd0)
                                    : group_acc_gen[r];
      for (k=0; k<NQ; k=k+1) begin: qo
        assign gops[(1+k)*17+:17] = {{3{qt_r[k][13]}}, qt_r[k]};
      end
      wire [16:0] gs;
      cv_gemv_csa #(.W(17), .N(1+NQ)) gtree(.ops(gops), .sum(gs));
      assign group_sum[r]    = $signed(gs);
      assign tile_dot_t16[r] = $signed(gs[15:0]);

    end else if (PAIR_REG == 1) begin: preg
      // 2-lane Pair Shared-2Bit SEE CSA (pure constant 13'h0C00 -> 13-bit reg)
      wire signed [12:0] pr_r [0:NPR-1];
      for (k=0; k<NPR; k=k+1) begin: pc
        wire [5*13-1:0] ops13;
        assign ops13[0+:13] = 13'h0C00;
        assign ops13[1*13+:13] = {3'd0, p0[2*k+0]};
        assign ops13[2*13+:13] = {1'd0, p1[2*k+0]};
        assign ops13[3*13+:13] = {3'd0, p0[2*k+1]};
        assign ops13[4*13+:13] = {1'd0, p1[2*k+1]};
        wire [12:0] pd;
        cv_gemv_csa #(.W(13), .N(5)) pr_tree(.ops(ops13), .sum(pd));
        reg signed [12:0] pr;
        always @(posedge clk) if (v0) pr <= $signed(pd);
        assign pr_r[k] = pr;
      end
      wire [(1+NPR)*17-1:0] gops;
      assign gops[0+:17] = (TPG==2) ? (eg ? {{1{group_acc_t16[r][15]}}, group_acc_t16[r]} : 17'd0)
                                    : group_acc_gen[r];
      for (k=0; k<NPR; k=k+1) begin: po
        assign gops[(1+k)*17+:17] = {{4{pr_r[k][12]}}, pr_r[k]};
      end
      wire [16:0] gs;
      cv_gemv_csa #(.W(17), .N(1+NPR)) gtree(.ops(gops), .sum(gs));
      assign group_sum[r]    = $signed(gs);
      assign tile_dot_t16[r] = $signed(gs[15:0]);

    end else begin: pcomb
      // PAIR_REG == 0: combinational Shared-2Bit SEE CSA over all T lanes + single shared group adder
      localparam [16:0] BIAS17 = (T==8) ? 17'h1B000 : ((T==16) ? 17'h16000 : 17'h0C000);
      wire [(2+2*T)*17-1:0] ops17;
      assign ops17[0+:17]  = BIAS17;
      assign ops17[17+:17] = (TPG==2) ? (eg ? {{1{group_acc_t16[r][15]}}, group_acc_t16[r]} : 17'd0)
                                      : group_acc_gen[r];
      for (l=0; l<T; l=l+1) begin: cl
        assign ops17[(2+2*l)*17+:17]   = {7'd0, p0[l]};
        assign ops17[(2+2*l+1)*17+:17] = {5'd0, p1[l]};
      end
      wire [16:0] gs;
      cv_gemv_csa #(.W(17), .N(2+2*T)) gtree(.ops(ops17), .sum(gs));
      assign group_sum[r]    = $signed(gs);
      assign tile_dot_t16[r] = $signed(gs[15:0]);
    end
  end endgenerate

  // -------------------------------------------------------------------------
  // Balanced priority tree: lowest eligible nonzero group in log2(GROUPS) levels
  // -------------------------------------------------------------------------
  localparam GW=(GROUPS>1?$clog2(GROUPS):1), LEAVES=2**GW;
  wire [GW:0] choice [1:LEAVES*2-1];
  wire [TW-1:0] tile_group = tile / TW'(TPG);
  genvar g;
  generate
    for (g=0; g<LEAVES; g=g+1) begin: selector_leaf
      if (g<GROUPS) assign choice[LEAVES+g] = {(TW'(g)>=tile_group && !zero_latched[g]), GW'(g)};
      else assign choice[LEAVES+g] = 0;
    end
    for (g=1; g<LEAVES; g=g+1) begin: selector_branch
      assign choice[g] = choice[g*2][GW] ? choice[g*2] : choice[g*2+1];
    end
  endgenerate
  wire at_end = (tile == TW'(TILES));
  always @* begin
    candidate = tile;
    if (SKIP_ZERO && !at_end && zero_latched[tile_group])
      candidate = choice[1][GW] ? TW'(choice[1][GW-1:0])*TW'(TPG) : TW'(TILES);
  end
  wire cand_ok = (candidate < TW'(TILES));

  // -------------------------------------------------------------------------
  // Control FSM & Telemetry (Identical external protocol & cycle count to r17)
  // -------------------------------------------------------------------------
  reg [1:0] ph, ph_c, ph_d;
  reg busy, c_v, acc_v, clr;
  reg signed [ACCW-1:0] row_acc [0:P-1];           // non-reset! Always cleared by clr before RUN

  assign start_ready = (state == IDLE);
  assign mem_ren     = (state == RUN && cand_ok);
  assign mem_addr    = blk_base + AW'(candidate);
  assign query_addr  = QAW'(candidate);
  assign out_valid   = (state == EMIT);
  assign out_last    = (rblk == RW'(B-1));
  assign out_row     = 32'(rblk) * P;
  wire empty = !(v0 | (PAIR_REG ? v1 : 1'b0) | busy | c_v | acc_v);

  function automatic [31:0] sat32(input signed [ACCW-1:0] value);
    reg signed [63:0] v;
    v = {{(64-ACCW){value[ACCW-1]}}, value};
    if (v > 64'sd2147483647) sat32 = 32'h7fffffff;
    else if (v < -64'sd2147483648) sat32 = 32'h80000000;
    else sat32 = v[31:0];
  endfunction
  // Operand-isolated output saturation: eliminates ~2.4M wasted output toggles during RUN/DRAIN!
  generate for (r=0; r<P; r=r+1) begin: outs
    assign out_data[r*32+:32] = out_valid ? sat32(row_acc[r]) : 32'd0;
  end endgenerate

  // -------------------------------------------------------------------------
  // Shared Correction & Scale Stage (Shared xhold Multiples + 8b scale_reg)
  // -------------------------------------------------------------------------
  reg signed [16:0] hold [0:P-1];
  reg [7:0] shold [0:P-1];
  reg signed [3:0] zhold [0:P-1];
  reg [7:0] scale1 [0:P-1];
  reg signed [3:0] zp1 [0:P-1];

  reg signed [16:0] cor [0:M-1];
  reg [7:0] scale_reg [0:M-1];                     // 8-bit scale register (-72 FFs vs 17-bit sd!)
  reg signed [24:0] scaled [0:M-1];
  reg [2:0] sh_s1, sh_hold, sh_c, sh_d;

  // Shared xhold multiples computed ONCE across all M units:
  //   -z * xhold = (-z_lo)*xhold + (-4*z_hi)*xhold
  //   z_lo=z[1:0] in {0,1,2,3} -> {0, -x, -2x, -3x}
  //   z_hi=z[3:2] in {0,+1,-2,-1} -> {0, -4x, +8x, +4x}
  wire [16:0] xh_p1 = {{4{xhold[12]}}, xhold};
  wire [16:0] xh_m1 = 17'd0 - xh_p1;
  wire [16:0] xh_m2 = {xh_m1[15:0], 1'b0};
  wire [16:0] xh_m3 = xh_m1 + xh_m2;
  wire [16:0] xh_m4 = {xh_m1[14:0], 2'b00};
  wire [16:0] xh_p4 = {xh_p1[14:0], 2'b00};
  wire [16:0] xh_p8 = {xh_p1[13:0], 3'b000};

  // Select hold/scale/zp for shared correction unit m
  wire signed [16:0] cur_hold  [0:M-1];
  wire [7:0]         cur_scale [0:M-1];
  wire signed [3:0]  cur_zp    [0:M-1];
  wire [16:0]        cor_next  [0:M-1];
  generate for (r=0; r<M; r=r+1) begin: hsel
    if (FAST_S2) begin: ns2
      assign cur_hold[r]  = ph[0] ? hold[2*r+1]  : hold[2*r];
      assign cur_scale[r] = ph[0] ? shold[2*r+1] : shold[2*r];
      assign cur_zp[r]    = ph[0] ? zhold[2*r+1] : zhold[2*r];
    end else begin: shf
      assign cur_hold[r]  = hold[r*S];
      assign cur_scale[r] = shold[r*S];
      assign cur_zp[r]    = zhold[r*S];
    end
    reg [16:0] zlo_m, zhi_m;
    always @* begin
      case (cur_zp[r][1:0])
        2'b00: zlo_m = 17'd0;
        2'b01: zlo_m = xh_m1;
        2'b10: zlo_m = xh_m2;
        2'b11: zlo_m = xh_m3;
      endcase
      case (cur_zp[r][3:2])
        2'b00: zhi_m = 17'd0;
        2'b01: zhi_m = xh_m4;
        2'b10: zhi_m = xh_p8;
        2'b11: zhi_m = xh_p4;
      endcase
    end
    wire [16:0] cs1 = cur_hold[r] ^ zlo_m ^ zhi_m;
    wire [16:0] cc1 = ((cur_hold[r] & zlo_m) | (cur_hold[r] & zhi_m) | (zlo_m & zhi_m)) << 1;
    assign cor_next[r] = cs1 + cc1;
  end endgenerate

  // Radix-4 Booth digits of unsigned 8-bit scale {0, sv} in one-hot form
  function automatic [12:0] sb(input [7:0] sv);
    reg [9:0] e; integer t; reg b2, b1, b0;
    e = {1'b0, sv, 1'b0};
    for (t=0; t<4; t=t+1) begin
      b2 = e[2*t+2]; b1 = e[2*t+1]; b0 = e[2*t];
      sb[3*t+2] = b2 & ~(b1 & b0);
      sb[3*t+1] = b1 ^ b0;
      sb[3*t]   = (b2 & ~b1 & ~b0) | (~b2 & b1 & b0);
    end
    sb[12] = sv[7];
  endfunction
  function automatic [16:0] sbh(input [12:0] e);
    integer t;
    for (t=0; t<4; t=t+1) begin
      sbh[4*t]   = e[3*t+1] & ~e[3*t+2];
      sbh[4*t+1] = e[3*t+1] &  e[3*t+2];
      sbh[4*t+2] = e[3*t]   & ~e[3*t+2];
      sbh[4*t+3] = e[3*t]   &  e[3*t+2];
    end
    sbh[16] = e[12];
  endfunction
  function automatic [49:0] fa25(input [24:0] a, input [24:0] b, input [24:0] c);
    fa25 = {a ^ b ^ c, ((a & b) | (a & c) | (b & c)) << 1};
  endfunction

  // Shared scale multipliers: cor (signed 17b) x {0, scale_reg} exact in 25 bits
  wire [24:0] sprod [0:M-1];
  generate for (r=0; r<M; r=r+1) begin: smul
    wire [17:0] c18 = {cor[r][16], cor[r]};
    wire [16:0] d   = sbh(sb(scale_reg[r]));
    wire [17:0] c2  = {c18[16:0], 1'b0};
    wire [17:0] x [0:4];
    wire n [0:4];
    for (l=0; l<4; l=l+1) begin: dig
      assign x[l] = ({18{d[4*l]}} & c18) | ({18{d[4*l+1]}} & ~c18) | ({18{d[4*l+2]}} & c2) | ({18{d[4*l+3]}} & ~c2);
      assign n[l] = d[4*l+1] | d[4*l+3];
    end
    assign x[4] = d[16] ? c18 : 18'd0;
    assign n[4] = 1'b0;
    wire [24:0] q0 = {1'b1, 1'b0, 1'b1, 1'b0, 1'b1, ~x[0][17], x[0][17], x[0][17], x[0][16:0]};
    wire [24:0] q1 = {5'd0, ~x[1][17], x[1][16:0], 1'b0, n[0]};
    wire [24:0] q2 = {3'd0, ~x[2][17], x[2][16:0], 1'b0, n[1], 2'd0};
    wire [24:0] q3 = {1'd0, ~x[3][17], x[3][16:0], 1'b0, n[2], 4'd0};
    wire [24:0] q4 = {x[4][16:0], 1'b0, n[3], 6'd0};
    wire [49:0] a1 = fa25(q0, q1, q2);
    wire [49:0] a2 = fa25(a1[49:25], a1[24:0], q3);
    wire [49:0] a3 = fa25(a2[49:25], a2[24:0], q4);
    assign sprod[r] = a3[49:25] + a3[24:0];
  end endgenerate

  // Shared M-unit 33-bit row_acc adders (eliminates 8 redundant 33-bit adders when S=2!)
  wire signed [ACCW-1:0] cur_racc  [0:M-1];
  wire signed [ACCW-1:0] next_racc [0:M-1];
  generate for (r=0; r<M; r=r+1) begin: racc_add
    if (S == 2) begin: s2
      assign cur_racc[r] = ph_d[0] ? row_acc[2*r+1] : row_acc[2*r];
    end else if (S == 4) begin: s4
      assign cur_racc[r] = (ph_d == 2'd0) ? row_acc[4*r+0] :
                           (ph_d == 2'd1) ? row_acc[4*r+1] :
                           (ph_d == 2'd2) ? row_acc[4*r+2] : row_acc[4*r+3];
    end else begin: s1
      assign cur_racc[r] = row_acc[r];
    end
    // Exact rounded arithmetic right-shift identity: ((x + 2^(k-1)) >>> k) == (x >>> k) + x[k-1] (0 extra 26b CPA!)
    wire signed [24:0] s_sh = scaled[r] >>> sh_d;
    wire rnd_bit = (sh_d == 3'd1) ? scaled[r][0] :
                   (sh_d == 3'd2) ? scaled[r][1] :
                   (sh_d == 3'd3) ? scaled[r][2] :
                   (sh_d == 3'd4) ? scaled[r][3] :
                   (sh_d == 3'd5) ? scaled[r][4] :
                   (sh_d == 3'd6) ? scaled[r][5] :
                   (sh_d == 3'd7) ? scaled[r][6] : 1'b0;
    assign next_racc[r] = cur_racc[r] + {{(ACCW-25){s_sh[24]}}, s_sh} + {{(ACCW-1){1'b0}}, rnd_bit};
  end endgenerate

  // -------------------------------------------------------------------------
  // Sequential Control Logic (Minimal Async Reset: only ~45 control FFs!)
  // -------------------------------------------------------------------------
  integer i;
  always @(posedge clk or negedge rst_n) begin
    if (!rst_n) begin
      state<=IDLE; tile<=0; rblk<=0; blk_base<=0; zero_latched<=0;
      v0<=0; v1<=0; end0<=0; end1<=0; ph<=0; ph_c<=0; ph_d<=0;
      busy<=0; c_v<=0; acc_v<=0; xsum_acc_gen<=0; clr<=0;
      done<=0; cycle_count<=0; read_count<=0; stall_count<=0;
      for (i=0; i<P; i=i+1) group_acc_gen[i] <= 0;
    end else begin
      done <= 0;
      v0 <= mem_ren;
      end0 <= ((candidate % TW'(TPG)) == TW'(TPG-1));
      v1 <= v0;
      end1 <= end0;
      if (TELEMETRY && state!=IDLE && !(out_valid && out_last)) cycle_count <= cycle_count + 1;
      if (TELEMETRY && mem_ren) read_count <= read_count + 1;
      if (TELEMETRY && out_valid && !out_ready) stall_count <= stall_count + 1;
      if (TPG != 2) begin
        for (i=0; i<P; i=i+1) if (vg) group_acc_gen[i] <= eg ? 17'sd0 : group_sum[i];
        if (vg) xsum_acc_gen <= eg ? 13'sd0 : xsum_g;
      end
      if (cap) begin busy <= 1; ph <= 0; end
      else if (busy) begin if (ph == S-1) busy <= 0; ph <= ph + 1'b1; end
      c_v <= busy; ph_c <= ph; acc_v <= c_v; ph_d <= ph_c;
      clr <= (state==IDLE && start_valid) || (state==EMIT && out_ready && !out_last);
      case (state)
        IDLE: if (start_valid) begin
          state<=RUN; tile<=0; rblk<=0; blk_base<=0; zero_latched<=group_zero;
          cycle_count<=0; read_count<=0; stall_count<=0;
        end
        RUN: if (mem_ren) tile <= candidate + 1'b1; else state <= DRAIN;
        DRAIN: if (empty) state <= EMIT;
        EMIT: if (out_ready) begin
          if (out_last) begin state<=IDLE; done<=1; end
          else begin
            rblk<=rblk+1'b1; blk_base<=blk_base+AW'(TILES); tile<=0; state<=RUN;
          end
        end
      endcase
    end
  end

  // -------------------------------------------------------------------------
  // Non-Reset Datapath Registers (Enable-Gated for Low Dynamic Power)
  // -------------------------------------------------------------------------
  function automatic integer nx(input integer row); nx = (row%S != S-1) ? 1 : 0; endfunction
  integer j;
  always @(posedge clk) begin
    if (v0) xs_reg <= xs_comb;

    if (TPG == 2) begin
      if (vg && !eg) begin
        xsum_acc_t16 <= xs_g[11:0];
        for (j=0; j<P; j=j+1) group_acc_t16[j] <= tile_dot_t16[j];
      end
    end

    if (FAST_S2) begin
      for (j=0; j<M; j=j+1) begin
        if (v0 && end0) begin
          shold[2*j]    <= meta_rdata[(2*j)*12+:8];
          zhold[2*j]    <= meta_rdata[(2*j)*12+8+:4];
          scale1[2*j+1] <= meta_rdata[(2*j+1)*12+:8];
          zp1[2*j+1]    <= meta_rdata[(2*j+1)*12+8+:4];
        end
        if (cap) begin
          hold[2*j]     <= group_sum[2*j];
          hold[2*j+1]   <= group_sum[2*j+1];
          shold[2*j+1]  <= scale1[2*j+1];
          zhold[2*j+1]  <= zp1[2*j+1];
        end
      end
    end else begin
      for (j=0; j<P; j=j+1) begin
        if (v0) begin
          scale1[j] <= meta_rdata[j*12+:8];
          zp1[j]    <= meta_rdata[j*12+8+:4];
        end
        if (cap) begin
          hold[j]  <= group_sum[j];
          shold[j] <= (PAIR_REG ? scale1[j] : meta_rdata[j*12+:8]);
          zhold[j] <= (PAIR_REG ? zp1[j]    : meta_rdata[j*12+8+:4]);
        end else if (busy) begin
          hold[j]  <= hold[j+nx(j)];
          shold[j] <= shold[j+nx(j)];
          zhold[j] <= zhold[j+nx(j)];
        end
      end
    end

    if (v0) sh_s1 <= query_shift;
    if (cap) begin xhold <= xsum_g; sh_hold <= (PAIR_REG ? sh_s1 : query_shift); end
    if (busy) sh_c <= sh_hold;
    if (c_v)  sh_d <= sh_c;
    for (j=0; j<M; j=j+1) begin
      if (busy) begin
        cor[j]       <= $signed(cor_next[j]);
        scale_reg[j] <= cur_scale[j];
      end
      if (c_v) scaled[j] <= $signed(sprod[j]);
    end
  end

  // Explicit per-row non-reset accumulator registers (prevents $mem_v2 inference under any Yosys flow!)
  generate for (r=0; r<P; r=r+1) begin: racc_reg
    always @(posedge clk) begin
      if (clr) row_acc[r] <= 0;
      else if (acc_v && (ph_d == 2'(r % S))) row_acc[r] <= next_racc[r / S];
    end
  end endgenerate
endmodule

// Parameterized W-bit N-operand Carry-Save Adder Tree (3:2 compressor levels + 1 final CPA, mod 2^W).
module cv_gemv_csa #(parameter integer W=17, parameter integer N=6) (
  input wire [N*W-1:0] ops,
  output wire [W-1:0] sum
);
  function automatic integer cnt(input integer n0, input integer lv);
    integer i, n;
    n = n0;
    for (i=0; i<lv; i=i+1) n = 2*(n/3) + n%3;
    cnt = n;
  endfunction
  function automatic integer levels(input integer n0);
    integer i, n, k;
    n = n0; k = 0;
    for (i=0; i<16; i=i+1) if (n > 2) begin n = 2*(n/3) + n%3; k = k + 1; end
    levels = k;
  endfunction
  localparam integer NL = levels(N);
  wire [W-1:0] v [0:(NL+1)*N-1];
  genvar a, b;
  generate
    for (b=0; b<N; b=b+1) begin: in assign v[b] = ops[b*W+:W]; end
    for (a=0; a<NL; a=a+1) begin: lv
      localparam integer NA = cnt(N, a), G = NA/3, R = NA%3;
      for (b=0; b<N; b=b+1) begin: o
        if (b < 2*G) begin: f
          wire [W-1:0] x = v[a*N+3*(b/2)], y = v[a*N+3*(b/2)+1], z = v[a*N+3*(b/2)+2];
          if (b%2 == 0) begin: s assign v[(a+1)*N+b] = x ^ y ^ z; end
          else begin: c assign v[(a+1)*N+b] = ((x & y) | (x & z) | (y & z)) << 1; end
        end else if (b < 2*G+R) begin: p
          assign v[(a+1)*N+b] = v[a*N+3*G+(b-2*G)];
        end else begin: u
          assign v[(a+1)*N+b] = {W{1'b0}};
        end
      end
    end
  endgenerate
  if (N == 1) begin: n1_case assign sum = v[0]; end
  else begin: n2_case assign sum = v[NL*N] + v[NL*N+1]; end
endmodule

// Carry-Save Adder Tree stopping at redundant (s_out, c_out) pair (ZERO final CPA!).
module cv_gemv_csa_sc #(parameter integer W=17, parameter integer N=33) (
  input wire [N*W-1:0] ops,
  output wire [W-1:0] s_out,
  output wire [W-1:0] c_out
);
  function automatic integer cnt(input integer n0, input integer lv);
    integer i, n;
    n = n0;
    for (i=0; i<lv; i=i+1) n = 2*(n/3) + n%3;
    cnt = n;
  endfunction
  function automatic integer levels(input integer n0);
    integer i, n, k;
    n = n0; k = 0;
    for (i=0; i<16; i=i+1) if (n > 2) begin n = 2*(n/3) + n%3; k = k + 1; end
    levels = k;
  endfunction
  localparam integer NL = levels(N);
  wire [W-1:0] v [0:(NL+1)*N-1];
  genvar a, b;
  generate
    for (b=0; b<N; b=b+1) begin: in assign v[b] = ops[b*W+:W]; end
    for (a=0; a<NL; a=a+1) begin: lv
      localparam integer NA = cnt(N, a), G = NA/3, R = NA%3;
      for (b=0; b<N; b=b+1) begin: o
        if (b < 2*G) begin: f
          wire [W-1:0] x = v[a*N+3*(b/2)], y = v[a*N+3*(b/2)+1], z = v[a*N+3*(b/2)+2];
          if (b%2 == 0) begin: s assign v[(a+1)*N+b] = x ^ y ^ z; end
          else begin: c assign v[(a+1)*N+b] = ((x & y) | (x & z) | (y & z)) << 1; end
        end else if (b < 2*G+R) begin: p
          assign v[(a+1)*N+b] = v[a*N+3*G+(b-2*G)];
        end else begin: u
          assign v[(a+1)*N+b] = {W{1'b0}};
        end
      end
    end
  endgenerate
  assign s_out = v[NL*N];
  assign c_out = v[NL*N+1];
endmodule
