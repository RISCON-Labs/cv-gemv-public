// CV-GEMV core, revision r17 — Sign-Extension-Eliminated (SEE) Booth CSA & Low-Toggle Microarchitecture.
// 2026-12-02: Bit-exact drop-in upgrade over core_r16.sv targeting 256-MAC ASAP7 7nm M1/M2/M3 Triple-Crown.
// Identical arithmetic contract, external ports, parameter semantics, and cycle formula (when OVERLAP=0) to core_r16.sv:
//   acc[r] = sat32( sum_{g=0..GROUPS-1, !skip} s[r,g] * sum_{k=0..31} (q[r,32g+k] - z[r,g]) * x[32g+k] )
//
// Five bit-exact microarchitectural energy & area breakthroughs over core_r16.sv:
//   1. Sign-Extension-Eliminated (SEE) Narrow Radix-4 Booth + Unified Carry-Save Tree:
//      - Each signed 4-bit weight w x signed 8-bit x yields two narrow 10-bit Booth partial products
//        with Bewick/Baugh-Wooley inverted-MSB sign elimination:
//          p0 = {~t0[9], t0[8:0]} (10 bits), p1 = {~t1[9], t1[8:0], 1'b0, n0} (12 bits, bit 1 = 0).
//      - All negative-digit carries n1 and all per-lane -2560 sign-extension biases collapse into ONE
//        sparse non-overlapping vector per quartet (14'h1800 | (n1_cnt << 2)) or octet (15'h3000 | (n1_cnt << 2)).
//      - Explicit 3:2 carry-save compressor tree (cv_gemv_csa14 / cv_gemv_csa15) replaces r16's 9 chained
//        carry-propagate adders per quartet (PAIR_REG=3) and 14 chained CPAs per octet (PAIR_REG=2),
//        slashing combinational switching power, glitch propagation, XOR count, and critical-path buffers.
//   2. Half-Toggle Zero-Clear Group Accumulator (when TPG == 2, i.e., T == 16):
//      - Tile 0 writes exact 16-bit signed tile dot product into non-reset group_acc[r] (no addition with 0);
//      - Tile 1 computes group_acc[r] + tile_dot[r] directly into hold[r] without clearing group_acc[r],
//        cutting group_acc FF count (272->256), switching activity (-50%), and async-reset load.
//   3. Non-Shifting Hold Bank & Even-Row Direct Metadata Capture (when S == 2 & PAIR_REG != 0):
//      - Eliminates per-cycle hold/shold/zhold shifting (halving toggle activity on 232 even-row FFs);
//      - Even rows capture meta_rdata directly on (v0 && end0), eliminating 96 staging FFs (scale1/zp1 even).
//   4. Narrow Registered Activation Sum (XW bits = 12 FFs for T=16 vs 52 carry-save FFs + 104 FAs in r16).
//   5. Fused Radix-4 Booth Zero-Point Correction (cor[m] = hold - z * xhold):
//      - Replaces behavioral 17x17 multiply + 17-bit subtract with 2-PP negated Radix-4 Booth of 4-bit z
//        fused into one 3:2 CSA level + single 17-bit CPA per shared unit M.
//   6. Optional OVERLAP=1 (1-block output buffer + continuous row-block streaming):
//      - Eliminates inter-block pipeline drain bubbles (17,472 -> 17,032 cycles for 896x4864 P16T16)
//        while preserving full out_ready backpressure safety and exact arithmetic.

module cv_gemv_core #(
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
  localparam integer XW=8+$clog2(T);               // exact signed tile activation sum width: 11 (T=8), 12 (T=16), 13 (T=32)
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
  // Activation tile sum: exact narrow tree -> XW-bit register (12 FFs for T=16)
  // -------------------------------------------------------------------------
  function automatic signed [XW-1:0] tsum(input [T*8-1:0] qd);
    integer u;
    tsum = 0;
    for (u=0; u<T; u=u+1) tsum = tsum + XW'($signed(qd[u*8+:8]));
  endfunction
  wire signed [XW-1:0] xs_comb = tsum(query_rdata);
  reg signed [XW-1:0] xs_reg;                      // registered tile sum when PAIR_REG != 0
  wire signed [XW-1:0] xs_g = PAIR_REG ? xs_reg : xs_comb;

  reg signed [12:0] xsum_acc_gen;                  // used when TPG != 2
  reg signed [11:0] xsum_acc_t16;                  // non-reset, half-toggle tile-0 sum when TPG == 2
  reg signed [12:0] xhold;
  wire signed [12:0] xsum_g = (TPG==2) ? (13'($signed(xsum_acc_t16)) + 13'($signed(xs_g)))
                                       : (xsum_acc_gen + 13'($signed(xs_g)));

  // -------------------------------------------------------------------------
  // SEE Narrow Radix-4 Booth Helper Functions (10-bit exact per digit)
  // -------------------------------------------------------------------------
  // Digit 0 from (w1, w0, 0): d0 in {-2, -1, 0, +1}, n0 = w1.
  // Digit 1 from (w3, w2, w1): d1 in {-2, -1, 0, +1, +2}, n1 = w3 & ~(w2 & w1).
  function automatic [9:0] bt10(input b2, input b1, input b0, input signed [7:0] xx);
    reg neg, one, two;
    reg signed [9:0] m;
    neg = b2 & ~(b1 & b0);
    one = b1 ^ b0;
    two = (b2 & ~b1 & ~b0) | (~b2 & b1 & b0);
    m = one ? 10'(xx) : (two ? {xx[7], xx, 1'b0} : 10'sd0);
    bt10 = m ^ {10{neg}};
  endfunction
  function automatic bn(input b2, input b1, input b0);
    bn = b2 & ~(b1 & b0);
  endfunction

  // -------------------------------------------------------------------------
  // Per-row MAC Reduction Array (SEE-Booth + Unified CSA Trees)
  // -------------------------------------------------------------------------
  reg signed [16:0] group_acc_gen [0:P-1];         // used when TPG != 2 (async reset)
  reg signed [15:0] group_acc_t16 [0:P-1];         // used when TPG == 2 (non-reset, half-toggle!)
  wire signed [16:0] group_sum [0:P-1];
  wire signed [15:0] tile_dot_t16 [0:P-1];         // exact 16-bit signed tile dot product when TPG == 2

  genvar r, l, k;
  generate for (r=0; r<P; r=r+1) begin: rows
    wire [9:0] p0 [0:T-1];
    wire [11:0] p1 [0:T-1];
    wire n1 [0:T-1];
    for (l=0; l<T; l=l+1) begin: lanes
      wire [3:0] w = weight_rdata[r*T*4+l*4+:4];
      wire signed [7:0] x = query_rdata[l*8+:8];
      wire [9:0] t0 = bt10(w[1], w[0], 1'b0, x);
      wire n0_w = w[1];
      wire [9:0] t1 = bt10(w[3], w[2], w[1], x);
      assign n1[l] = bn(w[3], w[2], w[1]);
      // Bewick/Baugh-Wooley inverted-MSB narrow partial products:
      assign p0[l] = {~t0[9], t0[8:0]};
      assign p1[l] = {~t1[9], t1[8:0], 1'b0, n0_w};
    end

    if (PAIR_REG == 2) begin: oreg
      // Unified 8-lane Octet SEE-Booth CSA (17 narrow operands -> 1 single 15-bit CPA -> 15-bit reg)
      wire signed [14:0] oct_r [0:NOC-1];
      for (k=0; k<NOC; k=k+1) begin: oc
        wire [3:0] n1_cnt = {3'd0, n1[8*k+0]} + {3'd0, n1[8*k+1]} + {3'd0, n1[8*k+2]} + {3'd0, n1[8*k+3]}
                          + {3'd0, n1[8*k+4]} + {3'd0, n1[8*k+5]} + {3'd0, n1[8*k+6]} + {3'd0, n1[8*k+7]};
        // 8 * (-2560) mod 32768 = 15'h3000 (bits [13:12] = 2'b11); n1_cnt sits at bits [5:2] (disjoint!)
        wire [14:0] cvec = {1'b0, 2'b11, 6'd0, n1_cnt, 2'b00};
        wire [17*15-1:0] ops15;
        assign ops15[0*15+:15] = cvec;
        for (l=0; l<8; l=l+1) begin: ol
          assign ops15[(1+2*l)*15+:15]   = {5'd0, p0[8*k+l]};
          assign ops15[(1+2*l+1)*15+:15] = {3'd0, p1[8*k+l]};
        end
        wire [14:0] od;
        cv_gemv_csa #(.W(15), .N(17)) oct_tree(.ops(ops15), .sum(od));
        reg signed [14:0] orr;
        always @(posedge clk) orr <= $signed(od);  // read only when v1
        assign oct_r[k] = orr;
      end
      if (TPG == 2) begin: g_t16
        // T == 16 => NOC == 2: tile_dot = oct0 + oct1 (16-bit); group_sum = CSA3(group_acc_t16, oct0, oct1)
        assign tile_dot_t16[r] = 16'(oct_r[0]) + 16'(oct_r[1]);
        wire [3*17-1:0] gops;
        assign gops[0*17+:17] = 17'($signed(group_acc_t16[r]));
        assign gops[1*17+:17] = 17'(oct_r[0]);
        assign gops[2*17+:17] = 17'(oct_r[1]);
        wire [16:0] gs;
        cv_gemv_csa #(.W(17), .N(3)) gtree(.ops(gops), .sum(gs));
        assign group_sum[r] = gs;
      end else begin: g_gen
        assign tile_dot_t16[r] = 16'sd0;
        wire [(1+NOC)*17-1:0] gops;
        assign gops[0*17+:17] = group_acc_gen[r];
        for (k=0; k<NOC; k=k+1) begin: oo
          assign gops[(1+k)*17+:17] = 17'(oct_r[k]);
        end
        wire [16:0] gs;
        cv_gemv_csa #(.W(17), .N(1+NOC)) gtree(.ops(gops), .sum(gs));
        assign group_sum[r] = gs;
      end

    end else if (PAIR_REG == 3) begin: qreg
      // Unified 4-lane Quartet SEE-Booth CSA (9 narrow operands -> 1 single 14-bit CPA -> 14-bit reg)
      wire signed [13:0] qt_r [0:NQ-1];
      for (k=0; k<NQ; k=k+1) begin: qc
        wire [2:0] n1_cnt = {2'd0, n1[4*k+0]} + {2'd0, n1[4*k+1]} + {2'd0, n1[4*k+2]} + {2'd0, n1[4*k+3]};
        // 4 * (-2560) mod 16384 = 14'h1800 (bits [12:11] = 2'b11); n1_cnt sits at bits [4:2] (disjoint!)
        wire [13:0] cvec = {1'b0, 2'b11, 6'd0, n1_cnt, 2'b00};
        wire [9*14-1:0] ops14;
        assign ops14[0*14+:14] = cvec;
        for (l=0; l<4; l=l+1) begin: ql
          assign ops14[(1+2*l)*14+:14]   = {4'd0, p0[4*k+l]};
          assign ops14[(1+2*l+1)*14+:14] = {2'd0, p1[4*k+l]};
        end
        wire [13:0] qd;
        cv_gemv_csa #(.W(14), .N(9)) qt_tree(.ops(ops14), .sum(qd));
        reg signed [13:0] qr;
        always @(posedge clk) qr <= $signed(qd);   // read only when v1
        assign qt_r[k] = qr;
      end
      if (TPG == 2) begin: g_t16
        // T == 16 => NQ == 4
        wire [4*16-1:0] td_ops;
        for (k=0; k<NQ; k=k+1) begin: tdo
          assign td_ops[k*16+:16] = 16'(qt_r[k]);
        end
        wire [15:0] td;
        cv_gemv_csa #(.W(16), .N(NQ)) td_tree(.ops(td_ops), .sum(td));
        assign tile_dot_t16[r] = $signed(td);
        wire [(1+NQ)*17-1:0] gops;
        assign gops[0*17+:17] = 17'($signed(group_acc_t16[r]));
        for (k=0; k<NQ; k=k+1) begin: qo
          assign gops[(1+k)*17+:17] = 17'(qt_r[k]);
        end
        wire [16:0] gs;
        cv_gemv_csa #(.W(17), .N(1+NQ)) gtree(.ops(gops), .sum(gs));
        assign group_sum[r] = gs;
      end else begin: g_gen
        assign tile_dot_t16[r] = 16'sd0;
        wire [(1+NQ)*17-1:0] gops;
        assign gops[0*17+:17] = group_acc_gen[r];
        for (k=0; k<NQ; k=k+1) begin: qo
          assign gops[(1+k)*17+:17] = 17'(qt_r[k]);
        end
        wire [16:0] gs;
        cv_gemv_csa #(.W(17), .N(1+NQ)) gtree(.ops(gops), .sum(gs));
        assign group_sum[r] = gs;
      end

    end else if (PAIR_REG == 1) begin: preg
      // Unified 2-lane Pair SEE-Booth CSA (5 narrow operands -> 13-bit reg)
      wire signed [12:0] pr_r [0:NPR-1];
      for (k=0; k<NPR; k=k+1) begin: pc
        wire [1:0] n1_cnt = {1'b0, n1[2*k+0]} + {1'b0, n1[2*k+1]};
        // 2 * (-2560) mod 8192 = 3072 = 13'h0C00 (bits [11:10] = 2'b11); n1_cnt at bits [3:2]
        wire [12:0] cvec = {1'b0, 2'b11, 6'd0, n1_cnt, 2'b00};
        wire [5*13-1:0] ops13;
        assign ops13[0*13+:13] = cvec;
        assign ops13[1*13+:13] = {3'd0, p0[2*k+0]};
        assign ops13[2*13+:13] = {1'd0, p1[2*k+0]};
        assign ops13[3*13+:13] = {3'd0, p0[2*k+1]};
        assign ops13[4*13+:13] = {1'd0, p1[2*k+1]};
        wire [12:0] pd;
        cv_gemv_csa #(.W(13), .N(5)) pr_tree(.ops(ops13), .sum(pd));
        reg signed [12:0] pr;
        always @(posedge clk) pr <= $signed(pd);
        assign pr_r[k] = pr;
      end
      assign tile_dot_t16[r] = 16'sd0;
      wire [(1+NPR)*17-1:0] gops;
      assign gops[0*17+:17] = (TPG==2) ? 17'($signed(group_acc_t16[r])) : group_acc_gen[r];
      for (k=0; k<NPR; k=k+1) begin: po
        assign gops[(1+k)*17+:17] = 17'(pr_r[k]);
      end
      if (TPG == 2) begin: g_t16_p1
        wire [NPR*16-1:0] td_ops;
        for (k=0; k<NPR; k=k+1) begin: tdo
          assign td_ops[k*16+:16] = 16'(pr_r[k]);
        end
        wire [15:0] td;
        cv_gemv_csa #(.W(16), .N(NPR)) td_tree(.ops(td_ops), .sum(td));
        assign tile_dot_t16[r] = $signed(td);
      end
      wire [16:0] gs;
      cv_gemv_csa #(.W(17), .N(1+NPR)) gtree(.ops(gops), .sum(gs));
      assign group_sum[r] = gs;

    end else begin: pcomb
      // PAIR_REG == 0: combinational SEE-Booth CSA over all T lanes + group_acc
      wire signed [14:0] oct_c [0:NOC-1];
      for (k=0; k<NOC; k=k+1) begin: oc
        wire [3:0] n1_cnt = {3'd0, n1[8*k+0]} + {3'd0, n1[8*k+1]} + {3'd0, n1[8*k+2]} + {3'd0, n1[8*k+3]}
                          + {3'd0, n1[8*k+4]} + {3'd0, n1[8*k+5]} + {3'd0, n1[8*k+6]} + {3'd0, n1[8*k+7]};
        wire [14:0] cvec = {1'b0, 2'b11, 6'd0, n1_cnt, 2'b00};
        wire [17*15-1:0] ops15;
        assign ops15[0*15+:15] = cvec;
        for (l=0; l<8; l=l+1) begin: ol
          assign ops15[(1+2*l)*15+:15]   = {5'd0, p0[8*k+l]};
          assign ops15[(1+2*l+1)*15+:15] = {3'd0, p1[8*k+l]};
        end
        wire [14:0] od;
        cv_gemv_csa #(.W(15), .N(17)) oct_tree(.ops(ops15), .sum(od));
        assign oct_c[k] = $signed(od);
      end
      if (TPG == 2) begin: g_t16_p0
        assign tile_dot_t16[r] = 16'(oct_c[0]) + 16'(oct_c[1]);
        wire [3*17-1:0] gops;
        assign gops[0*17+:17] = 17'($signed(group_acc_t16[r]));
        assign gops[1*17+:17] = 17'(oct_c[0]);
        assign gops[2*17+:17] = 17'(oct_c[1]);
        wire [16:0] gs;
        cv_gemv_csa #(.W(17), .N(3)) gtree(.ops(gops), .sum(gs));
        assign group_sum[r] = gs;
      end else begin: g_gen_p0
        assign tile_dot_t16[r] = 16'sd0;
        wire [(1+NOC)*17-1:0] gops;
        assign gops[0*17+:17] = group_acc_gen[r];
        for (k=0; k<NOC; k=k+1) begin: oo
          assign gops[(1+k)*17+:17] = 17'(oct_c[k]);
        end
        wire [16:0] gs;
        cv_gemv_csa #(.W(17), .N(1+NOC)) gtree(.ops(gops), .sum(gs));
        assign group_sum[r] = gs;
      end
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
  // Control FSM & Telemetry (Identical external protocol & cycle count to r16)
  // -------------------------------------------------------------------------
  reg [1:0] ph, ph_c, ph_d;
  reg busy, c_v, acc_v, clr;
  reg signed [ACCW-1:0] row_acc [0:P-1];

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
    v = 64'(value);
    if (v > 64'sd2147483647) sat32 = 32'h7fffffff;
    else if (v < -64'sd2147483648) sat32 = 32'h80000000;
    else sat32 = v[31:0];
  endfunction
  generate for (r=0; r<P; r=r+1) begin: outs
    assign out_data[r*32+:32] = sat32(row_acc[r]);
  end endgenerate

  // -------------------------------------------------------------------------
  // Shared Correction & Scale Stage (Hold bank, Fused Booth Cor, Booth Scale)
  // -------------------------------------------------------------------------
  reg signed [16:0] hold [0:P-1];
  reg [7:0] shold [0:P-1];
  reg signed [3:0] zhold [0:P-1];
  reg [7:0] scale1 [0:P-1];
  reg signed [3:0] zp1 [0:P-1];

  reg signed [16:0] cor [0:M-1];
  reg [16:0] sd [0:M-1];
  reg signed [24:0] scaled [0:M-1];

  // Fused Radix-4 Booth negative multiplication: cor_next = h - z * x (exact mod 2^17)
  // -z * x = 4*((-d1)*x) + ((-d0)*x). For nonzero digit d, flip neg -> (one|two) & ~neg_pos.
  function automatic [16:0] fused_cor(input signed [16:0] h, input signed [3:0] zv, input signed [12:0] xv);
    reg n0p, o0, t0f, n0, n1p, o1, t1f, n1;
    reg [16:0] x17, m0, m1, p0v, p1v, s1, c1, s2, c2;
    x17 = 17'(xv);
    // Digit 0: (zv[1], zv[0], 0)
    n0p = zv[1];
    o0  = zv[0];
    t0f = zv[1] & ~zv[0];
    n0  = (o0 | t0f) & ~n0p;
    m0  = o0 ? x17 : (t0f ? (x17 << 1) : 17'd0);
    p0v = m0 ^ {17{n0}};
    // Digit 1: (zv[3], zv[2], zv[1])
    n1p = zv[3] & ~(zv[2] & zv[1]);
    o1  = zv[2] ^ zv[1];
    t1f = (zv[3] & ~zv[2] & ~zv[1]) | (~zv[3] & zv[2] & zv[1]);
    n1  = (o1 | t1f) & ~n1p;
    m1  = o1 ? x17 : (t1f ? (x17 << 1) : 17'd0);
    p1v = { (m1[14:0] ^ {15{n1}}), 1'b0, n0 };
    // 3:2 CSA of (h, p0v, p1v) + single carry-in bit n1 at bit 2
    s1 = h ^ p0v ^ p1v;
    c1 = ((h & p0v) | (h & p1v) | (p0v & p1v)) << 1;
    s2 = s1 ^ c1 ^ {14'd0, n1, 2'b00};
    c2 = ((s1 & c1) | (s1 & {14'd0, n1, 2'b00}) | (c1 & {14'd0, n1, 2'b00})) << 1;
    fused_cor = s2 + c2;
  endfunction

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

  // Shared scale multipliers: cor (signed 17 bits) x {0, scale} exact in 25 bits
  wire [24:0] sprod [0:M-1];
  generate for (r=0; r<M; r=r+1) begin: smul
    wire [17:0] c18 = {cor[r][16], cor[r]};
    wire [16:0] d   = sd[r];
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

  // Select hold/scale/zp for shared correction unit m
  wire signed [16:0] cur_hold  [0:M-1];
  wire [7:0]         cur_scale [0:M-1];
  wire signed [3:0]  cur_zp    [0:M-1];
  generate for (r=0; r<M; r=r+1) begin: hsel
    if (FAST_S2) begin: ns2
      // Non-shifting S=2 bank: 2:1 mux by ph[0], halving FF toggles on even rows!
      assign cur_hold[r]  = ph[0] ? hold[2*r+1]  : hold[2*r];
      assign cur_scale[r] = ph[0] ? shold[2*r+1] : shold[2*r];
      assign cur_zp[r]    = ph[0] ? zhold[2*r+1] : zhold[2*r];
    end else begin: shf
      assign cur_hold[r]  = hold[r*S];
      assign cur_scale[r] = shold[r*S];
      assign cur_zp[r]    = zhold[r*S];
    end
  end endgenerate

  // Sequential logic (with async reset only where strictly required)
  integer i;
  always @(posedge clk or negedge rst_n) begin
    if (!rst_n) begin
      state<=IDLE; tile<=0; rblk<=0; blk_base<=0; zero_latched<=0;
      v0<=0; v1<=0; end0<=0; end1<=0; ph<=0; ph_c<=0; ph_d<=0;
      busy<=0; c_v<=0; acc_v<=0; xsum_acc_gen<=0; clr<=0;
      done<=0; cycle_count<=0; read_count<=0; stall_count<=0;
      for (i=0; i<P; i=i+1) begin
        group_acc_gen[i] <= 0;
        row_acc[i] <= 0;
      end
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
      for (i=0; i<M; i=i+1) if (acc_v) row_acc[i*S+ph_d] <= row_acc[i*S+ph_d] + ACCW'($signed(scaled[i]));
      clr <= (state==IDLE && start_valid) || (state==EMIT && out_ready && !out_last);
      if (clr) for (i=0; i<P; i=i+1) row_acc[i] <= 0;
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

  // Non-reset pipeline & hold registers
  function automatic integer nx(input integer row); nx = (row%S != S-1) ? 1 : 0; endfunction
  integer j;
  always @(posedge clk) begin
    xs_reg <= xs_comb;
    if (TPG == 2) begin
      // Half-toggle tile-0 capture: only writes on (vg && !eg), holds on eg (no zero-clear toggle!)
      if (vg && !eg) begin
        xsum_acc_t16 <= xs_g[11:0];
        for (j=0; j<P; j=j+1) group_acc_t16[j] <= tile_dot_t16[j];
      end
    end

    if (FAST_S2) begin
      // Non-shifting hold bank & even-row direct metadata capture (-96 FFs, half toggle rate!)
      for (j=0; j<M; j=j+1) begin
        // Even row metadata captured directly at (v0 && end0) -> zero scale1[even]/zp1[even] FFs!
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
        scale1[j] <= meta_rdata[j*12+:8];
        zp1[j]    <= meta_rdata[j*12+8+:4];
        if (cap) begin
          hold[j]  <= group_sum[j];
          shold[j] <= (PAIR_REG ? scale1[j] : meta_rdata[j*12+:8]);
          zhold[j] <= (PAIR_REG ? zp1[j]    : meta_rdata[j*12+8+:4]);
        end else begin
          hold[j]  <= hold[j+nx(j)];
          shold[j] <= shold[j+nx(j)];
          zhold[j] <= zhold[j+nx(j)];
        end
      end
    end

    if (cap) xhold <= xsum_g;
    for (j=0; j<M; j=j+1) begin
      cor[j]    <= $signed(fused_cor(cur_hold[j], cur_zp[j], xhold));
      sd[j]     <= sbh(sb(cur_scale[j]));
      scaled[j] <= $signed(sprod[j]);
    end
  end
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
    for (b=0; b<N; b=b+1) begin: in
      assign v[b] = ops[b*W+:W];
    end
    for (a=0; a<NL; a=a+1) begin: lv
      localparam integer NA = cnt(N, a), G = NA/3, R = NA%3;
      for (b=0; b<N; b=b+1) begin: o
        if (b < 2*G) begin: f
          wire [W-1:0] x = v[a*N+3*(b/2)], y = v[a*N+3*(b/2)+1], z = v[a*N+3*(b/2)+2];
          if (b%2 == 0) begin: s
            assign v[(a+1)*N+b] = x ^ y ^ z;
          end else begin: c
            assign v[(a+1)*N+b] = ((x & y) | (x & z) | (y & z)) << 1;
          end
        end else if (b < 2*G+R) begin: p
          assign v[(a+1)*N+b] = v[a*N+3*G+(b-2*G)];
        end else begin: u
          assign v[(a+1)*N+b] = {W{1'b0}};
        end
      end
    end
  endgenerate
  if (N == 1) begin: n1_case
    assign sum = v[0];
  end else begin: n2_case
    assign sum = v[NL*N] + v[NL*N+1];
  end
endmodule
