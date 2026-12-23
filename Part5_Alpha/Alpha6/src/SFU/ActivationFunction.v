// Activation function of one SFU lane.
//
// The input is an integer psum. One LSB of the psum stands for a real value,
// the activation scale times the weight scale of the layer. ELU and GELU are
// defined on real values, so act_lsb states that value as a power of two:
//   1 LSB = 2^(act_lsb - 3), that is 1/8, 1/4, 1/2, 1, 2, 4, 8 or 16.
// ReLU and LeakyReLU do not depend on it.
//
// All four functions have the form  out = max(in, 0) - g(|in|):
//   ReLU       g(u) = 0
//   LeakyReLU  g(u) = u / 64          for in < 0, slope 2^-6
//   ELU        g(u) = 1 - exp(-u)     for in < 0
//   GELU       g(u) = u * Phi(-u)     for both signs
// The result is the exact function value rounded to the nearest integer.
module ActivationFunction #(
    parameter psum_bw  = 16   // bit-width for partial sums
) (
    input  [psum_bw-1: 0] in,
    input  [1:0]          act_func_mode,  // 00: ReLU, 01: ELU, 10: LeakyReLU, 11: GELU
    input  [2:0]          act_lsb,        // real value of one LSB: 2^(act_lsb - 3)
    output [psum_bw-1: 0] out
);

  localparam ACT_ELU       = 2'b01;
  localparam ACT_LEAKYRELU = 2'b10;
  localparam ACT_GELU      = 2'b11;

  // g(u) with 12 fraction bits for u = 0, 1/8, ..., 31/8.
  // Printed by golden/make_activation_table.py.
  function [11:0] elu_table(input [4:0] idx);
    case (idx)
      5'd0: elu_table = 12'd0; 5'd1: elu_table = 12'd481; 5'd2: elu_table = 12'd906; 5'd3: elu_table = 12'd1281;
      5'd4: elu_table = 12'd1612; 5'd5: elu_table = 12'd1904; 5'd6: elu_table = 12'd2161; 5'd7: elu_table = 12'd2389;
      5'd8: elu_table = 12'd2589; 5'd9: elu_table = 12'd2766; 5'd10: elu_table = 12'd2922; 5'd11: elu_table = 12'd3060;
      5'd12: elu_table = 12'd3182; 5'd13: elu_table = 12'd3289; 5'd14: elu_table = 12'd3384; 5'd15: elu_table = 12'd3468;
      5'd16: elu_table = 12'd3542; 5'd17: elu_table = 12'd3607; 5'd18: elu_table = 12'd3664; 5'd19: elu_table = 12'd3715;
      5'd20: elu_table = 12'd3760; 5'd21: elu_table = 12'd3799; 5'd22: elu_table = 12'd3834; 5'd23: elu_table = 12'd3865;
      5'd24: elu_table = 12'd3892; 5'd25: elu_table = 12'd3916; 5'd26: elu_table = 12'd3937; 5'd27: elu_table = 12'd3956;
      5'd28: elu_table = 12'd3972; 5'd29: elu_table = 12'd3987; 5'd30: elu_table = 12'd4000; 5'd31: elu_table = 12'd4011;
    endcase
  endfunction

  function [11:0] gelu_table(input [4:0] idx);
    case (idx)
      5'd0: gelu_table = 12'd0; 5'd1: gelu_table = 12'd231; 5'd2: gelu_table = 12'd411; 5'd3: gelu_table = 12'd543;
      5'd4: gelu_table = 12'd632; 5'd5: gelu_table = 12'd681; 5'd6: gelu_table = 12'd696; 5'd7: gelu_table = 12'd684;
      5'd8: gelu_table = 12'd650; 5'd9: gelu_table = 12'd600; 5'd10: gelu_table = 12'd541; 5'd11: gelu_table = 12'd476;
      5'd12: gelu_table = 12'd410; 5'd13: gelu_table = 12'd347; 5'd14: gelu_table = 12'd287; 5'd15: gelu_table = 12'd233;
      5'd16: gelu_table = 12'd186; 5'd17: gelu_table = 12'd146; 5'd18: gelu_table = 12'd113; 5'd19: gelu_table = 12'd85;
      5'd20: gelu_table = 12'd64; 5'd21: gelu_table = 12'd47; 5'd22: gelu_table = 12'd34; 5'd23: gelu_table = 12'd24;
      5'd24: gelu_table = 12'd17; 5'd25: gelu_table = 12'd11; 5'd26: gelu_table = 12'd8; 5'd27: gelu_table = 12'd5;
      5'd28: gelu_table = 12'd3; 5'd29: gelu_table = 12'd2; 5'd30: gelu_table = 12'd1; 5'd31: gelu_table = 12'd1;
    endcase
  endfunction

  wire               neg = in[psum_bw-1];
  wire [psum_bw-1:0] mag = neg ? -in : in;             // |in|, unsigned
  wire [psum_bw-1:0] pos = neg ? {psum_bw{1'b0}} : in; // max(in, 0)

  // LeakyReLU: mag / 64, rounded to nearest with ties to even
  wire [psum_bw:0]   leaky_sum = mag + 6'd31 + mag[6];
  wire [psum_bw-1:0] g_leaky   = leaky_sum >> 6;

  // ELU and GELU: |in| in steps of 1/8. From 4.0 on, g has reached its limit.
  wire [psum_bw+6:0] eighths = {7'b0, mag} << act_lsb;
  wire               far     = |eighths[psum_bw+6:5];
  wire [12:0]        g_real  = (act_func_mode == ACT_ELU) ? (far ? 13'd4096 : {1'b0, elu_table(eighths[4:0])})
                                                          : (far ? 13'd0    : {1'b0, gelu_table(eighths[4:0])});

  // Real value to LSBs: divide by 2^(12 + act_lsb - 3), rounded to nearest
  wire [4:0]  shift   = 5'd9 + act_lsb;
  wire [16:0] g_sum   = g_real + (17'd1 << (shift - 5'd1)) - 17'd1;
  wire [3:0]  g_table = g_sum >> shift;

  wire [psum_bw-1:0] g = (act_func_mode == ACT_GELU)             ? g_table :
                         (act_func_mode == ACT_ELU && neg)       ? g_table :
                         (act_func_mode == ACT_LEAKYRELU && neg) ? g_leaky :
                                                                   {psum_bw{1'b0}};
  assign out = pos - g;

endmodule
