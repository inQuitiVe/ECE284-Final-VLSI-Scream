// Exhaustive test of ActivationFunction.v: every 16-bit input, all functions,
// and all eight LSB values for ELU and GELU. The expected value is computed here
// in floating point and does not use the tables of the design.
// Run it with "make activation".
`timescale 1ns/1ps

module activation_tb;

  reg  signed [15:0] x;
  reg         [1:0]  mode;
  reg         [2:0]  lsb_sel;
  wire signed [15:0] y;

  ActivationFunction dut (.in(x), .act_func_mode(mode), .act_lsb(lsb_sel), .out(y));

  integer i, bad, total_bad, n;
  real    lsb, r, err, max_err;

  // Lower tail of the normal distribution, Phi(-u) for u >= 0, by its Taylor series
  function real phi_tail(input real u);
    real term, sum;
    integer k;
    begin
      if (u > 6.0) phi_tail = 0.0;
      else begin
        term = u; sum = u;
        for (k = 1; k < 120; k = k + 1) begin
          term = -term * u * u / (2.0 * k);
          sum  = sum + term / (2.0 * k + 1.0);
        end
        phi_tail = 0.5 - sum * 0.3989422804014327;
      end
    end
  endfunction

  // Function value in LSBs, before rounding
  function real expected(input integer v, input [1:0] m, input real q);
    real a;
    begin
      a = v * q;
      case (m)
        2'b00: expected = (v > 0) ? v : 0.0;
        2'b01: expected = (v > 0) ? v : ($exp(a) - 1.0) / q;
        2'b10: expected = (v > 0) ? v : v / 64.0;
        2'b11: expected = (v > 0) ? v * (1.0 - phi_tail(a)) : v * phi_tail(-a);
      endcase
    end
  endfunction

  // Round to nearest, ties to even
  function integer round_even(input real a);
    real f;
    begin
      f = $floor(a);
      if      (a - f > 0.5) round_even = $rtoi(f) + 1;
      else if (a - f < 0.5) round_even = $rtoi(f);
      else                  round_even = 2 * $rtoi($floor(f / 2.0 + 0.5));
    end
  endfunction

  task sweep(input [1:0] m, input [2:0] s);
    begin
      mode = m; lsb_sel = s; lsb = (2.0 ** s) / 8.0;
      bad = 0; max_err = 0.0;
      for (i = -32768; i < 32768; i = i + 1) begin
        x = i; #1;
        r = expected(i, m, lsb);
        err = (y > r) ? y - r : r - y;
        if (err > max_err) max_err = err;
        if (y !== round_even(r)) begin
          bad = bad + 1;
          if (bad <= 5) $display("  x=%0d out=%0d expected=%0d (%f)", i, y, round_even(r), r);
        end
      end
      case (m)
        2'b00: $write("ReLU                 ");
        2'b01: $write("ELU,  1 LSB = %6.3f ", lsb);
        2'b10: $write("LeakyReLU            ");
        2'b11: $write("GELU, 1 LSB = %6.3f ", lsb);
      endcase
      $display(" 65536 inputs, %0d wrong, largest rounding distance %5.3f LSB", bad, max_err);
      total_bad = total_bad + bad;
    end
  endtask

  initial begin
    total_bad = 0;
    sweep(2'b00, 3'd3);
    sweep(2'b10, 3'd3);
    for (n = 0; n < 8; n = n + 1) sweep(2'b01, n[2:0]);
    for (n = 0; n < 8; n = n + 1) sweep(2'b11, n[2:0]);
    if (total_bad == 0) $display("PASS: ActivationFunction matches the rounded function for every input");
    else                $display("FAIL: %0d wrong outputs", total_bad);
    $finish;
  end

endmodule
