// Mode-switching test: one core instance runs all four modes back to back.
//
// The 13 runs below contain each of the 12 possible changes from one mode to
// another exactly once. Every run applies a reset, sets is_os and act_2b_mode,
// processes one tile, and compares the readout with the expected output of that
// mode (the same files that core_tb.v and core_tb_os.v use).
//
// Run it with "make switch" in Part3_Reconfigurable/hardware.
`timescale 1ns/1ps

module core_tb;

  localparam N_RUNS = 13;
  // {is_os, act_2b_mode} of each run, first run in the leftmost position
  localparam [2*N_RUNS-1:0] ORDER = {
    2'd0, 2'd1, 2'd0, 2'd2, 2'd0, 2'd3, 2'd1, 2'd2, 2'd1, 2'd3, 2'd2, 2'd3, 2'd0};

  reg          clk = 0, reset = 1;
  reg  [2:0]   inst_w = 0;
  reg          is_os = 0, act_2b_mode = 0;
  reg          CEN_xmem = 1, WEN_xmem = 1, CEN_wmem = 1, WEN_wmem = 1;
  reg  [10:0]  A_xmem = 0;
  reg  [7:0]   A_wmem = 0;
  reg  [31:0]  D_xmem = 0;
  reg  [63:0]  D_wmem = 0;
  reg  [3:0]   kij_ctrl = 0;
  reg          readout_start = 0;
  wire [127:0] readout;

  core core_instance (
    .clk(clk), .reset(reset), .inst_w(inst_w),
    .CEN_xmem(CEN_xmem), .WEN_xmem(WEN_xmem), .A_xmem(A_xmem), .D_xmem(D_xmem),
    .CEN_wmem(CEN_wmem), .WEN_wmem(WEN_wmem), .A_wmem(A_wmem), .D_wmem(D_wmem),
    .is_os(is_os), .act_2b_mode(act_2b_mode),
    .kij(kij_ctrl), .readout_start(readout_start), .readout(readout)
  );

  reg [8*6-1:0]  dir;                   // data folder of the current mode
  reg [8*64-1:0] name;
  reg [15:0]     act0, act1;
  reg [31:0]     wgt0, wgt1;
  reg [127:0]    answer;
  integer        fa0, fa1, fo;
  integer        fw0 [0:8], fw1 [0:8];
  integer        run, kij, t, b, rc, n_out, bad, bad_runs;

  task tick(input integer n);
    repeat (n) begin #0.5 clk = 1'b1; #0.5 clk = 1'b0; end
  endtask

  task idle_mem;
    begin CEN_xmem = 1; WEN_xmem = 1; CEN_wmem = 1; WEN_wmem = 1; inst_w = 0; end
  endtask

  // Open a data file and skip its three header lines.
  task open_file(output integer f);
    reg [8*64-1:0] word;
    begin
      f = $fopen(name, "r");
      if (f == 0) begin $display("ERROR: cannot open %0s", name); $finish; end
      repeat (3) rc = $fscanf(f, "%s", word);
    end
  endtask

  task open_all;
    begin
      $sformat(name, "../datafiles/%0s/activation_tile0.txt", dir); open_file(fa0);
      if (act_2b_mode) begin
        $sformat(name, "../datafiles/%0s/activation_tile1.txt", dir); open_file(fa1);
      end
      for (kij = 0; kij < 9; kij = kij + 1) begin
        $sformat(name, "../datafiles/%0s/weight_itile0_otile0_kij%0d.txt", dir, kij); open_file(fw0[kij]);
        if (act_2b_mode) begin
          $sformat(name, "../datafiles/%0s/weight_itile1_otile0_kij%0d.txt", dir, kij); open_file(fw1[kij]);
        end
      end
      if (act_2b_mode) $sformat(name, "../datafiles/%0s/expected_output_from_psum_binary.txt", dir);
      else             $sformat(name, "../datafiles/%0s/out.txt", dir);
      open_file(fo);
    end
  endtask

  task close_all;
    begin
      $fclose(fa0); $fclose(fo);
      if (act_2b_mode) $fclose(fa1);
      for (kij = 0; kij < 9; kij = kij + 1) begin
        $fclose(fw0[kij]);
        if (act_2b_mode) $fclose(fw1[kij]);
      end
    end
  endtask

  // Write n activation vectors to X_MEM. In 2-bit mode each 4-bit lane holds
  // two input channels: tile 1 in the high half, tile 0 in the low half.
  task write_activations(input integer n);
    begin
      for (t = 0; t < n; t = t + 1) begin
        if (act_2b_mode) begin
          rc = $fscanf(fa0, "%16b", act0);
          rc = $fscanf(fa1, "%16b", act1);
          for (b = 0; b < 8; b = b + 1) D_xmem[4*b +: 4] = {act1[2*b +: 2], act0[2*b +: 2]};
        end
        else rc = $fscanf(fa0, "%32b", D_xmem);
        CEN_xmem = 0; WEN_xmem = 0; A_xmem = t; tick(1);
      end
      idle_mem; tick(1);
    end
  endtask

  // Weight-stationary: for every kernel position, reset, load weights, stream 36 activations.
  task run_ws;
    integer n_load;
    begin
      write_activations(36);
      n_load = act_2b_mode ? 16 : 8;
      for (kij = 0; kij < 9; kij = kij + 1) begin
        kij_ctrl = kij;
        reset = 1; tick(2); reset = 0; tick(2);
        for (t = 0; t < n_load; t = t + 1) begin          // weights to X_MEM
          if (act_2b_mode && !t[0]) rc = $fscanf(fw1[kij], "%32b", D_xmem);
          else                      rc = $fscanf(fw0[kij], "%32b", D_xmem);
          CEN_xmem = 0; WEN_xmem = 0; A_xmem = 1024 + t; tick(1);
        end
        idle_mem; tick(1);
        for (t = 0; t < n_load; t = t + 1) begin          // weights to the PEs
          CEN_xmem = 0; inst_w = 3'b001; A_xmem = 1024 + t; tick(1);
        end
        idle_mem; tick(1);
        for (t = 0; t < 36; t = t + 1) begin              // activations to the PEs
          CEN_xmem = 0; inst_w = 3'b010; A_xmem = t; tick(1);
        end
        idle_mem; tick(31);
      end
      tick(20);
    end
  endtask

  // Output-stationary: stream activation and weight pairs, then shift the psums out.
  task run_os;
    integer ic;
    begin
      kij_ctrl = 0;
      for (ic = 0; ic < 8; ic = ic + 1) begin
        write_activations(9);
        for (t = 0; t < 9; t = t + 1) begin               // weights to W_MEM
          rc = $fscanf(fw0[t], "%32b", wgt0);
          wgt1 = 0;
          if (act_2b_mode) rc = $fscanf(fw1[t], "%32b", wgt1);
          for (b = 0; b < 8; b = b + 1) D_wmem[8*b +: 8] = {wgt1[4*b +: 4], wgt0[4*b +: 4]};
          CEN_wmem = 0; WEN_wmem = 0; A_wmem = t; tick(1);
        end
        idle_mem; tick(1);
        for (t = 0; t < 9; t = t + 1) begin
          CEN_xmem = 0; CEN_wmem = 0; inst_w = 3'b010; A_xmem = t; A_wmem = t; tick(1);
        end
        idle_mem; tick(1);
      end
      inst_w = 3'b100; tick(1);                           // flush
      inst_w = 3'b000; tick(100);
    end
  endtask

  task check;
    begin
      n_out = is_os ? 8 : 16;
      bad = 0;
      readout_start = 1; tick(1);
      readout_start = 0; tick(1);
      for (t = 0; t < n_out; t = t + 1) begin
        rc = $fscanf(fo, "%128b", answer);
        if (rc != 1 || readout !== answer) bad = bad + 1;
        tick(1);
      end
      tick(20);
    end
  endtask

  initial begin
    bad_runs = 0;
    #0.5;
    for (run = 0; run < N_RUNS; run = run + 1) begin
      {is_os, act_2b_mode} = ORDER[2*(N_RUNS-1-run) +: 2];
      case ({is_os, act_2b_mode})
        2'd0: dir = "ws4bit";
        2'd1: dir = "ws2bit";
        2'd2: dir = "os4bit";
        2'd3: dir = "os2bit";
      endcase
      reset = 1; tick(10); reset = 0; tick(2);
      open_all;
      if (is_os) run_os; else run_ws;
      check;
      close_all;
      $display("run %2d  %0s  %2d of %2d output positions match", run + 1, dir, n_out - bad, n_out);
      if (bad != 0) bad_runs = bad_runs + 1;
    end
    if (bad_runs == 0) $display("PASS: %0d runs, %0d mode changes on one core instance", N_RUNS, N_RUNS - 1);
    else               $display("FAIL: %0d of %0d runs have mismatches", bad_runs, N_RUNS);
    $finish;
  end

endmodule
