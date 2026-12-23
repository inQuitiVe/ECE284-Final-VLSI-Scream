// Counts operand-register loads over all 64 PEs. Not part of the design; add it to the compile line:
//   iverilog -s core_tb -s gating_probe -f filelist -o compiled src/gating_probe.v && vvp compiled
module gating_probe;
  integer exec_slots = 0, loads = 0;   // execute cycles summed over the PEs; cycles in which a_q is written
  genvar r, c;
  generate for (r=1; r<9; r=r+1) begin : R
    for (c=1; c<9; c=c+1) begin : C
      wire exec = core_tb.core_instance.corelet_instance.mac_array_instance.row_num[r].mac_row_instance.col_num[c].mac_tile_instance.inst_w[1];
      wire a_en = core_tb.core_instance.corelet_instance.mac_array_instance.row_num[r].mac_row_instance.col_num[c].mac_tile_instance.a_en;
      always @(posedge core_tb.clk) if (!core_tb.reset && exec) begin
        exec_slots = exec_slots + 1;
        if (a_en) loads = loads + 1;
      end
    end
  end endgenerate
  always @(posedge core_tb.readout_start)
    $display("GATING: %0d execute cycles, %0d operand loads (%0d avoided)", exec_slots, loads, exec_slots - loads);
endmodule
