puts "GENZED: logging AXI and compute signals"
foreach sig {clk resetn sw0 led sdata keep sv sr sl md mk mv mr ml} {
    set obj [get_objects /tb_accelerator/$sig]
    if {[llength $obj]} { log_wave $obj }
}
foreach sig {state feature bit_index mode8 skip_now sums hidden_reg pred_reg} {
    set obj [get_objects /tb_accelerator/dut/$sig]
    if {[llength $obj]} { log_wave $obj }
}
run all
puts "GENZED: simulation run returned"
quit
