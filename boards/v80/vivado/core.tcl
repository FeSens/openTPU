# Standalone synthesis of the same wrapper and sources as the AMR block design.
lassign $argv out
set out [file normalize $out]
set root [file normalize [file join [file dirname [info script]] ../../..]]
source $out/target.tcl
create_project -in_memory -part $PART
foreach f $RTL {read_verilog -sv $root/rtl/$f}
read_verilog $out/otpu_v80_ports.v
set_property include_dirs [list $out] [current_fileset]
set xdc [open $out/core_clocks.xdc w]
puts $xdc "create_clock -period [expr {1000./$CORE_MHZ}] \[get_ports clk\]"
puts $xdc "create_clock -period [expr {1000./$TMEM_MHZ}] \[get_ports clk_f\]"
puts $xdc "create_clock -period [expr {1000./$AXI_MHZ}] \[get_ports aclk\]"
close $xdc
read_xdc $out/core_clocks.xdc
synth_design -top otpu_v80_ports -mode out_of_context -part $PART -include_dirs [list $out]
file mkdir $out/reports
report_utilization -hierarchical -file $out/reports/core_utilization.rpt
write_checkpoint -force $out/core.dcp
