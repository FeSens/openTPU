# The posted-weight completion count crosses from the final aclk stage
# to the native adapter's first Gray synchronizer on clk (one bus per channel).
namespace eval ::otpu {}
set v80_mem_clk {}
for {set j 0} {$j < 8} {incr j} {
  set d [get_cells -quiet "u_board/u_mem/g_pc.pg1_reg?$j?\[*\]"]
  if {![llength $d]} {
    lappend ::otpu::fail "V80 HBM channel $j: missing posted-count synchronizers"
    continue
  }
  # Follow the D inputs. The number of pipeline stages and the names of the
  # generated first and subsequent stages depend on the target and synthesis.
  set dp [get_pins -quiet -of_objects $d -filter {REF_PIN_NAME == D}]
  set g [all_fanin -flat -only_cells -startpoints_only -to $dp]
  if {[llength $g] != [llength $d]} {
    lappend ::otpu::fail "V80 HBM channel $j: [llength $g] posted-count bits to [llength $d] synchronizers"
    continue
  }
  set launch [get_clocks -of_objects [get_pins -of_objects $g -filter {REF_PIN_NAME == C}]]
  set capture [get_clocks -of_objects [get_pins -of_objects $d -filter {REF_PIN_NAME == C}]]
  if {[llength $launch] != 1 || [llength $capture] != 1 || $launch eq $capture} {
    lappend ::otpu::fail "V80 HBM channel $j: posted-count clocks '$launch' -> '$capture'"
    continue
  }
  set ta [get_property PERIOD $launch]
  set tc [get_property PERIOD $capture]
  set v80_mem_clk $launch
  set_max_delay -datapath_only -from $g -to $dp $ta
  set_bus_skew -from $g -to $dp [expr {min($ta,$tc)}]
  incr ::otpu::ok(v80_count)
}

# AMR releases the memory reset on aclk. Bound its shared two-flop ready
# synchronizer's first stage to one core period. Stage two stays timed.
set v80_cal [get_cells -quiet cal_s1_reg]
set v80_core_clk [get_clocks -quiet -of_objects [get_pins -quiet -of_objects $v80_cal -filter {REF_PIN_NAME == C}]]
if {[llength $v80_cal] == 1 && [llength $v80_mem_clk] == 1 && [llength $v80_core_clk] == 1} {
  set_max_delay -datapath_only -from $v80_mem_clk -to $v80_cal [get_property PERIOD $v80_core_clk]
  incr ::otpu::ok(v80_cal)
} else {
  lappend ::otpu::fail "V80 calibration status: [llength $v80_cal] first-stage registers, '$v80_mem_clk' -> '$v80_core_clk'"
}
