# A scoped Tcl constraint can emit a warning and still let opt_design run.
# Count the bridges, lane RAMs and posted-count buses that actually matched.
if {[info exists ::otpu::fail] && [llength $::otpu::fail]} {error [join $::otpu::fail "\n"]}
foreach name {otpu_hbm_ch v80_count} {
  if {![info exists ::otpu::ok($name)] || $::otpu::ok($name) != 8} {
    error "$name: expected crossings for eight HBM channels"
  }
}
if {![info exists ::otpu::ok(v80_cal)] || $::otpu::ok(v80_cal) != 1} {
  error "expected the V80 memory-ready status crossing"
}
set stages [get_cells -quiet -hier -filter {ORIG_REF_NAME == otpu_mxu_stage || REF_NAME == otpu_mxu_stage}]
if {![llength $stages] || ![info exists ::otpu_mxu_stage_ok] || $::otpu_mxu_stage_ok != [llength $stages]} {
  error "expected constrained crossings for all [llength $stages] MXU posted-beat stages"
}
set pumps [get_cells -quiet -hier -filter {ORIG_REF_NAME == otpu_pump_bank || REF_NAME == otpu_pump_bank}]
if {![llength $pumps] || ![info exists ::otpu::ok(otpu_clk2x_tmem)] || $::otpu::ok(otpu_clk2x_tmem) != [llength $pumps]} {
  error "expected constrained 2x crossings for all [llength $pumps] pumped TMEM banks"
}
set mbuf [get_cells -quiet -hier -filter {REF_NAME == MBUFGCE && NAME =~ *mem_clock*}]
if {[llength $mbuf] != 1} {
  error "expected one MBUFGCE in mem_clock for core/TMEM leaf division, got [llength $mbuf]: $mbuf"
}
