# Build in a separate directory, using the board files and IP from AMD's AMR design.
set root [file normalize [file join [file dirname [info script]] ../../..]]
lassign $argv out amr stage jobs amr_project v80_python
if {$v80_python eq ""} {set v80_python python3}
set out [file normalize $out]
set amr [file normalize $amr]
source $out/target.tcl
set proj_name v80_base
set proj_dir $out/project
set marker $out/.bd_ready
set bd_inputs [list [info script] $amr/scripts/config_bd.tcl $out/target.tcl $out/otpu_v80_ports.v]
if {$amr_project ne ""} {
  set amr_project [file normalize $amr_project]
  set v80_ref_bd $amr_project/v80_base.gen/sources_1/bd/v80_base/nsln/v80_base.ncr
  set v80_ref_run $amr_project/v80_base.runs/impl_1
  set v80_ref_ncr $v80_ref_run/v80_base_wrapper.ncr
  set v80_noc_tool $root/boards/v80/scripts/amr_noc.py
  lappend bd_inputs $v80_ref_bd $v80_ref_ncr $v80_noc_tool
}
set bd_digest [exec sha256sum {*}$bd_inputs]
if {[file exists $proj_dir/$proj_name.xpr]} {
  if {![file exists $marker]} {error "incomplete project in $out; select a fresh OUT"}
  set f [open $marker r]
  set previous [read -nonewline $f]
  close $f
  if {$bd_digest ne $previous} {error "block design inputs changed; select a fresh OUT"}
  open_project $proj_dir/$proj_name.xpr
  open_bd_design [get_files $proj_name.bd]
} else {
  create_project $proj_name $proj_dir -part $PART
  set_property board_part [get_board_parts *:v80:* -latest_file_version] [current_project]
  set_property segmented_configuration true [current_project]
  set_property ip_repo_paths $amr/ip [current_project]
  update_ip_catalog
  add_files -fileset constrs_1 [list $amr/xdc/impl.xdc $amr/xdc/impl.pins.xdc]
  set_property used_in_synthesis false [get_files *impl*.xdc]
  foreach f $RTL {add_files -norecurse $root/rtl/$f}
  add_files -norecurse [list $out/otpu_v80_ports.v $out/otpu_v80_config.vh]
  set_property include_dirs [list $out] [current_fileset]
  update_compile_order -fileset sources_1
  source $amr/scripts/config_bd.tcl
}
if {![file exists $marker]} {
  if {![llength [get_files -quiet $out/otpu_v80_config.vh]]} {
    add_files -norecurse $out/otpu_v80_config.vh
  }
  create_bd_cell -type module -reference otpu_v80_ports accelerator
  # Generate the accelerator clocks in the reloadable PL from AMR's PL2.
  # clk_out1 (BUFG) clocks the HBM AXI path (aclk). clk_out2 uses a Versal
  # MBUFGCE so clk_f (O1, 300 MHz) and clk (O2, 150 MHz) share one global
  # clock tree with leaf division and minimal cross-SLR skew. PF1 retains PL0.
  set mem_clock [create_bd_cell -type ip -vlnv xilinx.com:ip:clk_wizard:* mem_clock]
  set_property -dict [list CONFIG.PRIM_SOURCE No_buffer \
    CONFIG.CLKOUT_USED {true,true,false,false,false,false,false} \
    CONFIG.CLKOUT_DRIVES {BUFG,MBUFGCE,BUFG,BUFG,BUFG,BUFG,BUFG} \
    CONFIG.CLKOUT_REQUESTED_OUT_FREQUENCY "$AXI_MHZ,$TMEM_MHZ,100,100,100,100,100" \
    CONFIG.CLKOUT_REQUESTED_PHASE {0.000,0.000,0.000,0.000,0.000,0.000,0.000} \
    CONFIG.USE_LOCKED true \
    CONFIG.RESET_TYPE ACTIVE_LOW] $mem_clock
  set clk_ce_one [create_bd_cell -type inline_hdl -vlnv xilinx.com:inline_hdl:ilconstant:1.0 clk_ce_one]
  set_property -dict [list CONFIG.CONST_WIDTH 1 CONFIG.CONST_VAL 1] $clk_ce_one
  connect_bd_net [get_bd_pins cips/pl2_ref_clk] [get_bd_pins mem_clock/clk_in1]
  connect_bd_net [get_bd_pins cips/pl0_resetn] [get_bd_pins mem_clock/resetn]
  connect_bd_net [get_bd_pins clk_ce_one/dout] [get_bd_pins mem_clock/clk_out2_ce]
  connect_bd_net [get_bd_pins mem_clock/locked] [get_bd_pins mem_clock/clk_out2_clr_n]
  create_bd_cell -type ip -vlnv xilinx.com:ip:proc_sys_reset:* core_reset
  connect_bd_net [get_bd_pins mem_clock/clk_out2_o2] [get_bd_pins core_reset/slowest_sync_clk] [get_bd_pins accelerator/clk]
  connect_bd_net [get_bd_pins mem_clock/clk_out2_o1] [get_bd_pins accelerator/clk_f]
  connect_bd_net [get_bd_pins mem_clock/locked] [get_bd_pins core_reset/dcm_locked]
  connect_bd_net [get_bd_pins cips/pl0_resetn] [get_bd_pins core_reset/ext_reset_in]
  connect_bd_net [get_bd_pins core_reset/peripheral_aresetn] [get_bd_pins accelerator/core_resetn]
  create_bd_cell -type ip -vlnv xilinx.com:ip:proc_sys_reset:* mem_reset
  connect_bd_net [get_bd_pins mem_clock/clk_out1] [get_bd_pins mem_reset/slowest_sync_clk] [get_bd_pins accelerator/aclk]
  connect_bd_net [get_bd_pins mem_clock/locked] [get_bd_pins mem_reset/dcm_locked]
  connect_bd_net [get_bd_pins cips/pl0_resetn] [get_bd_pins mem_reset/ext_reset_in]
  connect_bd_net [get_bd_pins mem_reset/peripheral_aresetn] [get_bd_pins accelerator/mem_resetn]

  # Preserve AMR's PF1 test GPIO. Decode a second 4 KiB window in user BAR2.
  current_bd_instance /PF1
  set_property -dict [list CONFIG.NUM_MI 2 CONFIG.NUM_CLKS 2] [get_bd_cells smartconnect_pf1]
  create_bd_intf_pin -mode Master -vlnv xilinx.com:interface:aximm_rtl:1.0 M_CTL
  create_bd_pin -dir I -type clk ctl_aclk
  connect_bd_net [get_bd_pins ctl_aclk] [get_bd_pins smartconnect_pf1/aclk1]
  connect_bd_intf_net [get_bd_intf_pins smartconnect_pf1/M01_AXI] [get_bd_intf_pins M_CTL]
  current_bd_instance /
  connect_bd_net [get_bd_pins mem_clock/clk_out2_o2] [get_bd_pins PF1/ctl_aclk]
  connect_bd_intf_net [get_bd_intf_pins PF1/M_CTL] [get_bd_intf_pins accelerator/S_CTL]
  assign_bd_address -offset [expr {0x20200000000 + $BAR_OFFSET}] -range 4K \
    -target_address_space [get_bd_addr_spaces cips/CPM_PCIE_NOC_1] \
    [get_bd_addr_segs accelerator/S_CTL/*]

  # Four consecutive pseudo-channels per NMU, two per HBM controller.
  set noc [get_bd_cells axi_noc_cips]
  set_property -dict [list CONFIG.NUM_HBM_BLI $NCH CONFIG.NUM_CLKS 10] $noc
  set ports {}
  for {set ch 0} {$ch < $NCH} {incr ch} {
    set axi [format HBM%02d_AXI $ch]
    set master [format accelerator/M%02d_AXI $ch]
    lappend ports $axi
    set connections {}
    for {set pc 0} {$pc < 4} {incr pc} {
      set ctrl [expr {2*$ch + $pc/2}]
      set port [expr {2*($pc%2)}]
      lappend connections HBM${ctrl}_PORT${port} {read_bw {1000} write_bw {100} read_avg_burst {16} write_avg_burst {8} initial_boot {false}}
    }
    connect_bd_intf_net [get_bd_intf_pins $master] [get_bd_intf_pins $noc/$axi]
    set_property -dict [list CONFIG.DATA_WIDTH 256 CONFIG.CONNECTIONS $connections] \
      [get_bd_intf_pins $noc/$axi]
  }
  set_property CONFIG.ASSOCIATED_BUSIF [join $ports :] [get_bd_pins $noc/aclk9]
  connect_bd_net [get_bd_pins mem_clock/clk_out1] [get_bd_pins $noc/aclk9]
  assign_bd_address
  validate_bd_design
  for {set ch 0} {$ch < $NCH} {incr ch} {
    set axi [format HBM%02d_AXI $ch]
    set master [format accelerator/M%02d_AXI $ch]
    for {set pc 0} {$pc < 4} {incr pc} {
      set ctrl [expr {2*$ch + $pc/2}]
      set half [expr {$pc%2}]
      assign_bd_address -offset [expr {$HBM_BASE + (($ch*4 + $pc) << 30)}] -range 1G \
        -target_address_space [get_bd_addr_spaces $master] [get_bd_addr_segs $noc/$axi/HBM${ctrl}_PC${half}]
    }
  }
  validate_bd_design
  foreach {pin mhz} [list clk $CORE_MHZ clk_f $TMEM_MHZ aclk $AXI_MHZ] {
    set hz [get_property CONFIG.FREQ_HZ [get_bd_pins accelerator/$pin]]
    if {abs($hz - 1e6*$mhz) > 1000} {error "$pin is $hz Hz, target specifies $mhz MHz"}
  }
  set core_hz [get_property CONFIG.FREQ_HZ [get_bd_pins accelerator/clk]]
  set tmem_hz [get_property CONFIG.FREQ_HZ [get_bd_pins accelerator/clk_f]]
  if {$TMEM_PMP == 1 && abs($tmem_hz - 2.0*$core_hz) > 1000} {
    error "clk_f ($tmem_hz Hz) must be 2x clk ($core_hz Hz) for TMEM_PMP=1"
  }
  foreach pin {clk_out2_o1 clk_out2_o2} {
    set ph [get_property CONFIG.PHASE [get_bd_pins mem_clock/$pin]]
    if {abs($ph) > 1e-3} {error "mem_clock/$pin phase is $ph deg, expected 0.0"}
  }
  set ctl_hz [get_property CONFIG.FREQ_HZ [get_bd_intf_pins PF1/smartconnect_pf1/M01_AXI]]
  if {abs($ctl_hz - 1e6*$CORE_MHZ) > 1000} {error "PF1 register master is $ctl_hz Hz"}
  save_bd_design
  set bd [get_files $proj_name.bd]
  add_files -norecurse [make_wrapper -files $bd -top]
  set_property top ${proj_name}_wrapper [current_fileset]
  update_compile_order -fileset sources_1
  foreach {path ref} {
    bcu1525/constraints/otpu_hbm_ch.tcl otpu_hbm_cs
    bcu1525/constraints/otpu_mxu_stage.tcl otpu_mxu_stage
    v80/constraints/otpu_v80_sys.tcl otpu_v80_sys
  } {
    set f $root/boards/$path
    add_files -fileset constrs_1 -norecurse $f
    set_property -dict [list SCOPED_TO_REF $ref PROCESSING_ORDER LATE USED_IN_SYNTHESIS false] [get_files $f]
  }
  set clk2x_tcl $root/boards/ypcb-00338/constraints/otpu_clk2x.tcl
  add_files -fileset constrs_1 -norecurse $clk2x_tcl
  set_property -dict [list PROCESSING_ORDER LATE USED_IN_SYNTHESIS false] [get_files $clk2x_tcl]
  set_property STEPS.OPT_DESIGN.TCL.PRE $root/boards/v80/vivado/check_cdc.tcl [get_runs impl_1]
  set_property strategy Performance_Auto_3 [get_runs impl_1]
  if {$amr_project ne ""} {
    set_property STEPS.INIT_DESIGN.TCL.PRE $root/boards/v80/vivado/noc_effort.tcl [get_runs impl_1]
    set_property STEPS.PLACE_DESIGN.ARGS.NO_NOC_OPT true [get_runs impl_1]
  }
  set f [open $marker w]
  puts $f $bd_digest
  close $f
}
if {$stage eq "bd"} {exit}
proc finish {run jobs step} {
  if {[get_property NEEDS_REFRESH [get_runs $run]]} {reset_run $run}
  if {[get_property PROGRESS [get_runs $run]] ne "100%"} {
    launch_runs $run -to_step $step -jobs $jobs
    wait_on_run $run
  }
  if {[get_property PROGRESS [get_runs $run]] ne "100%" ||
      ![string match {*Complete!*} [get_property STATUS [get_runs $run]]]} {
    error "$run: [get_property STATUS [get_runs $run]]"
  }
}
finish synth_1 $jobs synth_design
file mkdir $out/reports
open_run synth_1
report_utilization -hierarchical -file $out/reports/synth_utilization.rpt
if {$stage eq "synth"} {exit}
close_design
proc seed_amr_noc {v80_python v80_tool v80_reference v80_bd_reference v80_out v80_project} {
  # link_design consumes this BD-scoped solution along with the synthesized IP.
  # Use the implemented AMR's routes, including those to shared HBM ports.
  exec $v80_python -I $v80_tool seed $v80_reference $v80_bd_reference $v80_out/amr_seed.ncr
  set_param noc.enableCompilerHiEffort true
  open_bd_design [get_files v80_base.bd]
  read_noc_solution $v80_out/amr_seed.ncr
  write_noc_solution -force $v80_out/amr_locked.ncr
  puts [exec $v80_python -I $v80_tool verify $v80_reference $v80_out/amr_locked.ncr]
  file copy -force $v80_out/amr_locked.ncr $v80_project/v80_base.gen/sources_1/bd/v80_base/nsln/v80_base.ncr
}
if {$amr_project ne "" && ([get_property PROGRESS [get_runs impl_1]] ne "100%" ||
    [get_property NEEDS_REFRESH [get_runs impl_1]])} {
  seed_amr_noc $v80_python $v80_noc_tool $v80_ref_ncr $v80_ref_bd $out $proj_dir
}
finish impl_1 $jobs write_device_image
open_run impl_1
report_timing_summary -report_unconstrained -file $out/reports/timing.rpt
report_route_status -file $out/reports/route.rpt
report_drc -file $out/reports/drc.rpt
report_utilization -hierarchical -file $out/reports/utilization.rpt
report_cdc -details -file $out/reports/cdc.rpt
report_bus_skew -file $out/reports/bus_skew.rpt
# Named CDC result objects are only available in the GUI. The batch report's
# rule summary counts unwaived findings and lists waived endpoints separately.
set cdc_file [open $out/reports/cdc.rpt r]
set cdc_report [read $cdc_file]
close $cdc_file
if {![regexp -line {^CDC Report[[:blank:]]*$} $cdc_report]} {error "missing CDC report summary"}
if {[regexp -line {^[[:blank:]]*CDC-[0-9]+[[:blank:]]+Critical[[:blank:]]+[1-9][0-9]*[[:blank:]]} $cdc_report]} {
  error "critical clock-domain crossings in $out/reports/cdc.rpt"
}
set skew_file [open $out/reports/bus_skew.rpt r]
set skew_failed [regexp -line {^Slack \(VIOLATED\)} [read $skew_file]]
close $skew_file
if {$skew_failed} {error "bus skew violations in $out/reports/bus_skew.rpt"}
if {[llength [get_drc_violations -quiet -filter {SEVERITY == Error}]]} {error "implementation DRC errors"}
if {![report_route_status -boolean_check ROUTED_FULLY] ||
    [report_route_status -boolean_check ERRORS_IN_ROUTES]} {error "incomplete routing or routing errors"}
foreach delay {max min} {
  set path [get_timing_paths -delay_type $delay -max_paths 1]
  if {$path eq "" || [get_property SLACK $path] < 0} {error "$delay timing did not close"}
}
# Hand off both segments and the RPU hardware description to the AMR firmware build.
set xsa $proj_dir/$proj_name.xsa
write_hw_platform -force -fixed $xsa
validate_hw_platform -verbose $xsa
if {$amr_project ne ""} {
  set v80_impl [get_property DIRECTORY [get_runs impl_1]]
  puts [exec $v80_python -I $v80_noc_tool verify $v80_ref_ncr $v80_impl/v80_base_wrapper.ncr]
  close_design
  pr_verify -initial $v80_ref_run/v80_base_wrapper_routed.dcp -additional $v80_impl/v80_base_wrapper_routed.dcp \
      -file $out/reports/amr_compatibility.rpt
}
