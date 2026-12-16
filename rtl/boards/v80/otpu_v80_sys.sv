// Alveo V80 user logic. The PF1 SmartConnect delivers registers on the
// accelerator clock (clk); clk_f is 2x clk, phase-aligned, for TMEM_PMP 1.
// All HBM AXI ports share aclk.
// Each bridge issues ordered 32-byte INCR bursts to its 4 GiB window. Its
// posted weight reads land directly in the slice's chunk FIFO on aclk.
`ifndef OTPU_V80_NCH
`include "otpu_v80_config.vh"
`endif
module otpu_v80_sys #(
  parameter int NCH = `OTPU_V80_NCH,
  parameter int CAW = `OTPU_V80_CAW,
  parameter int CB  = 128,
  parameter logic [47:0] HBM_BASE = `OTPU_V80_HBM_BASE
) (
  input  logic clk, clk_f, rst, aclk, arst,
  input  logic [11:0]             s_ctl_awaddr,
  input  logic                    s_ctl_awvalid,
  output logic                    s_ctl_awready,
  input  logic [31:0]             s_ctl_wdata,
  input  logic [3:0]              s_ctl_wstrb,
  input  logic                    s_ctl_wvalid,
  output logic                    s_ctl_wready,
  output logic [1:0]              s_ctl_bresp,
  output logic                    s_ctl_bvalid,
  input  logic                    s_ctl_bready,
  input  logic [11:0]             s_ctl_araddr,
  input  logic                    s_ctl_arvalid,
  output logic                    s_ctl_arready,
  output logic [31:0]             s_ctl_rdata,
  output logic [1:0]              s_ctl_rresp,
  output logic                    s_ctl_rvalid,
  input  logic                    s_ctl_rready,
  output logic [NCH-1:0] m_awvalid,
  input  logic [NCH-1:0] m_awready,
  output logic [NCH-1:0][47:0] m_awaddr,
  output logic [NCH-1:0][7:0] m_awlen,
  output logic [NCH-1:0] m_wvalid,
  input  logic [NCH-1:0] m_wready,
  output logic [NCH-1:0][255:0] m_wdata,
  output logic [NCH-1:0][31:0] m_wstrb,
  output logic [NCH-1:0] m_wlast,
  input  logic [NCH-1:0] m_bvalid,
  output logic [NCH-1:0] m_bready,
  input  logic [NCH-1:0][1:0] m_bresp,
  output logic [NCH-1:0] m_arvalid,
  input  logic [NCH-1:0] m_arready,
  output logic [NCH-1:0][47:0] m_araddr,
  output logic [NCH-1:0][7:0] m_arlen,
  input  logic [NCH-1:0] m_rvalid,
  output logic [NCH-1:0] m_rready,
  input  logic [NCH-1:0][255:0] m_rdata,
  input  logic [NCH-1:0][1:0] m_rresp,
  input  logic [NCH-1:0] m_rlast
);
  localparam int CL  = CAW + $clog2(CB);
  localparam int XSW = `OTPU_XSW;
  logic [NCH-1:0]            n_cvalid, n_cready, n_cwe, n_wvalid, n_wready, n_rvalid, n_err;
  logic [NCH-1:0][5:0]       n_wfree;
  logic [NCH-1:0][CAW-1:0]   n_caddr;
  logic [NCH-1:0][CB*8-1:0]  n_wdata, n_rdata;
  logic [NCH-1:0][CB-1:0]    n_wmask;
  logic [NCH-1:0][15:0]      n_wdone;
  logic [NCH-1:0][1:0]       n_csrc;
  logic [NCH-1:0][XSW-1:0]   n_cslot;
  logic [NCH-1:0][4:0][XSW-1:0] p_slot;
  logic [NCH-1:0]            p_we;
  logic [NCH-1:0][1:0][CB/32-1:0] p_q;
  logic [NCH-1:0][255:0]     p_d;
  logic [NCH-1:0][XSW+1:0]   p_cntg;

  // All channels share AMR's memory reset. Cross its ready level once.
  (* ASYNC_REG = "TRUE" *) logic cal_s1, cal_s2;
  always_ff @(posedge clk) begin
    cal_s1 <= !arst;
    cal_s2 <= cal_s1;
  end

  otpu_board #(.S(1), .NCH(NCH), .CB(CB), .CORE_KHZ(`OTPU_V80_CORE_KHZ),
               .CH_LOG2(CL), .DRAM_LOG2(CL + $clog2(NCH)), .NAT_XQB(2),
               .HAS_TEMP(0), .HAS_I2C(0), .HOSTCAL(0), .DDR_MTS(0) `OTPU_BOARD) u_board (
    .clk, .clk_f, .rst, .ctl_mrst(rst), .calib({NCH{cal_s2}}), .ded('0), .temp('0),
    .led(), .i2c_lo(), .i2c_pin('1),
    .x2_s_tdata(), .x2_s_tvalid(), .x2_s_tlast(), .x2_s_tready('0),
    .x2_m_tdata('0), .x2_m_tvalid('0), .x2_m_tlast('0), .x2_m_thdr('0), .x2_m_tready(),
    .x2_up('0), .x2_rx_err('0), .x2_abort_in('0), .x2_abort(), .x2_rst(), .x2_card(),
    .x2_ncards(), .x2_c_we(), .x2_c_addr(), .x2_c_wd(), .x2_c_rd('0),
    .s_ctl_awaddr, .s_ctl_awvalid, .s_ctl_awready, .s_ctl_wdata, .s_ctl_wstrb,
    .s_ctl_wvalid, .s_ctl_wready, .s_ctl_bresp, .s_ctl_bvalid, .s_ctl_bready,
    .s_ctl_araddr, .s_ctl_arvalid, .s_ctl_arready, .s_ctl_rdata, .s_ctl_rresp,
    .s_ctl_rvalid, .s_ctl_rready,
    .n_cvalid, .n_cready, .n_cwe, .n_caddr, .n_wvalid, .n_wready, .n_wdata, .n_wmask,
    .n_rvalid, .n_rdata, .n_wdone, .n_wfree, .n_err, .n_csrc, .n_cslot,
    .p_clk(aclk), .p_we, .p_q, .p_slot, .p_d, .p_cntg);

  for (genvar j = 0; j < NCH; j++) begin : g_ch
    logic [CL-1:0] awaddr, araddr;
    logic [3:0] awlen, arlen;
    localparam logic [47:0] BASE = HBM_BASE + (48'(j) << CL);
    assign m_awaddr[j] = BASE + 48'(awaddr);
    assign m_araddr[j] = BASE + 48'(araddr);
    assign m_awlen[j] = {4'b0, awlen};
    assign m_arlen[j] = {4'b0, arlen};

    otpu_hbm_ch #(.CB(CB), .CAW(CAW), .OAW(CL), .PC(0), .ARD(32), .WDD(32),
                  .WPOST(`OTPU_WPOST), .XSW(XSW), .RHB(`OTPU_RHB), .WHB(`OTPU_WHB)) u_br (
      .clk, .rst, .aclk, .arst, .mwait(6'd8),
      .n_cvalid(n_cvalid[j]), .n_cready(n_cready[j]), .n_cwe(n_cwe[j]), .n_caddr(n_caddr[j]),
      .n_wvalid(n_wvalid[j]), .n_wready(n_wready[j]), .n_wfree(n_wfree[j]), .n_wdata(n_wdata[j]),
      .n_wmask(n_wmask[j]),
      .n_rvalid(n_rvalid[j]), .n_rdata(n_rdata[j]), .n_wdone(n_wdone[j]), .n_err(n_err[j]),
      .n_csrc(n_csrc[j]), .n_cslot(n_cslot[j]), .p_we(p_we[j]), .p_q(p_q[j]), .p_slot(p_slot[j]),
      .p_d(p_d[j]), .p_cntg(p_cntg[j]),
      .m_awaddr(awaddr), .m_awlen(awlen), .m_awvalid(m_awvalid[j]), .m_awready(m_awready[j]),
      .m_wdata(m_wdata[j]), .m_wstrb(m_wstrb[j]), .m_wlast(m_wlast[j]),
      .m_wvalid(m_wvalid[j]), .m_wready(m_wready[j]), .m_bresp(m_bresp[j]),
      .m_bvalid(m_bvalid[j]), .m_bready(m_bready[j]),
      .m_araddr(araddr), .m_arlen(arlen), .m_arvalid(m_arvalid[j]), .m_arready(m_arready[j]),
      .m_rdata(m_rdata[j]), .m_rresp(m_rresp[j]), .m_rlast(m_rlast[j]),
      .m_rvalid(m_rvalid[j]), .m_rready(m_rready[j]), .ev(), .ev_n());
  end
endmodule
