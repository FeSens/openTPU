// Exercise the V80 register and memory paths with the same host protocol as tb_board.
// The model holds a dense prefix of each physical channel and checks the full NoC
// address before projecting it into otpu_hbm_model's image. Time unit: ps.
module tb_v80;
  parameter int WORDS = 1 << 20;
  localparam int NCH = 8, BEATS = WORDS / NCH / 8;
  localparam int CP = 500_000_000 / `OTPU_V80_CORE_KHZ;
  localparam int AP = 500_000_000 / `OTPU_V80_AXI_KHZ;
  logic cclk = 0, cclk_f = 0, aclk = 0, rst = 1, arst = 1, dump = 0;
  longint cyc = 0;
  always #(AP) aclk = ~aclk;
  initial forever begin                   // clk_f rises with each edge of the core clock
    #(CP / 2) cclk_f = 1'b0;
    #(CP - CP / 2) begin cclk = ~cclk; cclk_f = 1'b1; end
  end
  always @(posedge cclk) cyc <= cyc + 1;
  initial begin repeat (40) @(negedge aclk); arst = 0; end
  logic [11:0] awaddr = '0, araddr = '0;
  logic [31:0] wdata = '0, rdata;
  logic        awvalid = 1'b0, wvalid = 1'b0, arvalid = 1'b0;
  logic        awready, wready, bvalid, arready, rvalid;
  logic [1:0]  bresp, rresp;
  logic [NCH-1:0] m_awvalid;
  logic [NCH-1:0] m_awready;
  logic [NCH-1:0][47:0] m_awaddr;
  logic [NCH-1:0][7:0] m_awlen;
  logic [NCH-1:0] m_wvalid;
  logic [NCH-1:0] m_wready;
  logic [NCH-1:0][255:0] m_wdata;
  logic [NCH-1:0][31:0] m_wstrb;
  logic [NCH-1:0] m_wlast;
  logic [NCH-1:0] m_bvalid;
  logic [NCH-1:0] m_bready;
  logic [NCH-1:0][1:0] m_bresp;
  logic [NCH-1:0] m_arvalid;
  logic [NCH-1:0] m_arready;
  logic [NCH-1:0][47:0] m_araddr;
  logic [NCH-1:0][7:0] m_arlen;
  logic [NCH-1:0] m_rvalid;
  logic [NCH-1:0] m_rready;
  logic [NCH-1:0][255:0] m_rdata;
  logic [NCH-1:0][1:0] m_rresp;
  logic [NCH-1:0] m_rlast;

  otpu_v80_sys dut(.clk(cclk), .clk_f(cclk_f), .rst, .aclk, .arst,
    .s_ctl_awaddr(awaddr), .s_ctl_awvalid(awvalid), .s_ctl_awready(awready),
    .s_ctl_wdata(wdata), .s_ctl_wstrb(4'hF), .s_ctl_wvalid(wvalid), .s_ctl_wready(wready),
    .s_ctl_bresp(bresp), .s_ctl_bvalid(bvalid), .s_ctl_bready(1'b1),
    .s_ctl_araddr(araddr), .s_ctl_arvalid(arvalid), .s_ctl_arready(arready),
    .s_ctl_rdata(rdata), .s_ctl_rresp(rresp), .s_ctl_rvalid(rvalid), .s_ctl_rready(1'b1),
    .m_awvalid, .m_awready, .m_awaddr, .m_awlen, .m_wvalid, .m_wready, .m_wdata,
    .m_wstrb, .m_wlast, .m_bvalid, .m_bready, .m_bresp, .m_arvalid, .m_arready,
    .m_araddr, .m_arlen, .m_rvalid, .m_rready, .m_rdata, .m_rresp, .m_rlast);

  int merr [NCH];
  logic dump_q = 0;
  always @(posedge aclk) dump_q <= dump;
  for (genvar j = 0; j < NCH; j++) begin : g_hbm
    localparam logic [47:0] BASE = 48'h0040_0000_0000 + (48'(j) << 32);
    always @(posedge aclk) begin
      if (m_awvalid[j] && ((m_awaddr[j] & ~48'h1fff_ffff) != BASE || m_awlen[j] > 15))
        $fatal(1, "channel %0d AW %h len %d", j, m_awaddr[j], m_awlen[j]);
      if (m_arvalid[j] && ((m_araddr[j] & ~48'h1fff_ffff) != BASE || m_arlen[j] > 15))
        $fatal(1, "channel %0d AR %h len %d", j, m_araddr[j], m_arlen[j]);
    end
    otpu_hbm_model #(.PC(5'(j)), .PHYS(1), .BEATS(BEATS)) u_mem (
      .clk(aclk), .rst(arst), .dump(dump && !dump_q),
      .awvalid(m_awvalid[j]), .awready(m_awready[j]), .awid('0),
      .awaddr({5'(j), m_awaddr[j][28:0]}), .awlen(m_awlen[j][3:0]),
      .wvalid(m_wvalid[j]), .wready(m_wready[j]), .wdata(m_wdata[j]), .wstrb(m_wstrb[j]),
      .wlast(m_wlast[j]), .bvalid(m_bvalid[j]), .bready(m_bready[j]), .bid(), .bresp(m_bresp[j]),
      .arvalid(m_arvalid[j]), .arready(m_arready[j]), .arid('0),
      .araddr({5'(j), m_araddr[j][28:0]}), .arlen(m_arlen[j][3:0]),
      .rvalid(m_rvalid[j]), .rready(m_rready[j]), .rid(), .rresp(m_rresp[j]),
      .rdata(m_rdata[j]), .rlast(m_rlast[j]), .wap(), .nerr(merr[j]));
  end
  // Handshakes driven and sampled on the falling edge, as tb_board's
  task automatic lwrite(input logic [11:0] a, input logic [31:0] v);
    @(negedge cclk);
    awaddr = a; wdata = v; awvalid = 1'b1; wvalid = 1'b1;
    #1;
    while (!(awready && wready)) begin
      @(negedge cclk);
      #1;
    end
    @(negedge cclk);
    awvalid = 1'b0; wvalid = 1'b0;
    while (!bvalid) @(negedge cclk);
  endtask
  task automatic lread(input logic [11:0] a, output logic [31:0] v);
    @(negedge cclk);
    araddr = a; arvalid = 1'b1;
    while (!arready) @(negedge cclk);
    @(negedge cclk);
    arvalid = 1'b0;
    while (!rvalid) @(negedge cclk);
    v = rdata;
  endtask

  string dir, op;
  integer fd, n;
  longint max_cycles = 64'd1 << 40;
  initial begin
    logic [31:0] a, m, v, r;
    if (!$value$plusargs("dir=%s", dir)) $fatal(1, "+dir= missing");
    void'($value$plusargs("max_cycles=%d", max_cycles));
    repeat (4) @(negedge cclk);
    rst = 1'b0;
    while (arst) @(negedge cclk);
    repeat (16) @(negedge cclk);            // (through otpu_board's synchronizers)
    fd = $fopen($sformatf("%s/host.txt", dir), "r");
    if (fd == 0) $fatal(1, "no host script");
    while (!$feof(fd)) begin
      n = $fscanf(fd, "%s", op);
      if (n != 1) break;
      case (op)
        "W": begin
          n = $fscanf(fd, "%h %h", a, v);
          lwrite(a[11:0], v);
        end
        "P": begin
          n = $fscanf(fd, "%h %h %h", a, m, v);
          do begin
            lread(a[11:0], r);
            if (cyc > max_cycles) begin
              $display("TIMEOUT polling %h (%h)", a, r);
              $finish;
            end
          end while ((r & m) != v);
        end
        "R": begin
          n = $fscanf(fd, "%h", a);
          lread(a[11:0], r);
          $display("REG %h %h", a, r);
        end
        "C": begin
          n = $fscanf(fd, "%h", v);
          repeat (v) @(posedge cclk);
        end
        default: $fatal(1, "bad host op %s", op);
      endcase
    end
    $fclose(fd);

    @(negedge cclk);
    dump = 1'b1;
    repeat (4) @(negedge aclk);
    dump = 1'b0;
    repeat (4) @(negedge aclk);
    for (int j = 0; j < NCH; j++)
      if (merr[j]) $fatal(1, "HBM channel %0d reported %0d errors", j, merr[j]);

    $display("DONE cycles=%0d", cyc);
    $finish;
  end
endmodule
