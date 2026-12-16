# Alveo V80

The `v80` target builds an openTPU user design for the Alveo V80 PQ. It uses the
AMR V80 base design, PF1 BAR2 for the openTPU registers, QDMA MM queue zero for
host transfers, and both HBM2e stacks. The target, address map and measurements
are in [docs/v80.md](../../docs/v80.md).

## Build

Use Vivado with the XCV80 part, the V80 board files and a synthesis/implementation
license. Install openTPU's Python dependencies in the build environment. The
default board directory is the one checked out by the AMR build on qfpga0.
`AMR` may also point at the `alveo_v80/platforms/v80_base` directory of AMD's
amr_vivado_designs repository. The build reads its scripts, IP and constraints.

```sh
python -m pip install -e .
export AMR="$HOME/workspace/amr/build_v80/amr_vivado_designs/alveo_v80/platforms/v80_base"
export OUT="$PWD/build/vivado_v80"
make -C boards/v80 core     # accelerator only, out-of-context utilization
make -C boards/v80 bd       # validate the block design, clocks and address map
make -C boards/v80 synth
make -C boards/v80 impl
```

`PYTHON`, `VIVADO`, `JOBS` and `OUT` override the interpreter, tool binary, job
count and build directory. The default output root is `build/vivado_v80`.
The build reports setup, hold, routing, DRC and hierarchical resource use.
The Versal flow produces separate boot and PL PDIs and validates the hardware
handoff in `project/v80_base.xsa`. For a PL reload onto an existing AMR boot,
compare its routed checkpoint with the new one in Vivado. Use the initial
checkpoint from the build that produced the board's running boot image.

When `$AMR/project` has the implemented reference design, the build reuses
its physical NoC routes and destination IDs, compares every reference route
after implementation, and runs the following check. Set `AMR_PROJECT` to the
original Vivado project directory if it was built elsewhere. A build from
the AMD sources alone produces a matched boot and PL pair. To request that
flow explicitly, use a fresh `OUT` with `AMR_PROJECT=`.

```tcl
pr_verify -initial $amr_routed_dcp -additional $opentpu_routed_dcp
```

Inspect the new PL image with `bootgen -arch versal -read "$PL_PDI" ih`.
Its `CONFIG_MASTER` parent ID must match the boot UUID reported by AMI on
the card. When the checks pass, use `v80_base_wrapper_pld.pdi` for live
loading. See [AMD's segmented configuration flow](https://github.com/Xilinx/Vivado-Design-Tutorials/blob/2025.2/Versal/Boot_and_Config/Segmented_Configuration/README.md#dynamic-reload-of-a-pl-image).

To build an AMR boot image for the new hardware, run the V80 firmware build
in a fresh output directory with the matching AMD tools on `PATH`. This
produces the board support package, AMC firmware and OSPI image on disk.

```sh
mkdir -p "$OUT/amr-fw"
cd "$OUT/amr-fw"
"$HOME/workspace/amr/fw/AMC/scripts/build.sh" -xsa "$OUT/project/v80_base.xsa" -profile v80
```

## Bring-up

On qfpga0 the normal QDMA 2025.2 probe stopped at CPM5 indirect command
`0x18f` (clear streaming prefetch context for queue 3). For the AMR MM path,
build the PF module from AMD's driver with `10ee:50b5` in its PF PCI ID table.
The tested driver commit is `a918c51`. From its `QDMA/linux-kernel` directory:

```sh
make driver MODULE=pf TANDEM_BOOT_SUPPORTED=1
make -C apps/dma-ctl dma-ctl EXTRA_FLAGS=-DTANDEM_BOOT_SUPPORTED
```

The staged initialization clears the MM contexts at probe. The openTPU host
uses MM queues throughout. The tested boot used the first QDMA PF as master
and polled PF1 with `mode=0x41:1:1` (bus 0x41, function 1, polling). Match
the bus to the current enumeration when configuring this parameter. See
[AMD's CPM5 tandem boot driver documentation](https://xilinx.github.io/dma_ip_drivers/master/QDMA/linux-kernel/html/tandem_boot_support.html).

Install the tested module under `/lib/modules/$(uname -r)/` and run
`depmod -a` for that kernel. On boot, udev matches PF1's PCI alias and loads
`qdma-pf`. The qfpga0 installation uses `/etc/modprobe.d/qdma-v80-mm.conf`
for the polling parameter. Install a matching module when changing kernels.
The queue allocation and start commands below apply on each boot.

The QDMA transport splits large HBM transfers into 256 KiB requests. The PF
driver allocates one contiguous scatterlist for the user pages in each request.
At 256 KiB the table fits within one 4 KiB page even for an unaligned buffer.

The management PF and user PF share a slot. Identify them after each boot,
as the PCI bus number can change. On a host with one V80, the following
commands select its user PF and verify that the management PF belongs to the
same card. For a host with multiple cards, set `pf1` to the desired BDF from
`lspci -Dnn -d 10ee:50b5`. Both drivers must be bound before proceeding.

```sh
ami_tool overview
dma-ctl dev list
pf1=$(lspci -D -d 10ee:50b5 | awk 'NR == 1 {id=$1} END {if (NR == 1) print id}')
test -n "$pf1" && test "${pf1##*.}" = 1 || exit 1
pf0=${pf1%.*}.0
sys=/sys/bus/pci/devices
test "$(cat "$sys/$pf0/vendor")/$(cat "$sys/$pf0/device")" = 0x10ee/0x50b4 || exit 1
test "$(basename "$(readlink "$sys/$pf0/driver")")" = ami || exit 1
test "$(basename "$(readlink "$sys/$pf1/driver")")" = qdma-pf || exit 1
qdma=$(dma-ctl dev list | awk -v bdf="$pf1" '$2 == bdf {print $1}')
test -n "$qdma" || exit 1
```

With the board available, a compatible AMR boot image present and a
timing-closed build, load the PL image using AMI. Inspect the queue allocation.
For an unused user PF with `qmax` zero and an unallocated queue zero, provision
one bidirectional memory-mapped queue. An already started queue can be used directly.
The QDMA PF module must match `50b5`. Leave `master_pf` at the driver's
default on this single-QDMA-PF card so its first QDMA function initializes the
queues. PF0 belongs to AMI. AMD describes the driver ID, queue operations
and DMA file comparison in the [AVED QDMA guide](https://xilinx.github.io/AVED/latest/AVED%2BQDMA.html).

```sh
sudo ami_tool pdi_program -d "${pf0#*:}" -i "$PL_PDI"
cat "$sys/$pf1/qdma/qmax"
echo 1 | sudo tee "$sys/$pf1/qdma/qmax"
sudo dma-ctl "$qdma" q add idx 0 mode mm dir bi
sudo dma-ctl "$qdma" q start idx 0 dir bi
```

The test process needs access to PF1's `resource2` and the QDMA queue device.
Set the device and target in that process's environment. The memory diagnostic
writes to HBM, so run it with exclusive use of the card. The model stage reads
the Qwen3-0.6B checkpoint in `models/Qwen3-0.6B`.

```sh
export OTPU_DEV="qdma:$pf1" OTPU_TARGET=v80
otpu-smi --dev "$OTPU_DEV"
otpu-diag --dev "$OTPU_DEV" --only mem --mem full
otpu-selftest --dev "$OTPU_DEV" --model qwen3
```

The repository's qualification tool records and compares a digest of every
logits vector. Use these revisions of the publishers' original checkpoints.
Under `models/<checkpoint>/`, keep the tokenizer, configuration, weight index
and all root-level safetensors shards named by that index. Verify each shard's
SHA-256 against the publisher's LFS metadata before running it on the card.

| Checkpoint | Official revision | Weight shards |
| --- | --- | ---: |
| Qwen3.6-35B-A3B | [Qwen at `345d467b117d`](https://huggingface.co/Qwen/Qwen3.6-35B-A3B/tree/345d467b117d1fd5eda9b879a5988de9ae5f47a7) | 26 |
| Qwen3.8-27B | [Qwen at `37561816e66b`](https://huggingface.co/Qwen/Qwen3.8-27B/tree/37561816e66b5b9153b1b64c10968c18c1e6f4a0) | 18 |
| gpt-oss-20b | [OpenAI at `6cee5e81ee83`](https://huggingface.co/openai/gpt-oss-20b/tree/6cee5e81ee83917806bbde320786a8fb61efebee) | 3 |

Qwen also publishes both checkpoints on ModelScope. On qfpga0's qualification
run, the remaining Qwen shards came from the publisher's ModelScope repositories.
All 44 shard sizes and SHA-256 digests matched the Hugging Face revisions above.
See [Qwen's official download instructions](https://github.com/QwenLM/Qwen3.8/blob/main/README.md).

Use the configuration read back from this card and run eight steps with the
same weights and head format in the two backends.

```sh
mkdir -p build/v80-qual
export REFCACHE="$PWD/build/v80-qual/refs"
cfg=build/v80-qual/device.pkl
python tools/qual/refs.py cfg "$cfg"
status=0
while read -r model rate; do
  (python tools/qual/refs.py one "$cfg" "$model" fp4 int8 8 &&
   python tools/qual/refs.py card "$cfg" "$model" fp4 int8 8 --resident \
     --min-decode-tok-s "$rate" &&
   python tools/qual/refs.py card "$cfg" "$model" fp4 int8 8 --card-loop) || status=1
done <<'MODELS'
qwen36-35b 34.7
qwen38-27b 4.77
gpt-oss-20b 26.9
MODELS
test "$status" -eq 0
```

The correctness check and the comparison against each BCU1525 rate are printed
separately. Either failure returns a nonzero exit status. The register clock
and total device cycles reproduce the rate over the seven steps after prefill.
The on-card loop checks the eight token IDs and the prefill logits with greedy
selection on the device. The GPT-OSS rate is an estimate from the BCU report.
See the [measured V80 and BCU1525 rates](../../docs/v80.md#real-weight-results-on-qfpga0).

To check the ISA reference independently against the publisher's BF16 model,
run Transformers on the same prompt and compare its greedy choice at all eight
positions. The checkpoint must still be present when looking up the reference.

```sh
model=qwen38-27b
ref=$(python tools/qual/refs.py key "$cfg" "$model" fp4 int8 8 | sed -n '1p')
python tools/qual/hf_ref.py "$model" --tokens 8 --ref "$ref"
```

To measure the posted weight-read path separately on the same card, use
the board performance tool. It checks the matrix result against the ISA simulator.

```sh
python tools/board_perf.py wstream --target v80 --dev "$OTPU_DEV" \
  --points 'wstream=fp4:8 fp4:32 fp4:128' --json build/v80-qual/wstream.json
```

## Board simulation

Run on the build host with Verilator, a C++ compiler, pytest, NumPy, CPU PyTorch
and Transformers. The test drives the synthesized board wrapper's datapath on
eight AXI memory models, checks the NoC addresses and compares model logits
with the ISA simulator.

```sh
python -m pytest -q tests/test_target.py tests/test_v80.py
```
