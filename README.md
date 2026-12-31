# pcb-ai

An open, locally runnable AI assistant for KiCad 9/10 PCB design.

The goal: give it component datasheets plus a request such as *"4-layer, 50 x 40 mm,
STM32 + USB-C + 3.3 V buck"*, and get back KiCad symbols, footprints, 3D STEP models,
a schematic and a routed board that pass ERC/DRC — for an engineer to review.

**Design principle:** the model *decides*, deterministic tools *draw*. The model never
writes pad coordinates freehand; it produces parameters that KiCad's own footprint
generator, CadQuery and `kicad-cli` turn into geometry and check.

## Status

| Phase | What | State |
|---|---|---|
| 1a | Dataset: datasheet URL -> package dimensions (from kicad-footprint-generator) | **working** |
| 1b | Datasheet PDF download + package-page finder | **working** (79% of URLs downloaded; finder: right page in top 3 for 69%) |
| RAG | Local knowledge index (`knowledge/` -> SQLite FTS5/BM25, cites file + page) | **working** |
| 1c | Model A: datasheet page text -> dimensions / pin table JSON. Training-set builder (real pages + synthetic tables), Kaggle QLoRA notebook, local CPU inference merged into `part` | **ready to train** (notebook tested end to end on CPU; the training run on Kaggle is yours, see `training/README.md`) |
| 1d | Footprint: parameters -> `.kicad_mod` via KiCad's generator, checked with kicad-cli | **working** (identical to KiCad's own output for 1,085/1,085 packages) |
| 1e | Symbol: pin table -> `.kicad_sym` (KLC layout, pin/pad cross-check) | **working** (2,457 KiCad stock pinouts rebuilt, all load in KiCad) |
| 1f | 3D model: same parameters -> `.step` via KiCad's CadQuery scripts, checked against the courtyard | **working** (645/648 dataset packages pass; the 3 failures are errors in the upstream data) |
| 1g | One command: datasheet PDF -> footprint + symbol + STEP, user confirms the numbers | **working** (rule-based extraction; accuracy below) |
| 2a | Spec (YAML) -> schematic: KiCad parts, support circuits with computed values, MCU pins from the symbol's alternate functions; checked with ERC + netlist | **working** (example board: 31 parts, ERC 0 errors / 0 warnings, KiCad netlist = intended netlist) |
| 2b | Free-text request -> spec: part numbers looked up in KiCad's libraries, roles from the library, board/rails/interfaces from the wording, every default announced; baseline for a later model B | **working** (rule-based; the example wording reproduces the example spec; a 2-layer logger request goes through to a clean board) |
| 3 | Spec -> placed, routed board: rule-based placement, plane fan-out, Freerouting, KiCad DRC + schematic parity, fab outputs | **working** (2, 4, 6, 8, 10 layers; example 50 x 40 mm and two free-text requests: DRC 0 errors, 0 unconnected, parity 0) |

## Minimum configuration

Training runs in the cloud (Kaggle / Colab free GPUs). Everything else runs on a laptop.

| | Minimum | Recommended |
|---|---|---|
| CPU | Intel i5 12th gen (or equivalent) | same |
| RAM | 8 GB (1.5–3B model) | 16 GB (7B model, 4-bit) |
| GPU | none (CPU inference; Intel Iris Xe optional via OpenVINO) | same |
| Disk | 20 GB free | 50 GB |
| Software | Python 3.10+, git, KiCad 9 or 10, Java 17+ (Freerouting 1.9, downloaded on first use) | |

## Repository layout

```
data_pipeline/   scripts that fetch sources and build datasets
rag/             local knowledge index: ingest + search (python -m rag)
knowledge/       YOUR reference documents (git-ignored; see knowledge/README.md)
designs/         per-board inputs: spec.yaml, datasheets, mechanical (example/ tracked)
pcbai/           the tools: footprint, symbol, STEP, schematic, PCB placement + routing, checks
training/        model A: Kaggle/Colab QLoRA notebook (phase 1c)
inference/       running model A on the PC (llama.cpp / Ollama)
tests/           unit tests (python -m unittest -v)
data/            created by the scripts, never committed (see below)
```

## Quick start

```bash
python3 -m venv .venv && . .venv/bin/activate
pip install -r requirements.txt

./data_pipeline/fetch_sources.sh                       # shallow-clone upstream sources
pip install -e "data/raw/kfg-kicad9[3d]"               # KiCad's generator (KiCad 9 format) + CadQuery for STEP
python -m data_pipeline.collect_footprint_params       # -> data/processed/footprint_params.jsonl
python -m data_pipeline.download_datasheets --limit 20 # try a few, then run without --limit
python -m data_pipeline.collect_symbol_pins            # pin tables of KiCad's stock symbols (needs KiCad)
python -m unittest -v
```

## Model A (phase 1c)

```bash
python -m data_pipeline.select_pin_train && \
python -m data_pipeline.download_datasheets --params data/processed/pin_train_sample.jsonl
python -m data_pipeline.build_training_set        # -> data/training/ (private: contains datasheet text)
# train: upload data/training to a PRIVATE Kaggle dataset, run training/model_a_qlora.ipynb on a T4
# use:   PCBAI_MODEL=build/model-a/model-a.q8_0.gguf python -m pcbai part datasheet.pdf --name X
```

Details in `training/README.md` (data, notebook) and `inference/README.md` (llama.cpp, Ollama).

## Using the tools

### Datasheet -> footprint + 3D model + symbol (one command)

```bash
python -m pcbai part TCA9535.pdf --name TCA9535PWR
```

It finds the package and pin count (here TSSOP-24, chosen from four packages because the
name contains `PW`), the drawing page, the body size and pitch, every package dimension and
the pin table, then shows them for review:

```
  dimension            min     nom     max  source    conf  evidence
  body_size_x        4.300       -   4.500  drawing  0.84  4.5 / 4.3
  lead_width         0.190       -   0.300  drawing  0.92  24X 0.30 0.19
  lead_len           0.500   0.500   0.500  drawing  0.45  0.50 TYP  <-- check
  pitch              0.650   0.650   0.650  drawing  0.70  22X 0.65
  pins (24, table on page 4):
    1:INT(output?)  2:A1(unspecified?)  ...  12:GND(power_in?)  ...  24:VCC(power_in?)
```

Everything is saved to `build/pcbai_lib/<name>.part.yaml`. Answer `y` to generate, or edit
the file (wrong numbers, pin types marked `guessed`), set `confirmed: true` and run
`python -m pcbai part --from build/pcbai_lib/<name>.part.yaml`. The output library is
`pcbai.pretty` + `pcbai.3dshapes` + `pcbai.kicad_sym`, checked the same way as below (pins
vs pads, 3D vs courtyard, KiCad loads all files). Give `--package`, `--pins`, `--body`,
`--pitch` when you know them: they are used as fixed values and improve everything else.

How it decides: the most similar package among ~1,100 KiCad-reviewed ones is the template
(style settings and reference values); dimension tables (JEDEC letters) are read directly;
drawing callouts (`3.00 ±0.10`, `0.17 – 0.27`, `1.2 MAX`, `22X 0.65`, stacked max/min) are
assigned by closeness to the template, physical limits and repeat counts. When the body size
is not given, every known package of that type is tried and the one the drawing confirms best
wins. Values not found stay at the template's value and are listed in the notes.

**Measured accuracy** (rule-based baseline; the trained model is meant to beat it):

| | Result |
|---|---|
| Package dimensions, 242 KiCad packages with downloaded drawings, body + pitch given | 66% of lead/height/pad/overall values right (template alone: 54%); 76% of extracted values right |
| Same, nothing given (pitch detected, template matched) | body x/y 62%/58%, pitch 72%, other values 60% |
| Pin tables, 71 datasheets vs KiCad symbols | 46% of pin names right, 83% of extracted names right; 22/71 parts >=80% right |

The review step is not optional decoration: about one value in four needs a correction.

### Design spec -> schematic

```bash
python -m pcbai schematic designs/example/spec.yaml      # -> build/designs/usb_sensor_node/
```

```
wrote build/designs/usb_sensor_node/usb_sensor_node.kicad_sch  (31 parts, 17 nets)
check: ERC 0 errors, 0 warnings; netlist matches the design
```

The spec lists the main parts by part number and role, the rails and the interfaces
(see `designs/example/spec.yaml`). From that:

- symbols come from KiCad's installed libraries by part number (`STM32G0B1CBT6` finds
  `STM32G0B1CBTx`), footprints from the symbol or by part number (`USB4105` finds GCT's
  footprint); parts KiCad lacks are made first with `python -m pcbai part`, then named in the spec
  with `symbol: pcbai:<name>` (`designs/<name>/pcbai_lib/pcbai.kicad_sym` is picked up automatically);
- each role is expanded with its support circuit, values computed and written on the sheet:
  buck feedback divider to E96 (`Vout = 0.8 V x (1 + 316k/100k) = 3.328 V, +0.8%`), USB-C Rd 5.1k
  per CC pin, shield RC, ESD array, one 100n per supply pin plus bulk, VREF+ 100n + 1u, NRST filter,
  I2C pull-ups from the spec, passive sizes from `passive_size` (larger for bulk capacitors);
- MCU pins for I2C, USB and SWD are chosen from the alternate functions in KiCad's symbol, shown on
  the pins (`I2C1_SCL`, `USB_DP (PA12)`), unused pins get no-connect flags;
- every pin must end on a net or a no-connect flag, otherwise nothing is written;
- the result is checked by KiCad: ERC must have no errors, and the netlist KiCad exports must equal
  the intended one pin for pin.

Recipes exist for: USB-C sink receptacle, TPS6213x buck, LDOs with VIN/VOUT/EN pins, MCUs (generic
power/reset, STM32G0 specifics), I2C devices, SWD (Tag-Connect or 10-pin). Other parts get their
power pins connected, a warning, and `connections:` in the spec for the rest. The schematic is
drawn net-label style: block frames per function, short stubs with labels or power symbols.

### Free-text request -> spec

```bash
python -m pcbai spec "2 layer 40x30 mm logger board, USB-C power, STM32G031K8T6, 24LC256 EEPROM on I2C, SWD debug header, 2 M2.5 mounting holes"
```

```
# NOTE: J1: USB-C receptacle USB4105-GF-A (GCT, 16-pin, KiCad footprint)
# NOTE: no rail given: +3V3 for the MCU
# NOTE: U3: no regulator named for +3V3; chose AP2112K-3.3 (LDO, 0.3 A)
# NOTE: USB-C used for power only; say 'USB data' to wire D+/D- to the MCU
...
parts:
- {ref: U1, mpn: STM32G031K8T6, role: MCU}
- {ref: U2, mpn: 24LC256, role: I2C EEPROM}
- {ref: J1, mpn: USB4105-GF-A, role: USB-C receptacle}
- {ref: U3, mpn: AP2112K-3.3, role: 3.3 V LDO}
wrote designs/logger/spec.yaml
```

Part numbers are looked up in KiCad's symbol libraries and the library says what each part is
(MCU, buck, LDO, sensor, EEPROM, USB-C). Layers, size, holes, rails and their currents, USB data,
I2C, SWD/Tag-Connect and passive size are read from the wording. Every default it chooses is
written as a `NOTE`, every part number it cannot use as a `TODO` (make it with `pcbai part`
first); nothing is dropped silently. Read the spec, edit it, then run `pcbai pcb` on it. A symbol
without a default footprint gets one from its footprint filters with the right pin count (the
ordering code decides when it is recognisable: `-I/ST` -> TSSOP, `/P` -> DIP), shown as a warning.

### Design spec -> routed PCB

```bash
python -m pcbai pcb designs/example/spec.yaml            # about 1 minute on an i5
```

```
check: ERC 0 errors, 0 warnings; netlist matches the design
placing and routing usb_sensor_node (4 layers, 50 x 40 mm) ...
routing: 197 tracks, 100 vias (43 plane fan-out), 283.5 mm of track
thermal: U2 TPS62130 (buck, VQFN-16-1EP_3x3mm_P0.5mm_EP1.68x1.68mm_ThermalVias): 5 -> 3.3 V at 1.00 A, loss 0.32 W, theta_JA ~45 C/W, Tj ~54 C: ok
EMI: 49 GND stitching vias, pour kept back from the diff pair, return path: all signals over a plane
pair /USB_D+//USB_D-: 0.29 mm / 0.2 mm gap, 12.67 mm coupled, skew -0.962 mm
DRC violations: 0 errors, 0 warnings
DRC unconnected: 0 errors, 0 warnings
DRC parity: 0 errors, 0 warnings
DRC footprint_internal: 0 errors, 4 warnings warning:hole_clearance
outputs: 20 files in build/designs/usb_sensor_node (fab/ holds gerbers, drill, BOM, positions)
review: build/designs/usb_sensor_node/usb_sensor_node_review.md (what passed, and what still needs a human look)
```

**Design review.** Every run writes `<name>_review.md`: a verdict ("Ready for human review" or
"NOT READY"), a table of every automatic check with its result (ERC, netlist, DRC, IPC-2221
power widths, differential-pair impedance and skew, regulator temperatures, thermal vias, GND
stitching, return paths, decoupling on every IC supply, ESD at USB connectors), a checklist of
what the tool cannot judge (footprints against ordering codes, mechanics, the regulator layout
against its datasheet, stackup with the fab, real currents, BOM, silkscreen) plus every warning
it raised, and the computed design values (divider ratios, soft start, pull-ups).

**Fab and mechanical checks.** After the Gerbers, every run also writes and checks what the
assembler and the enclosure need:

- `fab/<name>-bom-jlc.csv` and `fab/<name>-cpl-jlc.csv`: BOM (Comment, Designator, Footprint,
  LCSC Part #) and placement list (Designator, Mid X, Mid Y, Layer, Rotation) in JLCPCB's format,
  in the Gerbers' frame. Mid X/Y is the part centre: KiCad's anchor for SMD parts, the courtyard
  centre for through-hole parts (their anchor is pin 1). Checked: both lists hold the same parts,
  no SMD part with its anchor more than 0.5 mm off its body, parts without a stock number. Stock
  numbers come from `lcsc:` on a part or `assembly: {lcsc: {U1: C2040, "100n/0402": C1525}}`;
- `<name>_assembly.png`: top and bottom with every part's outline, reference and pin 1 (red dot),
  to hold against the assembler's placement preview. Rotations are KiCad's (IPC-7351 zero
  orientation); the assembler turns some packages to its reel orientation, so where its preview
  shows a part turned, add `assembly: {rotations: {"^SOT-23": 180}}` (footprint regex: degrees);
- silkscreen: reference designators avoid pads, vias (stitching vias too) and the board edge,
  measured by their drawn strokes and slid along the part's sides to find room; the finished board
  is checked again and anything left is a warning naming the pad or via;
- 3D, from the board STEP (every part named by its reference): height of each part above the
  top and below the bottom (limits: `mechanical: {max_height_top_mm: 8, max_height_bottom_mm: 2}`),
  and footprints whose model file the library lacks. Such a model is made first: a package that
  KiCad's footprint generator knows by name (VQFN-16 3x3, VQFN-24 4x4, ...) gets its real model
  from the generator's CadQuery script; otherwise a box over the fabrication outline, as high as
  the part's `height_mm` (or `mechanical: {heights: {J2: 13.5}}`), or 1.0 mm for a QFN/DFN/SON/LGA
  (their upper bound), reported as a placeholder. Parts whose height was read off the maker's
  drawing (the HR911105A MagJack: 13.30 mm, HanRun datasheet rev A/6; ST's UFBGA 176+25 /
  UFBGA-201: 0.60 mm max, DS10916 Rev 5 Table 121) get an envelope box of that height without a
  warning. A connector with no height known stays without a model, with a
  warning asking for one. The models go to `pcbai_lib/` beside the board and the
  footprints point there through `${KIPRJMOD}`. With `mechanical: {enclosure: case.step,
  board_at_mm: [x, y, z], board_rotate_deg: 0, clearance_mm: 0.5}` (where the board's lower-left
  bottom corner sits in the enclosure's coordinates) every part and the board are intersected
  with the enclosure: an overlap is an error naming the part, a gap under the clearance a warning.

The schematic is made and checked first (as above); then, in KiCad's own Python (`pcbnew`):

- **board**: outline from `size_mm`, stack-up from `layers` (table below), design rules and net
  classes from `fab:` (JLCPCB 2-layer, 4-layer, 6+ layer or generic); a Power class for rails,
  switch nodes and GND, its width from the largest rail current (IPC-2221, outer layer, 1 oz,
  10 °C rise: 0.35 mm at 1 A), a USB class for the data pair;
- **placement**: mounting holes in the corners, `connectors_on_edge` flush with the edge (rotated
  by the footprint's "PCB Edge" marker), then one cluster per block: the part with most pins in
  the middle, its passives at the pins they connect to (decoupling caps between the supply pin and
  the nearest ground pin), clusters placed by connection length, sensors kept away from regulators;
- **critical paths first**: a buck's switch node is drawn as a short direct track from the IC's
  SW pins to the inductor before anything else, so no via can end up in its way;
- **differential pairs** (USB D+/D-), next: width and gap for 90 ohm from the stack-up
  (IPC-2141 edge-coupled microstrip; 0.29 mm / 0.2 mm on JLCPCB 4-layer), the USB-C pins joined
  with the breakout that balances the two lengths, the ESD array passed straight under (its VBUS
  and GND pins between the lines get their vias first), then the two tracks coupled at a constant
  gap with 45-degree corners, kept 1.2 mm off other parts' pins so they can still escape, and
  length-matched with 45-degree bumps on the shorter track (example: skew 0.0 mm, guideline
  1.25 mm). On 2 layers the impedance cannot be controlled (1.5 mm to the plane) and the report
  says so. What does not fit is rolled back and left to the autorouter;
- **impedance on every layer**: the stack-up's dielectrics (JLCPCB's standard 2/4-layer builds,
  a generic symmetric 1.6 mm build for 6-10 layers, or `board.dielectrics_mm` / `board.er` from
  your fab) give each pair's width and gap on every signal layer: IPC-2141 microstrip outside,
  stripline between the two nearest planes inside (offset striplines combined in parallel).
  They go into the board as KiCad design rules per layer and net class, so KiCad's router uses
  the right geometry on whichever layer a pair is moved to and DRC flags a wrong width (e.g. USB
  on 8 layers: 0.27 / 0.2 mm outside, 0.13 / 0.2 mm inside). The autorouter keeps pairs on the
  outer layers (it cannot change width per layer); the review lists the table;
- **CAN and RS-485**: name a transceiver (SN65HVD230, TJA1051T-3, MCP2562, MAX3485, THVD1450...)
  or just say "CAN bus" / "RS-485". The recipe wires TXD/RXD to the MCU's FDCAN (RS-485: TX, RX
  and the USART's hardware DE to DE + /RE, with RO pull-up and DE pull-down), 5 V transceivers
  to the 5 V rail with VIO on the MCU rail, Rs/S/STBY to GND (high-speed mode), and on the bus
  side a 3-pole terminal block on a board edge, an NUP2105L clamp at the connector and the
  termination (CAN: split 2 x 60.4R + 4.7n; RS-485: 120R; `termination: false` for nodes in the
  middle of a bus). The pair is routed coupled at 120 ohm (0.16 / 0.2 mm on 4 layers) from the
  connector to the transceiver; the clamp and termination sit beside it on short stubs. Their
  load counts in the regulator choice (an LDO that would run hot becomes the buck);
- **thermal**: each regulator's loss (LDO (Vin - Vout) x I, buck from its efficiency) and its
  junction temperature from a typical theta_JA for the package (x1.4 on 2 layers), at the rail
  current from the spec or one estimated from the loads; over 100 C is a warning, over 125 C an
  error. Thermal pads (exposed pads, power tabs) on a plane net connect solidly to the planes and
  get a grid of thermal vias when the footprint has none; regulator pads on plane nets connect
  solidly too. `pcbai spec` picks an LDO only where it stays below 100 C, else the buck;
- **placement quality**: parts are placed by priority: small decoupling capacitors on the IC's
  supply pins (symbol type power_in, never EN or sense pins) and a buck's input capacitors
  first, then its inductor (pulled hard to the switch pin), then the feedback divider (pulled to
  FB), then the rest. A decoupling capacitor goes to the supply pin of the IC it serves, even
  when its block is anchored on a connector that carries the same rail, and it is tried first at
  exact spots straight out from that pin, slid sideways in 0.05 mm steps, so it fits a supply pin
  between two pairs' lanes (the lanes hold the pair's tracks and clearance; a part keeps its
  copper, not its courtyard, out of them). The finished board is measured pad edge to pad edge: decoupling <= 2 mm
  from each supply pin, buck small input capacitor <= 2 mm and bulk <= 3 mm from VIN, inductor
  <= 2 mm from SW, feedback divider <= 3 mm from FB, bulk capacitors <= 6 mm, crystal <= 4 mm;
  anything over is a warning with the distance;
- **two placements, the cleaner kept**: the standard placement is routed first. If it leaves a
  DRC error, an open connection or a pair out of guideline, the board is placed again with the
  crowded rules and the cleaner of the two is kept (`constraints: {placement: crowded}` forces
  one). Crowded rules: the straight way out of every fine-pitch IC pin (1.6 mm past the pad tip,
  a track and its clearance wide) stays free of other nets' small parts (a decoupling capacitor
  may come 0.05 mm closer, so it still fits in line with its own pin at 0.5 mm pitch), passives
  are pulled to their signal pins rather than to plane pins, each signal pin gets an escape stub
  before anything else is drawn, and the fan-out keeps vias and their tracks off those ways out;
- **crystal next to its pins**: a crystal is turned so its two pins face the IC pins they serve
  (with the crowded rules its load capacitors also go beside the crystal rather than the IC);
- **edge connectors face out**: a connector's opening (where the plug or wire goes in) is found
  from the footprint, either its "PCB Edge" mark or the side of the body reaching furthest from
  its pins (right-angle headers, terminal blocks, JST side-entry). It is turned to the edge and
  placed flush with its courtyard or silkscreen. The check measures every edge connector:
  opening on the edge the spec asked for, within 1 mm, facing out;
- **pair order kept from part to part**: a differential pair has to leave one part and enter the
  next without crossing. Which side D+ is on is taken across each part's pins (a turn never
  swaps it, and turning a part does not change it). The placer turns whole groups (the MCU and
  its capacitors) so the pair need not cross. Where it must (fixed pinouts on both ends), the
  pair router makes a via crossover at whichever end has room: a via beside the line, the
  bottom layer under the partner, a via beside the pin (none for a through-hole pin);
- **Ethernet**: name a W5500 or just say "Ethernet" / "RJ45". The recipe follows WIZnet's
  reference schematic (W5500-Ref-RJ45WithMag): SPI to the MCU plus CS, INT and RESET on GPIOs with
  10k pull-ups; a ferrite bead from the 3.3 V rail to the analog supply with 6 x 100n + 10u;
  EXRES1 12.4k 1%, TOCAP 4.7u, 1V2O 10n, RSVD 38-42 to GND; a 25 MHz crystal with 18p loads and 1M;
  49.9R 1% line terminations, the TX centre tap through 10R with 22n, the RX lines isolated from
  the jack's centre tap by 6.8n (WIZnet's note for MagJacks); an HR911105A MagJack (transformer,
  Bob-Smith network and LEDs inside) on a board edge with its shield to GND through 1nF/2kV. No
  pour on any layer under the jack; its plane pins are joined to the plane with tracks;
- **ENC28J60** (SPI, 10BASE-T; say "ENC28J60"): Microchip DS39662E figure 2-4 with the errata
  (DS80349): 100n on each of the five VDD pins + 10u, VCAP 10u, RBIAS 2.32k 1% (silicon B5/B7;
  B1/B4 need 2.7k), 25 MHz crystal with 27p loads (2 x (CL - 4 pF) for 18 pF), a ferrite bead from
  the rail to the TX centre tap with 100n, TPOUT+/- 49.9R to it, TPIN+/- 49.9R to a separate RX
  centre tap with 100n, the jack LEDs sourced from LEDA/LEDB through 330R with 10k across each
  (errata: the LED pin's level sets duplex), 10k pull-ups on CS and RESET; notes: SPI 8-20 MHz,
  about 180 mA while sending;
- **LAN8720A** (RMII PHY; say "LAN8720" or "RMII"): Microchip data sheet rev 1.4: 100n on each
  VDD1A/VDD2A/VDDIO + 1u + 10u, VDDCR 1u + 470p (its own 1.2 V regulator, a power flag for ERC),
  RBIAS 12.1k 1%, 25 MHz crystal 27p, LED2/nINTSEL strapped low with 10k so the PHY drives the
  50 MHz REF_CLK, REFCLKO through 22R to the MCU's ETH_REF_CLK, 4 x 49.9R to the centre tap,
  active-high LEDs through 270R, MDIO 1.5k pull-up, PHY address 0. The RMII pins come from the
  MCU's own pin alternates; an MCU without an Ethernet MAC (no ETH_REF_CLK) stops the design with
  an error instead of a board that cannot work;
- **STM32F4/F7 core**: the VCAP pins get their own nets with 2.2u each (4.7u if there is only
  one), BOOT0 10k to GND, PDR_ON to the rail, BYPASS_REG to GND (ST AN4488). Pin functions shared
  under two names (`SYS_JTMS-SWDIO`) answer to either, so SWD is found on F4 parts too;
- **any differential pair**: besides USB, CAN and RS-485, every pair of nets whose names differ
  only in a P/N or +/- suffix (`ETH_TX_P`/`ETH_TX_N`, `LVDS_CLK+`/`LVDS_CLK-`, `MIPI_D0P`/`MIPI_D0N`)
  is a pair, or list them under `diff_pairs:` (`p`, `n`, `z`, `kind`). Impedance and skew limit
  by kind: Ethernet 100 ohm / 1.25 mm, LVDS and MIPI 100 ohm / 0.25 mm, HDMI 100 ohm / 0.15 mm,
  PCIe 85 ohm / 0.13 mm, anything else 100 ohm / 0.5 mm. Series parts on a pair (AC-coupling
  capacitors, damping resistors) are placed side by side with their pins level, and the pair is
  routed through them as one; nothing else may sit in the lane where a pair leaves an IC
  (terminations go beside it), and an IC with several pairs to a connector keeps a routing
  channel to it wide enough for the pairs plus a series part and a decoupling capacitor; when
  the IC and a connector of the same block share two pairs or more, that lane runs all the way to
  the connector's pair pins. Length matching uses the smallest bumps that make up the whole skew
  on a segment, and bigger ones only where small ones cannot;
- **hole clearance**: JLCPCB's printed minimums: 0.2 mm from a via hole to copper (the board
  setting) and 0.28 mm from a plated through-hole pin (a custom rule); the repair router keeps the
  through-hole value (at least 0.25 mm) from every drilled pad, not just from its copper;
- **BGA fan-out**: a grid of round SMD balls named A1.. at 1.0 mm pitch or less is a BGA. Every
  ball on a net gets a dog-bone: a short diagonal track to a via in the middle of its four-ball
  square, pointing away from the package centre. Power and ground balls reach the planes through
  it, signal balls the bottom layer, where the autorouter takes them out; the outer ring's
  signals escape on top. Under the package a local rule allows 0.1 mm clearance (a 0.45 mm via
  between 0.8 mm-pitch balls is 0.14 mm from them; JLCPCB's minimum is 0.09 mm), everywhere else
  the board-wide rule holds. Decoupling capacitors of a BGA are measured to the package edge
  (their current reaches the ball through its via and the plane). Below 0.8 mm pitch a dog-bone
  via does not fit between the balls: each ball then gets a via in its own pad (0.25 mm via,
  0.15 mm hole), ordered epoxy filled and copper capped. JLCPCB does this by default on 6+ layer
  boards, so it is on there; elsewhere set `fab_options: {via_in_pad: true}` (or `{via_mm: 0.3,
  drill_mm: 0.15}`) once your board house confirms it, and a rule keeps the small via size under
  BGAs. The review lists the via-in-pad count as an ordering note. A differential pair with a ball
  on the outer row or one row in leaves the package on top: necked to 0.15 mm between the outer
  balls (diagonally into the channel for the inner ball), towards the nearest package edge, then
  coupled at its impedance width; if that fails, the balls get their dog-bones and the autorouter
  takes the pair. Tested: STM32G474 TFBGA-100 (0.8 mm, 4 layers, USB pair coupled into the
  ball grid), STM32L476 UFBGA-132 (0.5 mm) and STM32F746 UFBGA-201 (0.65 mm) on 6 layers;
- **length-matched groups**: after routing, the nets of a group (RMII's TXD0/TXD1/TX_EN and
  RXD0/RXD1/CRS_DV by default, any bus you name with `length_groups: [{name: QSPI, nets: [QSPI_CLK,
  QSPI_IO0, ...], tolerance_mm: 2}]`) are measured. A net far longer than its group's median (an
  autorouter detour, which bumps cannot fix) is routed again on the shortest free path, in every
  group before any is tuned (a net such as an SDRAM clock can be in two groups), and kept only if
  it is whole and shorter. Then each net more than the tolerance shorter
  than the longest gets serpentine bumps on its longest straight segments, only where they keep the
  clearance (more next to a differential pair), the board edge and keepouts, with 3x the track
  width between turns. A group still out of tolerance is a warning with every net's length
  (example: LAN8720A board, RMII TX spread 5.2 -> 2.7 mm, 3 bumps, DRC clean);
- **SDRAM on the FMC**: an SDR SDRAM (`role: SDRAM`; IS42S16400J, W9812G6KH, MT48LC16M16A2 and
  others with the standard pin names) on an STM32 with an FMC SDRAM controller (F429/F469, F7,
  H7): every DQ/A/BA/DQM/CLK/CKE/CS/RAS/CAS/WE pin to its FMC function on bank 1 (or bank 2 if
  bank 1's pins are taken), 100n at each VDD/VDDQ pin plus 10u, and two length groups, data and
  address/command, each matched to SDRAM_CLK within 10 mm (~70 ps, under 1 % of a 100 MHz clock).
  Tested: STM32F746 UFBGA-201 + IS42S16400J TSOP-54 on 6 layers, DRC clean and fully connected;
  the groups still spread about 33 mm (TSOP pins on the far side, a crowded BGA edge) and the
  review says so with every net's length. Parts with a USB OTG FS block (L4, F4, F7, H7) use its DP/DM pins for USB device;
- **MCU pins kept for fixed functions**: a peripheral that can sit on several pins (a UART's
  driver enable, FDCAN, SPI) keeps off the only pins of USB, SWD and the oscillators, and the
  peripheral instance that needs none of them is preferred, so USB still fits after CAN and
  RS-485 have taken their pins;
- **pairs on other layers**: where the top layer has no room, a pair drops through a via per line
  (in front of the IC, beyond its pins' escape zone, with a ground via within 2 mm for the return
  current) to an inner signal layer (6+ layers: stripline) or the bottom layer, runs coupled
  there at that layer's own width and gap, and comes back up. A through-hole connector needs no
  vias; if the two lines' order differs between the ends, one line stays below up to its pin and
  the other comes up through a via and crosses over it on the top layer. On the top layer too a
  needed swap is made at the through-hole end when there is one. Length matching adds its bumps
  on whichever layer the shorter line runs. The ground via goes just outside the pair's pour
  keepback, so the outer pours reach it as well as the plane; one that still ends up joined to a
  single layer is removed after the fill and the review says the return current has no via there;
- **thermal map**: after routing, a steady-state heat-spreading simulation of the board (0.5 mm
  finite differences; in-plane conduction through each copper layer weighted by how much of it
  is copper, plus the FR4; convection and radiation from both faces, still air). Sources are the
  regulators' losses and the other parts' power. The review gives the hottest point, the board
  temperature under each part (junction = board + P x theta_JB from the datasheet) and a
  `<name>_thermal.png` map; above 85 C is a warning, above 105 C an error;
- **EMC estimate**: each buck's hot loop (input capacitor -> IC input -> ground -> capacitor) is
  measured on the placed board; its area over the return plane and the switched current's
  trapezoidal spectrum (switching frequency, duty, 5 ns edges) give the radiated field at 3 m
  (Ott's small-loop formula), checked against CISPR 32 class B up to 1 GHz, with the margin
  (under 6 dB is a warning). Differential mode only: cable common-mode emission, usually what
  fails a test, cannot be predicted from the layout, so a pre-compliance scan is still needed;
- **assembly and test**: a 1.5 mm test pad on every supply rail and ground, labelled on the
  silkscreen with its net (bring-up, production test), and three fiducials near three corners
  (not symmetric) whenever a fine-pitch part (QFN, QFP, 0.5 mm pitch) is on the board, for the
  pick-and-place camera; `board.test_points: false` / `board.fiducials: false` turn them off;
- **repair router**: connections the autorouter leaves open are finished by an A* router on the
  signal layers (outer and inner signal layers; 0.1 mm grid, 0/45/90 degrees, vias between layers, fab clearance to all other
  copper, keepouts and the edge; under a BGA the rules file's local BGA clearance, as for the
  fan-out), and reported. Fan-out stubs of nets already whole are cleared away first, so dead
  stubs do not wall in an open pin. A connection that is boxed in gets rip-up and
  reroute: the other nets' segments in its way come out, it is routed, they are routed again,
  and if any of them cannot be, everything goes back as it was. The grid keeps half a cell of
  extra clearance; only where that leaves no way through is a tighter route tried, and then
  each new segment is checked against every other net's copper exactly before it is kept. When
  the nearest gap of a net is boxed in, its islands are tried against each other in order of
  distance before anything is ripped up;
- **fine-pitch supply pins**: a pin of a fine-pitch IC (0.65 mm pitch or less) on a supply with
  no plane (an analog rail behind a ferrite bead) gets a short stub straight out past the pin row
  before anything else is routed, so the pair fan-outs beside it leave it an exit; stubs that
  nothing joined are removed at the end;
- **clean-up**: router leftovers go: dangling tracks, slivers, and vias that copper reaches on
  only one layer (after the fill), so DRC has no dangling-track or dangling-via warnings;
- **EMI**: GND pours on both outer layers (kept back from the differential pair so it stays an
  edge-coupled microstrip), GND stitching vias every 4 mm along the board edge and on a 6 mm grid
  wherever they clear everything, and a return-path check that every signal track has a plane
  on the next layer: fast nets (USB, clocks, SPI/I2C, UART, switch nodes) are flagged at any
  stretch over 1 mm without one, other signals over 2 mm;
- **plane fan-out**: every SMD pad on a plane net gets a short track and via; pads inside a
  footprint keep-out (e.g. the SHT4x) first get an escape stub; where no via fits, a short hop to
  the nearest same-net pad or via;
- **routing**: Freerouting 1.9 on the rest (the plane nets are taken out of its net list), on
  the outer layers first; inner signal layers are used only if that leaves connections open, and
  the ones it does not need become GND pours. Then the session is imported, the fan-out
  re-applied, planes filled, reference designators placed where they do not touch pads,
  silkscreen or holes;
- **checks**: `kicad-cli pcb drc` with schematic parity. Violations between two pads of the same
  library footprint (the manufacturer's land pattern, like the USB4105's shell pads next to its
  locating holes) are reported separately as warnings, anything else counts;
- **outputs**: gerbers for the board's layers, drill + map, pick-and-place CSV, BOM (grouped by
  value/footprint/MPN), STEP of the assembled board, top/bottom renders, schematic PDF.

| layers | stack-up, top to bottom | planes |
|---|---|---|
| 2 | SIG / GND | bottom GND plane (vias), top GND pour after routing |
| 4 | SIG / GND / PWR / SIG | In1 GND, In2 main rail |
| 6 | SIG / GND / SIG / PWR / GND / SIG | In1, In4 GND; In3 main rail |
| 8 | SIG / GND / SIG / PWR / GND / SIG / GND / SIG | In1, In4, In6 GND; In3 main rail |
| 10 | SIG / GND / SIG / SIG / PWR / GND / SIG / SIG / GND / SIG | In1, In5, In8 GND; In4 main rail |

Every signal layer sits next to a plane (a return path under each track), the power plane next to
a GND plane, and the stack is symmetric so the board stays flat. Through vias only (no blind or
buried vias, which cost much more at low-cost fabs). A request for an odd or larger count is
rounded to the next supported one, with a note. The example design comes out clean on all five
(on 6-10 layers it needs no inner signal layer, so those become GND pours); more layers pay off
on dense boards (BGA, DDR, many fine-pitch parts), which the rules here do not yet target.

Freerouting runs locally with its analytics switched off (`-da`) and Java's network blocked, so the
design does not leave the machine. `--passes N` sets its pass limit, `--no-outputs` stops after DRC.

What it does not do yet: a full 3D thermal or field solver (the thermal map is a 2D board model
in still air; the EMC figure covers the switching loops' differential mode only, not cables,
clocks or common mode), coupled routing where a pair's pins are too crowded on every layer (it
then goes to the autorouter with a warning), length matching on segments too short for a bump
(a pair that is two short hops between neighbouring parts keeps its skew, with a warning),
Ethernet chips other than the W5500, ENC28J60 and LAN8720A, BGAs below 0.5 mm pitch or with
signals more than one row in on the top layer (microvias, HDI), DDR2/3/4 memory (it needs an
application processor recipe: fly-by address/command topology, VTT termination, on-die termination
and write levelling; SDR SDRAM on an STM32 FMC is covered), a differential pair from a ball two or
more rows in (it goes to the autorouter with a warning),
blind/buried vias, the assembler's reel rotations (only the corrections you give), or any placement judgement the
spec does not state. Treat the board as a starting point to review in KiCad, not a release.

### Individual tools

```bash
# Which page of this datasheet holds the package drawing?
python -m pcbai find-page datasheet.pdf --package QFN --pins 32 --body 5x5 --pitch 0.5

# Package parameters -> KiCad footprint, then loaded with kicad-cli as a check
python -m pcbai footprint --from-dataset SOIC-8_3.9x4.9mm_P1.27mm --dump > my_part.json
#   ...edit my_part.json with the numbers from your datasheet...
python -m pcbai footprint my_part.json --out build/footprints

# ...and its 3D model: <Library>.3dshapes/<name>.step, checked against the footprint
python -m pcbai footprint my_part.json --3d

# Pin table -> schematic symbol, checked against the footprint's pads, then loaded in KiCad
python -m pcbai symbol pins.csv --name TPS62130RGT \
    --footprint-file build/footprints/Package_DFN_QFN.pretty/QFN-16-1EP_3x3mm_P0.5mm_EP1.7x1.7mm.kicad_mod
```

**Pin table** (`.csv`, `.json` or `.yaml`): columns `pin`, `name`, and optionally `type`,
`side` (left/right/top/bottom) and `hidden`. Several pins may share a row (`1, 2, 3,SW,O`).
`type` accepts KiCad names (`power_in`, `bidirectional`, ...) and datasheet shorthand
(`I`, `O`, `I/O`, `P`, `G`, `OD`, `NC`, ...). A missing type is guessed from the name
(GND, VDD, PA0, EN, ...) and reported so you can confirm it.

**Symbol layout** follows KiCad Library Conventions: 100 mil grid, supplies on top, ground at
the bottom, inputs left, outputs right, I/O balanced and grouped (PA0..PA15 together).
Same-named pins are stacked with one visible pin and the others hidden and passive, so no
hidden power pin creates an implicit net. NC pins are never stacked. The symbol is written
only if every pin has a footprint pad and every pad has a pin.

**3D models** come from KiCad's own CadQuery scripts. Besides the footprint numbers they need
heights (`overall_height`, or two of `body_height` / `body_pcb_gap` / `overall_height`), the lead
thickness `lead_height` for gull-wing parts and `ball_diameter` for BGAs; the tool tells you
what is missing. Each STEP file is checked: valid solids, sitting on the board, centred on the
footprint and inside the courtyard. The footprint is pointed at the STEP file through
`${KIPRJMOD}/pcbai_lib/...`: copy the output folder into your KiCad project as `pcbai_lib`,
or pass `--model-prefix`.

Footprints and symbols use the **KiCad 9 file format** and open in KiCad 9 and 10. KiCad 8 cannot open them.
Supported package families: gull-wing (SOIC, SSOP, TSSOP, MSOP, QFP, SOT), no-lead
(QFN, DFN, SON, LGA), grid array (BGA, WLCSP) and PLCC. The kicad-cli check finds KiCad
whether it is installed natively or as a Flatpak (`flatpak install flathub org.kicad.KiCad`).

Checks you can re-run:

```bash
python -m unittest -v                         # unit tests
python -m tests.roundtrip_footprints --ref <dir of KiCad reference output>   # see file header
python -m tests.eval_pagefind                 # page finder vs KiCad librarians' page references
python tests/sweep_models.py --jobs 4         # build + check a STEP model for every dataset package
python tests/sweep_symbols.py                 # rebuild KiCad's stock symbols from pin tables, load in KiCad
python -m tests.eval_dimextract --hints type,pins,body,pitch   # dimension extraction vs KiCad values
python -m tests.eval_pinextract               # pin tables vs KiCad symbols (needs the sample, see file)
```

## Giving the assistant external data

| What | Where | How it is used |
|---|---|---|
| Reference material: app notes, your design rules, fab capabilities, checklists | `knowledge/` | Indexed once with `python -m rag ingest`; searched on every design, results cite file + page |
| One board's inputs: request, chosen parts' datasheets, enclosure STEP/DXF | `designs/<name>/` | Read for that design only (see `designs/example/spec.yaml`) |
| Training data | `data/` via `data_pipeline/` | Used only to fine-tune models |

```bash
python -m rag ingest                                        # re-run after adding documents
python -m rag search "buck converter switch node layout" -k 5
```

The index is SQLite full-text search with BM25 ranking: no model download, runs on
any laptop, about 4 minutes to index 600 datasheets. Both `knowledge/` and `designs/`
are git-ignored so company rules and vendor PDFs stay private.

`collect_footprint_params` produces one JSON record per package (about 1,100 today):
the package name and family, pin counts, datasheet URL(s), every dimension normalised to
`{min, nom, max}` in mm with the same rules as the generator's `TolerancedSize` parser,
the full raw parameters, and provenance (source repo, commit, file, licence). Records with
inconsistent upstream data (e.g. min > max) keep an entry in `dimension_errors` so training
can filter them.

`download_datasheets` is resumable and polite (one request at a time, 2 s between requests
to the same host). Every attempt is logged in `data/raw/datasheets/manifest.jsonl`; only
real PDFs are kept.

## Data and licences

Nothing under `data/` is committed. The scripts rebuild it.

- **kicad-footprint-generator** data is GPL-3.0-or-later. The derived
  `footprint_params.jsonl` must be treated as GPL-3.0-or-later too.
- **KiCad symbol libraries** (read from the installed KiCad by `collect_symbol_pins`) are
  CC-BY-SA-4.0 with the KiCad library exception; `symbol_pins.jsonl` keeps that licence.
- **Datasheets** are the manufacturers' copyright. They are downloaded for local
  processing only and are never redistributed.
- **Freerouting** (GPL-3.0) is downloaded into `tools/` or `~/.cache/pcbai/` and run as a
  separate program; it is not part of this repository.
- Trained model weights will be published separately (Git LFS or Hugging Face Hub)
  once the licensing of the training data has been reviewed.

The code in this repository is MIT-licensed (see `LICENSE`). That licence does not
extend to the downloaded data above.
