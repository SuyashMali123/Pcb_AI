"""pcb-ai command line.

    # where is the package drawing in this datasheet?
    python -m pcbai find-page datasheet.pdf --package QFN --pins 32 --body 5x5 --pitch 0.5

    # parameters (JSON) -> KiCad footprint, checked with kicad-cli if KiCad is installed
    python -m pcbai footprint params.json --out build/footprints

    # regenerate a package from the dataset by name (handy as a template)
    python -m pcbai footprint --from-dataset QFN-32-1EP_5x5mm_P0.5mm_EP3.1x3.1mm --out build/fp
    python -m pcbai footprint --from-dataset QFN-32-1EP_5x5mm_P0.5mm_EP3.1x3.1mm --dump > params.json

    # footprint + 3D model (.step), model checked against the footprint courtyard
    python -m pcbai footprint params.json --3d

    # datasheet -> footprint + 3D model + symbol, after you confirm the extracted values
    python -m pcbai part datasheet.pdf --name TCA9535PWR [--package TSSOP --pins 24 --body 4.4x7.8 --pitch 0.65]
    python -m pcbai part --from build/pcbai_lib/TCA9535PWR.part.yaml     # after editing the draft

    # pin table (CSV/JSON/YAML) -> schematic symbol, checked against the footprint
    python -m pcbai symbol pins.csv --name TPS62130 --footprint-file build/footprints/X.pretty/Y.kicad_mod

params.json format:
    {"family": "no_lead", "name": "MyChip_QFN-32", "datasheet": "https://...",
     "params": {"device_type": "QFN", "num_pins_x": 8, "num_pins_y": 8,
                "pitch": 0.5, "body_size_x": {"nominal": 5.0, "tolerance": 0.1}, ...}}
"""

from __future__ import annotations

import argparse
import os
import textwrap
import json
import sys
from pathlib import Path

from pcbai.footprint import DEFAULT_MODEL_PREFIX, SUPPORTED_FAMILIES, FootprintError, generate_footprint
from pcbai.kicad import check_footprint_library, check_symbol_library, kicad_cli_command
from pcbai.pagefind import PackageHint, rank_pages

DATASET = Path("data/processed/footprint_params.jsonl")


def parse_body(text: str | None) -> tuple[float | None, float | None]:
    if not text:
        return None, None
    parts = text.lower().replace("mm", "").split("x")
    if len(parts) != 2:
        raise argparse.ArgumentTypeError("--body must look like 5x5 or 4.9x6.0")
    return float(parts[0]), float(parts[1])


def cmd_find_page(args: argparse.Namespace) -> int:
    body_x, body_y = parse_body(args.body)
    hint = PackageHint(args.package, args.pins, body_x, body_y, args.pitch)
    ranked = rank_pages(args.pdf, hint)
    for item in ranked[: args.top]:
        print(f"page {item.page:>4}  score {item.score:6.2f}  {', '.join(item.reasons[:8])}")
    return 0


def load_from_dataset(name: str) -> dict:
    if not DATASET.exists():
        sys.exit(f"{DATASET} not found: run python -m data_pipeline.collect_footprint_params")
    for line in DATASET.open(encoding="utf-8"):
        record = json.loads(line)
        if record["name"] == name or record["id"] == name:
            return {"family": record["family"], "name": record["name"], "params": record["params"]}
    sys.exit(f"{name!r} not in dataset")


def cmd_footprint(args: argparse.Namespace) -> int:
    if args.from_dataset:
        job = load_from_dataset(args.from_dataset)
    elif args.params:
        job = json.loads(args.params.read_text(encoding="utf-8"))
    else:
        sys.exit("give a params.json file or --from-dataset NAME")

    if args.dump:
        print(json.dumps(job, indent=2))
        return 0

    family = job.get("family")
    if family not in SUPPORTED_FAMILIES:
        sys.exit(f"family must be one of {sorted(SUPPORTED_FAMILIES)}, got {family!r}")
    try:
        result = generate_footprint(family, job["params"], args.out,
                                    datasheet=job.get("datasheet"), name=job.get("name"),
                                    model=args.model, model_prefix=args.model_prefix)
    except FootprintError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    for path in result.files + result.models:
        print(f"wrote {path}")
    for warning in result.warnings:
        print(f"generator: {warning}", file=sys.stderr)

    if args.no_check:
        return 0
    status = 0
    if result.models:
        from pcbai.model3d import check_model
        for fp in result.files:
            step = max((m for m in result.models if fp.stem.startswith(m.stem)), key=lambda m: len(m.stem))
            chk = check_model(step, fp)
            w, d, h = chk.box.size if chk.box else (0, 0, 0)
            print(f"3D check {step.name}: {'OK' if chk.ok else 'FAILED'} ({w:.2f} x {d:.2f} x {h:.2f} mm)"
                  + (f" vs {fp.name}" if len(result.files) > 1 else ""))
            for problem in chk.problems:
                print(f"  {problem}", file=sys.stderr)
                status = 1
    if kicad_cli_command() is None:
        print("note: KiCad not found, skipped the kicad-cli load check", file=sys.stderr)
        return status
    for pretty in sorted({p.parent for p in result.files}):
        ok, log = check_footprint_library(pretty)
        print(f"kicad-cli check {pretty.name}: {'OK' if ok else 'FAILED'} ({log.splitlines()[0]})")
        if not ok:
            print(log, file=sys.stderr)
            status = 1
    return status


def cmd_symbol(args: argparse.Namespace) -> int:
    from pcbai.symbol import (SymbolError, SymbolSpec, check_symbol_footprint, check_symbol_node,
                              load_pin_table, make_symbol, write_library)
    try:
        pins = load_pin_table(args.pins)
        footprint = args.footprint or ""
        if args.footprint_file and not footprint:
            footprint = f"{args.footprint_file.parent.stem}:{args.footprint_file.stem}"
        spec = SymbolSpec(name=args.name, pins=pins, reference=args.reference, value=args.value,
                          footprint=footprint, datasheet=args.datasheet or "",
                          description=args.description or "", keywords=args.keywords or "",
                          fp_filters=args.fp_filters or "")
        node, _layout, warnings = make_symbol(spec)
    except (SymbolError, OSError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    problems = check_symbol_node(node)
    if args.footprint_file:
        if not args.footprint_file.is_file():
            print(f"error: footprint file {args.footprint_file} not found", file=sys.stderr)
            return 1
        problems += check_symbol_footprint(pins, args.footprint_file)
    for w in warnings:
        print(f"warning: {w}", file=sys.stderr)
    if problems:
        for prob in problems:
            print(f"error: {prob}", file=sys.stderr)
        print("symbol not written", file=sys.stderr)
        return 1
    write_library(args.lib, [node])
    print(f"wrote {args.name} ({len(pins)} pins) to {args.lib}")
    if args.no_check:
        return 0
    if kicad_cli_command() is None:
        print("note: KiCad not found, skipped the kicad-cli load check", file=sys.stderr)
        return 0
    ok, log, svgs = check_symbol_library(args.lib)
    print(f"kicad-cli check {args.lib.name}: {'OK' if ok else 'FAILED'} ({log.splitlines()[0]}); "
          f"preview: {svgs[0].parent if svgs else '-'}")
    if not ok:
        print(log, file=sys.stderr)
    return 0 if ok else 1


def cmd_part(args: argparse.Namespace) -> int:
    from pcbai.packages import PackageError, safe_name
    from pcbai.part import PartError, build_part, draft_part, load_draft, review_text, save_draft

    try:
        if args.from_draft:
            draft_path = args.from_draft
            draft = load_draft(draft_path)
            out_dir = args.out or draft_path.parent
        else:
            if not args.pdf or not args.name:
                sys.exit("give a datasheet PDF and --name (or --from a reviewed draft)")
            body_x, body_y = parse_body(args.body)
            model = None
            if args.model or os.environ.get("PCBAI_MODEL"):
                from pcbai.llm import LocalModel
                model = LocalModel(args.model) if args.model else LocalModel.from_env()
            draft = draft_part(args.pdf, args.name, package=args.package, pins=args.pins,
                               body=(body_x, body_y) if body_x else None, pitch=args.pitch,
                               exposed_pad=args.exposed_pad, page=args.page, model=model)
            if args.datasheet_url:
                draft["datasheet_url"] = args.datasheet_url
            out_dir = args.out or Path("build/pcbai_lib")
            draft_path = out_dir / f"{safe_name(args.name)}.part.yaml"
            save_draft(draft, draft_path)
    except (PartError, PackageError, OSError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1

    print(review_text(draft))
    print(f"\ndraft: {draft_path}")
    confirmed = args.yes or draft.get("confirmed")
    if not confirmed and sys.stdin.isatty():
        answer = input("\nGenerate footprint, 3D model and symbol with these values? [y/N] ").strip().lower()
        confirmed = answer in ("y", "yes")
    if not confirmed:
        print("not generated. Check the values in the draft, fix what is wrong, set 'confirmed: true' and run:\n"
              f"  python -m pcbai part --from {draft_path}")
        return 0
    if not draft.get("confirmed"):
        draft["confirmed"] = True
        save_draft(draft, draft_path)

    report = build_part(draft, out_dir, model_prefix=args.model_prefix, run_kicad_checks=not args.no_check)
    for path in report.footprints + report.models + ([report.symbol_lib] if report.symbol_lib else []):
        print(f"wrote {path}")
    for line in report.checks:
        print(f"check: {line}")
    for w in report.warnings:
        print(f"warning: {w}", file=sys.stderr)
    for prob in report.problems:
        print(f"error: {prob}", file=sys.stderr)
    if report.ok:
        print(f"\ndone. In KiCad add {out_dir}/pcbai.pretty (nickname 'pcbai') to the footprint libraries "
              f"and {out_dir}/pcbai.kicad_sym to the symbol libraries; copy the folder into the project "
              "as 'pcbai_lib' for the 3D view.")
    return 0 if report.ok else 1


def _make_schematic(args: argparse.Namespace):
    """spec -> (design, schematic path, output folder, name); None after printing an error."""
    from pcbai.design import DesignError, build_circuit, load_spec
    from pcbai.schematic import SchematicError, write_schematic

    try:
        spec = load_spec(args.spec)
        name = spec.get("name", args.spec.stem)
        out = args.out or Path("build/designs") / name
        libs = [Path(x) for x in args.lib]
        own = args.spec.parent / "pcbai_lib" / "pcbai.kicad_sym"
        if own.exists():
            libs.append(own)
        d = build_circuit(spec, libs)
        desc = " ".join(str(spec.get("description", "")).split())
        d.circ.notes = ["Generated by pcb-ai"] + textwrap.wrap(desc, 80)[:3]
        sch = write_schematic(d.circ, out / f"{name}.kicad_sch", title=name,
                              company=spec.get("company", ""), rev=str(spec.get("rev", "1")))
    except (DesignError, SchematicError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return None
    n_parts = len([r for r in d.circ.parts if not r.startswith("#")])
    print(f"wrote {sch}  ({n_parts} parts, {len(d.circ.nets)} nets)")
    for w in d.warnings:
        print(f"warning: {w}")
    return d, sch, out, name


def _check_schematic(d, sch: Path) -> bool:
    from pcbai.schematic import compare_netlists, export_netlist, run_erc

    violations, _log = run_erc(sch)
    errors = [v for v in violations if v.get("severity") == "error"]
    for v in violations:
        items = "; ".join(i.get("description", "") for i in v.get("items", []))
        print(f"ERC {v.get('severity')}: {v.get('description')} [{items}]")
    problems = compare_netlists(d.circ, export_netlist(sch))
    for pr in problems:
        print(f"netlist: {pr}")
    print(f"check: ERC {len(errors)} errors, {len(violations) - len(errors)} warnings; "
          f"netlist {'matches the design' if not problems else 'DIFFERS'}")
    d.check = {"erc_errors": len(errors), "erc_warnings": len(violations) - len(errors), "netlist_ok": not problems}
    return not errors and not problems


def cmd_schematic(args: argparse.Namespace) -> int:
    made = _make_schematic(args)
    if made is None:
        return 1
    d, sch, _out, _name = made
    if args.no_check:
        return 0
    return 0 if _check_schematic(d, sch) else 1


def cmd_pcb(args: argparse.Namespace) -> int:
    from pcbai.pcb import PcbError, build_pcb

    made = _make_schematic(args)
    if made is None:
        return 1
    d, sch, out, name = made
    if not _check_schematic(d, sch):
        print("error: fix the schematic first (ERC errors or netlist differences)", file=sys.stderr)
        return 1
    libraries = {}
    own = args.spec.parent / "pcbai_lib" / "pcbai.pretty"
    if own.is_dir():
        libraries["pcbai"] = own
    board = d.spec.get("board", {})
    size = board.get("size_mm", ["?", "?"])
    print(f"placing and routing {name} ({board.get('layers', 2)} layers, {size[0]} x {size[1]} mm) ...")
    try:
        rep = build_pcb(d, out, name, sch, libraries, passes=args.passes, outputs=not args.no_outputs)
    except PcbError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    r = rep.routing
    print(f"wrote {rep.pcb}")
    print(f"routing: {r.get('tracks', 0)} tracks, {r.get('vias', 0)} vias "
          f"({r.get('fanout_vias', 0)} plane fan-out), {r.get('length_mm', 0)} mm of track")
    for h in rep.thermal:
        print(f"thermal: {h.line()}")
    if r.get("stitch_vias") is not None:
        bad = len(r.get("return_path_issues", []))
        print(f"EMI: {r['stitch_vias']} GND stitching vias, pour kept back from the diff pair, "
              f"return path: {'all signals over a plane' if not bad else f'{bad} nets with gaps (see warnings)'}")
    lay = r.get("layout", [])
    if lay:
        bad = [i for i in lay if not i["ok"]]
        print(f"placement: {len(lay) - len(bad)} of {len(lay)} critical distances within limits "
              "(decoupling, regulator loop, switch node, feedback, edge connectors)")
    if r.get("repaired"):
        print(f"repair: {sum(1 for f in r['repaired'] if f['ok'])} of {len(r['repaired'])} open connections "
              "finished after the autorouter")
    for dp in r.get("diff_pairs", []):
        if dp.get("ok"):
            print(f"pair {dp['p']}/{dp['n']}: {dp['width']} mm / {dp['gap']} mm gap, {dp['coupled_mm']} mm coupled, "
                  f"skew {dp['skew_mm']} mm")
    for key in ("violations", "unconnected", "parity", "footprint_internal"):
        s_ = rep.drc.get(key, {})
        print(f"DRC {key}: {s_.get('errors', 0)} errors, {s_.get('warnings', 0)} warnings "
              f"{' '.join(s_.get('types', []))}".rstrip())
    for w in rep.warnings:
        print(f"warning: {w}")
    for pr in rep.problems:
        print(f"problem: {pr}")
    if rep.assembly is not None:
        a = rep.assembly
        print(f"assembly: {a.placed} parts to place ({a.smd} SMD, {a.tht} through-hole"
              + (f", {len(a.bottom)} on the bottom" if a.bottom else "") + "); JLCPCB BOM + placement files, "
              f"{name}_assembly.png with pin 1 marked"
              + (f"; {len(a.no_stock)} parts without an LCSC number" if a.no_stock else ""))
    if rep.mechanical is not None:
        m = rep.mechanical
        top, bot = m.tallest("top"), m.tallest("bottom")
        print("mechanical: tallest " + (f"{top[0]} {top[1]} mm on top" if top else "nothing on top")
              + (f", {bot[0]} {bot[1]} mm below" if bot else "")
              + (f"; enclosure: {len(m.enclosure['hits'])} collisions, nearest {m.enclosure['nearest_mm']} mm"
                 if m.enclosure else ""))
    if rep.outputs:
        print(f"outputs: {len(rep.outputs)} files in {out} (fab/ holds gerbers, drill, BOM, positions)")
    from pcbai.review import write_review
    review = write_review(d, rep, out / f"{name}_review.md", **getattr(d, "check", {}))
    print(f"review: {review} (what passed, and what still needs a human look)")
    return 0 if not rep.problems else 1


def cmd_spec(args: argparse.Namespace) -> int:
    from pcbai.request import parse_request, to_yaml

    text = " ".join(args.text) if args.text else sys.stdin.read()
    req = parse_request(text, name=args.name)
    out = args.out or Path("designs") / req.spec["name"] / "spec.yaml"
    if out.exists() and not args.force:
        print(f"error: {out} exists (use --force to overwrite, or --out)", file=sys.stderr)
        return 1
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(to_yaml(req), encoding="utf-8")
    print(to_yaml(req))
    print(f"wrote {out}")
    if req.unknown:
        print(f"{len(req.unknown)} item(s) need you first (TODO lines above)")
        return 1
    print(f"next: review it, then  python -m pcbai pcb {out}")
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m pcbai", description="pcb-ai tools")
    sub = parser.add_subparsers(dest="command", required=True)

    p = sub.add_parser("find-page", help="rank datasheet pages by how likely they hold the package drawing")
    p.add_argument("pdf", type=Path)
    p.add_argument("--package", help="package type, e.g. QFN, SOIC, TSSOP, BGA")
    p.add_argument("--pins", type=int)
    p.add_argument("--body", help="body size in mm, e.g. 5x5")
    p.add_argument("--pitch", type=float)
    p.add_argument("--top", type=int, default=5)
    p.set_defaults(func=cmd_find_page)

    p = sub.add_parser("footprint", help="package parameters -> .kicad_mod (KiCad 9+)")
    p.add_argument("params", type=Path, nargs="?", help="params.json")
    p.add_argument("--from-dataset", metavar="NAME", help="use a package from the dataset")
    p.add_argument("--out", type=Path, default=Path("build/footprints"))
    p.add_argument("--dump", action="store_true", help="print the params JSON instead of generating")
    p.add_argument("--3d", dest="model", action="store_true",
                   help="also build the STEP model (needs heights and lead thickness)")
    p.add_argument("--model-prefix", default=DEFAULT_MODEL_PREFIX,
                   help=f"path the footprint uses to find the STEP file (default {DEFAULT_MODEL_PREFIX})")
    p.add_argument("--no-check", action="store_true", help="skip the kicad-cli and 3D checks")
    p.set_defaults(func=cmd_footprint)

    p = sub.add_parser("symbol", help="pin table (CSV/JSON/YAML) -> .kicad_sym (KiCad 9+)")
    p.add_argument("pins", type=Path, help="pin table with columns pin,name[,type][,side][,hidden]")
    p.add_argument("--name", required=True, help="symbol name, e.g. TPS62130RGT")
    p.add_argument("--lib", type=Path, default=Path("build/footprints/pcbai.kicad_sym"),
                   help="library file; an existing symbol with the same name is replaced")
    p.add_argument("--reference", default="U")
    p.add_argument("--value")
    p.add_argument("--footprint", help="footprint as Library:Name")
    p.add_argument("--footprint-file", type=Path,
                   help=".kicad_mod to check pins against (and to fill --footprint)")
    p.add_argument("--datasheet")
    p.add_argument("--description")
    p.add_argument("--keywords")
    p.add_argument("--fp-filters")
    p.add_argument("--no-check", action="store_true", help="skip the kicad-cli load check")
    p.set_defaults(func=cmd_symbol)

    p = sub.add_parser("part", help="datasheet PDF -> footprint + 3D model + symbol (with review)")
    p.add_argument("pdf", type=Path, nargs="?")
    p.add_argument("--name", help="part name for the symbol, e.g. TPS62130RGT")
    p.add_argument("--from", dest="from_draft", type=Path, help="build from a reviewed <name>.part.yaml")
    p.add_argument("--package", help="package type, e.g. QFN, TSSOP (detected if omitted)")
    p.add_argument("--pins", type=int, help="number of pins, exposed pad not counted (detected if omitted)")
    p.add_argument("--body", help="body size in mm, e.g. 4.4x7.8 (detected if omitted)")
    p.add_argument("--pitch", type=float, help="pin pitch in mm (detected if omitted)")
    p.add_argument("--exposed-pad", dest="exposed_pad", action=argparse.BooleanOptionalAction, default=None)
    p.add_argument("--page", type=int, help="page with the package drawing (found if omitted)")
    p.add_argument("--datasheet-url", help="URL stored in the footprint and symbol")
    p.add_argument("--out", type=Path, help="library folder (default build/pcbai_lib)")
    p.add_argument("--model-prefix", default=DEFAULT_MODEL_PREFIX)
    p.add_argument("--model", help="model A for a second reading: .gguf path, http://host:port (llama-server) "
                                   "or ollama:<name>; default $PCBAI_MODEL, none if unset")
    p.add_argument("--yes", action="store_true", help="generate without asking (values still saved in the draft)")
    p.add_argument("--no-check", action="store_true", help="skip the kicad-cli load checks")
    p.set_defaults(func=cmd_part)

    p = sub.add_parser("schematic", help="design spec (YAML) -> checked KiCad schematic")
    p.add_argument("spec", type=Path, help="e.g. designs/example/spec.yaml")
    p.add_argument("--out", type=Path, help="output folder (default build/designs/<name>)")
    p.add_argument("--lib", action="append", default=[], help="extra .kicad_sym library (repeatable)")
    p.add_argument("--no-check", action="store_true", help="skip ERC and the netlist comparison")
    p.set_defaults(func=cmd_schematic)

    p = sub.add_parser("spec", help="free-text request -> design spec (YAML) to review")
    p.add_argument("text", nargs="*", help='e.g. "4 layer 50x40 mm board with STM32G0B1CBT6 ..." (or stdin)')
    p.add_argument("--name", help="design name (default: from the text)")
    p.add_argument("--out", type=Path, help="default designs/<name>/spec.yaml")
    p.add_argument("--force", action="store_true", help="overwrite an existing spec")
    p.set_defaults(func=cmd_spec)

    p = sub.add_parser("pcb", help="design spec (YAML) -> schematic -> placed, routed, DRC-checked board")
    p.add_argument("spec", type=Path, help="e.g. designs/example/spec.yaml")
    p.add_argument("--out", type=Path, help="output folder (default build/designs/<name>)")
    p.add_argument("--lib", action="append", default=[], help="extra .kicad_sym library (repeatable)")
    p.add_argument("--passes", type=int, default=40, help="Freerouting pass limit (default 40)")
    p.add_argument("--no-outputs", action="store_true", help="skip gerbers, drill, BOM, STEP and renders")
    p.set_defaults(func=cmd_pcb)

    args = parser.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
