"""Board-level simulation after routing: heat spreading and a first-order emission estimate.

Thermal: steady-state finite differences on the board outline (0.5 mm cells). Heat spreads in the
plane through every copper layer (weighted by how much of it is copper) and the FR4, and leaves
both faces by natural convection and radiation (a combined film coefficient). The sources are the
regulators' losses and the other active parts' power, spread over their footprints. The result is
the board temperature under each part: the junction sits above it by P x theta_JB (datasheet).

EMC: the differential-mode field of each switching regulator's hot loop (input capacitor ->
switch -> ground -> capacitor), from its loop area on the placed board (path length x height to
the return plane) and the trapezoidal spectrum of the switched current, with Ott's small-loop
formula (ground reflection included), against CISPR 32 class B at 3 m. Cable common-mode
emission, usually the largest contributor, cannot be predicted this way: the estimate says
whether the board itself is a likely problem, not whether the product passes.
"""
from __future__ import annotations

import math

import numpy as np

CELL_MM = 0.5
K_CU = 385.0             # W/(m K)
K_FR4 = 0.3
H_FILM = 12.0            # W/(m^2 K) per face: natural convection ~7 + radiation ~5
CU_OUTER_UM, CU_INNER_UM = 35.0, 17.5
BOARD_MM = 1.6
WARN_C, ERROR_C = 85.0, 105.0
SOURCE_HALF_MM = 1.5     # a part's heat enters the board over this half-size around its centre

# CISPR 32 class B radiated limits at 3 m, quasi-peak (dBuV/m)
CISPR32_B_3M = [(30e6, 230e6, 40.0), (230e6, 1000e6, 47.0)]
EDGE_S = 5e-9            # assumed switch-node edge (rise/fall) time of an integrated buck
DISTANCE_M = 3.0


def copper_kt(layers: int, cover: dict[str, float]) -> float:
    """In-plane thermal conductance of the board per square (W/K)."""
    names = ["F.Cu"] + [f"In{i}.Cu" for i in range(1, layers - 1)] + ["B.Cu"]
    kt = K_FR4 * BOARD_MM * 1e-3
    for i, n in enumerate(names):
        t = (CU_OUTER_UM if i in (0, layers - 1) else CU_INNER_UM) * 1e-6
        kt += K_CU * t * max(0.0, min(1.0, cover.get(n, 0.3)))
    return kt


def solve_heat(w_mm: float, h_mm: float, kt: float, sources: list[tuple[float, float, float]],
               cell_mm: float = CELL_MM, h_film: float = H_FILM, tol: float = 1e-5, iters: int = 20000):
    """Temperature rise (K) on a grid over the board: div(kt grad T) - 2 h T + q = 0, adiabatic
    edges. sources: (x mm, y mm, watts), each spread over a square of SOURCE_HALF_MM."""
    nx, ny = max(3, int(round(w_mm / cell_mm))), max(3, int(round(h_mm / cell_mm)))
    a = cell_mm * 1e-3
    q = np.zeros((ny, nx))
    for x, y, p in sources:
        r = max(1, int(round(SOURCE_HALF_MM / cell_mm)))
        i, j = int(x / cell_mm), int(y / cell_mm)
        i0, i1 = max(0, i - r), min(nx, i + r + 1)
        j0, j1 = max(0, j - r), min(ny, j + r + 1)
        q[j0:j1, i0:i1] += p / ((i1 - i0) * (j1 - j0))
    g = 2 * h_film * a * a              # film conductance of one cell, both faces
    T = np.zeros((ny, nx))
    jj, ii = np.indices((ny, nx))
    red = (ii + jj) % 2 == 0
    omega = 1.9
    for _ in range(iters):
        delta = 0.0
        for mask in (red, ~red):
            P = np.pad(T, 1, mode="edge")      # mirrored edge: no heat through the board edge
            nb = P[1:-1, :-2] + P[1:-1, 2:] + P[:-2, 1:-1] + P[2:, 1:-1]
            new = (kt * nb + q) / (4 * kt + g)
            d = omega * (new - T) * mask
            T += d
            delta = max(delta, float(np.abs(d).max()))
        if delta < tol:
            break
    return T


def thermal_map(plan: dict, sim: dict, sources: dict[str, float], ambient: float, png=None) -> dict:
    """Board temperatures from the placed and routed board (sim: part centres, copper cover)."""
    b = plan["board"]
    w, h, layers = float(b["width"]), float(b["height"]), int(b["layers"])
    kt = copper_kt(layers, sim.get("cover", {}))
    parts = sim.get("parts", {})
    src = [(parts[r][0], parts[r][1], p) for r, p in sources.items() if r in parts and p > 0]
    if not src:
        return {}
    T = solve_heat(w, h, kt, src)
    j, i = (int(v) for v in np.unravel_index(int(T.argmax()), T.shape))
    out = {"ambient_c": ambient, "max_c": round(ambient + float(T.max()), 1),
           "hotspot": [round((i + 0.5) * CELL_MM, 1), round((j + 0.5) * CELL_MM, 1)],
           "kt_w_per_k": round(kt, 4), "total_w": round(sum(p for *_xy, p in src), 3), "parts": {}}
    for r, p in sources.items():
        if r in parts:
            x, y = parts[r]
            tc = ambient + float(T[min(T.shape[0] - 1, int(y / CELL_MM)), min(T.shape[1] - 1, int(x / CELL_MM))])
            out["parts"][r] = {"watts": round(p, 3), "board_c": round(tc, 1)}
    out["verdict"] = "error" if out["max_c"] > ERROR_C else "warning" if out["max_c"] > WARN_C else "ok"
    if png is not None:
        try:
            import matplotlib
            matplotlib.use("Agg")
            import matplotlib.pyplot as plt
            fig, ax = plt.subplots(figsize=(6, 6 * h / w))
            im = ax.imshow(ambient + T, extent=(0, w, h, 0), cmap="inferno", origin="upper")
            for r, (x, y) in parts.items():
                if r in sources:
                    ax.annotate(r, (x, y), color="cyan", fontsize=7, ha="center")
            fig.colorbar(im, ax=ax, label="board temperature (C)")
            ax.set_title(f"Board temperature, {ambient:g} C ambient, still air")
            ax.set_xlabel("mm")
            fig.savefig(png, dpi=110, bbox_inches="tight")
            plt.close(fig)
            out["png"] = str(png)
        except Exception:                # the map is a picture; the numbers stand without it
            pass
    return out


def _sinc(x: float) -> float:
    return 1.0 if abs(x) < 1e-12 else math.sin(math.pi * x) / (math.pi * x)


def loop_field_dbuv(f: float, area_m2: float, i_a: float, r_m: float = DISTANCE_M) -> float:
    """Ott's differential-mode loop field (ground reflection included), in dBuV/m."""
    e = 2.63e-14 * f * f * area_m2 * i_a / r_m
    return 20 * math.log10(max(e, 1e-30) * 1e6)


def cispr_limit(f: float) -> float | None:
    return next((lim for lo, hi, lim in CISPR32_B_3M if lo <= f <= hi), None)


def buck_emission(fsw: float, i_out: float, duty: float, area_m2: float, edge_s: float = EDGE_S) -> dict:
    """Worst harmonic of a buck's input-loop current against CISPR 32 class B."""
    worst = None
    n0 = max(1, int(math.ceil(30e6 / fsw)))
    n1 = int(1000e6 / fsw)
    step = max(1, (n1 - n0) // 4000)
    for n in range(n0, n1 + 1, step):
        f = n * fsw
        i_n = 2 * i_out * duty * abs(_sinc(n * duty)) * abs(_sinc(n * edge_s * fsw))
        e = loop_field_dbuv(f, area_m2, i_n)
        margin = cispr_limit(f) - e
        if worst is None or margin < worst["margin_db"]:
            worst = {"f_mhz": round(f / 1e6, 1), "field_dbuv": round(e, 1), "limit_dbuv": cispr_limit(f),
                     "margin_db": round(margin, 1)}
    return worst or {}


def emc_estimate(plan: dict, sim: dict, loops: list[dict]) -> list[dict]:
    """One entry per switching regulator hot loop found on the board."""
    h_mm = float(plan.get("return_height_mm", BOARD_MM))
    by_ic = {lp["ic"]: lp for lp in sim.get("loops", [])}
    out = []
    for lp in loops:
        got = by_ic.get(lp["ic"])
        if not got:
            continue
        area = got["length_mm"] * h_mm * 1e-6
        res = buck_emission(lp["fsw"], lp["i_out"], lp["duty"], area)
        res.update(ic=lp["ic"], loop_mm=round(got["length_mm"], 1), area_mm2=round(area * 1e6, 2),
                   fsw_mhz=round(lp["fsw"] / 1e6, 2), i_a=lp["i_out"])
        res["verdict"] = "ok" if res["margin_db"] >= 6 else "warning" if res["margin_db"] >= 0 else "error"
        out.append(res)
    return out
