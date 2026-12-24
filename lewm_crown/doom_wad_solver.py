"""General Classic Doom WAD Geometry Parser & Multi-Level Speedrun Pathfinder.

Reads standard Doom IWAD/PWAD lumps (`THINGS`, `VERTEXES`, `LINEDEFS`, `SIDEDEFS`,
`SECTORS`) directly in pure Python with zero external WAD libraries, constructs the
exact walkable sector-and-mechanism graph (doors, keyed doors + keycards, tagged
switches/lifts, teleporters, and EXIT linedefs), and extracts clean 2D navigation
waypoints for offline exploratory data collection across entire Doom episodes
(e.g., 1993 Shareware `DOOM1.WAD` E1M1-E1M8, `freedoom1.wad` E1M1-E1M8, or
`freedoom2.wad` MAP01-MAP32).

Note: WAD geometry is used STRICTLY inside the offline data-collection script and
live HUD visualization -- NEVER passed to Sphere-WM's encoder, predictor, actor, or
System-2 planner at inference (which observe pure 64x64 RGB pixels only).
"""

from __future__ import annotations

import heapq
import math
import pathlib
import struct
from dataclasses import dataclass
from typing import Any

# Classic Doom Thing IDs for keys & teleport destinations
KEY_THINGS: dict[int, str] = {
    5: "blue",    # Blue keycard
    40: "blue",   # Blue skull key
    6: "yellow",  # Yellow keycard
    39: "yellow", # Yellow skull key
    13: "red",    # Red keycard
    38: "red",    # Red skull key
}
KEY_BIT: dict[str, int] = {"blue": 1, "yellow": 2, "red": 4}

# Linedef specials
NORMAL_DOOR_SPECS = {1, 31, 117, 118}
KEY_DOOR_SPECS: dict[int, str] = {
    26: "blue", 32: "blue", 99: "blue", 133: "blue",
    27: "yellow", 34: "yellow", 136: "yellow", 137: "yellow",
    28: "red", 33: "red", 134: "red", 135: "red",
}
EXIT_SWITCH_SPECS = {11, 51}
EXIT_WALK_SPECS = {52, 124}
TELEPORT_SPECS = {39, 97, 125, 126}

# Switch/walkover specials that open/lower/raise tagged doors, lifts, floors, or stairs
SWITCH_USE_SPECS = {
    7, 9, 14, 15, 18, 20, 21, 23, 24, 29, 41, 42, 43, 45, 46, 47, 49, 50,
    55, 60, 61, 62, 63, 64, 65, 66, 67, 68, 69, 70, 71, 99, 101, 102, 103,
    111, 112, 113, 114, 115, 116, 122, 123, 127, 131, 132, 133, 134, 135,
    136, 137, 138, 139, 140,
}
WALK_TRIGGER_SPECS = {
    2, 3, 4, 5, 6, 8, 10, 12, 13, 16, 17, 19, 22, 25, 30, 35, 36, 37, 38,
    40, 44, 53, 54, 56, 57, 58, 59, 72, 73, 74, 75, 76, 77, 79, 80, 81, 82,
    83, 84, 86, 87, 88, 89, 90, 91, 92, 93, 94, 95, 96, 98, 100, 104, 105,
    106, 107, 108, 109, 110, 119, 120, 121, 128, 129, 130, 141,
}


@dataclass
class Waypoint:
    x: float
    y: float
    use_action: bool = False
    kind: str = "nav"  # "nav", "door", "key", "switch", "exit_switch", "exit_walk"
    phase: int = 0


@dataclass
class LevelPlan:
    wad_path: pathlib.Path
    map_name: str
    start_xy: tuple[float, float]
    start_ang: float
    exit_xy: tuple[float, float]
    waypoints: list[Waypoint]
    n_phases: int
    keys_needed: list[str]


def list_wad_maps(wad_path: pathlib.Path) -> list[str]:
    """List classic map markers (`E1M1`.., `MAP01`..) present in a Doom WAD."""
    data = wad_path.read_bytes()
    _, nl, dofs = struct.unpack("<4sii", data[:12])
    out: list[str] = []
    for i in range(nl):
        _, _, rn = struct.unpack("<ii8s", data[dofs + i * 16 : dofs + (i + 1) * 16])
        nm = rn.rstrip(b"\x00").decode("ascii", errors="ignore")
        if (len(nm) == 4 and nm[0] == "E" and nm[2] == "M" and nm[1].isdigit() and nm[3].isdigit()) or (
            len(nm) == 5 and nm.startswith("MAP") and nm[3:].isdigit()
        ):
            out.append(nm)
    return out


def _read_map_lumps(wad_path: pathlib.Path, map_name: str) -> dict[str, bytes]:
    data = wad_path.read_bytes()
    _, nl, dofs = struct.unpack("<4sii", data[:12])
    in_map = False
    lumps: dict[str, bytes] = {}
    want = {"THINGS", "LINEDEFS", "SIDEDEFS", "VERTEXES", "SECTORS"}
    for i in range(nl):
        o, s, rn = struct.unpack("<ii8s", data[dofs + i * 16 : dofs + (i + 1) * 16])
        nm = rn.rstrip(b"\x00").decode("ascii", errors="ignore")
        if nm == map_name:
            in_map = True
            continue
        if in_map:
            if nm in want:
                lumps[nm] = data[o : o + s]
            elif nm not in {"SEGS", "SSECTORS", "NODES", "REJECT", "BLOCKMAP"}:
                break
    return lumps


def _point_in_sector_bbox_dist(
    px: float,
    py: float,
    sec_lines: dict[int, list[tuple[float, float, float, float]]],
) -> int:
    """Estimate containing sector using ray-casting point-in-polygon over sector lines,
    falling back to nearest linedef distance."""
    best_inside = None
    best_inside_area = 1e18
    for s_idx, lines in sec_lines.items():
        if not lines:
            continue
        xs = [seg[0] for seg in lines] + [seg[2] for seg in lines]
        ys = [seg[1] for seg in lines] + [seg[3] for seg in lines]
        if px < min(xs) or px > max(xs) or py < min(ys) or py > max(ys):
            continue
        inside = False
        for x1, y1, x2, y2 in lines:
            if (y1 > py) != (y2 > py):
                x_int = x1 + (py - y1) * (x2 - x1) / (y2 - y1 + 1e-12)
                if px < x_int:
                    inside = not inside
        if inside:
            area = (max(xs) - min(xs)) * (max(ys) - min(ys))
            if area < best_inside_area:
                best_inside_area = area
                best_inside = s_idx
    if best_inside is not None:
        return best_inside

    # Nearest segment fallback
    best_s, best_d = 0, 1e18
    for s_idx, lines in sec_lines.items():
        for x1, y1, x2, y2 in lines:
            dx, dy = x2 - x1, y2 - y1
            l2 = dx * dx + dy * dy + 1e-9
            t = max(0.0, min(1.0, ((px - x1) * dx + (py - y1) * dy) / l2))
            d = math.hypot(px - (x1 + t * dx), py - (y1 + t * dy))
            if d < best_d:
                best_d = d
                best_s = s_idx
    return best_s


def solve_wad_level(wad_path: pathlib.Path, map_name: str, max_states: int = 150000) -> LevelPlan | None:
    """Compute a valid multi-stage waypoint plan (Spawn -> Keys/Switches -> Exit)
    directly from classic Doom / Boom WAD geometry."""
    lumps = _read_map_lumps(wad_path, map_name)
    if "LINEDEFS" not in lumps or "SECTORS" not in lumps:
        return None

    verts = [struct.unpack("<hh", lumps["VERTEXES"][i : i + 4]) for i in range(0, len(lumps["VERTEXES"]), 4)]
    secs = [struct.unpack("<hh8s8shhh", lumps["SECTORS"][i : i + 26]) for i in range(0, len(lumps["SECTORS"]), 26)]
    sides = [struct.unpack("<hh8s8s8sh", lumps["SIDEDEFS"][i : i + 30]) for i in range(0, len(lumps["SIDEDEFS"]), 30)]
    n_secs = len(secs)

    sec_lines: dict[int, list[tuple[float, float, float, float]]] = {i: [] for i in range(n_secs)}
    sec_tag = {i: secs[i][6] for i in range(n_secs)}

    # Sector geometry + linedef actions
    # adj[u] holds (v, cost, kind, req_key_bit, req_tag, mx, my, use_req)
    adj: dict[int, list[tuple[int, float, str, int, int, float, float, bool]]] = {i: [] for i in range(n_secs)}
    exits: dict[int, tuple[float, float, bool]] = {}  # sec -> (mx, my, is_switch)
    switches_in_sec: dict[int, list[tuple[int, float, float, bool]]] = {i: [] for i in range(n_secs)}
    teleports_from_sec: dict[int, list[tuple[int, float, float]]] = {i: [] for i in range(n_secs)}

    for i in range(0, len(lumps["LINEDEFS"]), 14):
        v1, v2, flags, spec, tag, s1, s2 = struct.unpack("<hhhhhhh", lumps["LINEDEFS"][i : i + 14])
        spec_u = spec & 0xFFFF
        x1, y1 = float(verts[v1][0]), float(verts[v1][1])
        x2, y2 = float(verts[v2][0]), float(verts[v2][1])
        mx, my = 0.5 * (x1 + x2), 0.5 * (y1 + y2)

        if s1 >= 0:
            sec1 = sides[s1][5]
            sec_lines[sec1].append((x1, y1, x2, y2))
        else:
            sec1 = -1
        if s2 >= 0:
            sec2 = sides[s2][5]
            sec_lines[sec2].append((x1, y1, x2, y2))
        else:
            sec2 = -1

        # Exit linedefs
        if spec_u in EXIT_SWITCH_SPECS and sec1 >= 0:
            exits[sec1] = (mx, my, True)
        elif spec_u in EXIT_WALK_SPECS and sec1 >= 0:
            exits[sec1] = (mx, my, False)

        # Switches / walkover triggers activating a tag (including Boom generalized specials >= 142)
        if tag != 0 and sec1 >= 0:
            if spec_u in SWITCH_USE_SPECS:
                switches_in_sec[sec1].append((tag, mx, my, True))
            elif spec_u in WALK_TRIGGER_SPECS:
                switches_in_sec[sec1].append((tag, mx, my, False))
            elif spec_u in TELEPORT_SPECS or spec_u in {207, 208, 209, 210, 243, 244, 262, 263, 264, 265, 268, 269}:
                teleports_from_sec[sec1].append((tag, mx, my))
            elif spec_u >= 142:
                # Boom generalized trigger: low 3 bits encode W1/WR/S1/SR/G1/GR/D1/DR
                trig_type = spec_u & 7
                is_use = trig_type in (2, 3, 6, 7)
                switches_in_sec[sec1].append((tag, mx, my, is_use))

        # 2-sided traversable portals
        if sec1 >= 0 and sec2 >= 0 and sec1 != sec2:
            if flags & 1:
                continue
            f1, c1 = secs[sec1][0], secs[sec1][1]
            f2, c2 = secs[sec2][0], secs[sec2][1]
            t1, t2 = sec_tag[sec1], sec_tag[sec2]

            for a, b, fa, ca, fb, cb, ta, tb in (
                (sec1, sec2, f1, c1, f2, c2, t1, t2),
                (sec2, sec1, f2, c2, f1, c1, t2, t1),
            ):
                if spec_u in KEY_DOOR_SPECS:
                    kbit = KEY_BIT[KEY_DOOR_SPECS[spec_u]]
                    adj[a].append((b, 80.0, "door", kbit, 0, mx, my, True))
                elif spec_u in NORMAL_DOOR_SPECS or (spec_u >= 0x3C00 and (spec_u & 7) in (6, 7)):
                    adj[a].append((b, 60.0, "door", 0, 0, mx, my, True))
                elif (fb - fa <= 24) and (min(ca, cb) - max(fa, fb) >= 56):
                    adj[a].append((b, 40.0, "nav", 0, 0, mx, my, False))
                elif tb != 0 or ta != 0:
                    req_t = tb if tb != 0 else ta
                    adj[a].append((b, 400.0, "nav", 0, req_t, mx, my, False))

    # Parse things: player start, keys, teleport destinations
    start_xy: tuple[float, float] | None = None
    start_ang = 0.0
    keys_in_sec: dict[int, list[tuple[str, float, float]]] = {i: [] for i in range(n_secs)}
    tp_dest_by_tag: dict[int, tuple[int, float, float]] = {}

    for i in range(0, len(lumps["THINGS"]), 10):
        tx, ty, ang, tt, fl = struct.unpack("<hhhhh", lumps["THINGS"][i : i + 10])
        if tt == 1:
            start_xy = (float(tx), float(ty))
            start_ang = float(ang)
        elif tt in KEY_THINGS:
            s_k = _point_in_sector_bbox_dist(float(tx), float(ty), sec_lines)
            keys_in_sec[s_k].append((KEY_THINGS[tt], float(tx), float(ty)))
        elif tt == 14:  # Teleport destination
            s_tp = _point_in_sector_bbox_dist(float(tx), float(ty), sec_lines)
            if sec_tag[s_tp] != 0:
                tp_dest_by_tag[sec_tag[s_tp]] = (s_tp, float(tx), float(ty))

    if start_xy is None or not exits:
        return None

    # Add teleporter edges
    for s_from, tps in teleports_from_sec.items():
        for tag, mx, my in tps:
            if tag in tp_dest_by_tag:
                s_to, _, _ = tp_dest_by_tag[tag]
                adj[s_from].append((s_to, 100.0, "nav", 0, 0, mx, my, False))

    start_sec = _point_in_sector_bbox_dist(start_xy[0], start_xy[1], sec_lines)

    # Identify only tags that actually gate some blocked edge (keeps search space tiny!)
    gating_tags = {e[4] for edges in adj.values() for e in edges if e[4] != 0}
    tag_list = sorted(gating_tags)
    tag_to_bit = {t: (1 << idx) for idx, t in enumerate(tag_list)}

    # Dijkstra over (sector, keys_mask, tags_mask)
    init_state = (start_sec, 0, 0)
    pq: list[tuple[float, tuple[int, int, int]]] = [(0.0, init_state)]
    dist: dict[tuple[int, int, int], float] = {init_state: 0.0}
    parent: dict[tuple[int, int, int], tuple[tuple[int, int, int] | None, Waypoint | None]] = {
        init_state: (None, None)
    }

    goal_state: tuple[int, int, int] | None = None
    explored = 0

    while pq and explored < max_states:
        cost, st = heapq.heappop(pq)
        if cost > dist.get(st, 1e18):
            continue
        explored += 1
        sec, kmask, tmask = st

        if sec in exits:
            goal_state = st
            break

        # 1. Pick up any key in current sector
        for kname, kx, ky in keys_in_sec[sec]:
            kb = KEY_BIT[kname]
            if not (kmask & kb):
                nst = (sec, kmask | kb, tmask)
                nc = cost + 25.0
                if nc < dist.get(nst, 1e18):
                    dist[nst] = nc
                    parent[nst] = (st, Waypoint(kx, ky, use_action=False, kind="key"))
                    heapq.heappush(pq, (nc, nst))

        # 2. Trigger any gating switch in current sector
        for tag, sx, sy, is_use in switches_in_sec[sec]:
            if tag in tag_to_bit:
                tb = tag_to_bit[tag]
                if not (tmask & tb):
                    nst = (sec, kmask, tmask | tb)
                    nc = cost + 35.0
                    if nc < dist.get(nst, 1e18):
                        dist[nst] = nc
                        parent[nst] = (st, Waypoint(sx, sy, use_action=is_use, kind="switch"))
                        heapq.heappush(pq, (nc, nst))

        # 3. Traverse outgoing sector portals
        for nxt_sec, ecost, kind, req_k, req_tag, mx, my, use_req in adj[sec]:
            if req_k and not (kmask & req_k):
                continue
            if req_tag and not (tmask & tag_to_bit.get(req_tag, 0)):
                continue
            nst = (nxt_sec, kmask, tmask)
            nc = cost + ecost
            if nc < dist.get(nst, 1e18):
                dist[nst] = nc
                parent[nst] = (st, Waypoint(mx, my, use_action=use_req, kind=kind))
                heapq.heappush(pq, (nc, nst))

    if goal_state is None:
        return None

    # Reconstruct waypoint sequence + assign monotonic phase indices across key/switch subgoals
    # Track unlocked tags per phase so closed tagged doors stay solid in 2D A* until opened.
    raw_wps: list[Waypoint] = []
    raw_tmasks: list[int] = []
    cur: tuple[int, int, int] | None = goal_state
    while cur is not None:
        prev_st, wp = parent[cur]
        if wp is not None:
            raw_wps.append(wp)
            raw_tmasks.append(cur[2])
        cur = prev_st
    raw_wps.reverse()
    raw_tmasks.reverse()

    ex, ey, is_sw = exits[goal_state[0]]
    raw_wps.append(Waypoint(ex, ey, use_action=is_sw, kind="exit_switch" if is_sw else "exit_walk"))
    raw_tmasks.append(goal_state[2])

    # Pre-parse static walls vs. tag-gated barriers for 20-unit 2D wall-padded A*
    static_walls: list[tuple[float, float, float, float]] = []
    tagged_walls: list[tuple[int, float, float, float, float]] = []
    for i in range(0, len(lumps["LINEDEFS"]), 14):
        v1, v2, flags, spec, _tag, s1, s2 = struct.unpack("<hhhhhhh", lumps["LINEDEFS"][i : i + 14])
        x1, y1 = float(verts[v1][0]), float(verts[v1][1])
        x2, y2 = float(verts[v2][0]), float(verts[v2][1])
        spec_u = spec & 0xFFFF
        is_wall = (s2 < 0) or bool(flags & 1)
        if not is_wall and s1 >= 0 and s2 >= 0 and spec_u == 0:
            sec1, sec2 = sides[s1][5], sides[s2][5]
            f1, c1, t1 = secs[sec1][0], secs[sec1][1], secs[sec1][6]
            f2, c2, t2 = secs[sec2][0], secs[sec2][1], secs[sec2][6]
            if abs(f1 - f2) > 24 or min(c1, c2) - max(f1, f2) < 56:
                if t1 == 0 and t2 == 0:
                    is_wall = True
                else:
                    req_t = t2 if t2 != 0 else t1
                    tagged_walls.append((req_t, x1, y1, x2, y2))
        if is_wall:
            static_walls.append((x1, y1, x2, y2))

    cell, pad = 20.0, 18.0

    def _rasterize_walls(wall_segs: list[tuple[float, float, float, float]]) -> set[tuple[int, int]]:
        blk: set[tuple[int, int]] = set()
        for x1, y1, x2, y2 in wall_segs:
            gx0 = int(math.floor((min(x1, x2) - pad) / cell))
            gx1 = int(math.ceil((max(x1, x2) + pad) / cell))
            gy0 = int(math.floor((min(y1, y2) - pad) / cell))
            gy1 = int(math.ceil((max(y1, y2) + pad) / cell))
            dx, dy = x2 - x1, y2 - y1
            l2 = dx * dx + dy * dy + 1e-9
            for gx in range(gx0, gx1 + 1):
                cx = (gx + 0.5) * cell
                for gy in range(gy0, gy1 + 1):
                    cy = (gy + 0.5) * cell
                    t = max(0.0, min(1.0, ((cx - x1) * dx + (cy - y1) * dy) / l2))
                    if math.hypot(cx - (x1 + t * dx), cy - (y1 + t * dy)) < pad:
                        blk.add((gx, gy))
        return blk

    static_blocked = _rasterize_walls(static_walls)
    blocked_cache: dict[int, set[tuple[int, int]]] = {}

    def _get_blocked(tmask: int) -> set[tuple[int, int]]:
        if tmask in blocked_cache:
            return blocked_cache[tmask]
        extra = [
            (x1, y1, x2, y2)
            for req_t, x1, y1, x2, y2 in tagged_walls
            if not (tmask & tag_to_bit.get(req_t, 0))
        ]
        blk = static_blocked | _rasterize_walls(extra) if extra else static_blocked
        blocked_cache[tmask] = blk
        return blk

    def _astar_2d(
        p0: tuple[float, float], p1: tuple[float, float], blocked: set[tuple[int, int]]
    ) -> list[tuple[float, float]]:
        s = (int(math.floor(p0[0] / cell)), int(math.floor(p0[1] / cell)))
        t = (int(math.floor(p1[0] / cell)), int(math.floor(p1[1] / cell)))
        # Snap start/target to nearest unblocked neighbor if an anchor lies right on a door/switch linedef
        if s in blocked:
            for rad in (1, 2):
                cand = [
                    (s[0] + dx, s[1] + dy)
                    for dx in range(-rad, rad + 1)
                    for dy in range(-rad, rad + 1)
                    if (s[0] + dx, s[1] + dy) not in blocked
                ]
                if cand:
                    s = min(cand, key=lambda c: math.hypot(c[0] - t[0], c[1] - t[1]))
                    break
        pq_2d: list[tuple[float, float, tuple[int, int]]] = [(0.0, 0.0, s)]
        best_g: dict[tuple[int, int], float] = {s: 0.0}
        par_2d: dict[tuple[int, int], tuple[int, int] | None] = {s: None}
        nbrs = (
            (-1, 0, 1.0), (1, 0, 1.0), (0, -1, 1.0), (0, 1, 1.0),
            (-1, -1, 1.414), (1, -1, 1.414), (-1, 1, 1.414), (1, 1, 1.414),
        )
        exp = 0
        while pq_2d and exp < 60000:
            _, g_c, u = heapq.heappop(pq_2d)
            if u == t:
                pts: list[tuple[float, float]] = []
                cur_u: tuple[int, int] | None = u
                while cur_u is not None:
                    pts.append(((cur_u[0] + 0.5) * cell, (cur_u[1] + 0.5) * cell))
                    cur_u = par_2d[cur_u]
                pts.reverse()
                return pts
            if g_c > best_g.get(u, 1e18):
                continue
            exp += 1
            for ox, oy, dc in nbrs:
                v = (u[0] + ox, u[1] + oy)
                if v != t and v in blocked:
                    continue
                # Disallow diagonal corner-cutting across 45-degree Doom walls!
                if ox != 0 and oy != 0:
                    if (u[0] + ox, u[1]) in blocked or (u[0], u[1] + oy) in blocked:
                        continue
                wpen = 0.6 if any((v[0] + ax, v[1] + ay) in blocked for ax, ay in ((-1, 0), (1, 0), (0, -1), (0, 1))) else 0.0
                ng = g_c + dc + wpen
                if ng < best_g.get(v, 1e18):
                    best_g[v] = ng
                    par_2d[v] = u
                    heapq.heappush(pq_2d, (ng + math.hypot(t[0] - v[0], t[1] - v[1]), ng, v))
        return [p0, p1]

    anchors = [(w, tm) for w, tm in zip(raw_wps, raw_tmasks) if w.kind != "nav"]
    if not anchors or not anchors[-1][0].kind.startswith("exit"):
        anchors.append((raw_wps[-1], raw_tmasks[-1]))

    cleaned: list[Waypoint] = []
    cur_pt = start_xy
    phase = 0
    for aw, tm in anchors:
        blk = _get_blocked(tm)
        seg = _astar_2d(cur_pt, (aw.x, aw.y), blk)
        for px, py in seg[1:-1:3]:
            cleaned.append(Waypoint(px, py, use_action=False, kind="nav", phase=phase))
        cleaned.append(Waypoint(aw.x, aw.y, use_action=aw.use_action, kind=aw.kind, phase=phase))
        if aw.kind in ("key", "switch"):
            phase += 1
        cur_pt = (aw.x, aw.y)

    keys_used = [k for k, bit in KEY_BIT.items() if goal_state[1] & bit]
    return LevelPlan(
        wad_path=wad_path,
        map_name=map_name,
        start_xy=start_xy,
        start_ang=start_ang,
        exit_xy=(ex, ey),
        waypoints=cleaned,
        n_phases=phase + 1,
        keys_needed=keys_used,
    )


def verify_plan_in_vizdoom(plan: LevelPlan, max_steps: int = 450, frame_skip: int = 4) -> tuple[bool, int, float]:
    """Verify a WAD LevelPlan executes cleanly inside the real ViZDoom C++ engine."""
    import vizdoom as vzd

    def _tap(game: Any, act: list[int]) -> None:
        if act[3]:
            game.make_action(act, 1)
            if not game.is_episode_finished() and frame_skip > 1:
                game.make_action([act[0], act[1], act[2], 0], frame_skip - 1)
        else:
            game.make_action(act, frame_skip)

    g = vzd.DoomGame()
    g.set_doom_game_path(str(plan.wad_path))
    g.set_doom_map(plan.map_name)
    g.add_game_args("-nomonsters")
    g.set_window_visible(False)
    g.set_screen_resolution(vzd.ScreenResolution.RES_320X240)
    g.set_screen_format(vzd.ScreenFormat.RGB24)
    g.set_available_buttons(
        [vzd.Button.MOVE_FORWARD, vzd.Button.TURN_LEFT, vzd.Button.TURN_RIGHT, vzd.Button.USE]
    )
    g.set_available_game_variables(
        [vzd.GameVariable.POSITION_X, vzd.GameVariable.POSITION_Y, vzd.GameVariable.ANGLE]
    )
    g.set_episode_timeout(max_steps * frame_skip + 100)
    g.init()
    g.new_episode()

    wp_i = 0
    stuck = 0
    last_xy = (0.0, 0.0)
    used_wps: set[int] = set()
    for step in range(max_steps):
        if g.is_episode_finished():
            alive = not g.is_player_dead()
            g.close()
            return alive, step, 0.0 if alive else 9999.0
        st = g.get_state()
        x, y, ang = float(st.game_variables[0]), float(st.game_variables[1]), float(st.game_variables[2])
        if step > 0 and math.hypot(x - last_xy[0], y - last_xy[1]) < 3.0:
            stuck += 1
        else:
            stuck = 0
        last_xy = (x, y)

        wp = plan.waypoints[min(wp_i, len(plan.waypoints) - 1)]
        d = math.hypot(wp.x - x, wp.y - y)
        thresh = 24.0 if wp.kind == "key" else (48.0 if wp.kind == "nav" else 42.0)
        if d < thresh and wp_i < len(plan.waypoints) - 1:
            if wp.use_action and wp_i not in used_wps:
                _tap(g, [1, 0, 0, 1])
                used_wps.add(wp_i)
            wp_i += 1
            wp = plan.waypoints[wp_i]
            d = math.hypot(wp.x - x, wp.y - y)

        target_ang = math.degrees(math.atan2(wp.y - y, wp.x - x)) % 360.0
        diff = ((target_ang - ang + 180.0) % 360.0) - 180.0
        want_use_door = wp.use_action and wp.kind == "door" and wp_i not in used_wps and d < 92.0 and abs(diff) < 50.0
        want_use_sw = wp.use_action and wp.kind in ("switch", "exit_switch") and d < 92.0 and abs(diff) < 50.0
        if stuck >= 6:
            # Gentle wall-unstuck turn + periodic USE tap if a door closed
            tap_u = 1 if stuck % 6 == 0 else 0
            act = [1, 1, 0, tap_u] if (step // 5) % 2 == 0 else [1, 0, 1, tap_u]
        elif want_use_door or want_use_sw:
            if want_use_door:
                used_wps.add(wp_i)
            if diff > 18.0:
                act = [1, 1, 0, 1]
            elif diff < -18.0:
                act = [1, 0, 1, 1]
            else:
                act = [1, 0, 0, 1]
        elif diff > 14.0:
            act = [1, 1, 0, 0] if abs(diff) < 38.0 else [0, 1, 0, 0]
        elif diff < -14.0:
            act = [1, 0, 1, 0] if abs(diff) < 38.0 else [0, 0, 1, 0]
        else:
            act = [1, 0, 0, 0]
        _tap(g, act)

    done = bool(g.is_episode_finished()) and not bool(g.is_player_dead())
    st_end = g.get_state()
    rem = 0.0 if done or st_end is None else math.hypot(
        float(st_end.game_variables[0]) - plan.exit_xy[0],
        float(st_end.game_variables[1]) - plan.exit_xy[1],
    )
    g.close()
    return done or rem < 80.0, max_steps, round(rem, 1)
