import os

# Strategy, per maze:
#  1. A monotone depth-first search that only steps toward E.  Any
#     path it finds has Manhattan length, hence is optimal, and on
#     open / pillar / room / light-wall grids it finds one after
#     visiting little more than the path itself.
#  2. Otherwise, on fairly open large grids, a capped A* search
#     (Manhattan heuristic, bucket queue by f).  The cap bounds the
#     waste on mazes where A* would wander (no path, long detours);
#     those fall through to the exact searches below.
#  3. Exact bidirectional BFS, expanding the smaller frontier.
#     Two engines: whole-grid bitsets (Python big ints) for large
#     fairly-open squarish grids, and a per-cell search over a
#     padded byte grid for corridor mazes, where a bitset level
#     still scans the whole grid but a cell frontier is tiny.
#
# In the per-cell search, A-side cells carry byte 1 or 2 by depth
# parity and B-side cells 3 or 4 by depth parity.  Parity recovers
# the exact meeting distance: a cell already reached by the other
# side, met while expanding this side, sits at the other side's
# frontier depth or one less (any earlier cell would have produced
# a meeting when it was expanded, since every generated cell is
# checked against the other side on generation).  The bitset search
# uses the same bound, distinguishing the two cases by whether the
# meeting cell is in the other side's current frontier.

# '.' -> 0 (open), '#' and newline -> 255 (blocked); S/E kept.
_TO_ZERO = bytes(0 if c == 46 else 255 if c in (35, 10) else c
                 for c in range(256))
# Open cells -> '1', everything else -> '0', so int(..., 2) packs
# the grid into a bitset, one bit per cell.
_TO_BITS = bytes(49 if c in (46, 83, 69) else 48 for c in range(256))


def monotone(grid, stride, start, goal, cap):
    """DFS using only steps that reduce the Manhattan distance.

    Returns (answer, seen): answer is the Manhattan distance if a
    monotone path exists, -2 if none does, None if the visit cap
    was hit first.  Stack entries pack (cell, rows_left, cols_left).
    """
    g = bytearray(grid)
    sr, sc = divmod(start, stride)
    gr, gc = divmod(goal, stride)
    rows_left = abs(gr - sr)
    cols_left = abs(gc - sc)
    step_r = stride if gr > sr else -stride
    step_c = 1 if gc > sc else -1
    g[start] = 5
    stack = [(start << 22) | (rows_left << 11) | cols_left]
    seen = 0
    while stack:
        e = stack.pop()
        seen += 1
        if seen > cap:
            return None, seen
        x = e >> 22
        if x == goal:
            return rows_left + cols_left, seen
        rl = (e >> 11) & 2047
        cl = e & 2047
        # Push the less-preferred axis first so the axis with more
        # distance left is explored first.
        if rl and cl:
            if rl >= cl:
                n = x + step_c
                c = g[n]
                if c == 46 or c == 69:
                    g[n] = 5
                    stack.append((n << 22) | (rl << 11) | (cl - 1))
                n = x + step_r
                c = g[n]
                if c == 46 or c == 69:
                    g[n] = 5
                    stack.append((n << 22) | ((rl - 1) << 11) | cl)
            else:
                n = x + step_r
                c = g[n]
                if c == 46 or c == 69:
                    g[n] = 5
                    stack.append((n << 22) | ((rl - 1) << 11) | cl)
                n = x + step_c
                c = g[n]
                if c == 46 or c == 69:
                    g[n] = 5
                    stack.append((n << 22) | (rl << 11) | (cl - 1))
        elif rl:
            n = x + step_r
            c = g[n]
            if c == 46 or c == 69:
                g[n] = 5
                stack.append((n << 22) | ((rl - 1) << 11) | cl)
        elif cl:
            n = x + step_c
            c = g[n]
            if c == 46 or c == 69:
                g[n] = 5
                stack.append((n << 22) | (rl << 11) | (cl - 1))
    return -2, seen


def astar(grid, stride, start, goal, cap):
    """A* with Manhattan heuristic; None if the expansion cap hits.

    Buckets keyed by f = g + h, LIFO inside a bucket so equal-f
    entries prefer the deepest cell; a small heap holds bucket keys.
    Entries pack (cell, row, col).
    """
    from heapq import heappop, heappush

    g = grid
    s = stride
    gr, gc = divmod(goal, s)
    sr, sc = divmod(start, s)
    dist = [-1] * len(g)
    dist[start] = 0
    f0 = abs(sr - gr) + abs(sc - gc)
    buckets = {f0: [(start << 22) | (sr << 11) | sc]}
    keys = [f0]
    seen = 0
    while keys:
        f = heappop(keys)
        lst = buckets.pop(f, None)
        if lst is None:
            continue
        while lst:
            e = lst.pop()
            x = e >> 22
            r = (e >> 11) & 2047
            c = e & 2047
            d = dist[x]
            if d + abs(r - gr) + abs(c - gc) != f:
                continue
            seen += 1
            if seen > cap:
                return None
            if x == goal:
                return d
            nd = d + 1
            n = x + 1
            if g[n] != 35 and g[n] != 10 and (dist[n] < 0 or nd < dist[n]):
                dist[n] = nd
                nf = nd + abs(r - gr) + abs(c + 1 - gc)
                if nf == f:
                    lst.append((n << 22) | (r << 11) | (c + 1))
                else:
                    b = buckets.get(nf)
                    if b is None:
                        buckets[nf] = [(n << 22) | (r << 11) | (c + 1)]
                        heappush(keys, nf)
                    else:
                        b.append((n << 22) | (r << 11) | (c + 1))
            n = x - 1
            if g[n] != 35 and g[n] != 10 and (dist[n] < 0 or nd < dist[n]):
                dist[n] = nd
                nf = nd + abs(r - gr) + abs(c - 1 - gc)
                if nf == f:
                    lst.append((n << 22) | (r << 11) | (c - 1))
                else:
                    b = buckets.get(nf)
                    if b is None:
                        buckets[nf] = [(n << 22) | (r << 11) | (c - 1)]
                        heappush(keys, nf)
                    else:
                        b.append((n << 22) | (r << 11) | (c - 1))
            n = x + s
            if g[n] != 35 and g[n] != 10 and (dist[n] < 0 or nd < dist[n]):
                dist[n] = nd
                nf = nd + abs(r + 1 - gr) + abs(c - gc)
                if nf == f:
                    lst.append((n << 22) | ((r + 1) << 11) | c)
                else:
                    b = buckets.get(nf)
                    if b is None:
                        buckets[nf] = [(n << 22) | ((r + 1) << 11) | c]
                        heappush(keys, nf)
                    else:
                        b.append((n << 22) | ((r + 1) << 11) | c)
            n = x - s
            if g[n] != 35 and g[n] != 10 and (dist[n] < 0 or nd < dist[n]):
                dist[n] = nd
                nf = nd + abs(r - 1 - gr) + abs(c - gc)
                if nf == f:
                    lst.append((n << 22) | ((r - 1) << 11) | c)
                else:
                    b = buckets.get(nf)
                    if b is None:
                        buckets[nf] = [(n << 22) | ((r - 1) << 11) | c]
                        heappush(keys, nf)
                    else:
                        b.append((n << 22) | ((r - 1) << 11) | c)
    return -1


def solve_cells(grid, stride, start, goal):
    """Bidirectional BFS over the padded byte grid (see header)."""
    g = bytearray(grid.translate(_TO_ZERO))
    s = stride
    g[start] = 1
    g[goal] = 3
    fa = [start]
    fb = [goal]
    da = 0
    db = 0
    while fa and fb:
        if len(fa) <= len(fb):
            code = 2 if da & 1 == 0 else 1
            nxt = []
            ap = nxt.append
            nd = da + 1
            for x in fa:
                n = x + 1
                c = g[n]
                if not c:
                    g[n] = code
                    ap(n)
                elif c == 3 or c == 4:
                    return nd + db if (c & 1) == (db & 1) ^ 1 else nd + db - 1
                n = x - 1
                c = g[n]
                if not c:
                    g[n] = code
                    ap(n)
                elif c == 3 or c == 4:
                    return nd + db if (c & 1) == (db & 1) ^ 1 else nd + db - 1
                n = x + s
                c = g[n]
                if not c:
                    g[n] = code
                    ap(n)
                elif c == 3 or c == 4:
                    return nd + db if (c & 1) == (db & 1) ^ 1 else nd + db - 1
                n = x - s
                c = g[n]
                if not c:
                    g[n] = code
                    ap(n)
                elif c == 3 or c == 4:
                    return nd + db if (c & 1) == (db & 1) ^ 1 else nd + db - 1
            fa = nxt
            da = nd
        else:
            code = 4 if db & 1 == 0 else 3
            nxt = []
            ap = nxt.append
            nd = db + 1
            for x in fb:
                n = x + 1
                c = g[n]
                if not c:
                    g[n] = code
                    ap(n)
                elif c == 1 or c == 2:
                    return nd + da if (c & 1) == (da & 1) ^ 1 else nd + da - 1
                n = x - 1
                c = g[n]
                if not c:
                    g[n] = code
                    ap(n)
                elif c == 1 or c == 2:
                    return nd + da if (c & 1) == (da & 1) ^ 1 else nd + da - 1
                n = x + s
                c = g[n]
                if not c:
                    g[n] = code
                    ap(n)
                elif c == 1 or c == 2:
                    return nd + da if (c & 1) == (da & 1) ^ 1 else nd + da - 1
                n = x - s
                c = g[n]
                if not c:
                    g[n] = code
                    ap(n)
                elif c == 1 or c == 2:
                    return nd + da if (c & 1) == (da & 1) ^ 1 else nd + da - 1
            fb = nxt
            db = nd
    return -1


def solve_bits(grid, stride, start, goal):
    """Bidirectional BFS with whole-grid bitsets (see header).

    Bit order runs opposite to cell index (int(..., 2) reads the
    first cell as the most significant bit), so right/down moves
    are right shifts.  Sides expand alternately.
    """
    total = len(grid)
    open_mask = int(grid.translate(_TO_BITS), 2)
    fa = 1 << (total - 1 - start)
    fb = 1 << (total - 1 - goal)
    va = fa
    vb = fb
    free_a = open_mask ^ va
    free_b = open_mask ^ vb
    da = 0
    db = 0
    s = stride
    while fa and fb:
        nxt = ((fa >> 1) | (fa << 1) | (fa >> s) | (fa << s)) & free_a
        da += 1
        hit = nxt & vb
        if hit:
            return da + db - 1 if hit & ~fb else da + db
        va |= nxt
        free_a ^= nxt
        fa = nxt
        if not fa:
            break
        nxt = ((fb >> 1) | (fb << 1) | (fb >> s) | (fb << s)) & free_b
        db += 1
        hit = nxt & va
        if hit:
            return db + da - 1 if hit & ~fa else db + da
        vb |= nxt
        free_b ^= nxt
        fb = nxt
    return -1


def solve_maze(maze):
    """maze: bytes of one maze, rows joined by LF, no trailing LF."""
    nl = maze.find(b"\n")
    cols = len(maze) if nl < 0 else nl
    stride = cols + 1
    rows = (len(maze) + 1) // stride
    # Pad with a wall row above and below; the newline ending each
    # row blocks horizontal wrap, the pad rows block vertical exit.
    grid = bytearray(b"#" * stride + maze + b"\n" + b"#" * stride)
    start = grid.find(83)  # 'S'
    goal = grid.find(69)  # 'E'
    cells = len(grid)
    if cells <= 3000:
        return solve_cells(grid, stride, start, goal)
    sr, sc = divmod(start, stride)
    gr, gc = divmod(goal, stride)
    manhattan = abs(gr - sr) + abs(gc - sc)
    if manhattan == 1:
        return 1
    # S or E shut in by walls: no search can find a path, and the
    # monotone search from the open side would wander first.
    for x in (start, goal):
        if (grid[x + 1] in (35, 10) and grid[x - 1] in (35, 10)
                and grid[x + stride] == 35 and grid[x - stride] == 35):
            return -1
    cap = 4000 + 8 * manhattan
    third = cells // 3
    if cap > third:
        cap = third
    answer, seen = monotone(grid, stride, start, goal, cap)
    if answer is not None and answer >= 0:
        return answer
    walls = grid.count(35)
    openish = walls * 100 < cells * 42
    if openish and cells > 30000 and seen < 2500:
        answer = astar(grid, stride, start, goal, 10000)
        if answer is not None:
            return answer
    # Bitsets only where the monotone search died young (a large
    # monotone region with no monotone path means a wall line, a
    # diagonal, or a serpentine: there the cell search wins) and
    # walls are light (dense random walls favour cells too).
    if (walls * 100 < cells * 32 and cells > 60000 and seen < 2500
            and manhattan < 1600
            and cols < rows * 2 + rows // 5
            and rows < cols * 2 + cols // 5):
        return solve_bits(grid, stride, start, goal)
    return solve_cells(grid, stride, start, goal)


def main():
    name = os.listdir("/input")[0]
    with open("/input/" + name, "rb") as fh:
        data = fh.read()
    answers = [str(solve_maze(maze))
               for maze in data.rstrip(b"\n").split(b"\n\n")]
    out = "/output/" + (name[:-3] if name.endswith(".in") else name) + ".out"
    with open(out, "w") as fh:
        fh.write("\n".join(answers) + "\n")


main()
