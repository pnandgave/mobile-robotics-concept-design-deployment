import heapq

def astar(grid, start, goal):
    """A* on a 4-connected grid of strings ('#' = blocked).
    Cells are (row, col); returns (cost, path, expansions)."""
    rows, cols = len(grid), len(grid[0])
    h = lambda c: abs(c[0] - goal[0]) + abs(c[1] - goal[1])
    g, parent, closed = {start: 0}, {start: None}, set()
    open_ = [(h(start), 0, start)]           # (f, -g, cell)
    while open_:
        f, neg_g, u = heapq.heappop(open_)
        if u in closed:
            continue
        closed.add(u)
        if u == goal:
            path = [u]
            while parent[path[-1]] is not None:
                path.append(parent[path[-1]])
            return g[u], path[::-1], len(closed)
        for dr, dc in ((0, 1), (1, 0), (0, -1), (-1, 0)):
            v = (u[0] + dr, u[1] + dc)
            if not (0 <= v[0] < rows and 0 <= v[1] < cols):
                continue
            if grid[v[0]][v[1]] == "#" or v in closed:
                continue
            if g[u] + 1 < g.get(v, float("inf")):
                g[v], parent[v] = g[u] + 1, u
                heapq.heappush(open_, (g[v] + h(v), -g[v], v))
    return None, [], len(closed)

grid = ["........",
        "...#....",
        "...#....",
        "...#....",
        "...#....",
        "........"]
cost, path, n = astar(grid, (3, 1), (3, 6))
print(cost, n)
# prints: 9 15
