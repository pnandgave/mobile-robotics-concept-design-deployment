# Chapter 13: Path Planning Algorithms

| Program | What it does |
|---|---|
| `plan_lib.py` | warehouse map and planners (BFS, Dijkstra, A*, D* Lite, PRM, RRT, RRT*, Dubins, hybrid A*); imported by other folders |
| `planning.py` | the chapter's planning scenarios on the warehouse map |
| `listing_13_1.py` | Listing 13.1 |

## Run

```
cd ch13
python3 planning.py
python3 listing_13_1.py
```

Each program prints the results quoted in the chapter. Programs that save results write them to `_out/` in this folder.
