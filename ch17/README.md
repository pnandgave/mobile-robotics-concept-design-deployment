# Chapter 17: Advanced Mobile Robots

| Program | What it does |
|---|---|
| `multirobot.py` | multi-robot task allocation and prioritised planning on the warehouse grid |
| `learning.py` | tabular Q-learning against breadth-first search (about 1 min) |
| `gridlib.py` | warehouse grid shared by the two programs (imports `ch13/plan_lib.py`) |

## Run

```
cd ch17
python3 multirobot.py
python3 learning.py
```

Each program prints the results quoted in the chapter. Programs that save results write them to `_out/` in this folder.

This folder uses `ch13/plan_lib.py`, so keep the chapter folders side by side.
