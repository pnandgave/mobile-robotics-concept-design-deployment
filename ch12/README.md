# Chapter 12: Simultaneous Localisation and Mapping

| Program | What it does |
|---|---|
| `slam.py` | EKF-SLAM on the warehouse loop, pose-graph optimisation, ICP, ATE/RPE, loop-closure search |
| `listing_12_1.py` | Listing 12.1 |

## Run

```
cd ch12
python3 slam.py
python3 listing_12_1.py
```

Each program prints the results quoted in the chapter. Programs that save results write them to `_out/` in this folder.
