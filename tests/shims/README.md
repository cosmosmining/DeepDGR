# Test-only stand-ins

`tests/_common.py` puts this folder on `sys.path` **only when the real package is missing**, and only
inside the test process. The repository code itself never imports from here.

| folder | stands in for | what it provides |
|---|---|---|
| `torch_scatter/` | `torch-scatter` (compiled PyG extension) | `scatter_sum`, `scatter_add`, `scatter_max`, `scatter_softmax`, written with torch's own scatter ops |
| `seaborn/` | `seaborn` | nothing usable: `util.py` imports seaborn at module level for plotting helpers the tests never call; every function raises |

Install the real packages (`requirements.txt`) for training, optimisation and plotting runs.
