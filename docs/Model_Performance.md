# V1 · Evidence and interpretation

| Historical metric | Result | Support |
|---|---:|---:|
| Overall accuracy | 61.35% | 207 independent videos |
| Macro F1 | 53.19% | 8 classes |
| Fighting recall | 100% | 5 |
| Robbery recall | 40% | 5 |
| Normal recall | 52.67% | 150 |

These figures were supplied by the owner for the original evaluation. They were not reproduced in this build. Class imbalance makes accuracy alone a weak summary. A single miss on a five-example class changes recall by 20 percentage points. No V2 or V3 metric is used.

The dashboard reports the time spent on the latest detector pass including tracking and overlay, processed throughput since run start, and V1 processing time including RGB conversion, preprocessing and inference when available. Dividing 16 by window latency measures input frames per compute second. Overlapping windows reuse frames. This number cannot establish live throughput. See Testing_Report.md for measured results.

The expected V1 checkpoint size is 1,215,520,848 bytes. Its Drive SHA-256 is 9f4f6e7db2d9fd65b6d869f3ce9784a741eb5e82661d3b850e9fbe123cccf6b7. The configuration specifies a 1,024-feature input and eight outputs. Verifying tensor dimensions requires the actual file.
