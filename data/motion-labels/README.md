# Dense hand labels

Use `ankle/` for analysis of Front 01 and Back 01. The reviewer confirmed that
the last point was the near-side **ankle joint** on both swims. The six
targets are nose, wrist, shoulder, hip, knee and ankle. No prediction supplied
any coordinate.

The picker session saved these answers in the older `foot_index/` schema.
That directory is retained for provenance. It mixes newly clicked ankles
on the review queue with historical toe labels outside it. Do **not** score
that column as toes, rename the entire file, or combine both directories.
The `ankle/` files copy only reviewed rows, route their last point to the
corresponding ankle fields, retain other answers and preserve blank values.
The provenance JSON files record the original hashes and frame lists by hash.
Front frame 32 has no ankle location. The original sparse labels in
`data/labels/` remain unchanged.

Use the original frozen `motion-foot_index.csv` queues for reproducing this
experiment. They include ankle, hip and foot-tip candidate turns in addition
to the regular sample and dense second. The newer ankle-only queues have fewer
frames because the foot tip no longer contributes candidate turns.

| Recording | Side | Original reviewed frames | Placed points | New ankle queue frames |
|---|---|---:|---:|---:|
| Front 01 | Left | 236 | 1,415 | 211 |
| Back 01 | Right | 192 | 1,152 | 183 |

The two queue columns count the default `all` subset, with each frame counted
once. The number of placed points refers to the original reviewed frames.
The two original CSVs use CRLF line endings. [Git attributes](../../.gitattributes)
preserve their bytes across checkouts so the provenance hashes still match.
Converting line endings in an editor would change those hashes.

The [labeling guide](../../docs/measurement-validation.md#dense-labels-around-reversals)
covers new clips and corrections. The macOS launcher opens only the prepared
Front 01 and Back 01 ankle queues.
