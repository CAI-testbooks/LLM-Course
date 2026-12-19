# PR04 Gate 4 — provisional source-bounded knowledge entity materialization

## Purpose and boundaries

Accepted PR03 baseline: `e450729d7d894fcf4a835f22caba63cb88704b4d`.
Gate 4 materializes the accepted Gate 3C plan for the four source partitions of
*江行無題一百首*, not the complete Tang poetry corpus.

- 205 single-poem entities represent exact-normalized candidate groups, not 205
  established historical works. Four separate collection entities represent the
  four accepted source partitions. All 209 are PROVISIONAL.
- 400 SOURCE_ATTESTED / PROVISIONAL WorkVersions are one per source occurrence;
  each links to its original V1.0 source-verbatim TextVersion, not its normalized
  version. Their hashes are checked against the accepted source text.
- 400 SOURCE_WITNESS links and 400 SOURCE_SPECIFIC / PROVISIONAL memberships
  preserve the four observed orderings (each slots 1–100). No canonical order
  is inferred.
- 61 POSSIBLE_SAME_WORK / PROPOSED WorkRelations correspond exactly to the
  61 direct Gate 3B-04 candidate relations. There is no transitive closure or merge.
- The two AuthorName records and source-recorded assertions remain unchanged.
  No AuthorEntity, canonical title, historical attribution, new Evidence,
  approved candidate decision, or confirmed relationship is created.

## Input and lineage

The executable selects only directories matching the 36 pinned SHA-256
identities: Gate 1 (5), Gate 3A (9), Gate 3B-03 (3), Gate 3B-04 (12),
and Gate 3C (7). It recomputes Gate 3B-04 relations/evidence/review and
all four Gate 3C plan/case files using the actual accepted prior assertions.
It verifies V1.0 candidate membership, source record/occurrence/locator,
all 800 TextVersion hashes and normalization lineage, and 400 distinct
source witnesses before writing anything.

Gate 3C used `WKR-` for planned WorkRelation IDs; the authoritative V1.1
WorkRelation Schema requires `WRL-`. Gate 4 performs a deterministic
prefix-only conversion, validating the digest against the original
plan's endpoint pair and preserving the identical digest. The original
plan is copied without modifications. The one-to-one mapping is
`lineage/work_relation_id_mapping.jsonl`.

The eight existing V1.1 files from Gate 3B-04 are copied byte-for-byte
to the output snapshot. The four immutable Gate 3C plan/case files
are also copied to `lineage/`, preserving candidate decision association,
review case, original source metadata, source record/occurrence,
recorded author and title assertion IDs, and all evidence links.
The existing CandidateDecision stays PROPOSED / UNRESOLVED with no
resulting_work_entity_ids; the provisional candidate/entity association
is explicitly available in the lineage plan (not an approved decision).
No existing input JSONL or schemas are overwritten.

## Windows execution

Install the four bundle files into the existing repository with their
relative paths intact. Run from the repository:

```powershell
powershell.exe -NoProfile -ExecutionPolicy Bypass -File ".\scripts\run_pr04_gate4.ps1"
```

The runner selects the same Python 3.15 path used by the preceding gates,
or falls back to `python` on PATH. The existing jsonschema installation
and the previously installed Gate 3B-03, Gate 3B-04, Gate 3C scripts and
cross-file validator are required. No packages or network downloads are added.

The runner executes 19 unit/Schema tests, performs the full materialization
and cross-file audit, and automatically exports a timestamped
`TangPoetry_PR04_Gate4_Evidence_*.zip` to the user's Downloads directory.
Use `-EvidenceDir` if a different archive destination is desired.
The ZIP contains the complete 13-category V1.1 snapshot, four immutable
lineage files, the ID mapping, report and audit files; it preserves paths
and verifies archive contents byte-for-byte. No existing ZIP is overwritten.

## Acceptance and outputs

New timestamped directory `data/processed/pr04_gate4_*/`:

| V1.1 output | New rows |
|---|---:|
| work_entities.jsonl | 209 |
| work_versions.jsonl | 400 |
| work_version_text_links.jsonl | 400 |
| collection_memberships.jsonl | 400 |
| work_relations.jsonl | 61 |
| Total | 1470 |

Prior records preserved: 2536 across 8 files.
Together: 4006 records across 13 of 18 categories.
The cross-file audit must validate 18 schemas, load 5 V1.0 files, and
report zero errors, zero warnings and zero invalid records.
`gate4_report.json` is written only after materialization and cross-file
audit succeed. It includes hashes of all generated and copied artifacts,
counts, status and explicit research boundaries. Do not accept an
incomplete output directory or a failed run.

Development validation: full pipeline executed against true previously
uploaded PR03 and PR04 Gate 3A/B03/B04/C artifacts, including all 36
pinned inputs. 19/19 unit/Schema tests passed; real-data cross-file audit
validated 4006 rows, 13 V1.1 data files, 18 schemas, 0 errors and 0 warnings.
Local Windows execution is a separate acceptance step.
