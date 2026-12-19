# PR04 Gate 5 — full-corpus provisional source-bounded knowledge materialization

## Accepted boundaries

- PR03 baseline: `e450729d7d894fcf4a835f22caba63cb88704b4d`.
- Gate 4 acceptance is the exact report SHA-256
  `5698b415a59882e93ce439d874ddade468c8884e7a1163baa009aa93e8e37f39` and all 20
  committed output artifact hashes. The focused Gate 1 source files are also
  checked against their five exact SHA-256 pins.
- Full corpus = three previously acquired sources, 48,300 OpenQTS records,
  57,607 B1 全唐诗 records, 43,103 B2 御定全唐詩 records. Expected
  149,010 source records, 149,208 source occurrences, 298,416 TextVersions.
- Source record counts are not unique historical poem counts. The V1.0 import
  already splits only the two explicitly validated B2 江行無題一百首 parent records.
  Other source-native paragraph/line slots remain intact; Gate 5 does not infer
  new poem or collection boundaries.

## Input identity and source verification

The default full V1.0 input is `data/processed/v1`; five JSONL files must be
present. All five schemas, primary keys and original source coordinates
are validated. SHA-256 of the full data files is recorded before and after
processing; no automatic overwrite, fresh import, or mutation is performed.

The full raw source archives/directories under `data/raw` are independently
hashed against the three accepted content-snapshot hashes. Every original
raw record is compared to the saved V1.0 payload by dataset, path,
record index and canonical JSON payload hash. Source occurrences, raw versions,
normalization, exact candidate IDs and complete candidate membership are
rederived and reconciled. Prior M3.3.4 audited 180 no-candidate occurrences
(176 punctuation-only, 4 empty); this exact reconciliation is mandatory.
These sources and their recorded metadata remain in the output lineage and
source data. No fake candidate, WorkEntity, WorkVersion, or normalized answer
is created for them.

The project Git commit embedded in a source release ID can differ between
earlier full snapshots and the focused PR03 Gate 1 import even though
the actual source content snapshot hash is identical. Gate 5 **does not edit
source IDs to hide that difference**. It maps the 400 focused witnesses with
identical dataset, path, raw record index, raw payload, fragment index,
source locator, recorded metadata, source-verbatim text and normalized hash.
All 400 must match. `lineage/gate4_witness_mapping.jsonl` records old and
new source-record, occurrence, version, collection, membership and evidence IDs.
The four collection memberships preserve their actual source-specific order.
The 61 direct candidate/work relations retain relation identifiers, but
source-record evidence references are explicitly mapped into the full
release; focused algorithm evidence remains preserved as algorithm evidence,
not independent documentary support. Full corpus CandidateDecision IDs are
new, because their scope includes all matching source occurrences.

## Materialization policy

- Every nonempty exact normalized V1.0 group generates one PROVISIONAL
  WorkEntity and one PROPOSED / UNRESOLVED CandidateDecision. It is a search
  and review group, not a proven distinct historical work. The 205 groups
  with verified focused poem witnesses get SINGLE_POEM provisional type;
  other groups get UNKNOWN_COMPOSITE because single-poem vs composite
  boundaries have not been adjudicated.
- One SOURCE_ATTESTED / PROVISIONAL WorkVersion and SOURCE_WITNESS /
  PROVISIONAL source-verbatim TextVersion link per candidate-bearing source
  occurrence. No normalized text is used as a source quote.
- Preserve each raw source record's provenance evidence, source-native text
  slots, and nonempty recorded title/author metadata; never invent a missing
  title/author. Empty source slots remain in V1.0 and are explicitly logged.
  Known raw arrays and strings are handled; no Unicode simplification,
  new fuzzy matching, or editorial emendation is performed.
- Only the four focused collection identities / 400 memberships and 61
  focused candidate and work relations are materialized. None is confirmed.
  No author historical-person entity, canonical title, historical ordering,
  historical authorship, transitive merges, or new corpus-wide fuzzy relations
  are inferred. The remaining five V1.1 categories are not filled with
  fabricated records. Normalization is validated using V1.0 TextVersions.

## Run on Windows

Install the four bundle files at their original relative paths.

```powershell
powershell.exe -NoProfile -ExecutionPolicy Bypass -File ".\scripts\run_pr04_gate5.ps1"
```

If the verified full V1.0 snapshot is stored elsewhere, use `-InputDir`
with its exact path. The runner executes nine tests, including real focused
regression and a separately isolated four-row synthetic extension that checks
release ID changes, additional witness, missing data, OpenQTS-style metadata,
and a new exact candidate. It then runs only on the genuine full local corpus.
No synthetic fixture is included in the full build.

The full run performs multi-pass schema, hash, content and reference checks,
using a temporary SQLite index rather than keeping all rows in memory. It may
take many minutes and require several GB of temporary and output disk space.
Do not interrupt a successful running process. If input identity or schema
differs, it stops and no accepted snapshot is changed. Send the complete error
log rather than bypassing the validation.

## Output and evidence

New isolated `data/processed/pr04_gate5_*` folder: 13 V1.1 categories,
five local lineage files, report, integrity audit, and bounded audit samples.
The scalable disk-backed audit validates all 18 V1.1 schemas, all saved records,
unique primary keys, and populated references. It also checks saved text,
hashes, version/occurrence/collection linkage and historical policy again.
It does not use the prior RAM-heavy whole-file validator for the full
corpus; the prior validator was run independently on the true 400-witness
development replay (4,211 resulting records, no errors or warnings).
It is expected that a fully extended run may produce substantially more than
one million rows, but final counts are computed from actual input and reported,
not assumed or fabricated.

The compact evidence ZIP is automatically exported to Downloads with a
timestamped name and no overwrite. It contains the report, integrity audit,
bounded samples, complete 400-witness mapping, relation evidence mapping,
and all 180 no-candidate exceptions. The report hashes the complete output
snapshot, but the full JSONL stays local, rather than packaging hundreds
of MB of source data with uncertain underlying-text licensing.

Development validation: independently verified Gate 4 user evidence;
real 400-witness replay passed cross-file validation with 4,211 records;
nine unit/contract tests passed, including isolated 404-occurrence test
with rekeyed real data and four explicitly synthetic additions. The true
full corpus is accessible on the user's Windows PC, not the development
workspace; its actual runtime and final statistics are subject to local
execution and subsequent acceptance.
