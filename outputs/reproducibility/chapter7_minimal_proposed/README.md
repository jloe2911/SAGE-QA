# Chapter 7 minimal reproducibility archive (proposed; unpublished)

This archive preserves the frozen artifacts used for the final Chapter 7 tables. It does not rerun retrieval, answer generation, or evaluation. The authoritative adaptive SAGE-QA result is Answer F1 `0.6959930025623464` over 4,249 test questions (`symbolic_coefficients_original_v1_test_end_to_end`, method `sageqa_optimized`, setting `adaptive`). The earlier `final_manuscript_test_end_to_end` result, Answer F1 `0.6914359227511946`, is included only through the reconciliation audit and is not the authoritative result.

## Provenance boundary

- Repository snapshot inspected: `75010ef4dffde3fcbd89cc8669da3d63423924b0` on `feature/symbolic-coefficients-original-v1`.
- Frozen ontology scorer bytes are taken from that commit. Its last modifying commit is `4070ff56d2ddaa19365aa68e4d34bb9339a0186c`; SHA-256 is recorded in `PROVENANCE.json` and `SHA256SUMS.txt`.
- The optimized output and its generation/stagewise drivers were untracked at the inspected snapshot. They are preserved byte-for-byte, but no commit binds those files to the repository history. This is an unresolved source-provenance limitation.
- The optimized retrieval selection artifact is not present as a standalone local file. Its SHA-256 is `770ef934fca43279b875a5c711765d7771f600fdcfd382590070d2d166293264`; the selected supports needed to inspect and score the answers are preserved in `frozen_reader_inputs.jsonl` and `predictions.jsonl`.
- The selected symbolic-coefficients file is also absent locally; only its recorded SHA-256 (`9cc3d4b870721964d335c21605aeaf1134650aa53fc07397f467654a68e74f8b`) survives in the preflight report.

## Contents

- `results/authoritative/`: frozen optimized predictions, reader inputs, per-example scores, metrics, and freeze/preflight manifests.
- `results/full_context/`: Full Context per-example scores, metrics, and lineage manifests. Large reader inputs and raw model responses are deliberately excluded.
- `results/retrieval/`: canonical hard-pair-v2 retrieval table outputs and protocol/manifest.
- `results/stagewise/`: optimized stagewise per-example analysis, summaries, and table fragments.
- `audit/`: the verified precommittee report, reconciliation, SELECT cardinality, benchmark-version comparison, Family Joint-EM discrepancies, and audit evidence.
- `source/`: frozen scorer snapshots plus the exact local optimized generation/stagewise drivers and experiment protocol files.
- `EXCLUSIONS.csv`: omitted artifacts, reasons, hashes where known, and recovery guidance.
- `SHA256SUMS.txt`: SHA-256 for every payload file except itself.

## Verification

From the extracted archive root, recompute SHA-256 for every path in `SHA256SUMS.txt`. Confirm `results/authoritative/metrics.json` contains adaptive Answer F1 `0.6959930025623464` and that `audit/audit_evidence.json` reports population `4249`, optimized F1 `0.6959930025623464`, and earlier F1 `0.6914359227511946`.

The archive is a proposed local package only. It has not been committed, uploaded, released, or published.

## Redistribution

Repository-authored code is MIT-licensed. Dataset-derived records retain component licenses: HotpotQA is CC BY-SA 4.0; 2WikiMultiHopQA is Apache-2.0; Pizza-derived material is CC BY 3.0; OWL2Bench-derived material is Apache-2.0; and Family/FHKB-derived material is CC BY-SA 3.0. CORE-LLM-Bench original separable content is CC BY 4.0. Preserve attribution and ShareAlike notices. Raw datasets are excluded. Because the frozen JSONL/CSV artifacts contain dataset-derived questions, contexts, answers, and identifiers, public redistribution should remain approval-gated and should ship the component notices/attributions; Family-derived and HotpotQA-derived portions cannot be relicensed as MIT.

## Chapter 7 Source Code paragraph

```latex
The source code and frozen evaluation artifacts for Chapter~7 are preserved in a checksum-verified reproducibility archive tied to repository commit \texttt{75010ef4dffde3fcbd89cc8669da3d63423924b0}. The authoritative adaptive SAGE-QA evaluation comprises 4,249 test questions and yields an equal-dataset macro Answer F1 of \(0.6959930025623464\). The archive includes the frozen predictions, evaluation manifests, scorer snapshot, retrieval and Full Context results, stagewise and SELECT-cardinality analyses, and benchmark-version comparison, together with SHA-256 checksums and component-level licensing notices. The archive is released separately from the thesis manuscript; third-party dataset-derived material remains subject to its original licences.
```
