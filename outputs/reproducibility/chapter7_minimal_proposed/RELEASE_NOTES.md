# Chapter 7 thesis reproducibility v1.0.0

This release preserves the minimal frozen evidence underlying the final Chapter 7 SAGE-QA results. It does not rerun retrieval, inference, or scoring.

The authoritative adaptive SAGE-QA evaluation contains 4,249 test questions and has equal-dataset macro Answer F1 `0.6959930025623464`. The earlier Answer F1 `0.6914359227511946` evaluation is not the authoritative result.

## Assets

- `chapter7_sageqa_minimal.zip` — 3,946,874 bytes; SHA-256 `3e03844e49960c92c7639e84f6b50977f9e887fa9d6bc6fbafaa00b56d89290d`
- `chapter7_sageqa_minimal.zip.sha256` — detached checksum
- `README.md` — scope, verification, limitations, and Chapter 7 LaTeX paragraph
- `PROVENANCE.json` — machine-readable provenance and unresolved issues
- `EXCLUSIONS.csv` — omitted artifacts and recovery guidance
- `THIRD_PARTY_NOTICES.md` — component-level attribution, licence, modification, and ShareAlike notices

## Provenance limitations

- The standalone optimized retrieval artifact is missing locally; its recorded SHA-256 and embedded selected supports are preserved.
- The selected symbolic-coefficients file is missing locally; its recorded SHA-256 is preserved.
- The optimized generation and stagewise drivers were uncommitted in the source checkout. Their exact local bytes are included, but they are not represented as commit-bound source.
- The benchmark-version comparison does not infer performance on corrected CORE-LLM-Bench v1.1.1 inputs.

Dataset-derived material retains its component licences. In particular, HotpotQA-derived material is CC BY-SA 4.0 and Family/FHKB-derived material is CC BY-SA 3.0. See `THIRD_PARTY_NOTICES.md` before redistribution.
