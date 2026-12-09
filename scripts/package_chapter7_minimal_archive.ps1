param()
$ErrorActionPreference = 'Stop'
$repo = (Resolve-Path (Join-Path $PSScriptRoot '..')).Path
$proposal = Join-Path $repo 'outputs/reproducibility/chapter7_minimal_proposed'
$stage = Join-Path $proposal 'chapter7_sageqa_minimal'
$zip = Join-Path $proposal 'chapter7_sageqa_minimal.zip'

if (Test-Path -LiteralPath $stage) { throw "Refusing to overwrite staging directory: $stage" }
if (Test-Path -LiteralPath $zip) { throw "Refusing to overwrite archive: $zip" }
New-Item -ItemType Directory -Path $stage | Out-Null

function Copy-ArchiveFile([string]$source, [string]$target) {
    $src = Join-Path $repo $source
    if (-not (Test-Path -LiteralPath $src -PathType Leaf)) { throw "Missing required file: $source" }
    $dst = Join-Path $stage $target
    New-Item -ItemType Directory -Force -Path (Split-Path -Parent $dst) | Out-Null
    Copy-Item -LiteralPath $src -Destination $dst
}

$files = @(
    @('outputs/reproducibility/chapter7_minimal_proposed/README.md','README.md'),
    @('outputs/reproducibility/chapter7_minimal_proposed/EXCLUSIONS.csv','EXCLUSIONS.csv'),
    @('outputs/reproducibility/chapter7_minimal_proposed/PROVENANCE.json','PROVENANCE.json'),
    @('LICENSE','LICENSE'),
    @('outputs/final_results/symbolic_coefficients_original_v1_test_end_to_end/artifact_manifest.json','results/authoritative/artifact_manifest.json'),
    @('outputs/final_results/symbolic_coefficients_original_v1_test_end_to_end/frozen_reader_inputs.jsonl','results/authoritative/frozen_reader_inputs.jsonl'),
    @('outputs/final_results/symbolic_coefficients_original_v1_test_end_to_end/generation_freeze.json','results/authoritative/generation_freeze.json'),
    @('outputs/final_results/symbolic_coefficients_original_v1_test_end_to_end/metrics.json','results/authoritative/metrics.json'),
    @('outputs/final_results/symbolic_coefficients_original_v1_test_end_to_end/per_example_end_to_end.jsonl','results/authoritative/per_example_end_to_end.jsonl'),
    @('outputs/final_results/symbolic_coefficients_original_v1_test_end_to_end/predictions.jsonl','results/authoritative/predictions.jsonl'),
    @('outputs/final_results/symbolic_coefficients_original_v1_test_end_to_end/preflight_report.json','results/authoritative/preflight_report.json'),
    @('outputs/final_results/final_manuscript_baselines_test_end_to_end/artifact_manifest.json','results/full_context/artifact_manifest.json'),
    @('outputs/final_results/final_manuscript_baselines_test_end_to_end/generation_freeze.json','results/full_context/generation_freeze.json'),
    @('outputs/final_results/final_manuscript_baselines_test_end_to_end/input_freeze.json','results/full_context/input_freeze.json'),
    @('outputs/final_results/final_manuscript_baselines_test_end_to_end/lineage_metadata.json','results/full_context/lineage_metadata.json'),
    @('outputs/final_results/final_manuscript_baselines_test_end_to_end/metrics.json','results/full_context/metrics.json'),
    @('outputs/final_results/final_manuscript_baselines_test_end_to_end/per_example_end_to_end.jsonl','results/full_context/per_example_end_to_end.jsonl'),
    @('outputs/final_results/final_manuscript_baselines_test_end_to_end/summary.md','results/full_context/summary.md'),
    @('outputs/final_results/manuscript_retrieval_results_hard_pair_v2/artifact_manifest.json','results/retrieval/artifact_manifest.json'),
    @('outputs/final_results/manuscript_retrieval_results_hard_pair_v2/canonical_metrics.json','results/retrieval/canonical_metrics.json'),
    @('outputs/final_results/manuscript_retrieval_results_hard_pair_v2/cohort_audit.csv','results/retrieval/cohort_audit.csv'),
    @('outputs/final_results/manuscript_retrieval_results_hard_pair_v2/evaluation_protocol.md','results/retrieval/evaluation_protocol.md'),
    @('outputs/final_results/manuscript_retrieval_results_hard_pair_v2/main_table.tex','results/retrieval/main_table.tex'),
    @('outputs/final_results/manuscript_retrieval_results_hard_pair_v2/per_dataset.csv','results/retrieval/per_dataset.csv'),
    @('outputs/final_results/symbolic_coefficients_original_v1_stagewise_error_analysis/artifact_manifest.json','results/stagewise/artifact_manifest.json'),
    @('outputs/final_results/symbolic_coefficients_original_v1_stagewise_error_analysis/per_example_stagewise.csv','results/stagewise/per_example_stagewise.csv'),
    @('outputs/final_results/symbolic_coefficients_original_v1_stagewise_error_analysis/summary.json','results/stagewise/summary.json'),
    @('outputs/final_results/symbolic_coefficients_original_v1_stagewise_error_analysis/stagewise_table.tex','results/stagewise/stagewise_table.tex'),
    @('outputs/final_results/symbolic_coefficients_original_v1_stagewise_error_analysis/SUMMARY.md','results/stagewise/SUMMARY.md'),
    @('outputs/audits/chapter7_precommittee_reproducibility_audit/AUDIT_REPORT.md','audit/AUDIT_REPORT.md'),
    @('outputs/audits/chapter7_precommittee_reproducibility_audit/audit_evidence.json','audit/audit_evidence.json'),
    @('outputs/audits/chapter7_precommittee_reproducibility_audit/benchmark_version_overlap.csv','audit/benchmark_version_overlap.csv'),
    @('outputs/audits/chapter7_precommittee_reproducibility_audit/evaluation_reconciliation.csv','audit/evaluation_reconciliation.csv'),
    @('outputs/audits/chapter7_precommittee_reproducibility_audit/family_joint_em_discrepancies.csv','audit/family_joint_em_discrepancies.csv'),
    @('outputs/audits/chapter7_precommittee_reproducibility_audit/select_cardinality_verified.csv','audit/select_cardinality_verified.csv'),
    @('outputs/audits/chapter7_precommittee_reproducibility_audit/run_audit.py','audit/run_audit.py'),
    @('experiments/symbolic_coefficients_original_v1/PROTOCOL.md','source/experiments/symbolic_coefficients_original_v1/PROTOCOL.md'),
    @('experiments/symbolic_coefficients_original_v1/RUN_EXPERIMENT.md','source/experiments/symbolic_coefficients_original_v1/RUN_EXPERIMENT.md'),
    @('experiments/symbolic_coefficients_original_v1/test_pipeline.py','source/experiments/symbolic_coefficients_original_v1/test_pipeline.py'),
    @('generation/run_optimized_sageqa_answer_generation.py','source/generation/run_optimized_sageqa_answer_generation.py'),
    @('evaluation/analyze_optimized_stagewise_test_errors.py','source/evaluation/analyze_optimized_stagewise_test_errors.py')
)
foreach ($pair in $files) { Copy-ArchiveFile $pair[0] $pair[1] }

$scorerArchive = Join-Path $proposal 'scorer_snapshot_tmp.zip'
git -C $repo archive --format=zip --output=$scorerArchive 75010ef4dffde3fcbd89cc8669da3d63423924b0 evaluation/evaluate_owl_qa_predictions.py evaluation/hotpot_official_eval.py
if ($LASTEXITCODE -ne 0) { throw 'Could not extract committed scorer snapshot' }
$scorerExtract = Join-Path $proposal 'scorer_snapshot_tmp'
Expand-Archive -LiteralPath $scorerArchive -DestinationPath $scorerExtract
foreach ($scorer in @('evaluation/evaluate_owl_qa_predictions.py','evaluation/hotpot_official_eval.py')) {
    $dst = Join-Path $stage ('source/' + $scorer)
    New-Item -ItemType Directory -Force -Path (Split-Path -Parent $dst) | Out-Null
    Copy-Item -LiteralPath (Join-Path $scorerExtract $scorer) -Destination $dst
}
Remove-Item -LiteralPath $scorerExtract -Recurse
Remove-Item -LiteralPath $scorerArchive

$provPath = Join-Path $stage 'PROVENANCE.json'
$prov = Get-Content -LiteralPath $provPath -Raw | ConvertFrom-Json
$prov.scorer_revision.ontology_scorer_sha256 = (Get-FileHash -Algorithm SHA256 (Join-Path $stage 'source/evaluation/evaluate_owl_qa_predictions.py')).Hash.ToLowerInvariant()
$prov.scorer_revision.hotpot_scorer_sha256 = (Get-FileHash -Algorithm SHA256 (Join-Path $stage 'source/evaluation/hotpot_official_eval.py')).Hash.ToLowerInvariant()
$prov | ConvertTo-Json -Depth 8 | Set-Content -LiteralPath $provPath -Encoding utf8

$payload = Get-ChildItem -LiteralPath $stage -File -Recurse | Sort-Object FullName
$sumPath = Join-Path $stage 'SHA256SUMS.txt'
$lines = foreach ($file in $payload) {
    $relative = $file.FullName.Substring($stage.Length + 1).Replace('\','/')
    $hash = (Get-FileHash -Algorithm SHA256 -LiteralPath $file.FullName).Hash.ToLowerInvariant()
    "$hash  $relative"
}
$lines | Set-Content -LiteralPath $sumPath -Encoding ascii

Compress-Archive -LiteralPath $stage -DestinationPath $zip -CompressionLevel Optimal
$outer = (Get-FileHash -Algorithm SHA256 -LiteralPath $zip).Hash.ToLowerInvariant()
$outerLine = "$outer  chapter7_sageqa_minimal.zip"
$outerLine | Set-Content -LiteralPath (Join-Path $proposal 'chapter7_sageqa_minimal.zip.sha256') -Encoding ascii
Write-Output "ZIP=$zip"
Write-Output "SHA256=$outer"
Write-Output "BYTES=$((Get-Item -LiteralPath $zip).Length)"
Write-Output "PAYLOAD_FILES=$($payload.Count + 1)"
