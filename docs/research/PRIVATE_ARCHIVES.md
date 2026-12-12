# Private archive retirement — 12 December 2026

The private `jekkiechan/mtah-data` cache had reached its GitHub LFS storage quota: 14.7 GB in total, with
2.5 GB on `main` and 12.2 GB on unmerged archive branches. GitHub frees LFS storage only when a
repository is deleted. The user approved recreating the repository with the same name, keeping 20 branches
(2.92 GB). The migration kit and its exact lists are in private
[mtah-data PR #21](https://github.com/jekkiechan/mtah-data/pull/21) under `scripts/lfs-cleanup/`.

**Status:** approved and prepared. The branches below stay restorable until the old repository is deleted.
Check `git ls-remote --heads` on the private cache before relying on any of them.

## Kept

- `main`, which now includes the active tactical package and its reconstructed Fable predecessor
  (each versioned manifest is complete on the merged tree), plus the stage-1024 frontier checkpoints.
- Small archive branches cited by reports: `experiments/live-gap-had-v1`, `experiments/confidence-abstention-v1`,
  `experiments/possession-gaps-v1`, `experiments/light-corruption`, `experiments/realistic-corruption`,
  `experiments/spell-high-value-v1`, `research/lgbm-public-v1`, `research/spell-mbr-archive-v1`,
  `research/decoder-refinement-v3`, `research/decoder-search-v2`, `research/feed-spell-push-v1`,
  `research/calibrated-dense-baseline-v1`, `research/promote-original-full-v1`.
- Earlier package delivery branches: `baselines/adopt-ballgap25`, `cache/soccernet-capacity-baseline-v1`,
  `experiments/combined-objective-ensemble-v1`, `research/frontier-pooled-reconstruction-v1`,
  `claude/vigilant-einstein-0y14sc`, `ccr-4b4ab7f0-16sht0`.

## Retired

| Private branch | LFS only on this branch | Reports and receipts that cite it |
| --- | --- | --- |
| `research/turnover-supervision-v1-parts` | 2.51 GB | [Turnover supervision](../../experiments/TURNOVER_SUPERVISION_V1.md), STATUS |
| `research/short-quality-diversity-v1` | 1.72 GB | [SC2020 real feed](../../experiments/SC2020_REALFEED_V1.md), frontier reconstruction and complementary-spell restore receipts |
| `research/lgbm-spell-retention-v1` | 0.79 GB | [LightGBM spell retention](../../experiments/LGBM_SPELL_RETENTION_V1.md) delivery receipt |
| `experiments/short-spell-recovery-v1` | 0.41 GB | short-spell recovery remote verification receipt |
| `research/dense-short-team-v1` | 0.31 GB | dense short-team remote verification receipt |
| `research/frontier-recovery-v1` | shared | [Frontier postprocessing](../../experiments/FRONTIER_POSTPROCESS_V1.md), STATUS |
| `research/feed-robustness-v1` | shared | frontier reconstruction restore receipt |
| `research/dense-targeted-archive-v1` | shared | [Postprocessing runtime](../../experiments/POSTPROCESSING_RUNTIME_V1.md), decoder, spell-MBR and dense follow-up receipts |
| `experiments/temporal-spell-robustness-v1` | shared | [GRU slot robustness](../../experiments/GRU_SLOT_ROBUSTNESS.md) (`gru_slot_robustness_cache_manifest.json`) |
| `experiments/seed-gap-context-v1`, `experiments/objective-alignment-v1` | shared | [Seed-gap context](../../experiments/SEED_GAP_CONTEXT.md) |
| `baselines/adopt-seed-ensemble`, `research/promote-original-full-phase-v1`, `ccr-9579d51e-9073tq` | none (already on `main`) | — |

"Shared" branches hold their data in common with other retired branches. Together the retired branches
account for about 11.8 GB.

## Consequences

- Cited reports, receipts and runners stay unchanged as frozen historical evidence. Their restore commands
  stop working once the old repository is deleted. Treat those artifacts as unavailable, not as failed models.
- Re-creating a retired artifact is a declared reconstruction with a new ID, never an exact restore.
- Private PR links (mtah-data #5–#21) in older reports stop resolving when the repository is recreated.
  Commit hashes on kept branches are preserved.
