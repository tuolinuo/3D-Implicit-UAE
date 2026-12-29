# Round2 one-click scripts (2026-12-29)

These are the a05 scripts for the 2026-12-29 five tasks. Full docs live in the delivery folder
`GaussianDiT_第二阶段_2026-12-29/` (analysis: `01_分析报告/`; runbook: `02_执行手册/ROUND2_上机执行手册.md`).

Quick start (on a05, after `git fetch/reset` to the round2 commit):

```bash
cd ~/3D-Implicit-UAE
mkdir -p ~/gd/round2_scripts && cp scripts/round2/R2_*.sh ~/gd/round2_scripts/ && chmod +x ~/gd/round2_scripts/*.sh
GPU=1 bash ~/gd/round2_scripts/R2_00_deploy_and_test.sh
GPU=1 bash ~/gd/round2_scripts/R2_01_rubble_baseline.sh
GPU=1 LIMIT=12 bash ~/gd/round2_scripts/R2_02_other_domains_prepare.sh
GPU=1 bash ~/gd/round2_scripts/R2_03_other_domains_baseline.sh
GPU=1 bash ~/gd/round2_scripts/R2_04_other_domains_finetune.sh
GPU=1 bash ~/gd/round2_scripts/R2_05_sparse_rubble_probe.sh
GPU=1 bash ~/gd/round2_scripts/R2_06_orbit_views.sh
GPU=1 bash ~/gd/round2_scripts/R2_07_vae_decoder_ft.sh
bash ~/gd/round2_scripts/R2_08_collect_artifacts.sh
```

| Script | Purpose |
|---|---|
| `R2_00_deploy_and_test.sh` | optional zip unpack (skipped if code came via git) + full CPU unit tests |
| `R2_01_rubble_baseline.sh` | round2 eval on v4_rubble_ft + released-only baseline + bench |
| `R2_02_other_domains_prepare.sh` | sparse audit + prepare + latents for sciart / matrixcity / whu_omvs |
| `R2_03_other_domains_baseline.sh` | zero-shot released baseline on the three domains + bench |
| `R2_04_other_domains_finetune.sh` | per-domain 2000-step DiT finetune + eval + before/after bench |
| `R2_05_sparse_rubble_probe.sh` | sparse rubble audit, GT contact sheet, low-threshold reprocess + recon |
| `R2_06_orbit_views.sh` | 3D multi-angle orbit contact sheets / GIF |
| `R2_07_vae_decoder_ft.sh` | VAE decoder-only finetune + eval-vae before/after + DiT eval with new VAE |
| `R2_08_collect_artifacts.sh` | tar.gz all metrics/reports/images (no .ply/.pt/.npy) |
| `R2_99_run_all.sh` | run R2_00..R2_08 in order (START_STEP/END_STEP to subset) |
| `R2_upload_win.ps1` | optional Windows upload helper (scp alternative) |

Logs: `~/gd/logs/round2_*.log`; reports: `~/gd/reports/round2/*.md`.
