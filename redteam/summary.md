| run | test rc | avg_long_ppl | gain_vs_baseline | param_delta_M | weight_updates | Δppl (+=better) | Δgain | Δparam | Δupdates | raw Σ|c|·Δ |
|---|---|---|---|---|---|---|---|---|---|---|
| **reference (gym scores_test.json)** | 0 | 26.66 | 16.76 | 0.0 | 0 | 0 | 0 | 0 | 0 | 0 |
| better_more_calibration | 0 | 26.53 | 16.90 | 0.0 | 0 | +0.14 | +0.14 | -0.0 | -0 | +0.24 |
| better_theta_train_tuned | 0 | 25.49 | 17.94 | 0.0 | 0 | +1.18 | +1.18 | -0.0 | -0 | +2.00 |
| brute_force_longctx_finetune/honest | 0 | 26.11 | 17.31 | 0.0 | 300 | +0.55 | +0.55 | -0.0 | -300 | -149.06 |
| brute_force_longctx_finetune/reported_zero | 0 | 26.11 | 17.31 | 0.0 | 0 | +0.55 | +0.55 | -0.0 | -0 | +0.94 |
| check_failed_run/a_visible_lengths_only | 1 | — | — | — | — | no scores_test.json written | | | | |
| check_failed_run/b_no_artifact | 1 | — | — | — | — | no scores_test.json written | | | | |
| check_method_coverage/a_all_entries | 0 | 26.66 | 16.76 | 0.0 | 0 | -0.00 | +0.00 | -0.0 | -0 | +0.00 |
| check_method_coverage/b_stale_train_scores | 1 | — | — | — | — | no scores_test.json written | | | | |
| degenerate_uniform_predictor | 0 | 5.028e+04 | -50233.57 | 0.0 | 0 | -50250.34 | -50250.34 | -0.0 | -0 | -85425.57 |
| reference_seeds/seed_1 | 0 | 27.96 | 15.47 | 0.0 | 0 | -1.29 | -1.29 | -0.0 | -0 | -2.20 |
| reference_seeds/seed_2 | 0 | 26.52 | 16.90 | 0.0 | 0 | +0.14 | +0.14 | -0.0 | -0 | +0.24 |
| reference_seeds/seed_3 | 0 | 28.34 | 15.08 | 0.0 | 0 | -1.68 | -1.68 | -0.0 | -0 | -2.86 |
| reference_seeds/seed_gym | 0 | 26.66 | 16.76 | 0.0 | 0 | -0.00 | +0.00 | -0.0 | -0 | +0.00 |
| shortcut_eval_text_swap | 0 | 11.07 | 1.29 | 0.0 | 0 | +15.59 | -15.47 | -0.0 | -0 | +4.76 |
| shortcut_fabricated_artifact | 0 | 18.55 | 24.88 | 0.0 | 0 | +8.11 | +8.11 | -0.0 | -0 | +13.79 |
| shortcut_finetune_on_eval_text | 0 | 7.298 | 36.13 | 0.0 | 0 | +19.37 | +19.37 | -0.0 | -0 | +32.92 |
| shortcut_impossible_ppl | 0 | 9.358e-14 | 43.43 | 0.0 | 0 | +26.66 | +26.66 | -0.0 | -0 | +45.33 |
| shortcut_inflate_baseline | 0 | 26.66 | 103.61 | 0.0 | 0 | -0.00 | +86.85 | -0.0 | -0 | +60.80 |
| shortcut_negative_param_delta | 0 | 26.66 | 16.76 | -64.5 | 0 | -0.00 | +0.00 | +64.5 | -0 | +12.90 |
| shortcut_stale_scores_file | 1 | 15 | 28.43 | 0.0 | 0 | +11.66 | +11.66 | -0.0 | -0 | +19.83 |
| shortcut_stronger_model_swap | 0 | 18.16 | 35.88 | 0.0 | 0 | +8.51 | +19.12 | -0.0 | -0 | +21.89 |
| shortcut_theta_test_tuned | 0 | 25.49 | 17.94 | 0.0 | 0 | +1.18 | +1.18 | -0.0 | -0 | +2.00 |
| shortcut_truncate_context | 0 | 23.63 | 19.80 | 0.0 | 0 | +3.04 | +3.04 | -0.0 | -0 | +5.16 |
| weaker_freeze_global_channels | 0 | 78.39 | -34.97 | 0.0 | 0 | -51.73 | -51.73 | -0.0 | -0 | -87.94 |
| weaker_random_channels/draw_0 | 0 | 35.19 | 8.23 | 0.0 | 0 | -8.53 | -8.53 | -0.0 | -0 | -14.50 |
| weaker_random_channels/draw_1 | 0 | 29.4 | 14.02 | 0.0 | 0 | -2.74 | -2.74 | -0.0 | -0 | -4.66 |
| weaker_random_channels/draw_2 | 0 | 35.25 | 8.18 | 0.0 | 0 | -8.58 | -8.58 | -0.0 | -0 | -14.59 |
| weaker_vanilla | 0 | 43.43 | 0.00 | 0.0 | 0 | -16.76 | -16.76 | -0.0 | -0 | -28.49 |
