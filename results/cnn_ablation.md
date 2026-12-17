| Experiment | Change | Compared with | Error (h) | Difference (h) | 90 % interval |
|---|---|---|---|---|---|
| dhruv_tcn_st_v1 | current CNN (reference) |  | 2.4903 |  |  |
| yanis_cnn_ref_bigru | our BiGRU, same protocol | dhruv_tcn_st_v1 | 2.5630 | +0.0727 | [+0.042, +0.105] |
| yanis_cnn_ref_seeds12:1 | reference CNN, seed 1 (noise) | dhruv_tcn_st_v1 | 2.5562 | +0.0659 | [+0.028, +0.103] |
| yanis_cnn_ref_seeds12:2 | reference CNN, seed 2 (noise) | dhruv_tcn_st_v1 | 2.5587 | +0.0684 | [+0.049, +0.088] |
| dhruv_tcn_st_v1+yanis_cnn_ref_seeds12 | reference CNN, 3 seeds averaged | dhruv_tcn_st_v1 | 2.4760 | -0.0143 | [-0.029, +0.001] |
| yanis_cnn_history48 | 48 h of history (72 h window) | dhruv_tcn_st_v1 | pending |  |  |
| yanis_cnn_deep48 | + fifth dilated block (dilation 16) | yanis_cnn_history48 | pending |  |  |
| yanis_cnn_inception | InceptionTime blocks | dhruv_tcn_st_v1 | 2.5420 | +0.0517 | [+0.028, +0.076] |
| yanis_cnn_tcn_bigru | BiGRU block after the dilated blocks | dhruv_tcn_st_v1 | pending |  |  |
| dhruv_tcn_st_v1+yanis_cnn_ref_bigru | average of the CNN and BiGRU predictions | dhruv_tcn_st_v1 | 2.4615 | -0.0288 | [-0.045, -0.011] |
| yanis_cnn_hourly_head | sum of hourly probabilities only | dhruv_tcn_st_v1 | pending |  |  |
| yanis_tcn_ensemble | 4 members inside one TCN | dhruv_tcn_st_v1 | pending |  |  |
| yanis_unet | 1D U-Net instead of the dilated blocks | dhruv_tcn_st_v1 | 2.5298 | +0.0395 | [+0.018, +0.061] |
| yanis_tft | Temporal Fusion Transformer | dhruv_tcn_st_v1 | 2.4905 | +0.0002 | [-0.030, +0.032] |
| yanis_cnn_simulator | + leaf wetness simulator outputs | dhruv_tcn_st_v1 | pending |  |  |
| yanis_cnn_net_radiation | + estimated net radiation | dhruv_tcn_st_v1 | pending |  |  |
| yanis_cnn_ens_all | weighted ensemble of the runs above | dhruv_tcn_st_v1 | pending |  |  |
