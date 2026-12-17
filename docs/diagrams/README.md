# Architecture diagrams

Shown in the project README. Every box was checked against the code of the models.

| File | Diagram | Code |
|---|---|---|
| [`arch_1_tcn.png`](arch_1_tcn.png) | TCN member: Inception stem and dilated FiLM blocks | [`dhruv_tcn.py`](../../src/leafwet/models/dhruv_tcn.py) |
| [`arch_2_tft.png`](arch_2_tft.png) | TFT member (contribution C2): adapted Temporal Fusion Transformer | [`yanis_tft.py`](../../src/leafwet/models/yanis_tft.py) |
| [`arch_3_tcn_bigru.png`](arch_3_tcn_bigru.png) | TCN-BiGRU member (contribution C3): reads the dawn of the next day | [`dhruv_tcn_hybrid.py`](../../src/leafwet/models/dhruv_tcn_hybrid.py) |
| [`arch_4_ensemble.png`](arch_4_ensemble.png) | Final weighted ensemble of 14 networks | [`kit.py`](../../src/leafwet/kit.py) |

The codes of the variables (`t`, `u`, `rr`, `i5`...) are explained in
[`DATA_DICTIONARY.md`](../DATA_DICTIONARY.md).
