"""Hand-in model of team "Janaqi Fan Club" for the organisers' code kit (Phase 5, DEC-064).

Weighted average of three hourly networks: a temporal convolutional network (TCN, 20 %, 6 seeds),
a Temporal Fusion Transformer (TFT, 55 %, 5 seeds) and a TCN followed by a bidirectional GRU
(TCN-BiGRU, 25 %, 3 seeds). The model code is ``leafwet/`` (a generated copy of the research
harness, ``scripts/build_submission.py``); ``final_config.json`` (generated) holds the members'
configurations, the CV median training lengths and the ensemble weights, all selected by
cross-validation on the training data. ``fit`` trains every member on ``train_dir``; ``predict``
only reads the inputs of ``test_dir``. No external data.

Original contributions (constructor parameters, True by default, for the ablation study):

* ``attention_model``: the TFT member (off: TCN and TCN-BiGRU, weights rescaled);
* ``recurrent_model``: the TCN-BiGRU member (off: TCN and TFT, weights rescaled);
* ``physics_features``: the hourly physics channels and the engineered daily physics features of
  every member (off: raw inputs, site, calendar, lags and missing-value indicators).
"""

import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
"""Hand-in folder: holds ``leafwet/``, ``configs/`` and ``final_config.json``."""

os.environ["LEAFWET_ROOT"] = HERE  # the shipped configs/ resolve here, whatever the cwd
if HERE not in sys.path:
    sys.path.insert(0, HERE)

from leafwet.kit import SPEC_FILE, KitModel, load_kit_spec  # noqa: E402


class Model:
    """Kit interface around :class:`leafwet.kit.KitModel`."""

    def __init__(
        self,
        attention_model: bool = True,
        recurrent_model: bool = True,
        physics_features: bool = True,
    ) -> None:
        """Store the contribution switches.

        Args:
            attention_model: Keep the Temporal Fusion Transformer member.
            recurrent_model: Keep the TCN-BiGRU member.
            physics_features: Keep the physics features and channels.
        """
        self.attention_model = attention_model
        self.recurrent_model = recurrent_model
        self.physics_features = physics_features

    def fit(self, train_dir: str, external_dir: str | None = None) -> "Model":
        """Train every member on the training folder.

        Args:
            train_dir: Competition-format training folder.
            external_dir: Unused (no external data).

        Returns:
            The fitted model.
        """
        spec = load_kit_spec(os.path.join(HERE, SPEC_FILE))
        self.model_ = KitModel(
            spec,
            physics_features=self.physics_features,
            attention_model=self.attention_model,
            recurrent_model=self.recurrent_model,
        ).fit(train_dir)
        return self

    def predict(self, test_dir: str, external_dir: str | None = None):  # noqa: ANN201
        """Predict every station-day of the test folder.

        Args:
            test_dir: Competition-format test folder.
            external_dir: Unused (no external data).

        Returns:
            DataFrame with ``station_id``, ``date`` and ``dh`` (hours, 0 to 24).
        """
        return self.model_.predict(test_dir)
