"""Hand-in model of team "Janaqi Fan Club" for the organisers' code kit (Phase 5, DEC-064).

Ensemble of an hourly bidirectional GRU (10 seeds) and a daily LightGBM on engineered physics
features (3 seeds), combined with cross-validated weights and a monotone median map. The model
code is ``leafwet/`` (a generated copy of the research harness, ``scripts/build_submission.py``);
``final_config.json`` (generated) holds the members' configurations, the CV median training
lengths, the ensemble weights and the median maps, all selected by cross-validation on the
training data. ``fit`` trains every member on ``train_dir``; ``predict`` only reads the inputs of
``test_dir``. No external data.

Original contributions (constructor parameters, True by default, for the ablation study):

* ``hourly_sequence_model``: the hourly GRU member (off: LightGBM alone);
* ``physics_features``: the physics features of LightGBM and the physics channels of the GRU
  (off: raw inputs, site, calendar, lags and smoothing);
* ``median_map``: the monotone median map of the combined prediction (off: raw ensemble).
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
        hourly_sequence_model: bool = True,
        physics_features: bool = True,
        median_map: bool = True,
    ) -> None:
        """Store the contribution switches.

        Args:
            hourly_sequence_model: Keep the hourly GRU member.
            physics_features: Keep the physics features and channels.
            median_map: Apply the median map.
        """
        self.hourly_sequence_model = hourly_sequence_model
        self.physics_features = physics_features
        self.median_map = median_map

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
            spec, self.hourly_sequence_model, self.physics_features, self.median_map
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
