# External data declaration

These geographic sources are used only by the optional research-harness feature experiments.
The corresponding model flags default to `false`.

## Joly climate typology

- Source: Joly D. et al. (2010), *Les types de climats en France, une construction spatiale*.
- URL: <https://journals.openedition.org/cybergeo/26885?file=1>
- Raster source and checksum: documented in `configs/stations_climate.yaml`.
- Use: one-hot climate-region features when `climate_region_feature` is enabled. Test-station
  labels follow the hackathon subject where it differs from the raster.

## Natural Earth coastline

- Source: Natural Earth 10m Physical Vectors, `ne_10m_coastline.zip`, version 4.1.0.
- URL: <https://naciscdn.org/naturalearth/10m/physical/ne_10m_coastline.zip>
- SHA-256: `bfa04cdbcbef07ef90dfca1dabb48062eca29900a113df0f389303e255484017`
- Terms: public domain, <https://www.naturalearthdata.com/about/terms-of-use/>.
- Use: derive `configs/station_coast_distance.csv` from the station coordinates only. The training
  and prediction code reads that small derived table; it does not fetch coastline data. The
  optional `coast_distance_feature` adds log distance to the nearest coastline and indicators for
  distances within 25 km and 100 km.
- Derivation: `scripts/derive_station_coast_distance.py`. The coastline is generalized, so the
  distances are intended as broad coastal-exposure features, not precise property measurements.

No weather observations or leaf-wetness targets from test stations or test years are used to make
these features.
