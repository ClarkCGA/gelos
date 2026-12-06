# Changelog

All notable changes to GELOS will be documented in this file.

When releasing a new version:
1. Add an entry below under a new `## [vX.Y.Z]` heading
2. Bump `version` in `pyproject.toml` to match
3. Create a GitHub Release with the same tag (e.g., `v1.1.0`)

Downstream projects should pin to a release tag and update intentionally:
```toml
gelos = {git = "https://github.com/ClarkCGA/gelos.git", tag = "v1.0.0"}
```

## [Unreleased]

- **kNN comparison plots fit more than four legend entries.** The legend band below
  the kNN plots was sized for four experiments, so comparisons with more had the extra
  entries cut off the bottom of the image. The band (and figure height) now grows by one
  row per experiment beyond four; plots with four or fewer experiments are unchanged.

- **OlmoEarth v1.3 precomputed embeddings backend (issue #101).** New cloud-embedding
  backend `cloud_embedding.backend: olmoearth` reads Ai2's OlmoEarth v1.3 embeddings from
  the public Source Cooperative Zarr v3 store (one group per UTM zone, int8 signed-sqrt
  quantization). Values are dequantized to float32 in `[-1, 1]` with `-128` -> NaN on both
  fresh reads and cache hits; `init_args.dims: 64 | 128` selects the matryoshka 64-d head
  (bands `0:64`, half the download) or the full embedding. Default transport is HTTPS via
  fsspec/aiohttp (new optional extra `gelos[olmoearth-embeddings]`); the `s3://` mirror is
  supported through `init_args.endpoint_url` plus `gelos[alphaearth]` (s3fs). Each
  footprint is routed to exactly one zone group — the zone of a `EPSG:326NN`/`327NN` chip
  CRS, else the bbox-centre longitude — and read on the ~4 MB inner chunk rather than the
  ~512 MB shard. Zone groups are opened without dask (`chunks=None`, new
  `ZarrMosaicBackend(use_dask=...)` switch): with dask, each windowed read of the
  ~50M-chunk zone array spent ~65 s in GIL-bound graph optimisation for ~2 s of I/O,
  serialising the prefetch pool; AlphaEarth keeps dask's default chunking. Footprint cache
  files are namespaced per zone and width
  (`olmoearth_{utmNN}_d{dims}_*.tif`, lossless int8). `chunk_cache_dir` is rejected for
  this (sharded) store. Store opens (which eagerly read the coordinate arrays) and chunk
  reads retry transient network errors (connection resets, aiohttp client errors,
  timeouts, and HTTP 429/5xx responses such as `503 Service Unavailable`) with exponential
  backoff — `init_args.max_retries` (default 4) / `retry_backoff` (default 1.0 s) on both
  `ZarrMosaicBackend` and `OlmoEarthBackend` — because `data.source.coop` resets a
  connection every few minutes under 16 concurrent HTTPS readers and occasionally answers
  503 while a zone group is opened; HTTP 404/403 and programming errors (`KeyError`, ...)
  still fail immediately, and a failed open caches nothing. Every OlmoEarth footprint is resampled onto a
  grid pinned to the request bbox at 10 m (new `ZarrMosaicBackend(pin_native_grid=...)`
  switch, on for OlmoEarth zone readers, off for AlphaEarth): GELOS chip grids sit 5 m off
  the zone grid, so a `pool: mean` request (no `out_shape`) previously passed through the
  17x17 source pixels whose centres fell in the 160 m bbox — a half-pixel-offset 170 m
  window — and now yields the same 16x16 footprint-aligned window as `flatten`; the
  OlmoEarth cache version token is bumped (`olmo1` -> `olmo2`) so stale entries are
  orphaned. Years absent from the store raise; years present but not
  backfilled for a region (2017-2022 outside selected countries) come back as all-NaN
  vectors with one warning per fetch window. The shipped config sets `null_handling: zero`
  because ~3 % of chips are fully nodata in the store (water/ocean, gaps) and would
  otherwise be dropped from the analysis. Internal: `AlphaEarthBackend` now derives from
  the new `ZarrMosaicBackend` (`gelos/cloud_embeddings/backends/zarr_mosaic.py`), which
  holds the shared cache / padding / chunk-streaming machinery; its public API, cache-key
  format and behavior are unchanged (pinned by a snapshot test). New shipped config
  `configs/olmoearth_v1_3_embeddings.yaml` and a new "Cloud-embedding configs" section in
  the configuration reference documenting the `cloud_embedding` block and both backends.
- **OlmoEarth v1.3 Base backbone (issue #100).** New factories `olmoearth_v1_3_base`
  (S2) and `olmoearth_v1_3_base_s1s2` (S2+S1), both `allenai/OlmoEarth-v1_3-Base`
  (D=768; the only published v1.3 size), with configs `configs/olmoearth_v1_3_base*.yaml`.
  v1.3 keeps v1.2's 12-band S2 order, single S2 band set, band dropout (band subsets
  zero-fill as for v1.2) and pretraining normalization stats, so `gelos.normalization`'s
  `olmoearth_v1` prefix already covers it. `OlmoEarthBackbone` now falls back to
  downloading `config.json`/`weights.pth` from `allenai/<model_id>` on HuggingFace and
  `load_model_from_path` when a checkpoint is not in the installed package's `ModelID`
  enum (v1.3 is in none). **Requirement:** the v1.3 config references
  `AttentionPoolerConfig`, which no `olmoearth-pretrain` PyPI release (<=0.1.2) has;
  the Dockerfile installs the upstream main snapshot `7353d1b` with `--no-deps`, and on
  an older package the backbone raises an `ImportError` with the install hint. v1.2
  remains the default `model_id`. `requirements.txt` also pins `brotli>=1.2`: a fresh
  image build now resolves `huggingface_hub>=2`, whose vendored `httpx2` needs it, and
  the base image's `brotli` 1.1.0 made `hf_hub_download` of brotli-encoded files (e.g.
  the v1.2 `config.json`) fail with `TypeError: process() takes no keyword arguments`.
- **Analysis figures are always recreated (issue #97).** **Behavior change:**
  `run_analysis` now redraws every figure (plots and confusion matrices) from cached
  results on each run, so style, label, plot-parameter, `experiment_name`, strategy
  `title` and `figure_format` edits take effect without recomputation; previously an
  existing PNG was skipped and had to be deleted by hand. Each model now also writes
  `{run_name}_{model}_predictions.csv` (`id`, `label`, `prediction`) next to its results
  CSV so the confusion matrix can be redrawn without re-running the model (predictions
  are compared against the current chip ids and ignored when stale). The
  `.analysis_complete` marker now means "compute is done" rather than "do nothing": a
  completed config enters a figures-only pass that reads every compute step from its
  cache and skips (with a warning) anything missing; `--overwrite` still re-enters the
  run and computes missing steps. New `--no-recreate-figures` flag (`recreate_figures=False`)
  restores the old skip-everything behavior for the marker, existing plots and cached
  models. Outputs from before this change have no predictions CSV, so their confusion
  matrices are redrawn only after one `--overwrite` run back-fills it. Also fixes a
  missing space in the "plot ... already exists" log message.
- **OlmoEarth band subsets and v1 deprecation (issue #81).** `OlmoEarthBackbone`
  (`model_args.bands`) now accepts a subset of the 12 Sentinel-2 L2A bands with a v1.2
  checkpoint: absent bands are reordered into OlmoEarth's 12-band layout and set to
  exactly `0` *after* pretraining normalization, per band for the whole sample — the
  input v1.2's pretraining band dropout produced — so downstream datasets no longer
  need to synthesize fake bands. Construction emits one `UserWarning` naming the
  zero-filled bands (a stronger one when more than 3 of 12 are absent; never an error).
  Unknown band names now raise `ValueError` instead of being ignored, and the input's
  channel count must equal `len(model_args.bands)`. `build_band_reorder_index` returns
  `None` for absent bands instead of raising (new `absent_s2_bands` helper). The S2
  encoder mask's band-set dimension and the checkpoint generation are read from the
  loaded encoder's `tokenization_config` (1 band set = v1.2, 3 = v1) instead of being
  hard-coded. **Deprecated:** the OlmoEarth v1 factories `olmoearth_v1_{nano,tiny,base,
  large}` and `..._s1s2` emit a `DeprecationWarning`; they still work for the full
  12-band input, but a band subset with a v1 checkpoint raises. `OlmoEarthBackbone`'s
  default `model_id` is now `allenai/OlmoEarth-v1_2-Base`; the OlmoEarth test fixtures
  and docs were moved to v1.2.
- **kNN plot legends: no character limit; wider left margin (issue #84, follow-up).**
  Comparison-plot legend labels are no longer truncated to 25 characters
  (`_strip_common_prefix` still strips a shared prefix); since kNN legend entries are
  stacked one per line, label length is now up to the user's experiment `label`s. The
  shared kNN left margin grows from 0.6 in to 1.0 in so the `knn_gsd_plot` y-axis
  (4–5-digit km tick labels) no longer clips; all kNN figures are 0.4 in wider as a
  result.
- **kNN geographic-distance plots (issue #85).** New analysis metric `knn_geo_distance`
  (`gelos.metrics`) measures how geographically local a model's embedding neighbourhoods
  are: for each chip and each k it finds the k nearest neighbours in embedding space (the
  same brute-force Euclidean query as `knn_purity`, now shared via a private helper) and
  averages two ground-distance measures over them — `gsd_m`, the great-circle (haversine,
  R = 6 371 008.8 m) distance between chip centres in metres, and `lat_diff_deg`, the
  absolute latitude difference in decimal degrees. It is class-agnostic (no label needed)
  and writes `{prefix}_knn_geo_distance.csv` (long-form `k, measure, mean, median, q1, q3,
  n_samples`) plus `{prefix}_knn_geo_distance_per_query.csv` (`k, query_idx, chip_id,
  gsd_m, lat_diff_deg`). Chip centres come from the new `gelos.metrics.chip_centers_latlon`
  (bounds midpoint of the tracker geometry after reprojecting to EPSG:4326, or `lat`/`lon`
  / `latitude`/`longitude` columns of a CSV tracker). New comparison metric
  `knn_geo_distance_comparison` joins the per-experiment CSVs, and two new comparison
  plots — `knn_gsd_plot` (km) and `knn_lat_diff_plot` (degrees) — draw mean distance vs k
  with one line per experiment (`show_iqr`, `log_x` params) using the fixed #84 layout;
  both require `metric: knn_geo_distance_comparison` in the YAML. `run_analysis` now
  passes `chip_gdf` and `chip_indices` to every analysis metric (built-in metrics accept
  them via `**kwargs`).
- **Per-config figure folders (issue #89).** `run_analysis` now writes experiment figures
  to `{figures_base_dir}/{data_version}/{config_stem}/` instead of one flat
  `{figures_base_dir}/{data_version}/` folder, and the config stem is dropped from file
  names: `{strategy}_{layer}_{transform}_{plot}.png` and
  `{strategy}_{layer}_{model}_confusion_matrix.png` (new `gelos.analysis.build_figure_prefix`
  helper; `build_prefix` and all processed-data CSV/NPY names are unchanged). Comparison
  figures likewise drop the config-stem prefix: `comparisons/{config_stem}/{plot}.png`.
  Figures from earlier runs are not moved; they will be regenerated once in the new
  location on the next run and the old flat files can be deleted. Downstream code that
  globs `figures/{data_version}/{config}_*.png` must update to the new layout.
- **Prithvi TL backbone option (issue #78).** New wrapper `PrithviTLBackbone`
  (`gelos/backbones/prithvi_tl_backbone.py`) registers `prithvi_eo_v2_tiny_tl_coords`,
  `prithvi_eo_v2_100_tl_coords`, `prithvi_eo_v2_300_tl_coords` and
  `prithvi_eo_v2_600_tl_coords`, exposing Prithvi EO v2's time + location ("TL")
  checkpoints as a comparison axis against plain Prithvi. The wrapper consumes the
  existing `batch["timestamps"]` / `batch["location"]` side-channel via
  `set_batch_timestamps` / `set_batch_location` (so `location` now has a consumer) and
  forwards them explicitly as `temporal_coords` / `location_coords` to the terratorch TL
  encoder — terratorch's stock `prithvi_eo_v2_*_tl` names run in gelos but silently drop
  the TL embeddings, hence the separate `_coords` names (which keep the `prithvi_eo_v2`
  prefix so Prithvi's pretraining normalization is injected unchanged). Fail-loud
  contract: a dataset that does not override both `_get_timestamps` and `_get_location`,
  or a shape mismatch, raises `ValueError` — TL is never silently skipped. Canonical
  `[year, month, day]` dates are converted to Prithvi's `[year, day_of_year]` by the new
  pure helper `calendar_to_prithvi_temporal_coords`. Works under `TemporalWrapper`
  (4D b-major flatten; recommended, matches the plain Prithvi token layout) and on 5D
  input when `T == model_args.num_frames`. Adds `configs/prithvi_eo_v2_300_tl.yaml` and
  its no-TL control `configs/prithvi_eo_v2_300.yaml`. Defaults and existing backbones
  are unchanged.

## [v0.7.0] - 2026-09-30

- **DINOv3 backbones (issue #16).** New `gelos.backbones.dinov3_backbone` registers
  `dinov3_vitb16_pretrained` (web LVD-1689M ViT-B/16) and `dinov3_vitl16_sat_pretrained`
  (satellite SAT-493M ViT-L/16) in terratorch's backbone registry; registration happens on
  `import gelos.generation`. Pretrained weights are resolved at first run from a local
  checkpoint (per-variant env var), `torch.hub`, or the gated `facebook/dinov3-*`
  HuggingFace repos (requires `HF_TOKEN`; the transformers-format `model.safetensors` is
  converted to the hub layout on download). Configs must list S2 bands in RED, GREEN, BLUE
  order. Adds `termcolor` and `safetensors` as core dependencies.
- **Clip-and-stretch normalization for DINOv3.** New `GELOSDataModule`/`GELOSDataSet` param
  `clip_range_bands: dict[str, dict[str, list[float]]] | None` clips bands to a fixed
  `[min, max]` at load time (after any dB conversion), e.g.
  `{"S2L2A": {"RED": [0.0, 2500.0]}}`. `gelos.normalization` registers DINOv3 specs that
  clip S2 RGB to `[0, 2500]` DN and fold the `/2500` stretch into the z-score stats
  (ImageNet stats for web variants, SAT-493M stats for `dinov3_vitl16_sat`), with
  `set_nodata: 0`.
- **Embedding Parquet stored as float32.** `LenientEmbeddingGenerationTask.write_parquet`
  now writes the embedding column as nested `float32` lists (stock terratorch promoted to
  float64), with dictionary encoding disabled and `zstd` compression — roughly halving
  embedding storage. `gelos.extraction` is dtype-agnostic, so downstream analysis is
  unaffected, but external readers of the Parquet files will see `float32`.
- **Fixed-size kNN comparison plots (issue #84).** `knn_purity_plot`,
  `knn_purity_distribution_plot` and `knn_purity_violin_distribution_plot` now share one
  layout: the figure size depends only on the facet grid shape (margins fixed in
  inches), the legend is stacked one entry per line in a reserved band below the plots
  (room for four experiments) instead of a side-by-side legend outside the canvas, and
  files are saved at a fixed dpi without `bbox_inches="tight"`, so images of the same
  grid shape are pixel-identical in size regardless of experiment count or name length.
  Facets in all three plots now share their x and y axes. The distribution/violin
  plots drop `constrained_layout` and size their width per column (`6 in`, unchanged
  for the default two-column grid).

## [v0.6.0] - 2026-09-29

- **OlmoEarth nodata input mask + masked pooling.** Follow-up to the `nodata_value` /
  `set_nodata` remap below (#81): the datamodule's `NoDataRemap` now also attaches the
  raw-batch detection mask to the batch as `batch["nodata_mask"]`
  (`gelos.gelosdatamodule.NODATA_MASK_KEY`; `{modality: BoolTensor}` for dict batches, a
  single tensor otherwise), and `LenientEmbeddingGenerationTask.predict_step` pops it and
  stashes it on the backbone via `set_batch_nodata_mask` / `clear_batch_nodata_mask`,
  mirroring the `timestamps` side-channel (a no-op for Prithvi/TerraMind). `OlmoEarthBackbone`
  gains `mask_nodata` (default `true`) and `nodata_patch_threshold` (default `0`): a patch
  containing any nodata pixel (any band, per timestep; a value in `(0, 1]` instead requires
  that fraction) is flagged
  `MaskValue.MISSING`, so the encoder removes it before attention (the encoder is then run
  with `fast_pass=False` and its attention mask enabled, so zero-padded batch-mates cannot
  leak into attention), and every pooling step (band-set, S1/S2 fusion, spatial, temporal)
  becomes a masked mean over valid tokens. `spatial_pooling` additionally accepts `"mean"`
  (masked mean over the whole token grid per timestep: `(B, T, D)` with `temporal_pooling:
  keep`, `(B, 1, D)` with `mean`) so every sample yields a same-size vector. Masked grid
  positions are zero vectors; fully-masked samples are encoded unmasked with a warning.
  `gelos.normalization` now registers `set_nodata: 0` for Prithvi, TerraMind and OlmoEarth
  and injects it only when the config sets `nodata_value` (superseding the "not yet
  registered" note in the entry below), so downstream configs only need the dataset's
  nodata value. Documented in the configuration reference.
- **Dataset-side acquisition timestamps and chip location (issue #79).** Two new
  optional, non-abstract hooks on `GELOSDataSet`: `_get_timestamps(index)` returns a
  canonical `(T, 3)` integer `[year, month, day]` array (month 1–12, one row per
  timestep of the primary temporal sensor) that flows into `batch["timestamps"]`
  `(B, T, 3)` and into any backbone exposing `set_batch_timestamps`; and
  `_get_location(index)` returns a `(2,)` float `[lat, lon]` array that flows into
  `batch["location"]` `(B, 2)`, dispatched generically to any backbone exposing
  `set_batch_location`. OlmoEarth converts the canonical dates to its own
  `[day, month_index, year]` packing internally (new pure helper
  `calendar_to_olmoearth_timestamps`); no current backbone consumes `location` — it is
  groundwork for a future Prithvi TL wrapper. Both hooks default to `None`, so
  existing subclasses are unaffected. **Breaking format note:** `batch["timestamps"]`
  is now canonical calendar `[year, month, day]`, no longer OlmoEarth's
  `[day, month_index, year]` — no in-repo producers of the key existed, but anyone who
  hand-crafted the old packing must switch (a plausibility `UserWarning` fires on
  old-format-looking tensors).
- **Nodata pixel remapping in `GELOSDataModule`.** New `nodata_value` / `set_nodata` init
  args (must be set together) remap on-disk nodata sentinels so the model receives a chosen
  value instead of a normalized sentinel. Detection runs on the raw batch (the sentinel,
  e.g. `-999`, is only exactly matchable before z-scoring); the write runs AFTER the
  normalization aug, so with `nodata_value: -999, set_nodata: 0` the model sees exactly `0`
  at nodata positions, not `(0 - mean) / std`. Implemented as a `NoDataRemap` wrapper
  around whichever aug is active (`Normalize`, `MultimodalNormalize`, or `IdentityAug`
  for `normalize: false`). Scalars apply to every modality; `{modality: value}` dicts mask
  only their listed modalities (dicts are rejected for single-tensor batches, i.e.
  `concat_bands: true`, where modality boundaries are unknown). Construction fails fast
  on unknown modality keys or a `set_nodata` dict missing a masked modality, and logs a
  warning when a masked modality also appears in `db_scale_bands` or `perturb_bands`
  (those per-sample steps run first and corrupt the sentinel). Per-model target values
  are not yet registered in `gelos.normalization`, so both keys must currently be set
  explicitly per config. Documented in the configuration reference (#81).
- **OlmoEarth v1.2 backbones.** New terratorch factory functions
  `olmoearth_v1_2_{nano,tiny,small,base}` (Sentinel-2 only) and `..._s1s2` (S2+S1),
  registered in `BACKBONE_REGISTRY`, with hidden dims 128/192/384/768. New shipped
  configs `configs/olmoearth_v1_2_*.yaml`. v1.2 adds a `small` (D=384) size and drops
  `large`; it reuses v1's band order and pretraining normalization statistics unchanged,
  so `gelos/normalization.py` (prefix-matched to `olmoearth_v1`) already covers the new
  names. Bumps `olmoearth-pretrain>=0.1.1` (the first release exposing the v1.2 `ModelID`
  entries).

## [v0.5.0] - 2026-07-21

Entries below were recorded without per-release headings and may include changes
first shipped in earlier v0.3.x/v0.4 tags.

- **Renamed "raw pixels" to "spectral bands"** throughout the library for clarity.
  **Breaking** for configs and code that reference the old name.
- **Analysis completion markers.** `run_analysis` now writes a `.analysis_complete` marker
  (mirroring generation's `.embeddings_complete`) and skips fully-completed configs on
  re-runs. Model runs (`knn`/`linear_probe`/`random_forest`) now also skip individually
  when their results CSV and confusion-matrix figure already exist, closing the one gap in
  the per-step caching (embeddings, transforms, metrics, and plots already skipped). New
  `--overwrite` flag on `python -m gelos.analysis` re-enters completed runs; per-step
  caches still apply, so only missing artifacts are recomputed — delete cached outputs for
  a full redo.
- **Model-matched normalization by default in `gelos.generation`.** New module
  `gelos.normalization` maps backbone names to their pretraining statistics (Prithvi EO V2,
  TerraMind v1 — imported from terratorch with hard-coded fallbacks) and required scale
  conversions, and `setup_embedding_run` now injects them into the datamodule config:
  Prithvi/TerraMind get their pretraining `means`/`stds` (plus `db_scale_bands` for
  TerraMind S1, whose stats are in dB), OlmoEarth gets `normalize: false` (its backbone
  normalizes internally). Rationale: frozen encoders should see inputs normalized the way
  they were pretrained, not with dataset statistics. Keys set explicitly under
  `data.init_args` always win; unregistered models fall back to dataset statistics; a
  registered model with a configured band that has no pretraining stat raises (override
  with explicit `means`/`stds`).
- **Fix: silent normalization no-op in `GELOSDataModule`.** Stats were only looked up on
  lowercase `means`/`stds` dataset-class attributes, so downstream classes defining uppercase
  `MEANS`/`STDS` (e.g. gelos-lc's `GELOSLCDataSet`) silently resolved every band to mean 0.0 /
  std 1.0, making `Normalize`/`MultimodalNormalize` an identity — models received raw pixel
  values. Resolution order is now: explicit `means`/`stds` args → lowercase `means`/`stds`
  class attrs → uppercase `MEANS`/`STDS` class attrs → default 0.0/1.0, and a loud
  `logger.warning` is emitted when a modality resolves entirely to defaults.
- New `GELOSDataModule` param `normalize: bool = True`: when `false` (and no custom `aug`),
  `self.aug` is an identity — for backbones that apply their own pretraining normalization
  internally (e.g. OlmoEarth).
- New `GELOSDataModule`/`GELOSDataSet` param `db_scale_bands: dict[str, list[str]] | None`:
  converts the listed bands from linear power to decibels (`10 * log10(clip(x, 1e-10))`) at
  load time, before perturbation and transforms (e.g. `{"S1RTC": ["VV", "VH"]}`).
- **Fix: OlmoEarth S1 scale mismatch + missing pretraining normalization.** The dataset's
  S1RTC chips are linear-power gamma0 but OlmoEarth was pretrained on dB-scale S1, and its
  pretraining data loader (not the encoder) normalized all inputs. New
  `OlmoEarthBackbone`/factory arg `apply_pretraining_normalization: bool = True` replicates
  that data-loader normalization exactly inside `forward_features`: S1 raw linear power →
  clip `1e-10` → `10*log10` → per-band mean±2σ min-max; S2 raw DN (0–10000) → per-band
  mean±2σ min-max. Stats are read from the installed `olmoearth_pretrain` package's
  `norm_configs/computed.json` (hard-coded fallback included). **Breaking for OlmoEarth
  configs**: inputs must now be RAW sensor scale — set `normalize: false` under
  `data.init_args` (done in the shipped `configs/olmoearth_v1_*.yaml`) and do not apply
  `db_scale_bands` to S1 for this backbone.
- OlmoEarth `temporal_pooling` option on `OlmoEarthBackbone` (`model_args.temporal_pooling`):
  `mean` (default, unchanged behavior) averages tokens over timesteps; `keep` returns
  per-timestep tokens flattened time-major to `(B, T*H'*W', D)`, matching the Prithvi
  token layout so strided `slice_args` extraction strategies can compare single-timestep
  vs. all-timestep features.
- OlmoEarth `spatial_pooling` option on `OlmoEarthBackbone` (`model_args.spatial_pooling`):
  optional integer factor that average-pools the output token grid over non-overlapping
  `s×s` neighborhoods after encoding, so each token covers `(s*patch_size)²` pixels.
  With `patch_size: 4, spatial_pooling: 4`, OlmoEarth tokens cover the same 16×16-pixel
  footprint (and use the same token indices) as Prithvi/TerraMind patches.
- **OlmoEarth backbone moved to library-level package**: `gelos/backbones/olmoearth_backbone.py`
  replaces the old `models/olmoearth_backbone.py` + `custom_modules/` approach. The backbone now
  self-registers when `gelos.generation` is imported — no file placement in the working directory
  is required. Library users no longer need to maintain a `custom_modules/` package or add
  `models/` to `PYTHONPATH` to use OlmoEarth. The `custom_modules/` directory is now reserved
  exclusively for user-defined per-project backbones. **Migration**: update any direct
  `from models.olmoearth_backbone import ...` imports to
  `from gelos.backbones.olmoearth_backbone import ...`.
- OlmoEarth S1+S2 combined embedding support: new `bands_s1` parameter on `OlmoEarthBackbone` enables Sentinel-1 alongside Sentinel-2; new factory functions `olmoearth_v1_{nano,tiny,base,large}_s1s2` registered in `BACKBONE_REGISTRY`; new configs `configs/olmoearth_v1_{size}_s1s2.yaml`. **S1 data must be in decibel scale.** Backward compatibility: existing S2-only configs require no changes.
- Fix: `MaskedOlmoEarthSample` now receives explicit `sentinel2_l2a_mask` (shape `(B,H,W,T,3)`) as required by the OlmoEarth API.
- OlmoEarth (`olmoearth_v1_base`) is now selectable as a terratorch-compatible
  backbone via YAML (`model: olmoearth_v1_base`). Adds an in-process wrapper
  registered through `gelos.backbones.olmoearth_backbone` and example configs.
  `olmoearth-pretrain` is now a core gelos dependency. The wrapper is
  Sentinel-2 L2A only, requires the full 12-band S2L2A set (reordered to OlmoEarth's
  expected order), and uses constant dummy per-timestep timestamps (`[15, 0, 2020]`)
  as a documented limitation. The obsolete cloud-embeddings `OlmoEarthBackend` stub
  was removed in favor of this approach.
- `knn_purity_violin_distribution_plot` comparison plot: a violin-plot alternative
  to `knn_purity_distribution_plot` for the KNN per-query purity distribution.
  Draws a *split* violin (one half per group) when exactly two experiments are
  compared, and side-by-side single violins otherwise. The mode can be forced via
  the `split` param. Means are marked with a diamond and medians with a short line,
  matching the box-plot variant. Consumes the same
  `knn_purity_per_query_comparison` metric output, so YAML configs must set
  `metric: knn_purity_per_query_comparison` on the plot entry. A new `split_pairs`
  param (list of 2-element experiment-name lists) renders each pair as a
  side-by-side split violin per k, with any unpaired experiments drawn as single
  violins; pairs naming a missing experiment are warned about and skipped.
  `split_pairs` takes precedence over `split`.

## [v1.0.0] - 2026-03-23

Initial public release.

- `GELOSDataSet` abstract base class for multi-modal, multi-temporal geospatial chip datasets
- `GELOSDataModule` Lightning DataModule for inference (predict-only)
- Embedding generation via TerraTorch `EmbeddingGenerationTask` with YAML-driven configs
- Embedding extraction with configurable token slicing (`slice_args`)
- Transform registry: t-SNE, PCA
- Plot registry: t-SNE scatter plots colored by category
- Model registry: KNN, linear probe, random forest (all with stratified k-fold CV)
- Config-driven analysis pipeline (`run_analysis`) with caching
- Typer CLI entry points for generation and analysis
- Band perturbation and repetition support
- MkDocs documentation site
