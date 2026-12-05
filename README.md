# Déjà

Weather analogue search over CRA5 (compressed ERA5 latents, VAEformer-decoded).

## Data

- Raw CRA5 compressed bitstreams and decoded latents live in S3:
  `s3://deja-weather-385440008439/` (`raw/cra5/`, `processed/cra5_latents_full/`),
  bucket region `ap-southeast-2`.
- Decoded latent shape: `(256, 72, 144)` float32 per 6-hourly timestamp,
  1979-2023 (65,744 timestamps total, ~698GB decoded).

## Code vs. execution

Code lives here, in git. Experiments that touch the decoded latents should
run on an EC2 instance in `ap-southeast-2` (same region as the bucket) to
avoid cross-region/egress transfer cost -- sync this repo's code onto the
instance before running (e.g. via `git pull` if/once this has a remote, or
by copying through the bucket's own `code/` prefix via the instance's IAM
role, no extra credentials needed either way).

## Layout

- `modules/analogue_search.py` -- k-nearest-analogue search over decoded
  latents, with `anomalize()`/`standardize()` hooks for standardized-anomaly
  comparison (climatology computation itself still TODO, see
  `load_climatology()`).
