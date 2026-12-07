# Frozen Test-Set Selection

The formal test split was selected from the public trichromatic metadata before image content, reconstructions, or evaluation metrics were inspected.

Eligibility required `SceneNum >= 0063`, `Timezone = indoor`, and `Illumination = white`. Within the object and scene content strata, eligible records were ordered by the SHA-256 rule recorded verbatim in `selection_frozen.json`. The first eight object records and first two scene records became the formal test set. The next record in each stratum was frozen as an integrity-failure-only replacement.

The formal IDs are `1750`, `0432`, `0371`, `1410`, `0369`, `1742`, `0968`, `1758`, `0202`, and `0450`. The ordered replacements are `1745` for the object stratum and `1378` for the scene stratum.

The replacement rule cannot be activated because of reconstruction quality. `SHA256SUMS.csv` and `validation_report.json` provide file-level integrity evidence. No dataset arrays or masks are redistributed in this code archive.
