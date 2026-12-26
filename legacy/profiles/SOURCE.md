# Pilot inputs

Use the same 2012–2013 Ausgrid solar home electricity records as the expanded study.
The data source is described by Ratnam et al. (2017), https://doi.org/10.1080/14786451.2015.1100196.
Use the package-level restore_inputs.py with the original annual file supplied as 2012.csv.

The pilot takes the first 60,000 lines, skips the last potentially incomplete household and applies the quality checks in prepare_au.py. The first 31 eligible households form the pilot panel. The next eligible household supplies the replacement series. The influence test locates the pilot profile with the highest half-hour load locally. Keep all locally created files private, including intermediate archives and quality-control records.
