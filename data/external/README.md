# External timing checks

Run `.venv/bin/python -m resolution.external_timing --out results/external_timing_replica` from the package root. The analysis checks the table and supplement hashes and reads the two lag settings from the saved development models.

## Human peak times

Brobbin et al., Table 2, reports time from the end of drinking to each measured peak, in minutes. The local CSV contains only the public participant index and three time columns. The 32 rows were extracted from the Kent manuscript and cross-checked against the final article XML. All numeric cells agree. Missing values are dashes in the manuscript and blanks in the final XML. P27 has no Skyn value and P30 has no BARE value. A 15-minute reference cadence and a 210-minute observation window limit peak-time precision. The fixed-lag calculation uses the recorded wearable peak minus the previously fitted lag, without clipping inferred times at zero. The published endpoints do not provide waveforms for running the chamber inverse.

[Journal paper](https://doi.org/10.1093/alcalc/agad068) · [Final article XML](https://www.ebi.ac.uk/europepmc/webservices/rest/PMC12461868/fullTextXML) · [Kent manuscript](https://kar.kent.ac.uk/103457/2/Accuracy%20of%20transdermal%20alcohol%20monitoring%20devices%20in%20a%20laboratory%20setting_revised%20tracked%20changes%5B27%5D.pdf)

## Sensor-only headspace

Mirzakhaninafchi et al., Data S1. Save the publisher archive as `data/raw/headspace/supplement.zip`. SHA-256 is `e2a6d1b2ca7e3a2f6d0862279a3478613824a4f577f7222e4463ef6fa41af781`. We use the 121 pre-alignment minute bins from EtOH2. The paired after-alignment file section represents the same recording. We compare levels, first differences, fractional onset and peak within the authors' 15–45 minute response window. The MQ-3 is a timing proxy and the sensor clocks are asynchronous. This analysis can distinguish operational delay definitions within this configuration. It cannot partition physiology, mixing, clock offset and individual device latency.

[Study](https://doi.org/10.3390/s26216949) · [Publisher archive](https://mdpi-res.com/d_attachment/sensors/sensors-26-06949/article_deploy/sensors-26-06949-s001.zip)
