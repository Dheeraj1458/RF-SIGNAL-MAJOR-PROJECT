"""Dataset management: RadioML loading, statistics, splits, processed cache, uploads.

Modules
-------
radioml     safe loader + structure inspection for RadioML 2016.10a (.pkl)
statistics  dataset statistics computed from the loaded arrays
splits      stratified train/val/test splitting and leakage checks
store       on-disk processed cache (memory-mapped .npy) and path safety
ingest      background ingestion job that ties the above together
uploads     validation/parsing of user-uploaded I/Q files
"""
