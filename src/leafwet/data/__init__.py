"""Data layer: download/verification, loaders with leakage guards, cleaning, features, splits.

Every reader of training data goes through the leakage guards defined here, which only accept
allowed (station, year) pairs: training stations and training years.
"""
