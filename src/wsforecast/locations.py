"""Algerian locations (approximate city-centre coordinates, degrees).

The first 12 entries are spread over the coast, Tell, high plateaus and Sahara, so the default
12-location run still covers every climate zone. The full list has 48 entries.
"""
from __future__ import annotations

# (name, lat, lon)
LOCATIONS: list[tuple[str, float, float]] = [
    ("Alger", 36.75, 3.06), ("Oran", 35.70, -0.63), ("Constantine", 36.37, 6.61),
    ("Annaba", 36.90, 7.77), ("Tlemcen", 34.88, -1.32), ("Setif", 36.19, 5.41),
    ("Biskra", 34.85, 5.73), ("Djelfa", 34.67, 3.26), ("Ghardaia", 32.49, 3.67),
    ("Bechar", 31.62, -2.22), ("Tamanrasset", 22.79, 5.52), ("Illizi", 26.51, 8.48),
    ("Tizi Ouzou", 36.71, 4.05), ("Bejaia", 36.75, 5.06), ("Skikda", 36.88, 6.91),
    ("Jijel", 36.82, 5.77), ("Mostaganem", 35.93, 0.09), ("Chlef", 36.16, 1.33),
    ("Medea", 36.26, 2.75), ("Blida", 36.47, 2.83), ("Bouira", 36.37, 3.90),
    ("Batna", 35.56, 6.17), ("Tebessa", 35.40, 8.12), ("Guelma", 36.46, 7.43),
    ("Souk Ahras", 36.29, 7.95), ("Mila", 36.45, 6.26), ("Saida", 34.83, 0.15),
    ("Tiaret", 35.37, 1.32), ("Sidi Bel Abbes", 35.19, -0.63), ("Mascara", 35.40, 0.14),
    ("Relizane", 35.74, 0.56), ("Laghouat", 33.80, 2.88), ("El Bayadh", 33.68, 1.02),
    ("Naama", 33.27, -0.31), ("M'Sila", 35.71, 4.54), ("Barika", 35.39, 5.37),
    ("Ouargla", 31.95, 5.32), ("El Oued", 33.37, 6.86), ("Touggourt", 33.10, 6.06),
    ("Adrar", 27.87, -0.29), ("Timimoun", 29.26, 0.23), ("In Salah", 27.20, 2.48),
    ("Tindouf", 27.67, -8.15), ("Djanet", 24.55, 9.48), ("Beni Abbes", 30.13, -2.17),
    ("El Menia", 30.58, 2.88), ("Khenchela", 35.43, 7.14), ("Tissemsilt", 35.61, 1.81),
]


def get_locations(n: int) -> list[tuple[str, float, float]]:
    if not 2 <= n <= len(LOCATIONS):
        raise ValueError(f"n_locations must be in [2, {len(LOCATIONS)}], got {n}")
    return LOCATIONS[:n]
