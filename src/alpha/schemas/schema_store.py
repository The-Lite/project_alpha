from enum import Enum


class Store(str, Enum):
    ECOMAX = "EcoMax"
    FAMILIPRIX = "FamiliPrix"
    MARCHE_RUISSEAU = "Marche_Ruisseau"
    PANIER_CENTRAL = "Panier_Central"
    RABAIS_PLUS = "Rabais_Plus"
