"""Generate invented daily sales, used as the public sample file.

Usage: python ml/synthetic.py frontend/ejemplo.csv
"""
import csv
import random
import sys
from datetime import date, timedelta

PRODUCTS = {"Arroz 1 kg": 9, "Aceite 1 L": 5, "Leche evaporada": 14, "Azúcar 1 kg": 7,
            "Fideos 500 g": 6, "Agua 625 ml": 11, "Detergente 500 g": 3, "Galletas surtidas": 8}


def main(path):
    random.seed(7)
    start = date(2026, 9, 7)
    with open(path, "w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["fecha", "producto", "cantidad"])
        for offset in range(98):
            day = start + timedelta(days=offset)
            boost = 1.4 if day.weekday() >= 4 else 1.0
            for product, average in PRODUCTS.items():
                units = round(random.gauss(average * boost, average * 0.35))
                if units > 0:
                    writer.writerow([day.isoformat(), product, units])


if __name__ == "__main__":
    main(sys.argv[1])
