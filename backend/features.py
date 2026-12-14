"""CSV parsing and model features, shared by training and by the web API."""
import csv
import io
import math
from collections import defaultdict
from datetime import date, datetime, timedelta

MIN_WEEKS = 5  # 4 previous weeks plus the one that teaches or is predicted
MAX_ROWS = 20_000
COLUMNS = {"date": ("fecha", "date"), "product": ("producto", "product"), "quantity": ("cantidad", "quantity")}


def parse_day(text):
    for pattern in ("%Y-%m-%d", "%d/%m/%Y", "%d-%m-%Y"):
        try:
            return datetime.strptime(text, pattern).date()
        except ValueError:
            pass
    raise ValueError(f"Fecha no válida: {text[:20]}")


def parse_csv(text):
    """Return (day, product, quantity) records. Error messages are shown to the shop owner."""
    text = text.lstrip("﻿")
    delimiter = ";" if ";" in text.partition("\n")[0] else ","
    reader = csv.reader(io.StringIO(text), delimiter=delimiter)
    header = [name.strip().lower() for name in next(reader, [])]
    try:
        positions = [next(header.index(name) for name in names if name in header) for names in COLUMNS.values()]
    except StopIteration:
        raise ValueError("El archivo necesita las columnas fecha, producto y cantidad.") from None

    records = []
    for line, row in enumerate(reader, start=2):
        if not any(cell.strip() for cell in row):
            continue
        if len(records) >= MAX_ROWS:
            raise ValueError(f"El archivo supera las {MAX_ROWS} filas.")
        try:
            day, product, quantity = (row[i].strip() for i in positions)
            units = float(quantity.replace(",", "."))
        except (IndexError, ValueError):
            raise ValueError(f"La fila {line} está incompleta o su cantidad no es un número.") from None
        if not product or not math.isfinite(units) or not 0 <= units <= 1_000_000:
            raise ValueError(f"La fila {line} tiene un producto vacío o una cantidad no válida.")
        records.append((parse_day(day), product[:60], units))
    if not records:
        raise ValueError("El archivo no tiene ventas.")
    return records


def weekly_series(records):
    """Return (weeks, {product: units per week}) using finished weeks only."""
    totals = defaultdict(float)
    latest = date.min
    for day, product, units in records:
        latest = max(latest, day)
        totals[(product, day - timedelta(days=day.weekday()))] += units

    first = min(week for _, week in totals)
    last = max(week for _, week in totals)
    if latest < last + timedelta(days=4):  # drop the unfinished week
        last -= timedelta(weeks=1)
    count = max(0, (last - first).days // 7 + 1)
    if count > 520:
        raise ValueError("El archivo abarca más de 10 años: revisa las fechas.")
    weeks = [first + timedelta(weeks=i) for i in range(count)]
    series = {product: [totals.get((product, week), 0.0) for week in weeks]
              for product in sorted({product for product, _ in totals})}
    return weeks, series


def scale_of(history):
    """Typical weekly volume of a product, used to make every product comparable."""
    return max(1.0, sum(history) / len(history))


def build_features(week, history):
    """Features for one product and week; history holds only previous weeks.

    Sales are expressed relative to the product's own average, so the model learns
    shapes rather than volumes and works with any shop. The model predicts a ratio:
    multiply it by scale_of(history) to get units.
    """
    scale = scale_of(history)
    lags = [units / scale for units in history[-4:][::-1]]
    return [week.isocalendar()[1], week.month, *lags, sum(lags) / 4]
