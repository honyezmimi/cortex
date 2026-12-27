"""Two synthetic independent-row problems with deliberately noisy outcomes."""
import csv
import random
from pathlib import Path

r = random.Random(107)
def write(name, headers, rows):
    with Path("docs", name+".csv").open("w", newline="") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(headers.split())
        writer.writerows(rows)


def shipments():
    for i in range(600):
        distance = r.randrange(10, 910)
        weather = r.choice(["Clear", "Clear", "Rain", "Storm"])
        load = r.randrange(25, 101)
        promised = r.choice([12, 24, 36, 48])
        actual = 2 + distance/42 + (load>80)*9 + {"Clear":0,"Rain":4,"Storm":14}[weather] + r.gauss(0,4)
        yield i, distance, weather, load if r.random()>.04 else "", promised, "Late" if actual>promised else "On time"


def sales():
    for i in range(600):
        footfall = r.randrange(40, 401)
        price = r.randrange(10, 71)
        promotion = r.choice(["None", "None", "Display", "Voucher"])
        weekend = r.choice(["Yes", "No"])
        units = footfall * (.42 - price*.004 + {"Display":.08,"Voucher":.15,"None":0}[promotion])
        yield i,footfall,price,promotion,weekend,max(0,round(units+12*(weekend=="Yes")+r.gauss(0,7)))


write("shipments", "shipment_id distance_km weather load_pct promised_hours delivery", shipments())
write("sales", "shop_id expected_visitors price promotion weekend units_sold", sales())
