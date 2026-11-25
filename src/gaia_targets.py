import argparse
import csv
from pathlib import Path
from xml.etree import ElementTree as ET


def main():
    parser = argparse.ArgumentParser(description="Export public Kepler target positions as a TAP upload table.")
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    targets = {}
    with args.source.open(encoding="utf-8-sig", newline="") as handle:
        for row in csv.DictReader(handle):
            if row["ra"] and row["dec"]:
                position = (float(row["ra"]), float(row["dec"]))
                kepid = int(row["kepid"])
                if targets.setdefault(kepid, position) != position:
                    raise ValueError(f"Inconsistent coordinates for KIC {kepid}")
    root = ET.Element("VOTABLE", version="1.3", xmlns="http://www.ivoa.net/xml/VOTable/v1.3")
    table = ET.SubElement(ET.SubElement(root, "RESOURCE"), "TABLE")
    for field, datatype in (("kepid", "long"), ("ra", "double"), ("dec", "double")):
        ET.SubElement(table, "FIELD", name=field, datatype=datatype)
    data = ET.SubElement(ET.SubElement(table, "DATA"), "TABLEDATA")
    for kepid, (ra, dec) in sorted(targets.items()):
        record = ET.SubElement(data, "TR")
        for value in (kepid, ra, dec):
            ET.SubElement(record, "TD").text = str(value)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    ET.ElementTree(root).write(args.output, encoding="utf-8", xml_declaration=True)
    print(f"Exported {len(targets)} public Kepler target coordinates.")


if __name__ == "__main__":
    main()
