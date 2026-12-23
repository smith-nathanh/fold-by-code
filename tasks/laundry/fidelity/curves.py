"""Generate a mesh comparison plot from the pad study without a plotting dependency."""
import argparse
import csv
from pathlib import Path


def plot(source, output):
    with source.open() as stream:
        rows = list(csv.DictReader(stream))
    lines = ['<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 960 400" role="img">',
             '<title>Pad normal force at matched closure, 10 and 20 mm mesh</title>',
             '<rect width="960" height="400" fill="#f7f8fb"/>',
             '<g font-family="system-ui,sans-serif" font-size="13" fill="#243249">',
             '<text x="34" y="35" font-size="21" font-weight="600">Does a finer mesh change the squeeze?</text>',
             '<text x="34" y="62">Normal force per pad (N) during closure</text>']
    styles = [("nedo-area", "#ac540e", "Rest area"), ("nedo-pad", "#13689c", "Projected area")]
    for j, (model, colour, title) in enumerate(styles):
        for i, mesh in enumerate((20, 10)):
            x = 510+225*i
            y = 27+24*j
            dash = ' stroke-dasharray="6 4"' if i else ''
            lines.append(f'<path d="M{x} {y} h32" stroke="{colour}" stroke-width="3"{dash}/>')
            lines.append(f'<text x="{x+40}" y="{y+5}">{title}, {mesh} mm</text>')
    for col, layers in enumerate((1, 2, 4)):
        x = 58+302*col
        lines.append(f'<text x="{x}" y="102" font-size="16" font-weight="600">'
                     f'{layers} layer{"s" if layers > 1 else ""}</text>')
        for n in range(6):
            y = 326-38*n
            lines.append(f'<path d="M{x} {y} h254" stroke="#d6dee8"/>')
            lines.append(f'<text x="{x-19}" y="{y+4}">{n}</text>')
        for label in (0, .6, 1.2, 1.8, 2.4):
            lines.append(f'<text x="{x+254*label/2.4:.2f}" y="349" text-anchor="middle">{label}</text>')
        for model, colour, _ in styles:
            for mesh in (20, 10):
                data = [r for r in rows if r["backend"] == model and int(r["mesh_mm"]) == mesh
                        and int(r["layers"]) == layers and int(r["step"]) < 5]
                if len(data) != 5:
                    raise ValueError("incomplete compression series")
                pts = ' '.join(f'{x+254*float(r["closure_mm"])/2.4:.2f},{326-38*float(r["normal_N"]):.2f}'
                               for r in data)
                dash = ' stroke-dasharray="6 4"' if mesh == 10 else ''
                lines.append(f'<polyline points="{pts}" fill="none" stroke="{colour}" stroke-width="3"{dash}/>')
    lines.append('<text x="480" y="383" text-anchor="middle">Closure past nominal contact (mm)</text></g></svg>')
    output.write_text("\n".join(lines)+"\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("source", type=Path)
    p.add_argument("output", type=Path)
    args = p.parse_args()
    plot(args.source, args.output)
