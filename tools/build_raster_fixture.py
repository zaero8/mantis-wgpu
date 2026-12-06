"""Add render lumps to the original Mantis calibration room.

Copy point and body collision data verbatim so the same trajectory is
available to the CPU reference and the raster pipeline.
"""
from itertools import product
from pathlib import Path
import struct


def build(source):
    directory = [struct.unpack_from("<ii", source, 4 + 8 * i) for i in range(15)]
    lumps = [source[offset:offset + length] for offset, length in directory]
    bounds = [(-48, 64), (-48, 48), (0, 128)]
    vertices = list(product(*bounds))
    edges = [(0, 0)]
    surfedges, faces, texinfo = [], [], []
    samples = bytearray()

    for axis, (low, high) in enumerate(bounds):
        other = [i for i in range(3) if i != axis]
        axes = [[float(i == j) for i in range(3)] + [0.] for j in other]
        texinfo.append(struct.pack("<8fii", *axes[0], *axes[1], 0, 0))
        for side, coordinate in enumerate((low, high)):
            corner_ids = []
            for a, b in ((0, 0), (1, 0), (1, 1), (0, 1)):
                point = [0, 0, 0]
                point[axis] = coordinate
                point[other[0]] = bounds[other[0]][a]
                point[other[1]] = bounds[other[1]][b]
                corner_ids.append(vertices.index(tuple(point)))
            first = len(surfedges)
            for start, end in zip(corner_ids, corner_ids[1:] + corner_ids[:1]):
                # Exercise the signed surfedge path for alternating edges.
                reversed_edge = len(edges) % 2 == 0
                surfedges.append(-len(edges) if reversed_edge else len(edges))
                edges.append((end, start) if reversed_edge else (start, end))
            faces.append(struct.pack("<HHiHH4Bi", 2 * axis + side, 0, first, 4, axis,
                                     0, 255, 255, 255, len(samples)))
            columns, rows = (
                -(-bounds[i][1] // 16) - bounds[i][0] // 16 + 1 for i in other
            )
            samples.extend(200 + 4 * ((x + y + axis) % 8)
                           for y in range(rows) for x in range(columns))

    mips = []
    for side in (16, 8, 4, 2):
        mips.append(bytes(90 + 115 * ((2 * x // side) ^ (2 * y // side))
                          for y in range(side) for x in range(side)))
    texture_header = struct.pack("<16s6I", b"mantis_checks", 16, 16, 40, 296, 360, 376)
    lumps[2] = struct.pack("<ii", 1, 8) + texture_header + b"".join(mips)
    lumps[3] = b"".join(struct.pack("<3f", *v) for v in vertices)
    lumps[4] = b"\x01"
    lumps[6] = b"".join(texinfo)
    lumps[7] = b"".join(faces)
    lumps[8] = samples
    leaves = bytearray(lumps[10])
    struct.pack_into("<i6hHH", leaves, 28 + 4, 0, -48, -48, 0, 64, 48, 128, 0, len(faces))
    lumps[10] = leaves
    lumps[11] = b"".join(struct.pack("<H", i) for i in range(len(faces)))
    lumps[12] = b"".join(struct.pack("<2H", *edge) for edge in edges)
    lumps[13] = b"".join(struct.pack("<i", index) for index in surfedges)
    models = bytearray(lumps[14])
    struct.pack_into("<ii", models, 56, 0, len(faces))
    lumps[14] = models
    # Keep the explicit calibration spawn available when opened as --map.
    lumps[0] = (b'{\n"classname" "worldspawn"\n}\n'
                b'{\n"classname" "info_player_start"\n"origin" "0 0 24.03125"\n"angle" "0"\n}\n\0')

    header = bytearray(struct.pack("<i", 29))
    payload = bytearray()
    for data in lumps:
        header.extend(struct.pack("<ii", 124 + len(payload) if data else 0, len(data)))
        payload.extend(data)
    return header + payload


if __name__ == "__main__":
    fixtures = Path(__file__).resolve().parents[1] / "crates/mantis_lab/fixtures"
    data = build((fixtures / "calibration_room.bsp").read_bytes())
    (fixtures / "calibration_room_raster.bsp").write_bytes(data)
