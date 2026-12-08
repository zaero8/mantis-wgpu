"""Generate the two asset-free BSP29 halls for the scripted depth experiment."""

from pathlib import Path
import struct

from build_corridor import make_tree, transformed_bounds

ROOM = ((-64, 384), (0, 128), (-224, 224))
TRAIN = (
    ((112, 120), (0, 96), (-188, -100)),
    ((192, 200), (0, 100), (-88, -8)),
    ((144, 152), (0, 92), (8, 88)),
    ((224, 236), (0, 88), (100, 188)),
)
HELD_OUT = (((256, 268), (0, 78), (-42, 42)),)
TILE = 64


def quake(vector):
    x, y, z = vector
    return x, -z, y


def noise(x, y, scale, seed):
    period = TILE // scale
    cx, dx = divmod(x, scale)
    cy, dy = divmod(y, scale)

    def cell(column, row):
        number = ((column % period) * 0x9E3779B1
                  ^ (row % period) * 0x85EBCA77 ^ seed * 0xC2B2AE3D) & 0xFFFFFFFF
        number = ((number ^ (number >> 16)) * 0x7FEB352D) & 0xFFFFFFFF
        number = ((number ^ (number >> 15)) * 0x846CA68B) & 0xFFFFFFFF
        return (number ^ (number >> 16)) >> 24

    a = cell(cx, cy) * (scale - dx) + cell(cx + 1, cy) * dx
    b = cell(cx, cy + 1) * (scale - dx) + cell(cx + 1, cy + 1) * dx
    return (a * (scale - dy) + b * dy) // scale**2


def miptex(name, seed, fine, coarse, contrast):
    pixels = bytes(
        128 + ((2 * noise(x, y, fine, seed) + noise(x, y, coarse, seed + 1)) // 3 - 128)
        * contrast // 256
        for y in range(TILE) for x in range(TILE)
    )
    offsets, levels = [], []
    offset = 40
    side = TILE
    for _ in range(4):
        offsets.append(offset)
        levels.append(pixels)
        offset += len(pixels)
        pixels = bytes(
            sum(pixels[(y + dy) * side + x + dx] for dx, dy in ((0, 0), (1, 0), (0, 1), (1, 1))) // 4
            for y in range(0, side, 2) for x in range(0, side, 2)
        )
        side //= 2
    return struct.pack("<16s6I", name, TILE, TILE, *offsets) + b"".join(levels)


def build(panels, held_out):
    planes, plane_ids = [], {}

    def add_plane(axis, sign, distance):
        key = (axis, sign, distance)
        if key not in plane_ids:
            normal = [0, 0, 0]
            normal[axis] = sign
            plane_ids[key] = len(planes)
            planes.append(struct.pack("<4fi", *quake(normal), distance, (0, 2, 1)[axis]))
        return plane_ids[key]

    point_nodes, point_root = make_tree(ROOM, panels, add_plane, empty=-2, solid=-1)
    clip_nodes, clip_root = make_tree(
        transformed_bounds(ROOM, room=True),
        [transformed_bounds(panel, room=False) for panel in panels],
        add_plane, empty=-1, solid=-2,
    )

    vertices, edges, surfedges, faces, texinfo = [], [(0, 0)], [], [], []
    for material, bounds in enumerate((ROOM,) + panels):
        for axis, (low, high) in enumerate(bounds):
            u, v = [i for i in range(3) if i != axis]
            axes = [[float(i == j) for i in range(3)] for j in (u, v)]
            texture_index = len(texinfo)
            texinfo.append(struct.pack("<8fii", *quake(axes[0]), 0.0, *quake(axes[1]), 0.0,
                                       material, 0))
            for side, coordinate in enumerate((low, high)):
                toward_high = bool(side) if material else not side
                corners = [(0, 0), (1, 0), (1, 1), (0, 1)]
                if toward_high != (axis % 2 == 0):
                    corners.reverse()
                base = len(vertices)
                for a, b in corners:
                    vertex = [0, 0, 0]
                    vertex[axis], vertex[u], vertex[v] = coordinate, bounds[u][a], bounds[v][b]
                    vertices.append(quake(vertex))
                first = len(surfedges)
                for i in range(4):
                    surfedges.append(len(edges))
                    edges.append((base + i, base + (i + 1) % 4))
                plane = add_plane(axis, 1, coordinate)
                faces.append(struct.pack("<HHiHH4Bi", plane, int(not toward_high), first, 4,
                                         texture_index, 255, 255, 255, 255, -1))

    materials = [miptex(b"hall_wall", 303, 8, 16, 64)]
    if held_out:
        materials.append(miptex(b"held_out_panel", 241, 4, 16, 216))
    else:
        materials.extend([
            miptex(b"train_panel_a", 17, 4, 8, 246),
            miptex(b"train_panel_b", 53, 8, 16, 192),
            miptex(b"train_panel_c", 97, 4, 16, 176),
            miptex(b"train_panel_d", 131, 4, 8, 160),
        ])
    texture_directory = [struct.pack("<i", len(materials))]
    offset = 4 * (len(materials) + 1)
    for texture in materials:
        texture_directory.append(struct.pack("<i", offset))
        offset += len(texture)

    # Quake-coordinate world bounds and the single visible empty leaf.
    mins, maxs = (-64, -224, 0), (384, 224, 128)
    spawn = "192 0 24.03125" if held_out else "48 144 24.03125"
    entities = ('{\n"classname" "worldspawn"\n}\n'
                '{\n"classname" "info_player_start"\n'
                f'"origin" "{spawn}"\n"angle" "0"\n}}\n\0').encode("ascii")
    lumps = {
        0: entities,
        1: b"".join(planes),
        2: b"".join(texture_directory + materials),
        3: b"".join(struct.pack("<3f", *vertex) for vertex in vertices),
        4: b"\x01",
        5: b"".join(struct.pack("<i2h8h", *node, *mins, *maxs, 0, 0) for node in point_nodes),
        6: b"".join(texinfo),
        7: b"".join(faces),
        9: b"".join(struct.pack("<i2h", *node) for node in clip_nodes),
        10: (struct.pack("<ii6h2H4B", -2, -1, *mins, *maxs, 0, 0, 0, 0, 0, 0)
             + struct.pack("<ii6h2H4B", -1, 0, *mins, *maxs, 0, len(faces), 0, 0, 0, 0)),
        11: b"".join(struct.pack("<H", i) for i in range(len(faces))),
        12: b"".join(struct.pack("<2H", *edge) for edge in edges),
        13: b"".join(struct.pack("<i", edge) for edge in surfedges),
        14: struct.pack("<9f7i", *mins, *maxs, 0, 0, 0,
                        point_root, clip_root, -1, -1, 1, 0, len(faces)),
    }
    header = bytearray(struct.pack("<i", 29))
    payload = bytearray()
    for index in range(15):
        data = lumps.get(index, b"")
        header.extend(struct.pack("<ii", 124 + len(payload) if data else 0, len(data)))
        payload.extend(data)
    return header + payload


if __name__ == "__main__":
    fixtures = Path(__file__).resolve().parents[1] / "crates/mantis_lab/fixtures"
    (fixtures / "vision_hall_train.bsp").write_bytes(build(TRAIN, held_out=False))
    (fixtures / "vision_hall_eval.bsp").write_bytes(build(HELD_OUT, held_out=True))
