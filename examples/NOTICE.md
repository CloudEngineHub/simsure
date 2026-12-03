# Example credits

`cabinet_mjcf/` and `drawer_urdf/` are hand-built for this repo and are covered by its
MIT licence.

The other eight example dirs hold models built from upstream 3D assets. They are
examples only. Each keeps its upstream licence; none is covered by the repo's MIT
licence.

All eight are modified from the upstream model: rebuilt as an MJCF model (scaled, split
into parts, given collision meshes, masses and joints) by the SimSure Refiner. Seven are
SimSure-100K models (`sim/fixed_main/` of the released asset, only the files `model.xml`
names). `bedside_cabinet_raw` is the same cabinet built without any refinement. For the
three articulated Objaverse objects the joints were authored by SimSure. The bedside
cabinet was staged by `simsure.sources.uniphys` from UniPhys-40K (joints and parts
annotated by UniPhys-40K). In the three rigid Objaverse records, the
`convert_info.json` package path was shortened to `pkg_rigid`.

| Example dir | Object | SimSure-100K id | Source | Upstream | Licence | Credit |
| --- | --- | --- | --- | --- | --- | --- |
| `park_bench_rigid_standing` | "Low Poly Park Bench" | `objaverse/65389f99cf724857badfb955bdaf1592` | Objaverse 1.0 (Sketchfab) | https://sketchfab.com/3d-models/65389f99cf724857badfb955bdaf1592 | CC BY 4.0 | Bachtiar_A (https://sketchfab.com/Bachtiar_A) |
| `screwdriver_rigid_unposed` | "Screwdriver" | `objaverse/6d723cd51098458e90036f41d61adb7f` | Objaverse 1.0 (Sketchfab) | https://sketchfab.com/3d-models/6d723cd51098458e90036f41d61adb7f | CC BY 4.0 | Jiří Kuba (https://sketchfab.com/kuba.jirka) |
| `wall_lamp_rigid_mounted` | "Бра 96046 Eglo" (wall lamp) | `objaverse/7488996244fe4282bd129aee0323a76e` | Objaverse 1.0 (Sketchfab) | https://sketchfab.com/3d-models/7488996244fe4282bd129aee0323a76e | CC BY 4.0 | fedomo.ru (https://sketchfab.com/fedomo) |
| `fridge_articulated_standing` | "Aluminium Frigo" (fridge) | `objaverse_art/0e81ba2476c0471cb71e0905998a5c0e` | Objaverse 1.0 (Sketchfab) | https://sketchfab.com/3d-models/0e81ba2476c0471cb71e0905998a5c0e | CC BY 4.0 | FractDesign - Huguet Rémi (https://sketchfab.com/blendercreation) |
| `sunglasses_articulated_unposed` | "Shades" (sunglasses) | `objaverse_art/5f846f26f73b436e8e35c0a1ce6eebc0` | Objaverse 1.0 (Sketchfab) | https://sketchfab.com/3d-models/5f846f26f73b436e8e35c0a1ce6eebc0 | CC BY 4.0 | fantasticfrontier (https://sketchfab.com/fantasticfrontier) |
| `door_articulated_mounted` | "Medieval Labyrinth - Door" | `objaverse_art/1ee0a9434b7a4fdc94fde9e762252b78` | Objaverse 1.0 (Sketchfab) | https://sketchfab.com/3d-models/1ee0a9434b7a4fdc94fde9e762252b78 | CC BY 4.0 | Phil_XG (https://sketchfab.com/phil_xg) |
| `bedside_cabinet_raw`, `bedside_cabinet_refined` | 3-Drawer Bedside Cabinet | `uniphys/UP_00000124` | ABO, via UniPhys-40K | ABO item `B07H8PTW71`; UniPhys-40K `UP_00000124` (https://huggingface.co/datasets/breezexian/UniPhys-40K) | mesh: CC BY 4.0 (ABO); part/physics annotations: CC BY 4.0 (UniPhys-40K) | Amazon Berkeley Objects, Collins et al., CVPR 2022 (https://amazon-berkeley-objects.s3.amazonaws.com/index.html); UniPhysGen authors, arXiv:2607.13586 |

Licence: CC BY 4.0 https://creativecommons.org/licenses/by/4.0/

Licence sources, checked 2026-12-03: the Objaverse 1.0 annotation shards
(`hf-objaverse-v1/metadata`, field `license`: `by` for all six uids); the ABO dataset
licence (CC BY 4.0); the UniPhys-40K `LICENSE` (original annotations CC BY 4.0, upstream
assets keep their own terms) and the object's `uniphys.source` field (`dataset: ABO`).
