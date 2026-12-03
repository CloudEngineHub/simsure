# Test fixture credits

`staged/` holds six objects in the staged layout the converter reads. They are test
data only. Each keeps its upstream licence; none is covered by the repo's MIT licence.

All six are modified from the upstream model: split into parts and re-exported as OBJ
with an atlas per part, plus joint and part metadata. The four Objaverse objects were
staged by `simsure.sources.objaverse` (joints authored by SimSure). The two ABO objects
were staged by `simsure.sources.uniphys` from UniPhys-40K (joints and parts annotated
by UniPhys-40K). In the Objaverse records, the `authored.package` path was shortened to
`pkg`.

| Fixture dir | Object | Source | Upstream | Licence | Credit |
| --- | --- | --- | --- | --- | --- |
| `015e1461452a4b4aa79048cd192c52e7` | "hvs cover" (DVD case) | Objaverse 1.0 (Sketchfab) | https://sketchfab.com/3d-models/015e1461452a4b4aa79048cd192c52e7 | CC0 1.0 | tackboardmindshow (https://sketchfab.com/tackboardmindshow) |
| `33e60e9c177f46a08790bf1c6fd77511` | "Dresser" | Objaverse 1.0 (Sketchfab) | https://sketchfab.com/3d-models/33e60e9c177f46a08790bf1c6fd77511 | CC BY 4.0 | Emurga (https://sketchfab.com/Emurga) |
| `c2b22722e149416bacf7420a59cb472b` | "Night Stand" | Objaverse 1.0 (Sketchfab) | https://sketchfab.com/3d-models/c2b22722e149416bacf7420a59cb472b | CC BY 4.0 | Violet-Boom & NomnomKing (https://sketchfab.com/violetboom) |
| `d592ce42cbb14362b7a13308f9da2a5c` | "Alacena Cocina" | Objaverse 1.0 (Sketchfab) | https://sketchfab.com/3d-models/d592ce42cbb14362b7a13308f9da2a5c | CC BY 4.0 | Jorge Sakaino (https://sketchfab.com/jorgesakaino) |
| `UP_00002282` | Writing Desk with Drawer | ABO, via UniPhys-40K | ABO item `B07GFFKRSD`; UniPhys-40K `UP_00002282` (https://huggingface.co/datasets/breezexian/UniPhys-40K) | mesh: CC BY 4.0 (ABO); part/physics annotations: CC BY 4.0 (UniPhys-40K) | Amazon Berkeley Objects, Collins et al., CVPR 2022 (https://amazon-berkeley-objects.s3.amazonaws.com/index.html); UniPhysGen authors, arXiv:2607.13586 |
| `UP_00003230` | Two-Door Bedside Cabinet | ABO, via UniPhys-40K | ABO item `B079VMH24K`; UniPhys-40K `UP_00003230` (https://huggingface.co/datasets/breezexian/UniPhys-40K) | mesh: CC BY 4.0 (ABO); part/physics annotations: CC BY 4.0 (UniPhys-40K) | Amazon Berkeley Objects, Collins et al., CVPR 2022 (https://amazon-berkeley-objects.s3.amazonaws.com/index.html); UniPhysGen authors, arXiv:2607.13586 |

Licences: CC0 1.0 https://creativecommons.org/publicdomain/zero/1.0/ ·
CC BY 4.0 https://creativecommons.org/licenses/by/4.0/

Licence sources, checked 2026-12-03: the Objaverse 1.0 annotation shards
(`hf-objaverse-v1/metadata`, field `license`); the ABO dataset licence (CC BY 4.0);
the UniPhys-40K `LICENSE` (original annotations CC BY 4.0, upstream assets keep their
own terms) and each object's `uniphys.source` field (`dataset: ABO`).
