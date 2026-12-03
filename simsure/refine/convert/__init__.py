"""The release converter: a staged source object -> a simulatable MJCF on one arm.

`converter_for(oid, arm, out_root, src_root)` builds a :class:`Converter`; `run()` writes
`<out_root>/<name>/model.xml`, its meshes and `convert_info.json`, and returns the info.
An arm is a set of repairs (`core.arms`): `release_v6` is the release pipeline's main arm,
`S0` the source as given. Every source reaches here through the staged PhysX layout
(`<src_root>/<oid>/{<oid>.urdf, <oid>.json, partobj/<i>/}`), written by its stager.

What a build does, in order (`build.Converter.run`):

* **Read** the URDF and the source JSON (`source`), group links into rigid bodies and
  pick the target joint (`joints`, `roles`).
* **Frame and scale**: +Y up in the source, Z up in the model, metres. The scale comes
  from the declared size, else the VLM prior, else the raw extent (`frame`).
* **Colliders** per part: the visual mesh, or CoACD hulls with the repairs that
  thicken slivers, retry on wafers and keep cavities (`hulls`, `emit`).
* **Mass** from per-part density and material, or the VLM prior's masses (`mass`).
* **Joints**: ranges and directions (`joints`), then the carve of the leaf colliders.
* **Finish**: the rest pose, the rest-overlap clearing, then the joint resistance sized
  on the compiled model (`mjcf_edit`).

The meshes are non-watertight, so volume always comes from convex hulls, and their
normalised size is rescaled by the declared height.

Import names from the submodule that defines them (`convert.build.converter_for`).
"""
