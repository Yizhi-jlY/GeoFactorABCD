"""Write a GLB with the measured RGB point set and semantic furniture wireframe nodes."""
from __future__ import annotations

import argparse
import json
import struct
from pathlib import Path

import numpy as np
from geometry_core import wall_plane_lwh_mapping

AXIS_COLORS={"L":[1.0,0.08,0.08,1.0],"W":[0.08,0.9,0.18,1.0],"H":[0.08,0.3,1.0,1.0]}
EDGE_INDICES={"L":[0,1,2,3,4,5,6,7],
              "W":[0,2,1,3,4,6,5,7],
              "H":[0,4,1,5,2,6,3,7]}


def _corners(obj:dict)->np.ndarray:
    c=np.asarray(obj.get("center") or [],dtype=float)
    if c.shape!=(3,): return np.empty((0,3))
    if obj.get("geometry_model")=="wall_plane":
        plane=obj.get("wall_plane") or {}
        if plane.get("status")!="fitted_observed_plane": return np.empty((0,3))
        center=np.asarray(plane["center"],dtype=float)
        u=np.asarray(plane["basis_u"],dtype=float); v=np.asarray(plane["basis_v"],dtype=float)
        a,b=plane.get("plane_extents",[None,None])
        if a is None or b is None: return np.empty((0,3))
        return np.array([center+su*a*0.5*u+sv*b*0.5*v for sv in (-1,1) for su in (-1,1)])
    ext=obj.get("observed_extent") or {}
    dims={}
    for axis in ("L","W","H"):
        d=(obj.get("dimensions") or {}).get(axis,{})
        dims[axis]=d.get("value")
        if dims[axis] is None: dims[axis]=ext.get(axis)
    if any(dims[a] is None for a in ("L","W","H")): return np.empty((0,3))
    axes={}
    for k in ("L","W","H"):
        vector=np.asarray((obj.get("local_axes") or {}).get(k,[0,0,0]),dtype=float).reshape(-1)
        # Horizontal furniture directions are stored in the room XY plane.
        if vector.size==2 and k in {"L","W"}:
            vector=np.r_[vector,0.0]
        if vector.size!=3:
            return np.empty((0,3))
        axes[k]=vector
    if any(np.linalg.norm(v)<1e-8 for v in axes.values()): return np.empty((0,3))
    axes={k:v/np.linalg.norm(v) for k,v in axes.items()}
    pts=[]
    for z in (-.5,.5):
        for y in (-.5,.5):
            for x in (-.5,.5):
                pts.append(c+x*dims["L"]*axes["L"]+y*dims["W"]*axes["W"]+z*dims["H"]*axes["H"])
    return np.asarray(pts)


def _append(buffer:bytearray,data:bytes,alignment:int=4)->tuple[int,int]:
    while len(buffer)%alignment: buffer.append(0)
    offset=len(buffer); buffer.extend(data)
    return offset,len(data)


class _GlbBuilder:
    def __init__(self):
        self.bin=bytearray(); self.views=[]; self.accessors=[]

    def accessor(self,data:np.ndarray,component_type:int,type_name:str,normalized:bool=False,
                 target:int|None=None,add_minmax:bool=False)->int:
        arr=np.ascontiguousarray(data)
        off,length=_append(self.bin,arr.tobytes(),4)
        view={"buffer":0,"byteOffset":off,"byteLength":length}
        if target is not None: view["target"]=target
        view_id=len(self.views); self.views.append(view)
        acc={"bufferView":view_id,"componentType":component_type,"count":int(arr.shape[0]),
             "type":type_name,"normalized":normalized}
        if add_minmax:
            acc["min"]=arr.min(axis=0).astype(float).tolist()
            acc["max"]=arr.max(axis=0).astype(float).tolist()
        acc_id=len(self.accessors); self.accessors.append(acc)
        return acc_id

    def write(self,path:Path,gltf:dict)->None:
        while len(self.bin)%4: self.bin.append(0)
        gltf["buffers"]=[{"byteLength":len(self.bin)}]
        gltf["bufferViews"]=self.views
        gltf["accessors"]=self.accessors
        raw=json.dumps(gltf,separators=(",",":"),ensure_ascii=False).encode("utf-8")
        while len(raw)%4: raw+=b" "
        total=12+8+len(raw)+8+len(self.bin)
        with path.open("wb") as f:
            f.write(struct.pack("<4sII",b"glTF",2,total))
            f.write(struct.pack("<II",len(raw),0x4E4F534A)); f.write(raw)
            f.write(struct.pack("<II",len(self.bin),0x004E4942)); f.write(self.bin)


def export(pointcloud_npz:Path,predictions_path:Path,out_path:Path)->dict:
    cloud=np.load(pointcloud_npz,allow_pickle=False)
    points=cloud["xyz"].astype(np.float32); colors=cloud["rgb"].astype(np.uint8)
    if len(points)==0:
        raise RuntimeError("cannot export a scene GLB without observed RGB points")
    preds=json.loads(predictions_path.read_text(encoding="utf-8"))
    b=_GlbBuilder()
    pos=b.accessor(points,5126,"VEC3",target=34962,add_minmax=True)
    col=b.accessor(colors,5121,"VEC3",normalized=True,target=34962)
    nodes=[{"name":"R01_office_observed_RGB_point_cloud","mesh":0,
            "extras":{"semantic":"observed_room_surfaces","physical_object_id":None,
                      "reconstruction_status":"partial_observed_surfaces_only",
                      "color_source":"original RGB multi-view projection"}}]
    meshes=[{"name":"R01_office_observed_RGB_point_cloud",
             "primitives":[{"attributes":{"POSITION":pos,"COLOR_0":col},"mode":0}]}]
    materials=[]
    material_ids={}
    for axis,rgba in AXIS_COLORS.items():
        material_ids[axis]=len(materials)
        materials.append({"name":f"dimension_axis_{axis}","pbrMetallicRoughness":{"baseColorFactor":rgba,
                         "metallicFactor":0.0,"roughnessFactor":1.0},
                         "extensions":{"KHR_materials_unlit":{}}})
    for obj in preds.get("objects",[]):
        if obj.get("geometry_model")=="observed_point_anchor" and obj.get("center") is not None:
            anchor=np.asarray(obj["center"],dtype=np.float32).reshape(1,3)
            anchor_pos=b.accessor(anchor,5126,"VEC3",target=34962,add_minmax=True)
            material=len(materials)
            materials.append({"name":"sparse_observed_point_anchor","pbrMetallicRoughness":{
                "baseColorFactor":[1.0,0.72,0.18,1.0],"metallicFactor":0.0,"roughnessFactor":1.0},
                "extensions":{"KHR_materials_unlit":{}}})
            mesh_idx=len(meshes)
            meshes.append({"name":f"{obj['physical_object_id']}_{obj['name']}_observed_point_anchor",
                "primitives":[{"attributes":{"POSITION":anchor_pos},"mode":0,"material":material}]})
            nodes.append({"name":f"{obj['physical_object_id']}__{obj['name']}__sparse_observed_anchor",
                "mesh":mesh_idx,"extras":{"physical_object_id":obj["physical_object_id"],
                    "semantic_name":obj.get("name"),"category":obj.get("category"),
                    "center":obj.get("center"),"center_source":obj.get("center_source"),
                    "L":None,"W":None,"H":None,"units":obj.get("scale_source"),
                    "geometry_model":"observed_point_anchor",
                    "observed_anchor_point_count":obj.get("observed_anchor_point_count"),
                    "reconstruction_status":"point marker from mask-supported observed points only; no box or synthetic surface"}})
            continue
        corners=_corners(obj)
        if len(corners)<4: continue
        corner_accessor=b.accessor(corners.astype(np.float32),5126,"VEC3",target=34962,add_minmax=True)
        primitives=[]
        axes=("L","H") if obj.get("geometry_model")=="wall_plane" else ("L","W","H")
        plane_mapping=wall_plane_lwh_mapping(obj.get("wall_plane") or {}) if obj.get("geometry_model")=="wall_plane" else None
        for axis in axes:
            pair_indices=EDGE_INDICES[axis]
            # Wall plane has four vertices with two edge directions only.
            if len(corners)==4:
                pair_indices=[index for pair in plane_mapping["edge_pairs"][axis] for index in pair]
            idx=b.accessor(np.asarray(pair_indices,dtype=np.uint16),5123,"SCALAR",target=34963)
            primitives.append({"attributes":{"POSITION":corner_accessor},"indices":idx,
                               "mode":1,"material":material_ids[axis]})
        mesh_idx=len(meshes)
        meshes.append({"name":f"{obj['physical_object_id']}_{obj['name']}_observed_extent_wireframe",
                       "primitives":primitives})
        dim_meta={k:(obj.get("dimensions") or {}).get(k,{}) for k in ("L","W","H")}
        extras={"physical_object_id":obj["physical_object_id"],"room_id":obj.get("room_id"),
                "semantic_name":obj.get("name"),"category":obj.get("category"),
                "L":dim_meta["L"].get("value"),"W":dim_meta["W"].get("value"),
                "H":dim_meta["H"].get("value"),"units":dim_meta["L"].get("unit"),
                "observed_extent":obj.get("observed_extent"),"center":obj.get("center"),
                "yaw_rad":obj.get("yaw_rad"),"local_axes":obj.get("local_axes"),
                "scale_source":obj.get("scale_source"),"scale_confidence":obj.get("scale_confidence"),
                "axis_confidence":obj.get("axis_confidence"),
                "surface_completeness":obj.get("surface_completeness"),
                "geometry_model":obj.get("geometry_model"),
                "reconstruction_status":"partial_observed_surface_wireframe; no synthetic furniture surface"}
        nodes.append({"name":f"{obj['physical_object_id']}__{obj['name']}","mesh":mesh_idx,"extras":extras})
    root_index=len(nodes)
    nodes.append({"name":"R01_office_Zup_to_GLTF_Yup","children":list(range(root_index)),
                  "rotation":[-0.70710678,0.0,0.0,0.70710678],
                  "extras":{"source_coordinate_frame":"X/Y horizontal, Z up",
                            "glTF_coordinate_frame":"rotated to Y-up by this root node"}})
    gltf={"asset":{"version":"2.0","generator":"GeoFactor office blind V2"},
          "scene":0,"scenes":[{"name":"R01_office","nodes":[root_index]}],
          "nodes":nodes,"meshes":meshes,"materials":materials,
          "extensionsUsed":["KHR_materials_unlit"]}
    out_path.parent.mkdir(parents=True,exist_ok=True); b.write(out_path,gltf)
    return {"path":str(out_path),"bytes":out_path.stat().st_size,"n_point_vertices":len(points),
            "n_physical_object_nodes":len(nodes)-2,"semantic_nodes":[n["name"] for n in nodes[1:-1]],
            "glb_magic":"glTF","glb_version":2}


def main()->int:
    ap=argparse.ArgumentParser()
    ap.add_argument("--pointcloud",type=Path,required=True)
    ap.add_argument("--predictions",type=Path,required=True)
    ap.add_argument("--out",type=Path,required=True)
    args=ap.parse_args()
    result=export(args.pointcloud,args.predictions,args.out)
    print(json.dumps(result,ensure_ascii=False))
    return 0


if __name__=="__main__":
    raise SystemExit(main())
