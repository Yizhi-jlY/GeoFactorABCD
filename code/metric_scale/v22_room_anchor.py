"""Fit indoor wall pairs before converting their spacing into metres."""
import itertools
import numpy as np
from .common import fit_log_scale,ci

def vertical_planes(points, seed=42, threshold=.018, max_tilt=16):
    rng=np.random.default_rng(seed)
    p=points[rng.choice(len(points),min(18000,len(points)),replace=False)]
    planes=[]
    for _ in range(9):
        if len(p)<450: break
        triples=p[rng.integers(0,len(p),(850,3))]
        n=np.cross(triples[:,1]-triples[:,0],triples[:,2]-triples[:,0])
        norm=np.linalg.norm(n,axis=1)
        n=n/np.maximum(norm[:,None],1e-12)
        valid=(norm>1e-8)&(np.abs(n[:,2])<np.sin(np.deg2rad(max_tilt)))
        n=n[valid]; a=triples[valid,0]
        if not len(n):break
        d=(n*a).sum(axis=1)
        best=-1; vector=None; offset=None
        for i in range(0,len(n),40):
            dd=np.abs(p@n[i:i+40].T-d[i:i+40])
            hits=(dd<threshold).sum(axis=0)
            j=int(np.argmax(hits))
            if hits[j]>best:best=int(hits[j]);vector=n[i+j];offset=d[i+j]
        mask=np.abs(p@vector-offset)<threshold
        if mask.sum()<340:break
        sample=p[mask]
        _,_,axes=np.linalg.svd(sample-np.median(sample,axis=0),full_matrices=False)
        # Wall separation is measured horizontally even when the raw plane is slightly tilted.
        normal=axes[-1]
        if np.dot(normal,vector)<0:normal=-normal
        if abs(normal[2])>np.sin(np.deg2rad(max_tilt)):
            p=p[~mask];continue
        h=normal[:2]/np.linalg.norm(normal[:2])
        tangent=np.array([-h[1],h[0]])
        uv=sample[:,:2]@tangent
        base=sample[:,2]<.25
        zh=np.quantile(sample[:,2],[.04,.96])
        normal_coord=sample[:,:2]@h
        center=np.median(normal_coord)
        # Ground-level coverage comes from actual floor-height witness points.
        planes.append({"index":len(planes),"normal_xy":h.tolist(),"normal_3d":normal.tolist(),
                       "signed_offset_relative":float(center),"n_points":int(len(sample)),
                       "z_range":zh.tolist(),"tangent_range":np.quantile(uv,[.04,.96]).tolist(),
                       "floor_contact_fraction":float(np.mean(base)),
                       "plane_residual_median":float(np.median(np.abs((sample-np.median(sample,axis=0))@normal))),
                       "_points":sample})
        p=p[~mask]
    return planes

def room_pairs(planes, points, cameras, cfg):
    floor=points[np.abs(points[:,2])<.035]
    pair_rows=[]
    for a,b in itertools.combinations(planes,2):
        n=np.array(a["normal_xy"]); m=np.array(b["normal_xy"])
        angle=float(np.rad2deg(np.arccos(np.clip(abs(n@m),0,1))))
        if angle>cfg["angular_pair_tolerance_deg"]:continue
        axis=n+m*np.sign(n@m);axis/=np.linalg.norm(axis)
        t=np.array([-axis[1],axis[0]])
        pa,pb=a["_points"],b["_points"]
        sa,sb=sorted([np.median(pa[:,:2]@axis),np.median(pb[:,:2]@axis)])
        extent=sb-sa
        if extent<.30:continue
        ea,eb=[np.quantile(p[:,:2]@t,[.04,.96]) for p in (pa,pb)]
        shared=max(0.,min(ea[1],eb[1])-max(ea[0],eb[0]))
        floor_coord=floor[:,:2]@axis
        w=min(.07,.12*extent)
        good=(floor_coord>=sa-w)&(floor_coord<=sb+w)
        floor_bins=np.unique(np.clip(((floor_coord[good]-sa)/extent*12).astype(int),0,11))
        floor_span=len(floor_bins)/12
        camera_coord=cameras[:,:2]@axis
        bracket=float(np.mean((camera_coord>sa-.06)&(camera_coord<sb+.06)))
        wall_z_span=min(*(p["z_range"][1]-p["z_range"][0] for p in (a,b)))
        witnesses=[int((np.abs(floor_coord-s)<w).sum()) for s in (sa,sb)]
        n_support=min(len(pa),len(pb))
        witness_fraction=min(witnesses)/max(n_support,1)
        accepted=bool(shared>=cfg["min_wall_shared_span"] and wall_z_span>=.36
            and floor_span>=cfg["min_floor_span"] and witness_fraction>=cfg["min_boundary_witness"]
            and bracket>=.80 and n_support>=18000*cfg["min_support_ratio"])
        quality=shared*wall_z_span*np.sqrt(n_support)*bracket
        pair_rows.append({"planes":[a["index"],b["index"]],"axis":axis.tolist(),
                          "extent_relative":float(extent),"normal_angle_deg":angle,
                          "room_camera_bracket_fraction":bracket,"wall_overlap_span":float(shared),
                          "vertical_overlap_evidence":float(wall_z_span),"floor_bins_fraction":floor_span,
                          "floor_boundary_witness_counts":witnesses,"floor_boundary_witness_fraction":witness_fraction,
                          "status":"complete_candidate" if accepted else "partial_extent","quality":float(quality)})
    return pair_rows

def solve(points, cameras, anchor, cfg, boot=500, seed=42, objects=()):
    if not anchor.get("room_anchors",{}).get("enabled"):
        return {"status":"missing_anchor_config","estimated_m_per_unit":None},[]
    records=anchor["room_anchors"]["dimensions"]
    order=("room_length","room_width")
    target=np.array([records[k]["value_m"] for k in order],float)
    if not np.all(np.isfinite(target)&(target>0)):
        raise ValueError("room anchor values must be finite positive metres")
    planes=vertical_planes(points,seed,cfg["distance_threshold_relative"],cfg["max_tilt_deg"])
    pairs=room_pairs(planes,points,cameras,cfg)
    candidates=[]
    for a,b in itertools.permutations(pairs,2):
        if len(set(a["planes"]+b["planes"]))!=4:continue
        perpendicular=abs(float(np.dot(a["axis"],b["axis"])))
        if perpendicular>np.sin(np.deg2rad(15)):continue
        rr=np.array([x["extent_relative"] for x in (a,b)])
        log_ratio=np.log(target/rr)
        scale,loss=fit_log_scale(log_ratio,[.10,.10],[1,1])
        complete=all(x["status"]=="complete_candidate" for x in (a,b))
        candidates.append({"pairs":[a["planes"],b["planes"]],"residual_log":(scale-log_ratio).tolist(),
            "scale":float(np.exp(scale)),"objective":loss,"complete":complete,"quality":a["quality"]+b["quality"],
            "distance_log_disagreement":float(abs(np.diff(log_ratio)[0])),"extents_relative":rr.tolist()})
    candidates.sort(key=lambda x:(not x["complete"],x["objective"],-x["quality"]))
    selected=candidates[0] if candidates else None
    admitted=bool(selected and selected["complete"] and selected["distance_log_disagreement"]<=cfg["anchor_log_disagreement"])
    result={"status":"estimated_from_observed_wall_pairs" if admitted else "partial_extent_or_inconsistent_wall_pairs",
        "estimated_m_per_unit":selected["scale"] if admitted else None,"candidate":selected,
        "all_axis_assignments":candidates,"vertical_planes":[{k:v for k,v in p.items() if k!="_points"} for p in planes],
        "wall_pairs":pairs,"measurements_are_calibration_inputs":True,"independent_room_evaluation_axes":[],
        "measurement_uncertainty_m":{k:records[k].get("measurement_uncertainty_m") for k in order},
        "geographic_north_verified":False,"supporting_anchors":list(order) if admitted else []}
    if admitted:
        # Refit each fixed wall using bootstrap subsamples. Unknown measurement uncertainty is separately stress tested.
        rng=np.random.default_rng(seed); values=[]
        for _ in range(boot):
            d=[]
            for indices in selected["pairs"]:
                row=next(p for p in pairs if p["planes"]==indices)
                axis=np.asarray(row["axis"])
                med=[np.median(rng.choice(planes[i]["_points"][:,:2]@axis,500,replace=True)) for i in indices]
                d.append(abs(med[1]-med[0]))
            values.append(np.exp(fit_log_scale(np.log(target/d),[.10,.10],[1,1])[0]))
        result["wall_bootstrap_ci95"]=ci(values)
        width=max(.10,selected["distance_log_disagreement"]/2)
        result["ci95"]= (np.asarray(result["wall_bootstrap_ci95"])*np.exp([-width,width])).tolist()
        result["ci95_kind"]="wall bootstrap expanded by geometry sensitivity; measurement uncertainty remains unknown"
        result["measurement_sensitivity_scale_per_1_percent"]=float(selected["scale"]*.01)
        result["mean_normalized_residual"]=float(np.mean(np.abs(selected["residual_log"]))/.10)
        result["confidence"]="low" if any(x is None for x in result["measurement_uncertainty_m"].values()) else "moderate"
        result["anchor_residuals_m"]=(selected["scale"]*np.asarray(selected["extents_relative"])-target).tolist()
    else:
        # A doorway-to-window vector disambiguates the transverse width axis without using anchor magnitudes.
        fixed={cat:sorted([o for o in objects if o["category"]==cat and o.get("center")],
               key=lambda o:(-o["observed_views"],o["physical_object_id"])) for cat in ("door","window")}
        if all(fixed.values()):
            door,window=(fixed[k][0] for k in ("door","window"))
            track=np.asarray(window["center"][:2])-np.asarray(door["center"][:2])
            direction=track/max(np.linalg.norm(track),1e-9)
            is_width=lambda x: abs(float(np.dot(direction,x["axis"])))<=np.sin(np.deg2rad(15))
            width=sorted([x for x in pairs if is_width(x) and x["status"]=="complete_candidate"],
                         key=lambda x:-x["quality"])
            longitudinal=[x for x in pairs if abs(float(np.dot(direction,x["axis"])))>=np.cos(np.deg2rad(15))]
            if len(width)>=2 and min(door["observed_views"],window["observed_views"])>=3:
                extents=np.array([x["extent_relative"] for x in width])
                scale=float(target[1]/width[0]["extent_relative"])
                alternative_scales=target[1]/extents
                if np.ptp(np.log(alternative_scales))<=cfg["anchor_log_disagreement"]:
                    result.update(status="estimated_from_width_only_length_partial",estimated_m_per_unit=scale,
                        confidence="low", supporting_anchors=["room_width"],
                        ci95=(np.array([min(alternative_scales),max(alternative_scales)])*np.exp([-.12,.12])).tolist(),
                        ci95_kind="geometry sensitivity envelope across supported wall pairs, not a calibrated 95% interval",
                        width_axis_evidence={"door":door["physical_object_id"],"window":window["physical_object_id"],
                           "axis_direction":direction.tolist(),"selected_width_pair":width[0],"alternate_scales":alternative_scales.tolist()},
                        length_status="partial_extent_or_absent_opposing_end_wall",longitudinal_pairs=longitudinal,
                        anchor_residuals_m={"room_width":float(scale*width[0]["extent_relative"]-target[1]),"room_length":None},
                        mean_normalized_residual=float(np.std(np.log(alternative_scales))/.12))
    return result,planes

