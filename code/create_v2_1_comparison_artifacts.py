"""Create review screenshots comparing V2 and V2.1 selected-object projections."""
from __future__ import annotations

import json
import hashlib
from pathlib import Path

from PIL import Image,ImageDraw,ImageFont

ROOT=Path(__file__).resolve().parents[1]
V2_ROOT=ROOT.parent/"办公室图片_V2_blind"
COLORS={"L":(235,45,45),"W":(30,200,70),"H":(40,105,245)}
CASES=[
    ("沙发 / R01_sofa_01","IMG_20261201_155603","R01_sofa_01","sofa"),
    ("椅子 / R01_chair_01","IMG_20261201_155603","R01_chair_01","chair"),
    ("桌子 / R01_desk_01","IMG_20261201_155732","R01_desk_01","desk"),
    ("白板 / R01_whiteboard_02：没有边通过严格投影验证","IMG_20261201_155659","R01_whiteboard_02","whiteboard"),
]


def draw_edges(image:Image.Image, rows:list[dict], scale:float, offset:tuple[int,int],
               draw:ImageDraw.ImageDraw, font:ImageFont.FreeTypeFont)->int:
    count=0; ox,oy=offset
    for row in rows:
        for edge in row.get("edges",[]):
            if edge.get("status")!="visible_matched" or not edge.get("rendered_label"):
                continue
            pts=[(ox+p[0]*scale,oy+p[1]*scale) for p in edge.get("polyline_px",[])]
            if len(pts)<2:continue
            color=COLORS.get(edge.get("axis"),(255,255,255))
            draw.line(pts,fill=color,width=2,joint="curve")
            label=edge["rendered_label"]
            mid=pts[len(pts)//2];box=draw.textbbox(mid,label,font=font)
            draw.rectangle((box[0]-2,box[1]-1,box[2]+2,box[3]+1),fill=(12,18,26))
            draw.text(mid,label,fill=color,font=font)
            count+=1
    return count


def create()->dict:
    out=ROOT/"REVIEW"/"comparison_screenshots_final"
    if out.exists():raise FileExistsError(out)
    out.mkdir(parents=True)
    v2_annotations=json.loads((V2_ROOT/"dimension_annotations.json").read_text(encoding="utf-8"))
    strict=json.loads((ROOT/"dimension_overlay.json").read_text(encoding="utf-8"))
    try:
        title_font=ImageFont.truetype("C:/Windows/Fonts/msyh.ttc",22)
        small_font=ImageFont.truetype("C:/Windows/Fonts/msyh.ttc",16)
    except Exception:
        title_font=small_font=ImageFont.load_default()
    width,height,header,footer=640,480,42,28
    tile_height=header+height+footer
    sheet=Image.new("RGB",(2*width,len(CASES)*tile_height),"#0b1118")
    draw=ImageDraw.Draw(sheet)
    summary=[]
    for i,(label,stem,v21_pid,v2_prefix) in enumerate(CASES):
        y=i*tile_height
        draw.text((10,y+5),label,fill="white",font=title_font)
        source=ROOT/"blind_input"/"static_images"/(stem+".jpg")
        with Image.open(source) as raw:
            image=raw.convert("RGB"); original_size=image.size
            image.thumbnail((width,height),Image.Resampling.LANCZOS)
        scale=image.width/original_size[0]
        for side in range(2):
            x=side*width+(width-image.width)//2
            yy=y+header+(height-image.height)//2
            tile=image.copy();td=ImageDraw.Draw(tile)
            if side==0:
                baseline=V2_ROOT/"annotated"/"static"/(stem+"_dimensions.png")
                with Image.open(baseline) as prior:
                    tile=prior.convert("RGB");tile.thumbnail((width,height),Image.Resampling.LANCZOS)
                n=None
                cap="V2：原有全场景投影标注"
            else:
                entries=[v for v in strict["views"] if v["view_id"]==f"still:{stem}"
                         and v["physical_object_id"]==v21_pid]
                n=draw_edges(tile,entries,scale,(0,0),td,small_font)
                cap="V2.1：唯一物理实例的严格可见边" if n else "V2.1：没有匹配边，尺寸线不显示"
            sheet.paste(tile,(x,yy))
            draw.text((side*width+10,y+header+4),cap,fill="#63e5cf",font=small_font)
            footer=("来自 V2 原始标注" if side==0 else f"严格层显示边数：{n}；只标 relative，不表示米制")
            draw.text((side*width+10,y+header+height+4),footer,fill="#a8b8c3",font=small_font)
            summary.append({"case":label,"view_id":f"still:{stem}","side":"V2" if side==0 else "V2.1","drawn_edges":n})
    path=out/"v2_vs_v2_1_selected_object_projections.png"
    sheet.save(path,optimize=True)

    # A diagnostic-only rendering of the best whiteboard candidate edge, explicitly rejected by the strict visibility gate.
    source=ROOT/"blind_input"/"static_images"/"IMG_20261201_155603.jpg"
    annot=json.loads((ROOT/"dimension_annotations.json").read_text(encoding="utf-8"))
    rec=next(v for v in annot["views"] if v["physical_object_id"]=="R01_whiteboard_02" and v["view_id"]=="still:IMG_20261201_155603")
    edge=next(e for e in rec["edges"] if e.get("axis")=="L" and e.get("edge_index")==0)
    with Image.open(source) as im: probe=im.convert("RGB").copy()
    pd=ImageDraw.Draw(probe)
    points=[tuple(p) for p in edge["polyline_px"]]
    pd.line(points,fill=(255,45,45),width=5)
    note=(f"REJECTED WHITEBOARD CANDIDATE · edge match {edge['edge_match_score']:.2f} · "
          f"occluded {edge['occluded_ratio']:.2f} · axis confidence {edge['axis_confidence']:.2f} · no meter scale")
    pd.rectangle((8,8,probe.width-8,54),fill=(12,18,26));pd.text((18,18),note,fill=(255,100,100),font=small_font)
    probe.thumbnail((1280,960),Image.Resampling.LANCZOS)
    probe_path=out/"whiteboard_rejected_candidate_diagnostic.jpg";probe.save(probe_path,quality=92,optimize=True)
    manifest={"ground_truth_used":False,"prediction_files_modified":False,
        "prediction_freeze_sha256":hashlib.sha256((ROOT/"FINAL_PREDICTIONS_FROZEN.json").read_bytes()).hexdigest(),
        "comparison":summary,"whiteboard_candidate":{"status":edge["status"],"edge_match_score":edge["edge_match_score"],
            "occluded_ratio":edge["occluded_ratio"],"axis_confidence":edge["axis_confidence"],
            "final_action":"rejected from viewer overlay; diagnostic image is explicitly marked rejected"}}
    (out/"comparison_manifest.json").write_text(json.dumps(manifest,ensure_ascii=False,indent=2),encoding="utf-8")
    return {"screenshots":[path.name,probe_path.name],"cases":summary,"whiteboard_action":"rejected; no accepted whiteboard edge"}


if __name__=="__main__":
    print(json.dumps(create(),ensure_ascii=False))
