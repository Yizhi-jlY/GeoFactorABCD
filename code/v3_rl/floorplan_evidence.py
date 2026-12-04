"""Pure validation helpers for Qwen-read floorplan dimension candidates."""
from __future__ import annotations

import math
from typing import Any


def unit_value_m(value: Any, unit: Any) -> float | None:
    try:number=float(value)
    except (TypeError,ValueError):return None
    if not math.isfinite(number) or number<=0:return None
    unit=str(unit or "").strip().lower().replace("米","m").replace("厘米","cm").replace("毫米","mm")
    factor={"m":1.0,"meter":1.0,"meters":1.0,"cm":0.01,"mm":0.001,
            "ft":0.3048,"feet":0.3048}.get(unit)
    if factor is None:return None
    result=number*factor
    return result if 0.1<=result<=100.0 else None


def normalize_room_anchor_candidates(rows: list[dict], axis_mapping: dict | None,
                                     minimum_confidence: float=0.75,
                                     default_source: str="qwen_floorplan_vision") -> list[dict]:
    """Keep only explicit, unit-bearing room dimensions with supported axes."""
    if isinstance(rows,dict):rows=[rows]
    if not isinstance(rows,list):rows=[]
    mapping=axis_mapping if isinstance(axis_mapping,dict) else {}
    normalized=[]
    for index,row in enumerate(rows):
        if not isinstance(row,dict):continue
        anchor_id=str(row.get("anchor_id",f"plan_dim_{index+1}"))
        axis=row.get("room_axis",row.get("axis",mapping.get(anchor_id)))
        aliases={"room_length":"long_axis","length":"long_axis","x":"long_axis",
                 "room_width":"short_axis","width":"short_axis","y":"short_axis"}
        axis=aliases.get(str(axis),str(axis))
        if axis not in {"long_axis","short_axis"}:continue
        value=row.get("dimension_value_m")
        if value is None:value=unit_value_m(row.get("value",row.get("dimension_value")),row.get("unit"))
        else:value=unit_value_m(value,"m")
        if value is None:continue
        source=str(row.get("source",default_source))
        try:confidence=float(row.get("confidence",row.get("ocr_confidence",1.0 if source=="user_config" else 0.0)))
        except (TypeError,ValueError):confidence=0.0
        if not math.isfinite(confidence) or not 0.0<=confidence<=1.0 or confidence<minimum_confidence:continue
        uncertainty=row.get("measurement_uncertainty_m")
        try:uncertainty=float(uncertainty) if uncertainty is not None else None
        except (TypeError,ValueError):uncertainty=None
        normalized.append({"anchor_id":anchor_id,"dimension_value_m":value,"room_axis":axis,
            "label_text":str(row.get("label_text",row.get("dimension_text","")))[:120],
            "source":source,"confidence":confidence,"measurement_uncertainty_m":uncertainty,
            "dimension_line_evidence":str(row.get("dimension_line_evidence",row.get("rationale","")))[:300]})
    accepted=[]
    for axis in ("long_axis","short_axis"):
        group=[x for x in normalized if x["room_axis"]==axis]
        if not group:continue
        values=[x["dimension_value_m"] for x in group]
        if len(values)>1 and max(values)-min(values)>max(0.05,0.03*max(values)):
            continue
        accepted.append(max(group,key=lambda x:x["confidence"]))
    return accepted
