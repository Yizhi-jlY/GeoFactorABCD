"""Text-prompt SAM3; original pixel coordinates and per-instance masks."""
import numpy as np
def segment(image_path,phrases,out_dir):
    from PIL import Image
    from pathlib import Path
    from sam3.model_builder import build_sam3_image_model
    from sam3.model.sam3_image_processor import Sam3Processor
    model=Sam3Processor(build_sam3_image_model())
    im=Image.open(image_path).convert("RGB")
    output=Path(out_dir); output.mkdir(parents=True,exist_ok=False)
    records=[]
    for pi,prompt in enumerate(phrases):
        state=model.set_image(im)
        o=model.set_text_prompt(state=state,prompt=prompt)
        for j,(mask,box,score) in enumerate(zip(o["masks"],o["boxes"],o["scores"])):
            filename=f"mask_{pi}_{j}.npy"
            np.save(output/filename,mask.detach().cpu().numpy().squeeze().astype(bool))
            records.append({"category":prompt,"mask":filename,"box_xyxy":box.detach().cpu().tolist(),"score":float(score)})
    return {"width":im.width,"height":im.height,"instances":records}
