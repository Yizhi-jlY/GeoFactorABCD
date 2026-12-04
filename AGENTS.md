# Research workflow

- Keep source inputs, inference outputs, frozen predictions, and independent evaluator data in separate paths.
- Use only RGB/video/floorplan inputs and explicitly provided room-dimension anchors during inference.
- Do not read furniture measurements or sealed Ground Truth before prediction freeze.
- Freeze and SHA-256 hash predictions before the independent evaluator reads its private table.
- Never use evaluation values to tune inference parameters. A room dimension used as a calibration anchor cannot also be reported as independent accuracy evidence.
- Keep metric estimates labeled as approximate estimates, never as measurements.
- Do not commit office media, model weights, run outputs, room dimensions, furniture measurements, or evaluator data.
- The separate M0/A/B/M4 furniture-prior and fusion research runner is excluded from this V2.5 line.
